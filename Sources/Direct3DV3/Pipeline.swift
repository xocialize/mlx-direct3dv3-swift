// Port of upstream direct3d/pipeline.py (Direct3DV3Pipeline.__call__ and _generate_stage), for an RGBA cutout and a
// coarse mesh already in Direct3D-V3's frame (TRELLIS.2 output as it comes; see PLAN.md trap 9). Stages run 512, then
// 1024, then 1536, up to `resolution`; each voxelizes the previous stage's mesh, encodes the image at the stage's
// image_size, samples the sparse SDF and extracts the mesh. One denoiser is resident at a time.

import Foundation
import MLX

public struct Direct3DV3Options {
    public var resolution = 1024
    public var steps: [Int: Int] = [:]                 // per-stage override of sampling.steps
    public var guidanceScale: [Int: Float] = [:]
    public var maxTokens = 180_000
    public var mcThreshold: Float?                     // nil: the stage config's
    public var seed: UInt64 = 2026
    /// Per-stage injected noise ([steps + 1, N, 512]); used for golden replays. Missing stages use `seed`.
    public var noise: [Int: MLXArray] = [:]
    /// bf16 is upstream's path (CUDA autocast) and gated (AB-R-1275); fp32 is about 1.7x slower per forward.
    public var dtype: DType = .bfloat16
    /// Upstream export_mesh: reduce the final mesh to this many faces with the pyfqmr port (nil: keep it whole).
    public var targetFaces: Int? = 4_000_000
    /// First stage to run; `coarse` is that stage's input. 512 is upstream's cascade. A golden replay of a single
    /// late stage starts there with the oracle's own input mesh.
    public var startStage = 512
    /// Per-stage coarse mesh overriding the previous stage's output (golden replays feed each stage the oracle's input,
    /// so its noise lines up with the token count).
    public var stageInputs: [Int: TriangleMesh] = [:]
    /// Called with each stage's mesh (after hole filling), for gates and previews.
    public var onStage: ((Int, TriangleMesh) -> Void)?
    /// Polled once per sampler step and at each stage seam; returning true throws `CancellationError`.
    public var isCancelled: (() -> Bool)?
    public init() {}
}

public final class Direct3DV3Pipeline {
    public static let resolutions = [512, 1024, 1536]
    let weightsDir: URL
    let dinoDir: URL
    var encoder: DINOv3FeatureExtractor?
    /// Denoisers kept resident by `preload` (an engine lane); a stage not here is loaded for the run and freed.
    var resident: [Int: (StageConfig, SparseDiT)] = [:]
    var residentDType: DType?

    /// weightsDir: the Direct3D-V3-1.1 snapshot (shape_transformers_<res>/{config.json, model.safetensors}).
    /// dinoDir: the facebook/dinov3-vith16plus-pretrain-lvd1689m snapshot.
    public init(weightsDir: URL, dinoDir: URL) {
        self.weightsDir = weightsDir
        self.dinoDir = dinoDir
    }

    public typealias Progress = (_ stage: Int, _ message: String) -> Void

    /// Loads DINOv3 and the denoisers of every stage up to `resolution` and keeps them resident, so a run reads
    /// nothing from disk (an engine lane's prepare). Idempotent.
    public func preload(resolution: Int, dtype: DType) throws {
        if encoder == nil {
            encoder = DINOv3FeatureExtractor(weights: try loadArrays(url: dinoDir.appending(path: "model.safetensors")),
                                             dtype: dtype)
        }
        for stage in Self.resolutions where stage <= resolution && resident[stage] == nil {
            resident[stage] = try loadDenoiser(stageDir: weightsDir.appending(path: "shape_transformers_\(stage)"),
                                               dtype: dtype)
        }
        residentDType = dtype
    }

    public func callAsFunction(image: RGBAImage, coarse: TriangleMesh, options: Direct3DV3Options,
                               progress: Progress? = nil) throws -> TriangleMesh {
        guard Self.resolutions.contains(options.resolution) else { throw CheckpointError.mismatch(missing: ["resolution"], unused: []) }
        let pixels = prepareImage(image)
        eval(pixels)
        if encoder == nil {
            encoder = DINOv3FeatureExtractor(weights: try loadArrays(url: dinoDir.appending(path: "model.safetensors")),
                                             dtype: options.dtype)
        }
        var mesh = coarse
        for stage in Self.resolutions where stage <= options.resolution && stage >= options.startStage {
            if let given = options.stageInputs[stage] { mesh = given }
            if options.isCancelled?() == true { throw CancellationError() }
            mesh = try generateStage(mesh, pixels: pixels, stage: stage, options: options, progress: progress)
            options.onStage?(stage, mesh)
            MLX.Memory.clearCache()
        }
        if options.isCancelled?() == true { throw CancellationError() }
        let t0 = Date()
        D3DMemory.footprintTrace("before export")
        let out = exportMesh(mesh, targetFaces: options.targetFaces)
        D3DMemory.footprintTrace("after export")
        progress?(options.resolution, String(format: "exported %d vertices, %d faces, %.0f s", out.vertexCount, out.faceCount, Date().timeIntervalSince(t0)))
        return out
    }

    func generateStage(_ coarse: TriangleMesh, pixels: MLXArray, stage: Int, options: Direct3DV3Options,
                       progress: Progress?) throws -> TriangleMesh {
        let t0 = Date()
        let (config, denoiser) = try resident[stage].flatMap { residentDType == options.dtype ? $0 : nil }
            ?? loadDenoiser(stageDir: weightsDir.appending(path: "shape_transformers_\(stage)"), dtype: options.dtype)
        let patchSize = config.denoiser.patch_size
        let (coordsFlat, _) = try meshPatches(coarse, resolution: stage, patchSize: patchSize, maxTokens: options.maxTokens)
        let n = coordsFlat.count / 4
        let coords = MLXArray(coordsFlat, [n, 4])
        progress?(stage, "\(n) tokens")
        let context = encoder!(normalized: encoderInput(pixels, size: config.image_size).asType(options.dtype))
        eval(context)
        var sampling = SamplerOptions(config.sampling)
        if let s = options.steps[stage] { sampling.steps = s }
        if let g = options.guidanceScale[stage] { sampling.guidanceScale = g }
        let noise: NoiseSource = options.noise[stage].map { .golden($0) } ?? .seeded(options.seed &+ UInt64(stage))
        let sdf = try sampleX0(model: denoiser, latentsIndex: coords, cond: context, noise: noise, options: sampling,
                               isCancelled: options.isCancelled, progress: { i, total in progress?(stage, String(format: "step %d/%d  %.0f s", i, total, Date().timeIntervalSince(t0))) })
        if options.isCancelled?() == true { throw CancellationError() }
        D3DMemory.footprintTrace("\(stage) sampled")
        let sdfHost = sdf.asType(.float32).asArray(Float.self)
        var index3 = [Int32](repeating: 0, count: n * 3)
        for i in 0 ..< n { for a in 0 ..< 3 { index3[i * 3 + a] = coordsFlat[i * 4 + 1 + a] } }
        D3DMemory.footprintTrace("\(stage) sdf on host")
        if let dir = ProcessInfo.processInfo.environment["D3D_DUMP_MC"] {   // diagnostics: CPU-only replay input
            try save(arrays: ["sdf": MLXArray(sdfHost), "coords": MLXArray(index3, [n, 3])],
                     metadata: ["stage": "\(stage)", "patch_size": "\(patchSize)",
                                "mc_threshold": "\(options.mcThreshold ?? config.mc_threshold)"],
                     url: URL(fileURLWithPath: dir).appending(path: "mc_in_\(stage).safetensors"))
        }
        let mesh = try sparseMCInfer(latentSDF: sdfHost, latentIndex: index3, voxelSize: stage, patchSize: patchSize,
                                     mcThreshold: options.mcThreshold ?? config.mc_threshold)
        progress?(stage, String(format: "%d vertices, %d faces, %.0f s", mesh.vertexCount, mesh.faceCount, Date().timeIntervalSince(t0)))
        return mesh
    }
}
