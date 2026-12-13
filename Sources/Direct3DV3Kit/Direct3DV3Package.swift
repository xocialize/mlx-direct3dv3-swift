import Foundation
import Darwin
import MLX
import MLXToolKit
import Direct3DV3

// MARK: - ModelPackage conformer

/// Direct3D-V3 (DreamTech / NJU, MIT) as an `imageTo3D` refiner (contract 1.71.0, AB-A-0403 / AB-D-0323).
///
/// A request carries the picture and a REQUIRED guide mesh, the rough shape to refine (for garments, a
/// TRELLIS.2 mesh asked for in `frame: .yUpFront`). The package voxelizes the guide mesh into sparse patches
/// and denoises a signed distance field in them, guided by DINOv3 features of the picture, stage by stage
/// (512 → 1024 → 1536 up to the tier), then extracts and reduces the mesh. Output is geometry only (no
/// texture or vertex colour), in `.yUpFront`, normalised the way upstream normalises it (centred, largest
/// extent about 1.9).
///
/// The guide mesh must be in `.yUpFront`: the refiner cannot recover a rotation, and a mesh yawed 180° gives
/// front detail on both sides with no error (AB-R-1272, D1). The declaration makes the engine refuse any
/// other frame, and a request without a guide mesh, before admission.
///
/// C7 weight licence: DINOv3 governs (Direct3D-V3 itself is MIT). Display "Built with DINOv3" wherever shipped.
@InferenceActor
public final class Direct3DV3Package: ModelPackage {
    public typealias Configuration = Direct3DV3Configuration

    /// The declaration: a required guide mesh in `.yUpFront`; output in `.yUpFront`. No camera levers.
    public nonisolated static let controls = ImageTo3DControls(
        guideMesh: ImageTo3DGuideMeshSupport(frames: [.yUpFront], required: true),
        outputFrames: [.yUpFront])

    public nonisolated static var manifest: PackageManifest {
        PackageManifest(
            license: LicenseDeclaration(weightLicense: .dinov3,   // C7: DINOv3 governs; allowlisted
                                        portCodeLicense: .mit),   // C8: our Swift port
            provenance: Provenance(sourceRepo: Direct3DV3Configuration.denoiserRepo,
                                   revision: Direct3DV3Configuration.denoiserRevision, tier: 3),
            requirements: RequirementsManifest(
                footprints: [Direct3DV3Footprint.worstLane],
                requiredBackends: [.metalGPU],
                os: OSRequirement(minMacOS: SemanticVersion(major: 26, minor: 0, patch: 0)),
                chipFloor: .pro),
            specialties: [SpecialtyWeight(Specialty(rawValue: "3d-generation"), strength: 1.0)],
            surfaces: [ImageTo3DContract.descriptor(
                name: "direct3dv3-refine",
                summary: "Direct3D-V3: refine a rough 3D mesh into a detailed one, guided by the picture. Needs "
                       + "guideMesh in the yUpFront frame (e.g. TRELLIS.2 asked for frame yUpFront); returns "
                       + "geometry only (no texture), in yUpFront. Modes res512/res1024/res1536 (res1024 for "
                       + "garments). metaData: seed (int), targetFaces (int, 0 = no reduction).",
                modes: [ImageTo3DContract.res512, ImageTo3DContract.res1024, ImageTo3DContract.res1536],
                controls: controls)])
    }

    public nonisolated static var registration: PackageRegistration { .of(Direct3DV3Package.self) }
    /// The id hosts register it under. With TRELLIS.2 also registered, name it on every call: the engine's
    /// default routing for imageTo3D ignores declarations (AB-T-0750).
    public nonisolated static let suggestedID = "direct3dv3"

    private let configuration: Configuration
    private var pipeline: Direct3DV3Pipeline?

    public nonisolated init(configuration: Configuration) { self.configuration = configuration }

    private var dtype: DType { configuration.quant == .fp32 ? .float32 : .bfloat16 }

    // MARK: load

    public func load() async throws {
        guard pipeline == nil else { return }   // idempotent (C13)
        // The decoder's pixel attention is exact at any chunk size; 8192 is the P3-gated speed setting (upstream 1024).
        PixelAttentionBlock.chunkSize = 8192
        let dirs = try configuration.resolvedDirectories()
        let p = Direct3DV3Pipeline(weightsDir: dirs.weights, dinoDir: dirs.dino)
        try p.preload(resolution: configuration.chargedTier.rawValue, dtype: dtype)
        pipeline = p
    }

    public func unload() async {
        pipeline = nil
        MLX.Memory.clearCache()
    }

    // MARK: run

    public func run(_ request: any CapabilityRequest) async throws -> any CapabilityResponse {
        try Task.checkCancellation()   // CAN: the first act, before validation and the notLoaded guard
        guard request.capability == .imageTo3D, let req = request as? ImageTo3DRequest else {
            throw PackageError.unsupportedCapability(request.capability)
        }
        // The engine refuses these before admission; checked again for a host that calls the package directly.
        if let why = ImageTo3DControls.refusal(for: req, declared: Self.controls) {
            throw PackageError.unsupportedRequestFeature(why)
        }
        if let views = req.additionalViews, !views.isEmpty {
            throw PackageError.unsupportedRequestFeature(
                "additionalViews — Direct3D-V3 is conditioned on one picture; send the front view alone")
        }
        let mode = req.mode ?? configuration.defaultMode
        guard let tier = Direct3DV3Tier(mode: mode) else {
            throw PackageError.unsupportedRequestFeature("mode \(mode.rawValue): one of res512 / res1024 / res1536")
        }
        if tier.rawValue > configuration.chargedTier.rawValue {
            throw PackageError.unsupportedRequestFeature(
                "mode \(mode.rawValue) is above this registration's tier \(configuration.chargedTier.mode.rawValue) "
                    + "(tierCeiling); send it to the \(mode.rawValue) lane")
        }
        var options = Direct3DV3Options()
        options.resolution = tier.rawValue
        options.maxTokens = configuration.maxTokens
        options.dtype = dtype
        options.seed = UInt64(truncatingIfNeeded: configuration.seed)
        options.targetFaces = configuration.targetFaces > 0 ? configuration.targetFaces : nil
        for (key, value) in req.metaData {
            switch (key, value) {
            case let ("seed", .int(s)): options.seed = UInt64(truncatingIfNeeded: s)
            case let ("targetFaces", .int(f)) where f >= 0: options.targetFaces = f > 0 ? f : nil
            case ("seed", _), ("targetFaces", _):
                throw PackageError.unsupportedRequestFeature("metaData[\"\(key)\"] — a non-negative integer")
            default:
                throw PackageError.unsupportedRequestFeature(
                    "metaData[\"\(key)\"] — this package takes seed and targetFaces only")
            }
        }
        options.isCancelled = { Task.isCancelled }

        guard let pipeline else { throw PackageError.notLoaded }
        guard let guide = req.guideMesh else {   // unreachable after the refusal check (required)
            throw PackageError.unsupportedRequestFeature("guideMesh — required")
        }
        let coarse: TriangleMesh
        do { coarse = try loadCoarse(data: guide.mesh.data) } catch {
            throw Direct3DV3PackageError.guideMeshDecodeFailed("\(error)")
        }
        let picture = try await rgba(req.image)
        try Task.checkCancellation()

        // D3D_TRACE=1 prints each stage's progress with MLX and heap memory (diagnostics; off by default).
        let trace: Direct3DV3Pipeline.Progress? = ProcessInfo.processInfo.environment["D3D_TRACE"] == "1"
            ? { stage, message in
                let m = mstats()
                print(String(format: "[d3d %d] %@ | MLX active %.2f GB, peak %.2f GB | malloc in use %.2f GB",
                             stage, message, Double(MLX.Memory.activeMemory) / 1e9, Double(MLX.Memory.peakMemory) / 1e9,
                             Double(m.bytes_used) / 1e9))
            }
            : nil
        let mesh = try pipeline(image: picture, coarse: coarse, options: options, progress: trace)
        try Task.checkCancellation()
        let data = glbData(mesh)
        return ImageTo3DResponse(mesh: Mesh(format: .glb, data: data, vertexCount: mesh.vertexCount,
                                            faceCount: mesh.faceCount, hasVertexColors: false),
                                 frame: .yUpFront)
    }

    /// The picture as straight RGBA with a usable alpha: its own, else the injected matting's, else refused
    /// (an opaque picture would refine the background into the mesh).
    private func rgba(_ image: Image) async throws -> RGBAImage {
        var picture = try Self.decode(image)
        if Self.hasUsableAlpha(picture) { return picture }
        guard let matting = configuration.matting else {
            throw PackageError.unsupportedRequestFeature(
                "image has no transparent background — send a matted RGBA PNG, or register the package with "
                    + "a matting hook (Direct3DV3Configuration.matting)")
        }
        let matte = try await matting(image)
        let m: RGBAImage
        do { m = try loadRGBA(data: matte.data) } catch {
            throw Direct3DV3PackageError.imageDecodeFailed("matte: \(error)")
        }
        let alpha = Self.resized(channel: 0, of: m, width: picture.width, height: picture.height)
        for i in 0 ..< picture.width * picture.height { picture.pixels[i * 4 + 3] = alpha[i] }
        return picture
    }

    nonisolated static func decode(_ image: Image) throws -> RGBAImage {
        switch image.format {
        case .png, .jpeg:
            do { return try loadRGBA(data: image.data) } catch {
                throw Direct3DV3PackageError.imageDecodeFailed("\(error)")
            }
        case .rawBGRA8:
            guard let w = image.width, let h = image.height else {
                throw Direct3DV3PackageError.imageDecodeFailed("rawBGRA8 without width and height")
            }
            let stride = image.bytesPerRow ?? w * 4
            guard image.data.count >= stride * h else { throw Direct3DV3PackageError.imageDecodeFailed("short rawBGRA8") }
            var px = [UInt8](repeating: 0, count: w * h * 4)
            image.data.withUnsafeBytes { (b: UnsafeRawBufferPointer) in
                for y in 0 ..< h {
                    for x in 0 ..< w {
                        let s = y * stride + x * 4, o = (y * w + x) * 4
                        px[o] = b[s + 2]; px[o + 1] = b[s + 1]; px[o + 2] = b[s]; px[o + 3] = b[s + 3]
                    }
                }
            }
            return RGBAImage(width: w, height: h, pixels: px)
        default:
            throw Direct3DV3PackageError.imageDecodeFailed("format \(image.format.rawValue): send png, jpeg or rawBGRA8")
        }
    }

    /// Upstream's test: an alpha channel that is not everywhere opaque.
    nonisolated static func hasUsableAlpha(_ image: RGBAImage) -> Bool {
        var i = 3
        while i < image.pixels.count { if image.pixels[i] < 255 { return true }; i += 4 }
        return false
    }

    /// One channel of `image`, bilinearly resampled to width × height.
    nonisolated static func resized(channel: Int, of image: RGBAImage, width: Int, height: Int) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: width * height)
        let sx = Double(image.width) / Double(width), sy = Double(image.height) / Double(height)
        for y in 0 ..< height {
            let fy = max(0, min(Double(image.height - 1), (Double(y) + 0.5) * sy - 0.5))
            let y0 = Int(fy), y1 = min(y0 + 1, image.height - 1), ty = fy - Double(y0)
            for x in 0 ..< width {
                let fx = max(0, min(Double(image.width - 1), (Double(x) + 0.5) * sx - 0.5))
                let x0 = Int(fx), x1 = min(x0 + 1, image.width - 1), tx = fx - Double(x0)
                func v(_ xx: Int, _ yy: Int) -> Double { Double(image.pixels[(yy * image.width + xx) * 4 + channel]) }
                let top = v(x0, y0) * (1 - tx) + v(x1, y0) * tx
                let bottom = v(x0, y1) * (1 - tx) + v(x1, y1) * tx
                out[y * width + x] = UInt8(max(0, min(255, (top * (1 - ty) + bottom * ty).rounded())))
            }
        }
        return out
    }
}
