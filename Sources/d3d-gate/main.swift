// d3d-gate: the Swift port against the P1 CUDA goldens (DEV/Direct3DV3Oracle, AB-R-1272).
//
//   swift run -c release d3d-gate --mode <mode> --golden <evidence>/G_ex6_1024/golden_st --stage 512
//        [--weights <Direct3D-V3-1.1 snapshot>] [--dino <dinov3 snapshot>] [--dtype fp32|bf16] [--step 0]
//        [--max-gb N] [--budget-gb 2] [--pad 0|128] [--chunk 1024]
//
// Modes:
//   partition  no model: the plain and shifted window partitions from the golden coords. Lengths must be equal and
//              every window must hold the same token set (the order inside a window is free).
//   dino       DINOv3 H+ on the golden encoder input (dino<stage>_input) against s<stage>_context.
//   forward    one SparseDiT pass on the golden step's x_t / t / coords / context: x_cond (and, at step 0, the
//              x/t embeddings, blocks 0, 11, 12, 21 and the decoder), then x_uncond and the guided output.
//   sample     the whole 15-step trajectory from the golden noise, compared at steps 0, 7, 14 and at the end.
//
// The goldens are the oracle's npz converted by Tools/goldens_to_safetensors.py. Upstream ran in bf16 autocast, so
// fp32 Swift is compared by cosine and relative L2, never equality. Every mode runs under a hard MLX memory cap.

import Foundation
import MLX
import MLXNN
import MLXRandom
import Direct3DV3

func arg(_ name: String, _ fallback: String) -> String {
    let a = CommandLine.arguments
    guard let i = a.firstIndex(of: "--" + name), i + 1 < a.count else { return fallback }
    return a[i + 1]
}
func log(_ s: String) { FileHandle.standardError.write((s + "\n").data(using: .utf8)!) }

let mode = arg("mode", "partition")
let goldenDir = URL(fileURLWithPath: arg("golden", "/Volumes/DEV_VOL1/Evidence/direct3dv3-oracle-2026-12-12/G_ex6_1024/golden_st"))
let stage = Int(arg("stage", "512"))!
let weightsDir = URL(fileURLWithPath: arg("weights", "/Volumes/DEV_VOL1/Models/models--wushuang98--Direct3D-V3-1.1/snapshots/3df0baaf29128ec512e878e4d630489aec72a85d"))
let dinoDir = URL(fileURLWithPath: arg("dino", "/Volumes/DEV_VOL1/Models/models--facebook--dinov3-vith16plus-pretrain-lvd1689m/snapshots/c807c9eeea853df70aec4069e6f56b28ddc82acc"))
let dtype: DType = arg("dtype", "fp32") == "bf16" ? .bfloat16 : .float32
let capGB = Double(arg("max-gb", mode == "partition" ? "8" : "40"))!
SparseAttentionOptions.scoreBudgetBytes = Int(Double(arg("budget-gb", "1024"))! * 1_073_741_824)
SparseAttentionOptions.padHeadDim = Int(arg("pad", "0"))!
PixelAttentionBlock.chunkSize = Int(arg("chunk", "1024"))!
PixelAttentionBlock.useCompile = arg("compile", "1") == "1"
PixelAttentionBlock.narrowChannelOps = arg("narrow", "1") == "1"

let available = D3DMemory.guardProcess(capGB: capGB, label: "d3d-gate")
log("memory: \(Int(available)) GB available, cap \(Int(capGB)) GB; dtype \(dtype); pad \(SparseAttentionOptions.padHeadDim)")

func golden(_ name: String) -> [String: MLXArray] {
    let url = goldenDir.appending(path: name + ".safetensors")
    guard let g = try? loadArrays(url: url) else { log("missing golden \(url.path)"); exit(2) }
    return g
}

struct Report { var worst = 1.0; var lines: [String] = [] }
var report = Report()
var gated = true

/// Cosine and relative L2 over all elements, in fp32. Non-finite golden elements (fp16 overflow) are left out.
func compare(_ name: String, _ ours: MLXArray, _ ref: MLXArray, gate: Double = 0.99) {
    let a = ours.asType(.float32).flattened(), b = ref.asType(.float32).flattened()
    guard a.size == b.size else {
        log("FAIL \(name): size \(ours.shape) vs golden \(ref.shape)"); report.worst = 0; return
    }
    let finite = MLX.isFinite(b)
    let az = MLX.where(finite, a, MLXArray(Float(0))), bz = MLX.where(finite, b, MLXArray(Float(0)))
    let dot = (az * bz).sum().item(Float.self)
    let na = sqrt((az * az).sum()).item(Float.self), nb = sqrt((bz * bz).sum()).item(Float.self)
    let cos = Double(dot / max(na * nb, 1e-30))
    let rel = Double(sqrt(((az - bz) * (az - bz)).sum()).item(Float.self) / max(nb, 1e-30))
    let maxAbs = abs(az - bz).max().item(Float.self)
    let ok = cos >= gate
    let line = String(format: "%@ %-28@ cos %.7f  relL2 %.5f  maxAbs %.4g  %@", ok ? "PASS" : "FAIL",
                      name as NSString, cos, rel, maxAbs, "\(ours.shape)")
    log(line)
    report.lines.append(line)
    report.worst = min(report.worst, cos)
}

let s = "s\(stage)"
let t0 = Date()

switch mode {
case "partition":
    let stageCfg = try JSONDecoder().decode(StageConfig.self, from: Data(contentsOf: weightsDir.appending(path: "shape_transformers_\(stage)/config.json")))
    let coords = golden("\(s)_patches")["coords"]!
    let (plain, shifted) = SparseDiT.partitions(index: coords, config: stageCfg.denoiser)
    var allOK = true
    for (name, ours) in [("plain", plain), ("shift", shifted)] {
        let g = golden("\(s)_window_\(name)")
        let gl = g["seq_lens"]!.asArray(Int32.self).map(Int.init)
        let gf = g["fwd"]!.asArray(Int32.self)
        var ok = gl == ours.seqLens
        if ok {
            var start = 0
            for len in gl {
                if Set(gf[start ..< start + len]) != Set(ours.fwdHost[start ..< start + len]) { ok = false; break }
                start += len
            }
        }
        allOK = allOK && ok
        log("\(ok ? "PASS" : "FAIL") \(name): \(ours.seqLens.count) windows, max \(ours.seqLens.max() ?? 0); golden \(gl.count), max \(gl.max() ?? 0)")
    }
    report.worst = allOK ? 1 : 0

case "dino":
    let raw = try loadArrays(url: dinoDir.appending(path: "model.safetensors"))
    let enc = DINOv3FeatureExtractor(weights: raw, dtype: dtype)
    let input = golden("dino\(stage)_input")["pixels"]!
    let ctx = enc(normalized: input)
    eval(ctx)
    log(String(format: "dino %.1f s", Date().timeIntervalSince(t0)))
    compare("context", ctx, golden("\(s)_context")["context"]!)
    let ref = golden("\(s)_context")["context"]!
    for (i, layer) in DINO_FEATURE_LAYERS.enumerated() {
        compare("context tap \(layer)", ctx[0..., 0..., (i * 1280) ..< ((i + 1) * 1280)], ref[0..., 0..., (i * 1280) ..< ((i + 1) * 1280)])
    }

case "forward", "sample":
    let (cfg, model) = try loadDenoiser(stageDir: weightsDir.appending(path: "shape_transformers_\(stage)"), dtype: dtype)
    log(String(format: "loaded stage %d in %.1f s", stage, Date().timeIntervalSince(t0)))
    let context = golden("\(s)_context")["context"]!.asType(dtype)
    let coords = golden("\(s)_patches")["coords"]!
    if mode == "forward" {
        let step = Int(arg("step", "0"))!
        let g = golden(String(format: "%@_step%02d", s, step))
        var taps: [String: MLXArray] = [:]
        if step == 0 { SparseDiT.tap = { name, x in eval(x); taps[name] = x } }
        let tf = Date()
        let xCond = model(g["x_t"]!, index: g["coords"]!, t: g["t"]!, cond: context)
        eval(xCond)
        let fwdS = Date().timeIntervalSince(tf)
        SparseDiT.tap = nil
        log(String(format: "forward (cond) %.2f s, %d tokens, %d attention chunks", fwdS, coords.dim(0), SparseAttentionOptions.chunksIssued))
        if step == 0 {
            compare("t_embed", taps["t_embed"]!, golden("\(s)_t_embed")["out"]!)
            compare("x_embed", taps["x_embed"]!, golden("\(s)_x_embed")["out"]!)
            for b in ["00", "11", "12", "21"] { compare("block\(b)", taps["block\(b)"]!, golden("\(s)_block\(b)")["x_out"]!) }
            compare("decoder", taps["decoder"]!, golden("\(s)_decoder")["out"]!)
        }
        compare("x_cond", xCond, g["x_cond"]!)
        if let gu = g["x_uncond"] {
            let xu = model(g["x_t"]!, index: g["coords"]!, t: g["t"]!, cond: MLX.zeros(like: context))
            eval(xu)
            compare("x_uncond", xu, gu)
            let t = g["t"]!.item(Float.self)
            let lo = cfg.sampling.cfg_interval[0], hi = cfg.sampling.cfg_interval[1]
            let scale: Float = (t < hi && (lo == 0 || t > lo)) ? cfg.sampling.guidance_scale : 1
            compare("output", clip(xu + scale * (xCond - xu), min: -1, max: 1), g["output"]!)
        }
    } else {
        let noise = golden("\(s)_noise")["noise"]!
        var opts = SamplerOptions(cfg.sampling)
        opts.skipUnusedUncond = arg("full-uncond", "0") == "0"
        let keep: Set<Int> = [0, opts.steps / 2, opts.steps - 1]
        let latents = try sampleX0(model: model, latentsIndex: coords, cond: context, noise: .golden(noise), options: opts,
            onStep: { i, xt, xc, _, out in
                guard keep.contains(i) else { return }
                let g = golden(String(format: "%@_step%02d", s, i))
                compare(String(format: "step%02d x_t", i), xt, g["x_t"]!)
                compare(String(format: "step%02d x_cond", i), xc, g["x_cond"]!)
                compare(String(format: "step%02d output", i), out, g["output"]!)
            },
            progress: { i, n in log(String(format: "step %d/%d  %.1f s", i, n, Date().timeIntervalSince(t0))) })
        compare("final latents", latents, golden("\(s)_final")["latents"]!)
    }

case "replay":
    // Diagnostics (AB-T-0756): the CPU tail of a run (marching cubes, hole fill, export) from a D3D_DUMP_MC file.
    let inPath = arg("mc-in", "")
    guard !inPath.isEmpty else { fatalError("--mc-in <mc_in_N.safetensors> required") }
    let (arrays, meta) = try loadArraysAndMetadata(url: URL(fileURLWithPath: inPath))
    let sdfIn = arrays["sdf"]!.asType(.float32).asArray(Float.self)
    let coordsIn = arrays["coords"]!.asType(.int32).asArray(Int32.self)
    D3DMemory.footprintTrace("replay: input loaded")
    var tr = Date()
    let mcMesh = try sparseMCInfer(latentSDF: sdfIn, latentIndex: coordsIn, voxelSize: Int(meta["stage"]!)!,
                                   patchSize: Int(meta["patch_size"]!)!, mcThreshold: Float(meta["mc_threshold"]!)!)
    log(String(format: "replay MC+fill %.1f s: %d vertices, %d faces", Date().timeIntervalSince(tr), mcMesh.vertexCount, mcMesh.faceCount))
    let nextStage = Int(arg("then-patches", "0")) ?? 0     // res1024: the next stage voxelizes the full mesh
    if nextStage > 0 {
        tr = Date()
        let (nextCoords, _) = try meshPatches(mcMesh, resolution: nextStage, patchSize: 8, maxTokens: 180_000)
        D3DMemory.footprintTrace("replay: patches \(nextStage)")
        log(String(format: "replay patches %d %.1f s: %d tokens", nextStage, Date().timeIntervalSince(tr), nextCoords.count / 4))
    }
    tr = Date()
    let exported = exportMesh(mcMesh)
    D3DMemory.footprintTrace("replay: exported")
    log(String(format: "replay export %.1f s: %d vertices, %d faces", Date().timeIntervalSince(tr), exported.vertexCount, exported.faceCount))
    let replayOut = arg("out", "")
    if !replayOut.isEmpty { try writeGLB(exported, to: URL(fileURLWithPath: replayOut)) }

case "mesh":
    // CPU geometry against the goldens, each step fed the golden input of that step.
    func i32(_ a: MLXArray) -> [Int32] { a.asType(.int32).asArray(Int32.self) }
    func f32(_ a: MLXArray) -> [Float] { a.asType(.float32).asArray(Float.self) }
    func setReport(_ name: String, ours: [[Int32]], ref: [[Int32]]) {
        let a = Set(ours), b = Set(ref)
        let inter = a.intersection(b).count
        let iou = Double(inter) / Double(max(1, a.union(b).count))
        let ordered = ours == ref
        let line = String(format: "%@ %-20@ ours %d, golden %d, IoU %.6f, same order %@", iou >= 0.999 ? "PASS" : "FAIL",
                          name as NSString, ours.count, ref.count, iou, ordered ? "yes" : "no")
        log(line); report.lines.append(line); report.worst = min(report.worst, iou >= 0.999 ? 1 : iou)
    }
    func rows(_ flat: [Int32], _ w: Int) -> [[Int32]] { stride(from: 0, to: flat.count, by: w).map { Array(flat[$0 ..< $0 + w]) } }

    // 1. mesh_patches
    let gp = golden("\(s)_patches")
    let mesh = TriangleMesh(vertices: f32(gp["vertices"]!), faces: i32(gp["faces"]!))
    var tv = Date()
    let (coords, scale) = try meshPatches(mesh, resolution: stage, patchSize: 8, maxTokens: 180_000)
    log(String(format: "voxelize %.2f s (scale %.4f)", Date().timeIntervalSince(tv), scale))
    setReport("patches", ours: rows(coords, 4), ref: rows(i32(gp["coords"]!), 4))

    // 2. sparse marching cubes (before fill) and 3. hole fill, from the golden SDF
    let gm = golden("\(s)_mc_in"), gout = golden("\(s)_mc_out"), gfill = golden("\(s)_fill")
    tv = Date()
    let raw = try sparseMarchingCubes(latentSDF: f32(gm["sdf"]!), latentIndex: i32(gm["coords"]!), voxelSize: stage,
                                      patchSize: 8, mcThreshold: gm["mc_threshold"]!.item(Float.self))
    log(String(format: "marching cubes %.2f s: %d vertices, %d faces", Date().timeIntervalSince(tv), raw.vertexCount, raw.faceCount))
    let refV = f32(gout["vertices"]!)
    if refV.count == raw.vertices.count {
        var maxd: Float = 0
        for i in 0 ..< refV.count { maxd = max(maxd, abs(refV[i] - raw.vertices[i])) }
        let ok = maxd < 1e-5
        let line = String(format: "%@ vertices             %d, max |d| %.3g (index order)", ok ? "PASS" : "FAIL", raw.vertexCount, maxd)
        log(line); report.lines.append(line); if !ok { report.worst = 0 }
    } else {
        log("FAIL vertices count \(raw.vertexCount) vs golden \(refV.count / 3)"); report.worst = 0
    }
    let refBefore = i32(gfill["faces_before"]!)
    log("faces before fill: ours \(raw.faceCount), golden \(refBefore.count / 3), identical \(raw.faces == refBefore)")
    if raw.faces != refBefore { setReport("faces before fill", ours: rows(raw.faces, 3), ref: rows(refBefore, 3)) }
    tv = Date()
    let filled = fillHoles(vertices: refV, faces: refBefore, maxEdgeLength: 0.30)
    let refAfter = i32(gfill["faces_after"]!)
    log(String(format: "fill holes %.2f s: %d -> %d faces (golden %d), identical %@", Date().timeIntervalSince(tv),
               refBefore.count / 3, filled.count / 3, refAfter.count / 3, filled == refAfter ? "yes" : "no"))
    if filled != refAfter {
        setReport("faces after fill", ours: rows(filled, 3), ref: rows(refAfter, 3))
        let o = rows(filled, 3), r = rows(refAfter, 3)
        let firstDiff = (0 ..< min(o.count, r.count)).first { o[$0] != r[$0] } ?? -1
        let kept = Set(o.map { Set($0) }), refKept = Set(r.map { Set($0) })
        log("first differing face \(firstDiff) of \(o.count); as unordered triangles: ours-only \(kept.subtracting(refKept).count), golden-only \(refKept.subtracting(kept).count)")
        for (a, b) in zip(o, r).dropFirst(max(0, firstDiff)).prefix(6) { log("  ours \(a)  golden \(b)") }
    }

case "image":
    // prepare_image on the RGBA the oracle fed in, then the encoder's antialiased bicubic resize from golden pixels.
    let rgba = try loadRGBA(URL(fileURLWithPath: arg("image", "")))
    let pixels = prepareImage(rgba)
    let gpix = golden("pixels")["pixels"]!
    compare("pixels", pixels, gpix, gate: 0.9999)
    let exact = (abs(pixels - gpix) .> Float(0.5 / 255)).sum().item(Int.self)
    log("pixels off by >= 1/255: \(exact) of \(pixels.size)")
    for size in [512, 1024] {
        compare("dino\(size)_input (golden pixels)", encoderInput(gpix, size: size), golden("dino\(size)_input")["pixels"]!, gate: 0.9999)
        compare("dino\(size)_input (our pixels)", encoderInput(pixels, size: size), golden("dino\(size)_input")["pixels"]!, gate: 0.9999)
    }

case "pipeline":
    // End to end: RGBA + coarse mesh -> mesh, compared per stage with the golden meshes. --noise golden replays the
    // oracle's draws (same trajectory up to numerics); --noise seed uses MLX's RNG (a different sample).
    let rgba = try loadRGBA(URL(fileURLWithPath: arg("image", "")))
    let coarse: TriangleMesh
    if arg("coarse", "") != "" {
        coarse = try loadCoarse(URL(fileURLWithPath: arg("coarse", "")))
    } else {
        let gp = golden("s\(arg("start-stage", "512"))_patches")
        coarse = TriangleMesh(vertices: gp["vertices"]!.asArray(Float.self), faces: gp["faces"]!.asType(.int32).asArray(Int32.self))
    }
    var opts = Direct3DV3Options()
    opts.startStage = Int(arg("start-stage", "512"))!
    opts.resolution = Int(arg("resolution", "1024"))!
    opts.dtype = dtype
    opts.seed = UInt64(arg("seed", "2026"))!
    opts.targetFaces = arg("target-faces", "4000000") == "0" ? nil : Int(arg("target-faces", "4000000"))!
    let replay = arg("noise", "golden") == "golden"
    if replay {
        for st in Direct3DV3Pipeline.resolutions where st <= opts.resolution && st >= opts.startStage {
            opts.noise[st] = golden("s\(st)_noise")["noise"]!
            if st > opts.startStage {
                let gp = golden("s\(st)_patches")
                opts.stageInputs[st] = TriangleMesh(vertices: gp["vertices"]!.asArray(Float.self), faces: gp["faces"]!.asType(.int32).asArray(Int32.self))
            }
        }
    }
    let compareTo = arg("compare", replay ? "golden" : "none")
    gated = compareTo == "golden"
    opts.onStage = { st, mesh in
        guard compareTo == "golden" else { return }
        let g = golden("s\(st)_mc_out")
        let ref = TriangleMesh(vertices: g["vertices"]!.asArray(Float.self), faces: g["faces"]!.asType(.int32).asArray(Int32.self))
        for tau in [Float(1) / Float(st), 0.005] {
            let m = meshAgreement(mesh, ref, tau: tau)
            let line = String(format: "%@ s%d mesh tau %.4f: precision %.4f recall %.4f F %.4f chamfer %.2e (ours %d v, golden %d v)",
                              m.fscore >= 0.95 ? "PASS" : "FAIL", st, tau, m.precision, m.recall, m.fscore, m.chamfer,
                              mesh.vertexCount, ref.vertexCount)
            log(line); report.lines.append(line)
            if tau == 0.005 { report.worst = min(report.worst, m.fscore >= 0.95 ? 1 : m.fscore) }
        }
    }
    let pipe = Direct3DV3Pipeline(weightsDir: weightsDir, dinoDir: dinoDir)
    let mesh = try pipe(image: rgba, coarse: coarse, options: opts, progress: { st, msg in log("[\(st)] \(msg)") })
    let outPath = arg("out", "")
    if outPath != "" { try writeGLB(mesh, to: URL(fileURLWithPath: outPath)); log("wrote \(outPath)") }
    // A different sample (seeded noise) of the same input: agreement with upstream's exported GLB is loose by nature.
    if arg("compare-glb", "") != "" {
        let ref = try loadCoarse(URL(fileURLWithPath: arg("compare-glb", "")))
        gated = true
        for tau in [Float(0.005), 0.01] {
            let m = meshAgreement(mesh, ref, tau: tau)
            // Gate: a different sample of the same input still lands within 1% of the voxel-scale surface.
            if tau == 0.01 { report.worst = min(report.worst, m.fscore >= 0.99 ? 1 : m.fscore) }
            log(String(format: "vs %@ tau %.3f: precision %.4f recall %.4f F %.4f chamfer %.2e", (arg("compare-glb", "") as NSString).lastPathComponent,
                       tau, m.precision, m.recall, m.fscore, m.chamfer))
        }
    }

case "bench":
    // One SparseDiT forward on a real token set (the coarse GLB voxelized at --stage), random latents and context,
    // timed per variant: "<budget-gb>:<dtype>" pairs in --variants. The first variant is the reference; the others
    // report cosine against it. Run under `bridge gpu run --require-quiet` for numbers worth filing.
    let coarse = try loadCoarse(URL(fileURLWithPath: arg("coarse", "")))
    let (coordsFlat, _) = try meshPatches(coarse, resolution: stage, patchSize: 8, maxTokens: 180_000)
    let n = coordsFlat.count / 4
    let coords = MLXArray(coordsFlat, [n, 4])
    MLXRandom.seed(7)
    let xt = MLXRandom.normal([n, 512])
    let ctx = MLXRandom.normal([1, (stage / 16) * (stage / 16) + 5, 5120])   // DINOv3 patches + cls + 4 registers
    let variants = arg("variants", "2:fp32,1000:fp32,1000:bf16").split(separator: ",").map { v -> (Double, DType) in
        let p = v.split(separator: ":"); return (Double(p[0])!, p[1] == "bf16" ? .bfloat16 : .float32)
    }
    let repeats = Int(arg("repeats", "2"))!
    var reference: MLXArray?
    var loaded: (DType, SparseDiT)?
    for (budget, dt) in variants {
        if loaded?.0 != dt {
            loaded = nil; MLX.Memory.clearCache()
            loaded = (dt, try loadDenoiser(stageDir: weightsDir.appending(path: "shape_transformers_\(stage)"), dtype: dt).1)
        }
        let model = loaded!.1
        SparseAttentionOptions.scoreBudgetBytes = Int(budget * 1_073_741_824)
        let windows = SparseDiT.partitions(index: coords, config: model.config)
        let sq = { (w: WindowPartition) in w.seqLens.reduce(0.0) { $0 + Double($1) * Double($1) } }
        // Per forward: 22 blocks + 2 decoder blocks, each attending 8 heads over plain and 8 over shifted windows,
        // QK^T and PV at 2 flops per multiply-add each -> 4 * D flops per (query, key) pair per head.
        let attnFlops = 24.0 * 8 * 4 * 96 * (sq(windows.0) + sq(windows.1))
        log(String(format: "windows: plain max %d, shifted max %d; attention %.1f TFLOP per forward",
                   windows.0.seqLens.max() ?? 0, windows.1.seqLens.max() ?? 0, attnFlops / 1e12))
        var out = MLXArray(0)
        var times: [Double] = []
        MLX.Memory.peakMemory = 0
        for _ in 0 ..< repeats {
            SparseAttentionOptions.chunksIssued = 0
            let t = Date()
            out = model(xt.asType(dt), index: coords, t: MLXArray([Float(0.5)]), cond: ctx.asType(dt), windows: windows)
            eval(out)
            times.append(Date().timeIntervalSince(t))
        }
        let label = String(format: "budget %.0f GiB %@", budget, dt == .bfloat16 ? "bf16" : "fp32")
        if arg("profile", "0") == "1" {
            D3DProfile.on = true; D3DProfile.totals = [:]
            eval(model(xt.asType(dt), index: coords, t: MLXArray([Float(0.5)]), cond: ctx.asType(dt), windows: windows))
            D3DProfile.on = false
            let parts = D3DProfile.totals.sorted { $0.value > $1.value }.map { String(format: "%@ %.2f s", $0.key, $0.value) }
            log(label + " profile: " + parts.joined(separator: ", "))
        }
        log(String(format: "%@: %d tokens, forward %@ s, %d attention calls, MLX peak %.1f GB", label, n,
                   times.map { String(format: "%.2f", $0) }.joined(separator: " / "), SparseAttentionOptions.chunksIssued,
                   Double(MLX.Memory.peakMemory) / 1_073_741_824))
        if let reference { compare(label + " vs first", out, reference, gate: 0.999) } else { reference = out.asType(.float32); eval(reference!) }
    }

case "tokens":
    // Voxelize each GLB in --glbs (comma-separated) at --stage and print its token count (CPU only).
    for path in arg("glbs", "").split(separator: ",") {
        let (c, _) = try meshPatches(try loadCoarse(URL(fileURLWithPath: String(path))), resolution: stage, patchSize: 8, maxTokens: 180_000)
        log("\(path): \(c.count / 4) tokens at \(stage)")
    }

case "simplify":
    // pyfqmr port: reduce a GLB (or the golden s<stage>_mc_out) to --target faces and write it, for comparison with
    // pyfqmr's own output (Tools/check_simplify.py).
    let src: TriangleMesh
    if arg("coarse", "") != "" { src = try loadCoarse(URL(fileURLWithPath: arg("coarse", ""))) } else {
        let g = golden("\(s)_mc_out")
        src = TriangleMesh(vertices: g["vertices"]!.asArray(Float.self), faces: g["faces"]!.asType(.int32).asArray(Int32.self))
    }
    let target = Int(arg("target", "1000000"))!
    let ts = Date()
    let out = simplifyMesh(src, targetCount: target)
    log(String(format: "simplify %d -> %d faces (%d vertices) in %.1f s", src.faceCount, out.faceCount, out.vertexCount, Date().timeIntervalSince(ts)))
    try writeGLB(out, to: URL(fileURLWithPath: arg("out", "/tmp/simplified.glb")))

default:
    log("unknown mode \(mode)"); exit(2)
}

if mode == "pipeline" && !gated {
    log("no gate: pass --noise golden or --compare-glb for a comparison; the run itself is not evidence")
    report.lines.append("no gate")
}
let peak = Double(D3DMemory.peakFootprintBytes()) / 1_073_741_824
log(String(format: "%@ mode %@: worst cos %.7f, %.1f s, peak footprint %.1f GB, MLX peak %.1f GB",
           report.worst >= 0.99 ? "PASS" : "FAIL", mode, report.worst, Date().timeIntervalSince(t0), peak,
           Double(MLX.Memory.peakMemory) / 1_073_741_824))
exit(report.worst >= 0.99 ? 0 : 1)
