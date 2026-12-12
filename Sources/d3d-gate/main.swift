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
SparseAttentionOptions.scoreBudgetBytes = Int(Double(arg("budget-gb", "2"))! * 1_073_741_824)
SparseAttentionOptions.padHeadDim = Int(arg("pad", "0"))!
PixelAttentionBlock.chunkSize = Int(arg("chunk", "1024"))!

let available = D3DMemory.guardProcess(capGB: capGB, label: "d3d-gate")
log("memory: \(Int(available)) GB available, cap \(Int(capGB)) GB; dtype \(dtype); pad \(SparseAttentionOptions.padHeadDim)")

func golden(_ name: String) -> [String: MLXArray] {
    let url = goldenDir.appending(path: name + ".safetensors")
    guard let g = try? loadArrays(url: url) else { log("missing golden \(url.path)"); exit(2) }
    return g
}

struct Report { var worst = 1.0; var lines: [String] = [] }
var report = Report()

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
        let latents = sampleX0(model: model, latentsIndex: coords, cond: context, noise: .golden(noise), options: opts,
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

default:
    log("unknown mode \(mode)"); exit(2)
}

let peak = Double(D3DMemory.peakFootprintBytes()) / 1_073_741_824
log(String(format: "%@ mode %@: worst cos %.7f, %.1f s, peak footprint %.1f GB, MLX peak %.1f GB",
           report.worst >= 0.99 ? "PASS" : "FAIL", mode, report.worst, Date().timeIntervalSince(t0), peak,
           Double(MLX.Memory.peakMemory) / 1_073_741_824))
exit(report.worst >= 0.99 ? 0 : 1)
