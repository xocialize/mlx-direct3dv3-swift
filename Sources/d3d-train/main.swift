// d3d-train: training readiness probes for the SparseDiT denoiser (P5, AB-T-0756). Not a trainer: upstream's
// recipe is unreleased. These modes check that gradients through the port are right and measure what a step costs.
//
//   swift run -c release d3d-train --mode gradcheck [--max-gb 8]
//   swift run -c release d3d-train --mode step --tokens 8000 [--lora 16 | --lora 0] [--dtype bf16|fp32]
//        [--steps 3] [--checkpoint 1] [--golden <G_dress_1024/golden_st>] [--max-gb 40]
//
// gradcheck  tiny random SparseDiT in fp32: (1) the checkpointed gradients equal the plain ones for every
//            parameter and none is missing, (2) a central finite difference along a random direction matches
//            <grad, direction> for the full model and for LoRA, (3) LoRA leaves every frozen weight without a
//            gradient.
// step       the real 1024 denoiser on a crop of the golden dress (coords, DINOv3 context, final SDF as x0):
//            forward + backward + one AdamW update per step; prints loss, step time, MLX peak and phys peak.

import Foundation
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom
import Direct3DV3

func arg(_ name: String, _ fallback: String) -> String {
    let a = CommandLine.arguments
    guard let i = a.firstIndex(of: "--" + name), i + 1 < a.count else { return fallback }
    return a[i + 1]
}
func log(_ s: String) { FileHandle.standardError.write((s + "\n").data(using: .utf8)!) }
func gb(_ b: Int) -> Double { Double(b) / 1_073_741_824 }

let mode = arg("mode", "gradcheck")
// MLX runs fp32 matmuls as TF32 by default (MLX_ENABLE_TF32=1): about 1e-3 relative error, which hides real gradient
// bugs at that size. The checks run in true fp32; the step probe keeps the default, as training would.
if (mode != "step" || arg("compare", "0") == "1") && getenv("MLX_ENABLE_TF32") == nil { setenv("MLX_ENABLE_TF32", "0", 1) }
let verbose = arg("verbose", "0") == "1"
let capGB = Double(arg("max-gb", mode == "gradcheck" ? "8" : "40"))!
D3DMemory.guardProcess(capGB: capGB, cacheGB: 4, label: "d3d-train")
D3DTraining.active = true
D3DTraining.unfusedMaxQueries = Int(arg("unfused-max", "8"))!
D3DTraining.evalInBackward = arg("eval-backward", "0") == "1"

// MARK: - gradcheck

func tinyConfig() -> SparseDiTConfig {
    // --tiny-heads 4 (hidden 384) gives two heads per window set, so self-attention runs MLX's fused backward the
    // way the released configs do (8 per set). With 2 heads (one per set) it takes the written-out path instead.
    let heads = Int(arg("tiny-heads", "4"))!
    let json = """
    {"in_channels": 1, "hidden_size": \(96 * heads), "context_dim": 48, "depth": 5, "num_heads": \(heads), "patch_size": 8,
     "decoder_hidden_size": 4, "num_decoder_blocks": 1, "window_size": 8, "shift_window": 4,
     "time_factor": 1000, "qk_norm": true, "qkv_bias": false}
    """
    return try! JSONDecoder().decode(SparseDiTConfig.self, from: Data(json.utf8))
}

/// Random distinct coords in a 16^3 grid (several windows of 8, plain and shifted).
func randomCoords(_ n: Int, seed: UInt64) -> MLXArray {
    var g = SplitMix(seed: seed)
    var seen = Set<Int>(), out: [Int32] = []
    while out.count < n * 4 {
        let x = Int(g.next() % 16), y = Int(g.next() % 16), z = Int(g.next() % 16)
        if seen.insert(x * 256 + y * 16 + z).inserted { out += [0, Int32(x), Int32(y), Int32(z)] }
    }
    return MLXArray(out, [n, 4])
}
struct SplitMix { var s: UInt64; init(seed: UInt64) { s = seed }
    mutating func next() -> UInt64 { s &+= 0x9E37_79B9_7F4A_7C15; var z = s
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9; z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB; return z ^ (z >> 31) } }

func flatGrads(_ g: ModuleParameters) -> [String: MLXArray] { Dictionary(uniqueKeysWithValues: g.flattened()) }

/// Module.update(parameters:) writes into the module's existing arrays in place, so a list taken from the module
/// changes with it. Probes that nudge weights work on copies.
func snapshot(_ list: [(String, MLXArray)]) -> [(String, MLXArray)] {
    let copies = list.map { ($0.0, $0.1 + 0) }
    eval(copies.map(\.1))
    return copies
}

func gradcheck() -> Bool {
    // The smooth (pre-clip) loss for finite differences; --clip 1 reruns the exact comparisons with the clip.
    let clipLoss = arg("clip", "0") == "1"
    MLXRandom.seed(7)
    let cfg = tinyConfig()
    let model = SparseDiT(cfg)
    // Give every weight a non-trivial value (zero-init layers would hide missing gradients).
    let perturbed = model.parameters().flattened().map { ($0.0, $0.1 + 0.05 * MLXRandom.normal($0.1.shape)) }
    model.update(parameters: ModuleParameters.unflattened(perturbed))
    eval(model.parameters())
    let n = 300
    let index = randomCoords(n, seed: 11)
    let windows = SparseDiT.partitions(index: index, config: cfg)
    let x0 = MLX.tanh(MLXRandom.normal([n, 512]))
    let noise = MLXRandom.normal([n, 512])
    let cond = MLXRandom.normal([1, 9, cfg.context_dim])
    let t = MLXArray([Float(0.37)])
    eval(x0, noise, cond)
    var ok = true

    func lossFn(_ fwd: TrainingForwardOptions) -> (SparseDiT, [MLXArray]) -> [MLXArray] {
        { m, _ in [x0Loss(model: m, x0: x0, noise: noise, t: t, cond: cond, dropCondition: false,
                          index: index, windows: windows, forward: fwd, clipPrediction: clipLoss)] }
    }
    let plain = TrainingForwardOptions(checkpointBlocks: false, checkpointDecoder: false)
    let ckpt = TrainingForwardOptions(checkpointBlocks: true, checkpointDecoder: true)

    // (0) gradient with respect to the input (no parameter machinery), along its own direction.
    do {
        let f: ([MLXArray]) -> [MLXArray] = { a in
            [x0Loss(model: model, x0: x0, noise: a[0], t: t, cond: cond, dropCondition: false,
                    index: index, windows: windows, forward: plain)] }
        let gIn = grad(f, argumentNumbers: [0])([noise])[0]
        let dirIn = gIn / sqrt((gIn * gIn).sum())
        let an = Double(sqrt((gIn * gIn).sum()).item(Float.self))
        for eps: Float in [1e-2, 1e-3] {
            let lp = Double(f([noise + eps * dirIn])[0].item(Float.self)), lm = Double(f([noise - eps * dirIn])[0].item(Float.self))
            log(String(format: "input gradient: eps %.0e finite difference %.6e, autograd %.6e", eps, (lp - lm) / (2 * Double(eps)), an))
        }
    }
    // (0b) one weight, through the module transform and through a plain functional grad.
    do {
        let names = ["x_embedder.weight", "blocks.0.attn1.to_q.weight", "decoder.final_layer.linear.bias"]
        let (_, gm) = valueAndGrad(model: model, lossFn(plain))(model, [])
        let gmf = flatGrads(gm)
        let base = snapshot(model.parameters().flattened())
        for name in names {
            let w0 = base.first { $0.0 == name }!.1
            let f: ([MLXArray]) -> [MLXArray] = { a in
                model.update(parameters: ModuleParameters.unflattened([(name, a[0])]))
                return [x0Loss(model: model, x0: x0, noise: noise, t: t, cond: cond, dropCondition: false,
                               index: index, windows: windows, forward: plain)] }
            let gf = grad(f, argumentNumbers: [0])([w0])[0]
            let d = gf / sqrt((gf * gf).sum())
            for eps: Float in [1e-2, 1e-3] {
                let lp = Double(f([w0 + eps * d])[0].item(Float.self)), lm = Double(f([w0 - eps * d])[0].item(Float.self))
                log(String(format: "  %@ functional finite difference eps %.0e: %.6e", name, eps, (lp - lm) / (2 * Double(eps))))
            }
            model.update(parameters: ModuleParameters.unflattened([(name, w0)]))
            let a = gmf[name]!
            log(String(format: "  %@: |module grad| %.6e, |functional grad| %.6e, rel diff %.2e", name,
                       sqrt((a * a).sum()).item(Float.self), sqrt((gf * gf).sum()).item(Float.self),
                       (sqrt(((a - gf) ** 2).sum()) / sqrt((gf * gf).sum())).item(Float.self)))
        }
    }
    // (1) checkpointed == plain, every parameter present.
    let (l0, g0) = valueAndGrad(model: model, lossFn(plain))(model, [])
    let (l1, g1) = valueAndGrad(model: model, lossFn(ckpt))(model, [])
    let (_, g2) = valueAndGrad(model: model, lossFn(arg("floor", "plain") == "ckpt" ? ckpt : plain))(model, [])
    let a = flatGrads(g0), b = flatGrads(g1), a2 = flatGrads(g2)
    eval(Array(a.values) + Array(b.values) + Array(a2.values) + l0 + l1)
    // Run-to-run noise: the gathers' backward scatter-adds in no fixed order, so two plain runs differ slightly.
    var floor = 0.0
    let floorRef = arg("floor", "plain") == "ckpt" ? b : a
    for (name, ga) in floorRef {
        let den = Double(sqrt((ga * ga).sum()).item(Float.self))
        if den > 0 { floor = max(floor, Double(sqrt(((ga - a2[name]!) ** 2).sum()).item(Float.self)) / den) }
    }
    let names = Set(model.trainableParameters().flattened().map(\.0))
    var worst = 0.0, worstName = "", missing: [String] = [], zero: [String] = []
    var diffs: [(String, Double, Double)] = []
    for name in names.sorted() {
        guard let ga = a[name], let gbb = b[name] else { missing.append(name); continue }
        let na = Double(sqrt((ga * ga).sum()).item(Float.self))
        if na == 0 { zero.append(name) }
        let d = Double(sqrt(((ga - gbb) * (ga - gbb)).sum()).item(Float.self)) / max(na, 1e-12)
        if d > worst { worst = d; worstName = name }
        diffs.append((name, d, na))
    }
    log(String(format: "checkpoint vs plain: loss %.7f vs %.7f, %d parameters, worst rel L2 %.2e (%@); plain vs plain %.2e",
               l0[0].item(Float.self), l1[0].item(Float.self), names.count, worst, worstName, floor))
    let nonFinite = names.sorted().filter { n in a[n].map { !MLX.isNaN($0).any().item(Bool.self) && !MLX.isInf($0).any().item(Bool.self) } == false }
    if !nonFinite.isEmpty { log("  NON-FINITE gradients (\(nonFinite.count)); finite: \(names.sorted().filter { !nonFinite.contains($0) })"); ok = false }
    for (n, d, na) in diffs.sorted(by: { $0.1 > $1.1 }).prefix(6) { log(String(format: "    %@ rel %.2e (|g| %.2e)", n, d, na)) }
    let median = diffs.map(\.1).sorted()[diffs.count / 2]
    log(String(format: "    median rel diff %.2e", median))
    if !missing.isEmpty { log("  MISSING gradients: \(missing)"); ok = false }
    // (1b) the blockwise backward against plain autograd.
    do {
        let (lb, gbw) = blockwiseX0LossAndGrad(model: model, x0: x0, noise: noise, t: t, cond: cond, dropCondition: false,
                                               index: index, windows: windows, clipPrediction: clipLoss)
        var worstB = 0.0, worstBName = ""
        let missingB = names.filter { gbw[$0] == nil }, extraB = gbw.keys.filter { !names.contains($0) }
        for name in names { guard let x = gbw[name], let y = a[name] else { continue }
            let den = Double(sqrt((y * y).sum()).item(Float.self))
            let d = den > 0 ? Double(sqrt(((x - y) ** 2).sum()).item(Float.self)) / den : Double(sqrt((x * x).sum()).item(Float.self))
            if d > worstB { worstB = d; worstBName = name } }
        log(String(format: "blockwise vs plain: loss %.7f vs %.7f, %d gradients, worst rel L2 %.2e (%@), missing %d, extra %d",
                   lb.item(Float.self), l0[0].item(Float.self), gbw.count, worstB, worstBName, missingB.count, extraB.count))
        if !missingB.isEmpty || !extraB.isEmpty || worstB > 1e-5 { log("  FAIL: blockwise gradients \(missingB.prefix(5)) \(extraB.prefix(5))"); ok = false }
    }
    if !zero.isEmpty { log("  zero gradients: \(zero.prefix(8)) (\(zero.count))") }
    if worst > max(1e-5, 3 * floor) { log("  FAIL: checkpointed gradients differ"); ok = false }

    // (2) finite differences. Along the gradient of one tensor at a time (the largest signal, so fp32 can see
    // it), the central difference must match |g| for that tensor; plus one random direction over everything.
    func lossWith(_ params: [(String, MLXArray)]) -> Double {
        model.update(parameters: ModuleParameters.unflattened(params))
        let l = x0Loss(model: model, x0: x0, noise: noise, t: t, cond: cond, dropCondition: false,
                       index: index, windows: windows, forward: plain, clipPrediction: clipLoss)
        return Double(l.item(Float.self))
    }
    func directionalErr(_ label: String, grads: [String: MLXArray], params: [(String, MLXArray)], eps: Float,
                        only: Set<String>? = nil) -> Double {
        var dir: [String: MLXArray] = [:]
        for (k, p) in params where only?.contains(k) ?? true {
            dir[k] = only == nil ? MLXRandom.normal(p.shape) : (grads[k] ?? MLX.zeros(like: p))
        }
        let norm = sqrt(dir.values.reduce(MLXArray(Float(0))) { $0 + ($1 * $1).sum() })
        guard norm.item(Float.self) > 0 else { log("\(label): zero direction"); return .infinity }
        for k in dir.keys { dir[k] = dir[k]! / norm }
        let an = Double(dir.reduce(MLXArray(Float(0))) { acc, kv in acc + ((grads[kv.key] ?? MLX.zeros(like: kv.value)) * kv.value).sum() }.item(Float.self))
        func shifted(_ s: Float) -> [(String, MLXArray)] { params.map { kv in (kv.0, dir[kv.0].map { d in kv.1 + s * d } ?? kv.1) } }
        let fd = (lossWith(shifted(eps)) - lossWith(shifted(-eps))) / (2 * Double(eps))
        _ = lossWith(params)
        let rel = abs(fd - an) / max(abs(an), 1e-12)
        if verbose { log(String(format: "    %@: finite difference %.6e, autograd %.6e, rel err %.2e", label, fd, an, rel)) }
        return rel
    }
    let full = snapshot(model.trainableParameters().flattened())
    // Best over a sweep of steps: large steps see curvature, small ones fp32 noise in a loss of about 1.
    func sweep(_ name: String, grads: [String: MLXArray], params: [(String, MLXArray)]) -> Bool {
        var best = Double.infinity
        for e: Float in [3e-2, 1e-2, 3e-3, 1e-3, 3e-4] {
            best = min(best, directionalErr(name + String(format: " eps %.0e", e), grads: grads, params: params, eps: e, only: [name]))
        }
        // The clipped loss has kinks where outputs cross +-1, so finite differences only gate the smooth loss.
        let pass = best < 1e-2 || clipLoss
        log(String(format: "  %@ %@: best rel err %.2e", best < 1e-2 ? "ok  " : (clipLoss ? "info" : "FAIL"), name, best))
        return pass
    }
    log("finite differences, full model:")
    let probes = ["x_embedder.weight", "x_embedder.bias", "t_embedder.mlp_0.weight", "t_embedder.mlp_2.weight", "blocks.0.attn1.to_q.weight", "blocks.0.attn1.to_k.weight",
                  "blocks.1.attn2.to_k.weight", "blocks.2.mlp.fc1.weight", "blocks.3.skip_linear.weight",
                  "blocks.4.adaLN_modulation.weight", "decoder.res_blocks.0.attn1.to_v.weight",
                  "decoder.res_blocks.0.compact_proj.weight", "decoder.res_blocks.0.norm1.weight", "decoder.input_proj.weight"]
    for name in probes {
        guard full.contains(where: { $0.0 == name }) else { log("  (no parameter \(name))"); continue }
        if !sweep(name, grads: a, params: full) { ok = false }
    }

    // (3) LoRA: only lora_a / lora_b train; with B = 0 at init only B gets a gradient, so set B random first.
    let adapted = applyLoRA(model, rank: 4, alpha: 4)
    let loraParams = model.trainableParameters().flattened().map { ($0.0, $0.0.hasSuffix("lora_b") ? 0.05 * MLXRandom.normal($0.1.shape) : $0.1) }
    model.update(parameters: ModuleParameters.unflattened(loraParams))
    eval(model.parameters())
    let (pt, pa) = parameterCounts(model)
    let (_, gl) = valueAndGrad(model: model, lossFn(ckpt))(model, [])
    let lg = flatGrads(gl)
    eval(Array(lg.values))
    do {
        let (_, gbw) = blockwiseX0LossAndGrad(model: model, x0: x0, noise: noise, t: t, cond: cond, dropCondition: false,
                                              index: index, windows: windows, clipPrediction: clipLoss)
        var w = 0.0
        for (k, y) in lg { guard let x = gbw[k] else { w = .infinity; continue }
            w = max(w, Double((sqrt(((x - y) ** 2).sum()) / sqrt((y * y).sum())).item(Float.self))) }
        log(String(format: "LoRA blockwise vs autograd: %d vs %d gradients, worst rel L2 %.2e", gbw.count, lg.count, w))
        if gbw.count != lg.count || w > 1e-5 { log("  FAIL: LoRA blockwise"); ok = false }
    }
    let nonLora = lg.keys.filter { !$0.hasSuffix("lora_a") && !$0.hasSuffix("lora_b") }
    log("LoRA: \(adapted) layers adapted, \(pt) of \(pa) parameters trainable, \(lg.count) gradients, \(nonLora.count) outside LoRA")
    if !nonLora.isEmpty || lg.count != loraParams.count { log("  FAIL: LoRA gradient set"); ok = false }
    let loraNow = snapshot(model.trainableParameters().flattened())
    // Exact chain rule: with y = W x + s (x A) B and G = dL/dy, dL/dW = G^T x, dL/dA = s x^T G B^T = s (dL/dW)^T B^T,
    // dL/dB = s A^T x^T G = s A^T (dL/dW)^T. Unfreeze the base weights for one pass and check every adapted layer.
    do {
        model.unfreeze()
        let (_, gAll) = valueAndGrad(model: model, lossFn(ckpt))(model, [])
        let g = flatGrads(gAll)
        eval(Array(g.values))
        var worstA = 0.0, worstB = 0.0, count = 0
        for (path, module) in model.leafModules().flattened() {
            guard let lora = module as? LoRALinear, let gW = g[path + ".weight"], let gA = g[path + ".lora_a"],
                  let gB = g[path + ".lora_b"] else { continue }
            let a = lora.loraA, b = lora.loraB, sc = lora.scale
            let wantA = sc * matmul(gW.T, b.T), wantB = sc * matmul(a.T, gW.T)
            func rel(_ x: MLXArray, _ y: MLXArray) -> Double {
                Double((sqrt(((x - y) ** 2).sum()) / sqrt((y * y).sum())).item(Float.self)) }
            worstA = max(worstA, rel(gA, wantA)); worstB = max(worstB, rel(gB, wantB)); count += 1
        }
        log(String(format: "LoRA chain rule over %d layers: worst rel diff dA %.2e, dB %.2e", count, worstA, worstB))
        if count != adapted || worstA > 1e-5 || worstB > 1e-5 { log("  FAIL: LoRA gradients"); ok = false }
        model.freeze()
        for (_, module) in model.leafModules().flattened() {
            if let lora = module as? LoRALinear { try? lora.unfreeze(recursive: false, keys: ["lora_a", "lora_b"]) }
        }
    }
    log("finite differences, LoRA:")
    for name in ["blocks.0.attn1.to_q.lora_a", "blocks.0.attn1.to_q.lora_b", "blocks.2.attn2.to_k.lora_a",
                 "blocks.3.mlp.fc2.lora_b", "blocks.4.attn1.out_proj.lora_a"] {
        guard loraNow.contains(where: { $0.0 == name }) else { log("  (no parameter \(name))"); continue }
        if !sweep(name, grads: lg, params: loraNow) { ok = false }
    }
    return ok
}

// MARK: - step

func stepProbe() throws {
    let tokens = Int(arg("tokens", "8000"))!
    let rank = Int(arg("lora", "16"))!
    let dtype: DType = arg("dtype", "bf16") == "fp32" ? .float32 : .bfloat16
    let steps = Int(arg("steps", "3"))!
    let useCkpt = arg("checkpoint", "1") == "1"
    let blockwise = arg("blockwise", "1") == "1"
    let goldenDir = URL(fileURLWithPath: arg("golden", "/Volumes/DEV_VOL1/Evidence/direct3dv3-oracle-2026-12-12/G_dress_1024/golden_st"))
    let weights = URL(fileURLWithPath: arg("weights", "/Volumes/DEV_VOL1/Models/models--wushuang98--Direct3D-V3-1.1/snapshots/3df0baaf29128ec512e878e4d630489aec72a85d"))

    let (_, model) = try loadDenoiser(stageDir: weights.appending(path: "shape_transformers_1024"), dtype: dtype)
    let coordsAll = try loadArrays(url: goldenDir.appending(path: "s1024_patches.safetensors"))["coords"]!
    let x0All = try loadArrays(url: goldenDir.appending(path: "s1024_final.safetensors"))["latents"]!
    let cond = try loadArrays(url: goldenDir.appending(path: "s1024_context.safetensors"))["context"]!.asType(dtype)
    // A slab of the shape (lowest x first), so window occupancy stays realistic.
    let host = coordsAll.asArray(Int32.self)
    let total = coordsAll.dim(0)
    let order = (0 ..< total).sorted { (host[$0 * 4 + 1], host[$0 * 4 + 2], host[$0 * 4 + 3]) < (host[$1 * 4 + 1], host[$1 * 4 + 2], host[$1 * 4 + 3]) }
    let n = min(tokens, total)
    let pick = MLXArray(order.prefix(n).map { Int32($0) })
    let index = coordsAll[pick]
    let x0 = x0All[pick].asType(dtype)
    eval(index, x0, cond)
    let windows = SparseDiT.partitions(index: index, config: model.config)
    let maxWin = max(windows.0.seqLens.max() ?? 0, windows.1.seqLens.max() ?? 0)

    var adapted = 0
    if rank > 0 { adapted = applyLoRA(model, rank: rank, alpha: Float(rank), dtype: .float32) }
    let (trainable, all) = parameterCounts(model)
    let opt = AdamW(learningRate: 1e-5, weightDecay: 0.0)
    let fwd = TrainingForwardOptions(checkpointBlocks: useCkpt, checkpointDecoder: useCkpt)
    eval(model.parameters())
    let afterLoad = gb(MLX.Memory.activeMemory)
    log(String(format: "step probe: %d of %d tokens (largest window %d), %@, %@, %@; %d trainable of %d parameters%@; resident %.2f GB",
               n, total, maxWin, dtype == .bfloat16 ? "bf16" : "fp32", rank > 0 ? "LoRA rank \(rank)" : "full fine-tune",
               blockwise ? "blockwise backward" : (useCkpt ? "checkpointed autograd" : "plain autograd"), trainable, all, rank > 0 ? " (\(adapted) layers)" : "", afterLoad))

    var key = MLXRandom.key(1234)
    let vg = valueAndGrad(model: model) { (m: SparseDiT, a: [MLXArray]) -> [MLXArray] in
        [x0Loss(model: m, x0: x0, noise: a[0], t: a[1], cond: cond, dropCondition: false,
                index: index, windows: windows, forward: fwd)]
    }
    // --compare 1: the blockwise backward against checkpointed autograd on the real model (16 heads, fused attention),
    // one draw, before any update. Both run the same bf16 ops, so they should agree to bf16 rounding.
    if arg("compare", "0") == "1" {
        let ks = MLXRandom.split(key: key, into: 3)
        let noise = MLXRandom.normal([n, 512], key: ks[1]).asType(dtype)
        let t = MLXRandom.uniform(low: 0.2, high: 0.8, [1], key: ks[2])
        eval(noise, t)
        let (lb, gb) = blockwiseX0LossAndGrad(model: model, x0: x0, noise: noise, t: t, cond: cond, dropCondition: false,
                                              index: index, windows: windows)
        eval(lb); for (_, v) in gb { eval(v) }
        let ckptVG = valueAndGrad(model: model) { (m: SparseDiT, a: [MLXArray]) -> [MLXArray] in
            [x0Loss(model: m, x0: x0, noise: a[0], t: a[1], cond: cond, dropCondition: false, index: index, windows: windows,
                    forward: TrainingForwardOptions(checkpointBlocks: arg("compare-ckpt", "1") == "1", checkpointDecoder: arg("compare-ckpt", "1") == "1"))]
        }
        let (la, ga) = ckptVG(model, [noise, t])
        let flat = ga.flattened()
        var worst = 0.0, worstKey = "", sum = 0.0, missing = 0
        for (k, a) in flat {
            eval(a)
            guard let b = gb[k] else { missing += 1; continue }
            let af = a.asType(.float32), bf = b.asType(.float32)
            let d = (sqrt(((af - bf) * (af - bf)).sum()) / (sqrt((af * af).sum()) + 1e-12)).item(Float.self)
            sum += Double(d)
            if Double(d) > worst { worst = Double(d); worstKey = k }
        }
        log(String(format: "compare at t %.3f: loss blockwise %.6f vs autograd %.6f; %d vs %d gradients, missing %d; rel L2 worst %.2e (%@), mean %.2e",
                   t.item(Float.self), lb.item(Float.self), la[0].item(Float.self), gb.count, flat.count, missing, worst, worstKey,
                   sum / Double(max(flat.count, 1))))
        log(missing == 0 && worst < 2e-2 ? "COMPARE PASSED" : "COMPARE FAILED")
        return
    }
    for s in 0 ..< steps {
        let ks = MLXRandom.split(key: key, into: 3); key = ks[0]
        let noise = MLXRandom.normal([n, 512], key: ks[1]).asType(dtype)
        let t = MLXRandom.uniform(low: 0, high: 1, [1], key: ks[2])
        eval(noise, t)
        MLX.Memory.peakMemory = 0
        let start = Date()
        let loss: MLXArray, grads: ModuleParameters
        if blockwise {
            let (l, g) = blockwiseX0LossAndGrad(model: model, x0: x0, noise: noise, t: t, cond: cond, dropCondition: false,
                                                index: index, windows: windows)
            loss = l; grads = ModuleParameters.unflattened(g.map { ($0.key, $0.value) })
        } else {
            let (l, g) = vg(model, [noise, t]); loss = l[0]; grads = g
        }
        eval(loss, grads)
        let back = Date().timeIntervalSince(start)
        let peakGrad = gb(MLX.Memory.peakMemory)
        log(String(format: "  step %d backward done: %.2f s, MLX peak %.2f GB, active %.2f GB", s, back, peakGrad, gb(MLX.Memory.activeMemory)))
        opt.update(model: model, gradients: grads)
        eval(model, opt)
        let total = Date().timeIntervalSince(start)
        log(String(format: "step %d: t %.3f loss %.5f | forward+backward %.2f s, with AdamW %.2f s | MLX peak %.2f GB (backward %.2f), active %.2f GB, phys peak %.2f GB",
                   s, t.item(Float.self), loss.item(Float.self), back, total, gb(MLX.Memory.peakMemory), peakGrad,
                   gb(MLX.Memory.activeMemory), gb(D3DMemory.peakFootprintBytes())))
    }
}

/// The fused attention's backward against the written-out attention, for the shapes this model makes.
func sdpaCheck() -> Bool {
    var ok = true
    let heads = Int(arg("heads", "2"))!
    for (lq, lk, d) in [(9, 9, 96), (12, 12, 96), (16, 16, 96), (23, 23, 96), (37, 37, 96), (64, 64, 96), (300, 300, 96),
                        (1000, 1000, 96), (300, 9, 96), (300, 4101, 96), (64, 64, 64), (64, 64, 128), (37, 37, 128)] {
        MLXRandom.seed(3)
        // Laid out as the model lays them out: [L, H, D] slices, transposed to [1, H, L, D] (not row-contiguous).
        func tr(_ x: MLXArray) -> MLXArray { x.transposed(1, 0, 2).expandedDimensions(axis: 0) }
        let q = tr(MLXRandom.normal([lq, heads, d])), k = tr(MLXRandom.normal([lk, heads, d])), v = tr(MLXRandom.normal([lk, heads, d]))
        let ct = MLXRandom.normal([1, heads, lq, d])
        let scale = 1 / Float(d).squareRoot()
        let fused: ([MLXArray]) -> [MLXArray] = { a in
            [(MLXFast.scaledDotProductAttention(queries: a[0], keys: a[1], values: a[2], scale: scale, mask: .none) * ct).sum()] }
        let plain: ([MLXArray]) -> [MLXArray] = { a in
            let w = softmax(matmul(a[0] * scale, a[1].transposed(0, 1, 3, 2)), axis: -1)
            return [(matmul(w, a[2]) * ct).sum()] }
        let gf = grad(fused, argumentNumbers: [0, 1, 2])([q, k, v])
        let gp = grad(plain, argumentNumbers: [0, 1, 2])([q, k, v])
        var line = "sdpa q\(lq) k\(lk) d\(d):"
        for (i, name) in ["dq", "dk", "dv"].enumerated() {
            let diff = sqrt(((gf[i] - gp[i]) ** 2).sum()).item(Float.self) / sqrt((gp[i] ** 2).sum()).item(Float.self)
            line += String(format: " %@ %.1e", name, diff)
            if !(diff < 1e-5) { ok = false }
        }
        log(line)
    }
    return ok
}

/// Several windows in one graph, as the model runs them: gather, per-window attention, concatenate, scatter back.
func windowsCheck() -> Bool {
    MLXRandom.seed(5)
    let heads = Int(arg("heads", "1"))!, d = 96
    let lens = arg("lens", "37,12,3,64,23,9,1,40").split(separator: ",").map { Int($0)! }
    let n = lens.reduce(0, +)
    var rng = Seeded(seed: 9)
    let perm = MLXArray((0 ..< n).map { Int32($0) }.shuffled(using: &rng))
    let inv = argSort(perm)
    let q = MLXRandom.normal([n, heads, d]), k = MLXRandom.normal([n, heads, d]), v = MLXRandom.normal([n, heads, d])
    let ct = MLXRandom.normal([n, heads, d])
    let scale = 1 / Float(d).squareRoot()
    func run(_ fusedMin: Int) -> ([MLXArray]) -> [MLXArray] {
        { a in
            let (qf, kf, vf) = (take(a[0], perm, axis: 0), take(a[1], perm, axis: 0), take(a[2], perm, axis: 0))
            var outs: [MLXArray] = [], start = 0
            for len in lens {
                func win(_ x: MLXArray) -> MLXArray { x[start ..< start + len].transposed(1, 0, 2).expandedDimensions(axis: 0) }
                let o: MLXArray
                if len >= fusedMin {
                    o = MLXFast.scaledDotProductAttention(queries: win(qf), keys: win(kf), values: win(vf), scale: scale, mask: .none)
                } else {
                    let w = softmax(matmul(win(qf) * scale, win(kf).transposed(0, 1, 3, 2)), axis: -1)
                    o = matmul(w, win(vf))
                }
                outs.append(o[0].transposed(1, 0, 2)); start += len
            }
            return [(take(concatenated(outs, axis: 0), inv, axis: 0) * ct).sum()]
        }
    }
    let gf = grad(run(9), argumentNumbers: [0, 1, 2])([q, k, v])
    let gp = grad(run(Int.max), argumentNumbers: [0, 1, 2])([q, k, v])
    var ok = true, line = "windows \(lens) heads \(heads):"
    for (i, name) in ["dq", "dk", "dv"].enumerated() {
        let diff = sqrt(((gf[i] - gp[i]) ** 2).sum()).item(Float.self) / sqrt((gp[i] ** 2).sum()).item(Float.self)
        line += String(format: " %@ %.1e", name, diff)
        if !(diff < 1e-3) { ok = false }
    }
    log(line)
    return ok
}
struct Seeded: RandomNumberGenerator { var g: SplitMix; init(seed: UInt64) { g = SplitMix(seed: seed) }
    mutating func next() -> UInt64 { g.next() } }

/// MLXFast layer norm and RMS norm backward against the written-out forms.
func normsCheck() -> Bool {
    var ok = true
    for (rows, dim) in [(300, 192), (300, 96), (4000, 1536), (2, 4)] {
        MLXRandom.seed(4)
        let x = 1 + 2 * MLXRandom.normal([rows, dim]), w = 1 + 0.3 * MLXRandom.normal([dim]), b = 0.3 * MLXRandom.normal([dim])
        let ct = MLXRandom.normal([rows, dim])
        let eps: Float = 1e-6
        let cases: [(String, ([MLXArray]) -> [MLXArray], ([MLXArray]) -> [MLXArray])] = [
            ("layerNorm", { a in [(MLXFast.layerNorm(a[0], weight: a[1], bias: a[2], eps: eps) * ct).sum()] },
             { a in let m = a[0].mean(axis: -1, keepDims: true); let v = ((a[0] - m) ** 2).mean(axis: -1, keepDims: true)
                 return [(((a[0] - m) * rsqrt(v + eps) * a[1] + a[2]) * ct).sum()] }),
            ("rmsNorm", { a in [(MLXFast.rmsNorm(a[0], weight: a[1], eps: eps) * ct).sum()] },
             { a in [((a[0] * rsqrt((a[0] * a[0]).mean(axis: -1, keepDims: true) + eps) * a[1]) * ct).sum()] }),
        ]
        for (name, fast, plain) in cases {
            let gf = grad(fast, argumentNumbers: [0, 1, 2])([x, w, b]), gp = grad(plain, argumentNumbers: [0, 1, 2])([x, w, b])
            var line = "\(name) rows \(rows) dim \(dim):"
            for (i, arg) in ["dx", "dw", "db"].enumerated() {
                let den = sqrt((gp[i] ** 2).sum()).item(Float.self)
                if den == 0 { continue }
                let diff = sqrt(((gf[i] - gp[i]) ** 2).sum()).item(Float.self) / den
                line += String(format: " %@ %.1e", arg, diff)
                if !(diff < 1e-3) { ok = false }
            }
            log(line)
        }
    }
    return ok
}

/// What the pretrained 1024 denoiser predicts, on the golden dress: for each t, the error of its output read as
/// x0 (the inferred objective), read as the noise, and read as the velocity (noise - x0), with and without the image.
func objectiveProbe() throws {
    let tokens = Int(arg("tokens", "16000"))!
    let goldenDir = URL(fileURLWithPath: arg("golden", "/Volumes/DEV_VOL1/Evidence/direct3dv3-oracle-2026-12-12/G_dress_1024/golden_st"))
    let weights = URL(fileURLWithPath: arg("weights", "/Volumes/DEV_VOL1/Models/models--wushuang98--Direct3D-V3-1.1/snapshots/3df0baaf29128ec512e878e4d630489aec72a85d"))
    D3DTraining.active = false
    let (_, model) = try loadDenoiser(stageDir: weights.appending(path: "shape_transformers_1024"), dtype: .bfloat16)
    let coordsAll = try loadArrays(url: goldenDir.appending(path: "s1024_patches.safetensors"))["coords"]!
    let x0All = try loadArrays(url: goldenDir.appending(path: "s1024_final.safetensors"))["latents"]!
    let cond = try loadArrays(url: goldenDir.appending(path: "s1024_context.safetensors"))["context"]!.asType(.bfloat16)
    let host = coordsAll.asArray(Int32.self), total = coordsAll.dim(0)
    let order = (0 ..< total).sorted { (host[$0 * 4 + 1], host[$0 * 4 + 2], host[$0 * 4 + 3]) < (host[$1 * 4 + 1], host[$1 * 4 + 2], host[$1 * 4 + 3]) }
    let n = min(tokens, total)
    let pick = MLXArray(order.prefix(n).map { Int32($0) })
    let index = coordsAll[pick], x0 = x0All[pick]
    let windows = SparseDiT.partitions(index: index, config: model.config)
    let noise = MLXRandom.normal([n, 512], key: MLXRandom.key(99))
    let x0Var = Double(((x0 - x0.mean()) ** 2).mean().item(Float.self))
    log(String(format: "objective probe: %d tokens; target x0 mean %.3f, variance %.4f; |x0| clamp share %.3f", n,
               x0.mean().item(Float.self), x0Var, (abs(x0) .>= 0.999).asType(.float32).mean().item(Float.self)))
    log("    t   | x0 MSE (image) | pre-clip MSE | pre-clip MSE where |x0|<1 | x0 MSE (no image) | as noise | as velocity | outside [-1,1] | max |pre-clip|")
    for tv: Float in [0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95] {
        let t = MLXArray([tv])
        let xt = t * x0 + (1 - t) * noise
        func run(_ c: MLXArray) -> MLXArray {
            D3DTraining.active = true
            let out = model.trainingForward(xt.asType(.bfloat16), index: index, t: t, cond: c, windows: windows,
                                            options: TrainingForwardOptions(checkpointBlocks: false, checkpointDecoder: false))
            D3DTraining.active = false
            return out.asType(.float32)
        }
        let p = run(cond); eval(p)
        let pu = run(MLX.zeros(like: cond)); eval(pu)
        let pc = clip(p, min: -1, max: 1)
        func mse(_ a: MLXArray, _ b: MLXArray) -> Double { Double(((a - b) ** 2).mean().item(Float.self)) }
        let inner = (abs(x0) .< 0.999).asType(.float32)
        let innerMSE = Double((((p - x0) ** 2) * inner).sum().item(Float.self) / inner.sum().item(Float.self))
        log(String(format: "  %.2f |   %.5f      |   %.4f     |   %.5f                 |    %.5f        | %.4f   | %.4f      | %.4f         | %.2f",
                   tv, mse(pc, x0), mse(p, x0), innerMSE, mse(clip(pu, min: -1, max: 1), x0), mse(p, noise), mse(p, noise - x0),
                   (abs(p) .> 1).asType(.float32).mean().item(Float.self), abs(p).max().item(Float.self)))
    }
}

switch mode {
case "objective":
    do { try objectiveProbe() } catch { log("error: \(error)"); exit(1) }
case "norms":
    let ok = normsCheck(); log(ok ? "NORMS PASSED" : "NORMS FAILED"); exit(ok ? 0 : 1)
case "windows":
    let ok = windowsCheck(); log(ok ? "WINDOWS PASSED" : "WINDOWS FAILED"); exit(ok ? 0 : 1)
case "sdpa":
    let ok = sdpaCheck(); log(ok ? "SDPA PASSED" : "SDPA FAILED"); exit(ok ? 0 : 1)
case "gradcheck":
    let ok = gradcheck()
    log("attention calls built under training: fused \(D3DTraining.fusedCalls), written out \(D3DTraining.unfusedCalls)")
    log(ok ? "GRADCHECK PASSED" : "GRADCHECK FAILED")
    exit(ok ? 0 : 1)
case "step":
    do { try stepProbe() } catch { log("error: \(error)"); exit(1) }
case "export-check":
    do { let ok = try exportCheck(); log(ok ? "EXPORT CHECK PASSED" : "EXPORT CHECK FAILED"); exit(ok ? 0 : 1) }
    catch { log("error: \(error)"); exit(1) }
case "train":
    do { try trainLoop() } catch { log("error: \(error)"); exit(1) }
case "context":
    do { try contextMode() } catch { log("error: \(error)"); exit(1) }
case "sanity":
    do { try sanityMode() } catch { log("error: \(error)"); exit(1) }
default:
    log("unknown mode \(mode)"); exit(2)
}
