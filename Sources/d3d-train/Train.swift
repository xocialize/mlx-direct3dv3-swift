// export-check and train: the fine-tune -> export -> judge loop, run before upstream's training materials exist.
//
// export-check  (1) load the released 1024 denoiser in fp32, export it unchanged, and require every tensor of the new
//               file to equal the release bit for bit; (2) put a LoRA with a NON-ZERO B on it, export the merge, reload
//               it, and require the merged model's prediction to match the adapter model's (TF32 off).
// train         a short LoRA (or full) fine-tune on the oracle goldens' own final 1024 latents (CUDA's samples, so a
//               mechanics test, not a fine-tune that teaches anything), then export. It tracks one fixed (noise, t)
//               batch per golden, because the loss moves ~300x with t and a random-t curve says nothing in 50 steps.
//               Assumed, because upstream has not said: t ~ U(0, 1), the image dropped with probability --drop.

import Foundation
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom
import Direct3DV3

let defaultSnapshot = "/Volumes/DEV_VOL1/Models/models--wushuang98--Direct3D-V3-1.1/snapshots/3df0baaf29128ec512e878e4d630489aec72a85d"
let goldenRoot = "/Volumes/DEV_VOL1/Evidence/direct3dv3-oracle-2026-12-12"

/// One oracle golden at the 1024 stage: the tokens, CUDA's final latents (the training target) and the DINOv3 context.
struct GoldenSample {
    let name: String
    let coords: MLXArray      // [N, 4] int32
    let x0: MLXArray          // [N, 512]
    let cond: MLXArray        // [1, T, C]
    let orders: [[Int32]]     // token order sorted along x, y, z (for contiguous slab crops)

    init(_ name: String, dtype: DType) throws {
        let dir = URL(fileURLWithPath: goldenRoot).appending(path: name).appending(path: "golden_st")
        try self.init(name: name,
                      coords: try loadArrays(url: dir.appending(path: "s1024_patches.safetensors"))["coords"]!.asType(.int32),
                      x0: try loadArrays(url: dir.appending(path: "s1024_final.safetensors"))["latents"]!.asType(dtype),
                      cond: try loadArrays(url: dir.appending(path: "s1024_context.safetensors"))["context"]!.asType(dtype))
    }

    init(name: String, coords: MLXArray, x0: MLXArray, cond: MLXArray) throws {
        self.name = name
        self.coords = coords
        self.x0 = x0
        self.cond = cond
        eval(coords, x0, cond)
        let host = coords.asArray(Int32.self), n = coords.dim(0)
        orders = (1 ... 3).map { axis in
            (0 ..< n).sorted { host[$0 * 4 + axis] < host[$1 * 4 + axis] }.map { Int32($0) }
        }
    }

    var count: Int { coords.dim(0) }

    /// A contiguous slab of `n` tokens along `axis` (0, 1, 2) starting at `start` in that order.
    func slab(_ n: Int, axis: Int, start: Int) -> (MLXArray, MLXArray) {
        let m = min(n, count), s = max(0, min(start, count - m))
        let pick = MLXArray(Array(orders[axis][s ..< s + m]))
        return (coords[pick], x0[pick])
    }
}

func relL2(_ a: MLXArray, _ b: MLXArray) -> Float {
    let af = a.asType(.float32), bf = b.asType(.float32)
    return (sqrt(((af - bf) * (af - bf)).sum()) / (sqrt((af * af).sum()) + 1e-12)).item(Float.self)
}

// MARK: - export-check

func exportCheck() throws -> Bool {
    let base = URL(fileURLWithPath: arg("weights", defaultSnapshot))
    let out = URL(fileURLWithPath: arg("out", "/Volumes/DEV_VOL1/Models/direct3dv3-p5-export"))
    var ok = true

    // (1) Round trip: export the unchanged fp32 model; every tensor must equal the release bit for bit.
    let (_, model) = try loadDenoiser(stageDir: base.appending(path: "shape_transformers_1024"), dtype: .float32)
    let rt = out.appending(path: "roundtrip")
    try exportDenoiser(model, resolution: 1024, baseSnapshot: base, to: rt)
    let a = try loadArrays(url: base.appending(path: "shape_transformers_1024/model.safetensors"))
    let b = try loadArrays(url: rt.appending(path: "shape_transformers_1024/model.safetensors"))
    var unequal: [String] = []
    for (k, v) in a {
        guard let w = b[k], w.dtype == v.dtype, w.shape == v.shape, arrayEqual(v, w).item(Bool.self) else { unequal.append(k); continue }
    }
    log("round trip: \(a.count) tensors in the release, \(b.count) written, \(unequal.count) not bit-equal \(unequal.prefix(4))")
    if unequal.count > 0 || a.count != b.count { ok = false }

    // (2) LoRA merge with a non-zero B (B starts at zero, and a zero delta passes anything).
    let sample = try GoldenSample("G_dress_1024", dtype: .float32)
    let (index, x0) = sample.slab(3000, axis: 0, start: 0)
    let windows = SparseDiT.partitions(index: index, config: model.config)
    MLXRandom.seed(11)
    let noise = MLXRandom.normal(x0.shape)
    let t = MLXArray([Float(0.5)])
    let xt = t * x0 + (1 - t) * noise
    let rank = 16
    applyLoRA(model, rank: rank, alpha: Float(rank))
    var updates: [(String, MLXArray)] = []
    for (k, v) in model.parameters().flattened() where k.hasSuffix(".lora_b") {
        updates.append((k, 0.02 * MLXRandom.normal(v.shape)))
    }
    model.update(parameters: ModuleParameters.unflattened(updates))
    let predAdapter = model.trainingForward(xt, index: index, t: t, cond: sample.cond, windows: windows)
    eval(predAdapter)
    let merged = out.appending(path: "merged-test")
    let report = try exportDenoiser(model, resolution: 1024, baseSnapshot: base, to: merged,
                                    adapterInfo: ["purpose": "export-check merge test (random B, not trained)"])
    log("merge: \(report)")
    let (_, reloaded) = try loadDenoiser(stageDir: merged.appending(path: "shape_transformers_1024"), dtype: .float32)
    let predMerged = reloaded.trainingForward(xt, index: index, t: t, cond: sample.cond, windows: windows)
    let (_, plain) = try loadDenoiser(stageDir: base.appending(path: "shape_transformers_1024"), dtype: .float32)
    let predBase = plain.trainingForward(xt, index: index, t: t, cond: sample.cond, windows: windows)
    let mergeErr = relL2(predMerged, predAdapter), moved = relL2(predBase, predAdapter)
    log(String(format: "merged model vs adapter model: rel L2 %.2e (the adapter moved the prediction by %.2e from base)", mergeErr, moved))
    if !(mergeErr < 1e-5) || !(moved > 1e-3) || report.adaptedTensors != 220 { ok = false }
    return ok
}

// MARK: - train

func trainLoop() throws {
    let base = URL(fileURLWithPath: arg("weights", defaultSnapshot))
    let rank = Int(arg("lora", "16"))!
    let dtype: DType = arg("dtype", "bf16") == "fp32" ? .float32 : .bfloat16
    let steps = Int(arg("steps", "60"))!
    let tokens = Int(arg("tokens", "16000"))!
    let lr = Float(arg("lr", rank > 0 ? "1e-4" : "1e-5"))!
    let drop = Float(arg("drop", "0.1"))!
    let evalEvery = Int(arg("eval-every", "10"))!
    let trainNames = nameList(arg("train", "G_dress_1024,G_trellis2_shoes_1024"))
    let holdNames = nameList(arg("holdout", "G_ex6_1024"))
    let condKind = arg("cond", "rgb")
    let out = URL(fileURLWithPath: arg("out", "/Volumes/DEV_VOL1/Models/direct3dv3-p5-export/trained"))

    let (_, model) = try loadDenoiser(stageDir: base.appending(path: "shape_transformers_1024"), dtype: dtype)
    let train = try trainNames.map { try GoldenSample.named($0, cond: condKind, dtype: dtype) }
    let hold = try holdNames.map { try GoldenSample.named($0, cond: condKind, dtype: dtype) }
    if rank > 0 { applyLoRA(model, rank: rank, alpha: Float(rank)) }
    let opt = AdamW(learningRate: lr, weightDecay: 0.0)
    log(String(format: "train: %@, %@, lr %.0e, %d steps of %d tokens, drop %.2f, t ~ U(0,1); train %@; held out %@",
               dtype == .bfloat16 ? "bf16" : "fp32", rank > 0 ? "LoRA rank \(rank)" : "full fine-tune", lr, steps, tokens,
               drop, trainNames.joined(separator: ","), holdNames.joined(separator: ",")))

    // Fixed evaluation batches: one slab per golden, fixed noise, t 0.05 (most headroom) and 0.5; no condition drop.
    struct EvalBatch { let name: String; let index: MLXArray; let x0: MLXArray; let cond: MLXArray; let noise: MLXArray
                       let windows: (WindowPartition, WindowPartition) }
    let evalTrain = Array(train.prefix(Int(arg("eval-train", "\(train.count)"))!))
    let evalBatches: [EvalBatch] = (evalTrain + hold).enumerated().map { i, s in
        let (idx, x) = s.slab(min(tokens, 8000), axis: 0, start: s.count / 3)
        let nz = MLXRandom.normal(x.shape, key: MLXRandom.key(UInt64(500 + i))).asType(dtype)
        eval(nz)
        return EvalBatch(name: s.name + (i >= evalTrain.count ? " (held out)" : ""), index: idx, x0: x, cond: s.cond, noise: nz,
                         windows: SparseDiT.partitions(index: idx, config: model.config))
    }
    func evaluate(_ label: String) {
        var parts: [String] = []
        for e in evalBatches {
            let l = [Float(0.05), 0.5].map { tv -> Float in
                let loss = x0Loss(model: model, x0: e.x0, noise: e.noise, t: MLXArray([tv]), cond: e.cond, dropCondition: false,
                                  index: e.index, windows: e.windows)
                return loss.item(Float.self)
            }
            parts.append(String(format: "%@ %.6f / %.6f", e.name, l[0], l[1]))
        }
        log("eval \(label) (x0 MSE at t 0.05 / 0.5): " + parts.joined(separator: "; "))
    }
    evaluate("before")

    var key = MLXRandom.key(UInt64(arg("seed", "2026"))!)
    let t0 = Date()
    for s in 0 ..< steps {
        let ks = MLXRandom.split(key: key, into: 6); key = ks[0]
        let sample = train[Int(MLXRandom.randInt(low: 0, high: train.count, [1], key: ks[1]).item(Int32.self))]
        let axis = Int(MLXRandom.randInt(low: 0, high: 3, [1], key: ks[2]).item(Int32.self))
        let start = Int(MLXRandom.randInt(low: 0, high: max(1, sample.count - tokens + 1), [1], key: ks[3]).item(Int32.self))
        let (index, x0) = sample.slab(tokens, axis: axis, start: start)
        let windows = SparseDiT.partitions(index: index, config: model.config)
        let noise = MLXRandom.normal(x0.shape, key: ks[4]).asType(dtype)
        let tu = MLXRandom.uniform(low: 0, high: 1, [2], key: ks[5])
        eval(noise, tu)
        let tv = tu[0].item(Float.self), dropped = tu[1].item(Float.self) < drop
        let before: [(String, MLXArray)] = s == 0 ? model.trainableParameters().flattened().map { ($0.0, $0.1 + 0) } : []
        if s == 0 { eval(before.map(\.1)) }
        let start0 = Date()
        let (loss, g) = blockwiseX0LossAndGrad(model: model, x0: x0, noise: noise, t: MLXArray([tv]), cond: sample.cond,
                                               dropCondition: dropped, index: index, windows: windows)
        opt.update(model: model, gradients: ModuleParameters.unflattened(g.map { ($0.key, $0.value) }))
        eval(model, opt)
        if s == 0 {
            // How much of the first update survives the trainable tensors' own dtype (bf16 full fine-tune: often little).
            let after = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened())
            var changed = 0, total = 0
            for (k, v) in before { changed += (after[k]! .!= v).asType(.int32).sum().item(Int.self); total += v.size }
            log(String(format: "first update: %d of %d trainable elements changed (%.2f%%) in %@", changed, total,
                       100 * Double(changed) / Double(max(total, 1)), "\(before.first?.1.dtype ?? dtype)"))
        }
        log(String(format: "step %d: %@ axis %d, %d tokens, t %.3f%@, loss %.6f, %.1f s, MLX peak %.2f GB", s, sample.name, axis,
                   index.dim(0), tv, dropped ? " (no image)" : "", loss.item(Float.self), Date().timeIntervalSince(start0),
                   gb(MLX.Memory.peakMemory)))
        if (s + 1) % evalEvery == 0 || s + 1 == steps { evaluate("after step \(s + 1)") }
    }
    log(String(format: "trained %d steps in %.0f s", steps, Date().timeIntervalSince(t0)))
    if rank == 0 && dtype != .float32 {
        log("note: a bf16 full fine-tune exports bf16-rounded weights for every tensor, not only the trained change")
    }
    let report = try exportDenoiser(model, resolution: 1024, baseSnapshot: base, to: out, adapterInfo: [
        "rank": "\(rank)", "alpha": "\(rank)", "base": "wushuang98/Direct3D-V3-1.1@3df0baaf29128ec512e878e4d630489aec72a85d",
        "steps": "\(steps)", "lr": "\(lr)", "tokens": "\(tokens)", "train": trainNames.joined(separator: ","),
        "assumed": "t ~ U(0,1), condition drop \(drop), loss after the clip; targets are CUDA's own samples (mechanics test)",
    ])
    log("exported to \(out.path): \(report)")
}
