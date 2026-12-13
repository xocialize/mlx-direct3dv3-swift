// Garment samples (Tools/garments: VRoid garments as thin-shell targets) in the training loop.
//
// context  --garments ROOT [--names a,b | @file]: encode each garment's render.png (rgb) and normal.png (normal) with
//          DINOv3 at the 1024 stage's image size, the same preprocessing as inference, into context_rgb.safetensors
//          and context_normal.safetensors beside the sample.
// sanity   --garments ROOT --names ... [--cond rgb|normal] [--tokens 24000]: before any training, the released model's
//          x0 loss on each sample, as is and against wrong answers: no image, another garment's image, the target
//          mirrored left-right, and the target turned 180 degrees. A sample whose own image doesn't beat those, or whose
//          turned target scores as well as the real one, is wrong (frame, sign or scale), not hard.
//
// A name in --train / --holdout that is a path (or resolves under --garments) loads a garment sample instead of a golden.

import Foundation
import MLX
import MLXNN
import MLXRandom
import Direct3DV3

let dinoDefault = "/Volumes/DEV_VOL1/Models/models--facebook--dinov3-vith16plus-pretrain-lvd1689m/snapshots/c807c9eeea853df70aec4069e6f56b28ddc82acc"

/// Names from "a,b,c" or "@file" (one per line).
func nameList(_ spec: String) -> [String] {
    if spec.hasPrefix("@"), let text = try? String(contentsOfFile: String(spec.dropFirst()), encoding: .utf8) {
        return text.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }
    return spec.split(separator: ",").map(String.init).filter { !$0.isEmpty }
}

func garmentDir(_ name: String) -> URL? {
    if name.hasPrefix("/") { return URL(fileURLWithPath: name) }
    let root = arg("garments", "")
    if root.isEmpty { return nil }
    let d = URL(fileURLWithPath: root).appending(path: name)
    return FileManager.default.fileExists(atPath: d.appending(path: "sample.safetensors").path) ? d : nil
}

extension GoldenSample {
    /// A garment sample at the 1024 stage: its shell targets and the context of its rgb or normal image.
    init(garment dir: URL, cond kind: String, dtype: DType) throws {
        let s = try loadArrays(url: dir.appending(path: "sample.safetensors"))
        let ctx = try loadArrays(url: dir.appending(path: "context_\(kind).safetensors"))["context"]!
        try self.init(name: dir.lastPathComponent, coords: s["s1024_coords"]!.asType(.int32), x0: s["s1024_x0"]!.asType(dtype),
                      cond: ctx.asType(dtype))
    }

    static func named(_ name: String, cond kind: String, dtype: DType) throws -> GoldenSample {
        if let d = garmentDir(name) { return try GoldenSample(garment: d, cond: kind, dtype: dtype) }
        return try GoldenSample(name, dtype: dtype)
    }
}

func garmentNames() -> [String] {
    let spec = arg("names", "")
    if !spec.isEmpty { return nameList(spec) }
    let root = URL(fileURLWithPath: arg("garments", ""))
    let all = (try? FileManager.default.contentsOfDirectory(atPath: root.path)) ?? []
    return all.filter { FileManager.default.fileExists(atPath: root.appending(path: $0).appending(path: "sample.safetensors").path) }.sorted()
}

func contextMode() throws {
    let dtype: DType = arg("dtype", "bf16") == "fp32" ? .float32 : .bfloat16
    let root = URL(fileURLWithPath: arg("garments", ""))
    let size = 1024                                   // the 1024 stage's image_size
    let enc = DINOv3FeatureExtractor(weights: try loadArrays(url: URL(fileURLWithPath: arg("dino", dinoDefault)).appending(path: "model.safetensors")),
                                     dtype: dtype)
    for name in garmentNames() {
        for (kind, file) in [("rgb", "render.png"), ("normal", "normal.png")] {
            let dir = root.appending(path: name)
            let out = dir.appending(path: "context_\(kind).safetensors")
            if FileManager.default.fileExists(atPath: out.path) { continue }
            let t0 = Date()
            let pixels = prepareImage(try loadRGBA(dir.appending(path: file)))
            let ctx = enc(normalized: encoderInput(pixels, size: size).asType(dtype))
            eval(ctx)
            try save(arrays: ["context": ctx], url: out)
            log(String(format: "%@ %@: context %@ in %.1f s", name, kind, ctx.shape.description, Date().timeIntervalSince(t0)))
        }
    }
}

/// The target mirrored left-right (x -> -x) or turned 180 degrees about y (x -> -x, z -> -z). With V = 8 G samples per
/// axis, voxel 8 p + l maps to 8 (G - 1 - p) + (7 - l): the patch index and the local index both flip.
func transformTarget(_ coords: MLXArray, _ x0: MLXArray, turn: Bool, grid: Int32 = 128) -> (MLXArray, MLXArray) {
    let n = coords.dim(0)
    let rev = MLXArray((0 ..< 8).reversed().map { Int32($0) })
    var c = coords
    var x = x0.reshaped([n, 8, 8, 8]).take(rev, axis: 1)
    let flipX = MLXArray([Int32(0), 1, 0, 0]).reshaped([1, 4])
    let flipZ = MLXArray([Int32(0), 0, 0, 1]).reshaped([1, 4])
    var flip = flipX
    if turn { flip = flip + flipZ; x = x.take(rev, axis: 3) }
    c = c * (1 - 2 * flip) + flip * (grid - 1)
    return (c.asType(.int32), x.reshaped([n, 512]))
}

func sanityMode() throws {
    let dtype: DType = arg("dtype", "bf16") == "fp32" ? .float32 : .bfloat16
    let kind = arg("cond", "rgb")
    let tokens = Int(arg("tokens", "24000"))!
    let (_, model) = try loadDenoiser(stageDir: URL(fileURLWithPath: arg("weights", defaultSnapshot)).appending(path: "shape_transformers_1024"),
                                      dtype: dtype)
    let names = garmentNames()
    let samples = try names.map { try GoldenSample.named($0, cond: kind, dtype: dtype) }
    let ts: [Float] = [0.05, 0.3, 0.5]
    log("sanity (\(kind) image, x0 MSE at t \(ts.map { String($0) }.joined(separator: " / ")), \(tokens)-token slab, one noise per sample)")
    log("  sample | own image | no image | other image | mirrored target | turned target")
    var wins = [0, 0, 0, 0]
    for (i, s) in samples.enumerated() {
        let (idx, x) = s.slab(tokens, axis: 1, start: s.count / 2 - tokens / 2)
        // --noises N averages each loss over N noise draws (the same draws for every column and every run).
        let noises = (0 ..< Int(arg("noises", "1"))!).map {
            MLXRandom.normal(x.shape, key: MLXRandom.key(UInt64(900 + i + 1000 * $0))).asType(dtype)
        }
        let noise = noises[0]
        let other = samples[(i + 1) % samples.count].cond
        func loss(_ idx: MLXArray, _ x: MLXArray, _ cond: MLXArray, drop: Bool = false) -> [Float] {
            let w = SparseDiT.partitions(index: idx, config: model.config)
            return ts.map { tv in
                noises.map { n in
                    x0Loss(model: model, x0: x, noise: n, t: MLXArray([tv]), cond: cond, dropCondition: drop, index: idx, windows: w)
                        .item(Float.self)
                }.reduce(0, +) / Float(noises.count)
            }
        }
        let own = loss(idx, x, s.cond)
        let none = loss(idx, x, s.cond, drop: true)
        let swap = loss(idx, x, other)
        let (mi, mx) = transformTarget(idx, x, turn: false)
        let mirrored = loss(mi, mx, s.cond)
        let (ti, tx) = transformTarget(idx, x, turn: true)
        let turned = loss(ti, tx, s.cond)
        // Bias at t 0.3, where the prediction leans on the model's prior: does the released model make this target's
        // shells thicker or thinner (inside fraction), or shifted (mean signed error near the surface)?
        let w0 = SparseDiT.partitions(index: idx, config: model.config)
        let tb = MLXArray([Float(0.3)])
        let pred = clip(model.trainingForward(tb * x + (1 - tb) * noise, index: idx, t: tb, cond: s.cond, windows: w0).asType(.float32),
                        min: -1, max: 1)
        let xf = x.asType(.float32)
        let band = (abs(xf) .< 0.999).asType(.float32)
        let inPred = (pred .< 0).asType(.float32).mean().item(Float.self), inTgt = (xf .< 0).asType(.float32).mean().item(Float.self)
        let bias = (((pred - xf) * band).sum() / band.sum()).item(Float.self)
        let fmt = { (v: [Float]) in v.map { String(format: "%.5f", $0) }.joined(separator: "/") }
        log(String(format: "    bias at t 0.3: inside fraction predicted %.4f target %.4f; mean (pred - target) on the band %+.4f", inPred, inTgt, bias))
        log("  \(s.name) | \(fmt(own)) | \(fmt(none)) | \(fmt(swap)) | \(fmt(mirrored)) | \(fmt(turned))")
        // Judged at t 0.3: enough noise that the image matters, enough signal that the frame does.
        for (k, alt) in [none, swap, mirrored, turned].enumerated() where own[1] < alt[1] { wins[k] += 1 }
    }
    log("own image beats, at t 0.3, of \(samples.count): no image \(wins[0]), other image \(wins[1]), mirrored \(wins[2]), turned \(wins[3])")
}
