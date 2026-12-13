// Writing trained denoiser weights back out in upstream's layout, so the inference pipeline (`--weights`), the engine
// package and the CUDA oracle job (D3D_WEIGHTS_REPO) all load them unchanged.
//
// Layout: a snapshot-shaped folder, `<out>/shape_transformers_<res>/{config.json, model.safetensors}`, with the stages
// that were not trained symlinked to the base snapshot, and `model_index.json` / `LICENSE` copied as bytes. Never write
// into a Hugging Face snapshot: its files are symlinks into `blobs/`, and a save there would overwrite the release.
//
// Keys go back to upstream's names (the inverse of `sanitizeDenoiserKey`) and tensors are fp32, as released.
// LoRA is merged against the base file's own fp32 tensors (W + scale * (A B)^T), so every tensor the adapter does not
// touch is copied bit for bit; the adapter is also saved on its own (`adapter.safetensors` + `adapter.json`).
//
// bf16 caveat: a small update can vanish when the merged fp32 weight is rounded to bf16 for inference. `mergeReport`
// counts how many bf16 elements actually change; judge a light fine-tune in fp32 if that count is near zero.

import Foundation
import MLX
import MLXNN

/// upstream key for a Swift parameter path (inverse of `sanitizeDenoiserKey`).
public func upstreamDenoiserKey(_ key: String) -> String {
    var k = key.replacingOccurrences(of: ".adaLN_modulation.", with: ".adaLN_modulation.1.")
    k = k.replacingOccurrences(of: "t_embedder.mlp_0.", with: "t_embedder.mlp.0.")
    k = k.replacingOccurrences(of: "t_embedder.mlp_2.", with: "t_embedder.mlp.2.")
    return k
}

public enum ExportError: Error, CustomStringConvertible {
    case insideSnapshot(String)
    case keyMismatch(missing: [String], extra: [String])
    case shapeMismatch(String, [Int], [Int])
    public var description: String {
        switch self {
        case let .insideSnapshot(p): return "refusing to write into a Hugging Face snapshot (\(p)); pick a new folder"
        case let .keyMismatch(m, e): return "exported keys differ from the base checkpoint: missing \(m.prefix(6)), extra \(e.prefix(6))"
        case let .shapeMismatch(k, a, b): return "shape of \(k) is \(a), base has \(b)"
        }
    }
}

/// What a LoRA merge changed, in fp32 and after rounding to bf16 (the dtype inference runs in).
public struct MergeReport: Sendable, CustomStringConvertible {
    public var adaptedTensors = 0
    public var elements = 0
    public var changedFP32 = 0
    public var changedBF16 = 0
    public var maxAbsDelta: Float = 0
    public var description: String {
        String(format: "%d adapted tensors, %d elements: %d change in fp32, %d (%.3f%%) survive bf16 rounding; max |delta| %.3e",
               adaptedTensors, elements, changedFP32, changedBF16, 100 * Double(changedBF16) / Double(max(elements, 1)), maxAbsDelta)
    }
}

/// The merged weights of every LoRALinear in `model`, keyed by Swift path (`blocks.3.attn1.to_q.weight`), computed in
/// fp32 against `base` (Swift-keyed fp32 tensors from the released file).
public func mergedLoRAWeights(_ model: SparseDiT, base: [String: MLXArray]) -> ([String: MLXArray], MergeReport) {
    var out: [String: MLXArray] = [:]
    var report = MergeReport()
    for (path, module) in model.leafModules().flattened() {
        guard let lora = module as? LoRALinear, let w0 = base[path + ".weight"] else { continue }
        let delta = (lora.scale * matmul(lora.loraA.asType(.float32), lora.loraB.asType(.float32))).transposed()
        let w = w0.asType(.float32) + delta
        eval(w)
        report.adaptedTensors += 1
        report.elements += w.size
        report.changedFP32 += (w .!= w0).asType(.int32).sum().item(Int.self)
        report.changedBF16 += (w.asType(.bfloat16) .!= w0.asType(.bfloat16)).asType(.int32).sum().item(Int.self)
        report.maxAbsDelta = max(report.maxAbsDelta, abs(delta).max().item(Float.self))
        out[path + ".weight"] = w
    }
    return (out, report)
}

/// Writes `model`'s denoiser for stage `res` to `outDir` in the snapshot layout, based on the released snapshot at
/// `baseSnapshot`. A LoRA model is merged against the base's fp32 tensors (other tensors copied exactly); a plain model
/// is written as its current tensors in fp32. Returns the merge report (empty for a plain model).
@discardableResult
public func exportDenoiser(_ model: SparseDiT, resolution res: Int, baseSnapshot: URL, to outDir: URL,
                           adapterInfo: [String: String] = [:]) throws -> MergeReport {
    let fm = FileManager.default
    if outDir.path.contains("/snapshots/") || outDir.standardizedFileURL.path.hasPrefix(baseSnapshot.standardizedFileURL.path) {
        throw ExportError.insideSnapshot(outDir.path)
    }
    let stage = "shape_transformers_\(res)"
    let baseStage = baseSnapshot.appending(path: stage)
    let raw = try loadArrays(url: baseStage.appending(path: "model.safetensors"))
    var baseSwift: [String: MLXArray] = [:]
    for (k, v) in raw { baseSwift[sanitizeDenoiserKey(k)] = v }

    let hasLoRA = model.leafModules().flattened().contains { $0.1 is LoRALinear }
    var tensors: [String: MLXArray] = [:]
    var report = MergeReport()
    if hasLoRA {
        let (merged, r) = mergedLoRAWeights(model, base: baseSwift)
        report = r
        for (k, v) in raw { tensors[k] = merged[sanitizeDenoiserKey(k)] ?? v }
    } else {
        for (k, v) in model.parameters().flattened() { tensors[upstreamDenoiserKey(k)] = v.asType(.float32) }
    }
    // Same keys, shapes and dtype as the release, or nothing is written.
    let missing = Set(raw.keys).subtracting(tensors.keys).sorted(), extra = Set(tensors.keys).subtracting(raw.keys).sorted()
    if !missing.isEmpty || !extra.isEmpty { throw ExportError.keyMismatch(missing: missing, extra: extra) }
    for (k, v) in raw where tensors[k]!.shape != v.shape { throw ExportError.shapeMismatch(k, tensors[k]!.shape, v.shape) }
    for (k, v) in tensors { tensors[k] = v.asType(raw[k]!.dtype) }

    try fm.createDirectory(at: outDir.appending(path: stage), withIntermediateDirectories: true)
    eval(Array(tensors.values))
    try save(arrays: tensors, url: outDir.appending(path: stage).appending(path: "model.safetensors"))
    try copyReplacing(baseStage.appending(path: "config.json"), to: outDir.appending(path: stage).appending(path: "config.json"))
    for name in ["model_index.json", "LICENSE"] where fm.fileExists(atPath: baseSnapshot.appending(path: name).path) {
        try copyReplacing(baseSnapshot.appending(path: name), to: outDir.appending(path: name))
    }
    // Untrained stages point at the base so the folder is a complete snapshot.
    for other in Direct3DV3Pipeline.resolutions where other != res {
        let link = outDir.appending(path: "shape_transformers_\(other)")
        if (try? fm.destinationOfSymbolicLink(atPath: link.path)) != nil || fm.fileExists(atPath: link.path) { continue }
        try fm.createSymbolicLink(at: link, withDestinationURL: baseSnapshot.appending(path: "shape_transformers_\(other)").resolvingSymlinksInPath())
    }
    if hasLoRA {
        var adapter: [String: MLXArray] = [:]
        for (k, v) in model.parameters().flattened() where k.hasSuffix(".lora_a") || k.hasSuffix(".lora_b") { adapter[k] = v.asType(.float32) }
        eval(Array(adapter.values))
        try save(arrays: adapter, url: outDir.appending(path: stage).appending(path: "adapter.safetensors"))
        var info = adapterInfo
        info["merge"] = report.description
        let json = try JSONSerialization.data(withJSONObject: info, options: [.prettyPrinted, .sortedKeys])
        try json.write(to: outDir.appending(path: stage).appending(path: "adapter.json"))
    }
    return report
}

private func copyReplacing(_ src: URL, to dst: URL) throws {
    let fm = FileManager.default
    if fm.fileExists(atPath: dst.path) { try fm.removeItem(at: dst) }
    try fm.copyItem(at: src.resolvingSymlinksInPath(), to: dst)
}
