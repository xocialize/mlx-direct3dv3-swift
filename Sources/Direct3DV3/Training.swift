// Training readiness (P5, AB-T-0756). Upstream has released no training code; this is what the inference code
// implies, kept apart from the gated inference path:
// - the objective is x0-prediction: x_t = t * x0 + (1 - t) * eps, t in [0, 1], the model sees 1000 * t and
//   returns x0 (the sampler's update is exactly that interpolation, X0PredictionSampler.swift);
// - CFG drops the condition to zeros, so training drops it to zeros with some probability;
// - targets are SDF values clamped to [-1, 1] on each token's 8^3 patch.
// Unknowns until the recipe lands: the t distribution, the drop rate, loss weighting, and whether the loss sits after
// the final clip or the targets run past +-1. The pretrained 1024 denoiser overshoots saturated SDF values to about
// +-1.2 (pre-clip MSE floors at 0.0027 while post-clip MSE reaches 4e-5, d3d-train --mode objective), so it was not
// trained with a pre-clip loss on targets clamped to +-1. The default here is the loss after the clip, which matches
// what inference uses and leaves the overshoot alone; `clipPrediction: false` gives the smooth pre-clip loss.
//
// With `D3DTraining.active` the model code skips its per-sublayer evals and its compiled fusions, so autograd traces
// the plain ops; inference never sets it.

import Foundation
import MLX
import MLXNN
import MLXRandom

public enum D3DTraining {
    /// Set while tracing gradients. Inference leaves it false (the evals and compiled kernels stay as gated).
    public nonisolated(unsafe) static var active = false
    /// Under training, attention with at most this many queries is written out instead of fused (MLX's vector
    /// kernel, used for <= 8 queries, cannot give the logsumexp its backward needs).
    public nonisolated(unsafe) static var unfusedMaxQueries = 8
    /// Evaluate each checkpointed segment's gradients as soon as its backward is built, so MLX runs the backward
    /// segment by segment instead of as one graph that keeps every recomputed activation alive.
    public nonisolated(unsafe) static var evalInBackward = false
    /// Attention calls issued under training, by path (counted at graph build; for checks and reports).
    public nonisolated(unsafe) static var fusedCalls = 0
    public nonisolated(unsafe) static var unfusedCalls = 0
}

/// `eval` for the model code: skipped under training, so the traced graph stays intact for autograd.
@inline(__always) func d3dEval(_ arrays: MLXArray...) {
    if !D3DTraining.active { eval(arrays) }
}

// MARK: - Gradient checkpointing

/// Wraps `f` so its activations are recomputed in the backward pass instead of stored. The module's trainable
/// parameters are passed to the custom function as inputs, so their gradients flow (a parameter captured by the
/// closure would get none). Frozen parameters stay captured.
public func checkpointed(_ module: Module, _ f: @escaping ([MLXArray]) -> [MLXArray]) -> ([MLXArray]) -> [MLXArray] {
    { inputs in
        let flat = module.trainableParameters().flattened()
        let keys = flat.map(\.0)
        let params = flat.map(\.1)
        let nIn = inputs.count
        nonisolated(unsafe) let m = module
        nonisolated(unsafe) let body = f
        let inner: @Sendable ([MLXArray]) -> [MLXArray] = { all in
            if !keys.isEmpty {
                m.update(parameters: ModuleParameters.unflattened(Array(zip(keys, all[nIn...]))))
            }
            return body(Array(all[..<nIn]))
        }
        let cf = CustomFunction {
            Forward { inner($0) }
            VJP { primals, cotangents in
                let g = vjp(inner, primals: primals, cotangents: cotangents).1
                if D3DTraining.evalInBackward { eval(g) }
                return g
            }
        }
        // Module.update writes into the module's arrays in place, so after this the module holds the custom
        // function's inputs (same values). Nothing reads them before the next valueAndGrad call re-binds them.
        return cf(inputs + params)
    }
}

public struct TrainingForwardOptions {
    /// Recompute each transformer block in the backward pass.
    public var checkpointBlocks = true
    /// Recompute the pixel-attention decoder in the backward pass.
    public var checkpointDecoder = true
    public init(checkpointBlocks: Bool = true, checkpointDecoder: Bool = true) {
        self.checkpointBlocks = checkpointBlocks
        self.checkpointDecoder = checkpointDecoder
    }
}

extension SparseDiT {
    /// The forward pass for training: same math as `callAsFunction`, with the output BEFORE the final clip, and
    /// optional checkpointing. Call with `D3DTraining.active = true`.
    public func trainingForward(
        _ xIn: MLXArray, index: MLXArray, t tIn: MLXArray, cond: MLXArray,
        windows: (WindowPartition, WindowPartition), options: TrainingForwardOptions = .init()
    ) -> MLXArray {
        let x = xIn.asType(cond.dtype)
        let c = tEmbedder(tIn.asType(cond.dtype) * config.time_factor)
        var s = xEmbedder(x)
        var skips: [MLXArray] = []
        for (layer, block) in blocks.enumerated() {
            let skip: MLXArray? = layer <= config.depth / 2 ? nil : skips.removeLast()
            if options.checkpointBlocks {
                let hasSkip = skip != nil
                let run = checkpointed(block) { a in
                    [block(a[0], c: a[1], textStates: a[2], index: index, skipValue: hasSkip ? a[3] : nil,
                           windowCache: windows)]
                }
                s = run([s, c, cond] + (skip.map { [$0] } ?? []))[0]
            } else {
                s = block(s, c: c, textStates: cond, index: index, skipValue: skip, windowCache: windows)
            }
            if layer < config.depth / 2 { skips.append(s) }
        }
        let p3 = config.patch_size * config.patch_size * config.patch_size
        let xr = x.reshaped([-1, p3, config.in_channels])
        let out: MLXArray
        if options.checkpointDecoder {
            let dec = decoder
            out = checkpointed(dec) { a in [dec(a[0], a[1], index: index, windowCache: windows)] }([xr, s])[0]
        } else {
            out = decoder(xr, s, index: index, windowCache: windows)
        }
        return out.squeezed(axis: -1)
    }
}

// MARK: - The x0 objective

public struct X0LossOptions {
    /// Probability of replacing the condition with zeros (CFG training). Upstream's rate is unknown.
    public var conditionDrop: Float = 0.1
    public init(conditionDrop: Float = 0.1) { self.conditionDrop = conditionDrop }
}

/// One sample of the x0 objective: mean squared error between the model's x0 and the target.
/// `x0`: [N, p^3] target SDF in [-1, 1]; `noise`: [N, p^3]; `t`: [1] in [0, 1]; `dropCondition` zeros `cond`.
public func x0Loss(
    model: SparseDiT, x0: MLXArray, noise: MLXArray, t: MLXArray, cond: MLXArray, dropCondition: Bool,
    index: MLXArray, windows: (WindowPartition, WindowPartition), forward: TrainingForwardOptions = .init(),
    clipPrediction: Bool = true
) -> MLXArray {
    let xt = t * x0 + (1 - t) * noise
    let c = dropCondition ? MLX.zeros(like: cond) : cond
    let pred = model.trainingForward(xt, index: index, t: t, cond: c, windows: windows, options: forward)
    return x0MSE(pred, x0, clipPrediction: clipPrediction)
}

/// Mean squared error in fp32, after the model's [-1, 1] clip unless `clipPrediction` is false.
public func x0MSE(_ pred: MLXArray, _ x0: MLXArray, clipPrediction: Bool) -> MLXArray {
    var p = pred.asType(.float32)
    if clipPrediction { p = clip(p, min: -1.0, max: 1.0) }
    return ((p - x0.asType(.float32)) ** 2).mean()
}

// MARK: - LoRA

/// A frozen Linear plus a low-rank update: y = W x + b + (alpha / rank) * (x A) B, with B zero at the start.
public final class LoRALinear: Linear {
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    public let scale: Float

    public init(_ base: Linear, rank: Int, alpha: Float, dtype: DType = .float32) {
        let inDim = base.weight.dim(1), outDim = base.weight.dim(0)
        let bound = 1 / Float(inDim).squareRoot()
        scale = alpha / Float(rank)
        _loraA.wrappedValue = MLXRandom.uniform(low: -bound, high: bound, [inDim, rank]).asType(dtype)
        _loraB.wrappedValue = MLX.zeros([rank, outDim], dtype: dtype)
        super.init(weight: base.weight, bias: base.bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = super.callAsFunction(x)
        let z = matmul(matmul(x.asType(loraA.dtype), loraA), loraB)
        return y + (scale * z).asType(y.dtype)
    }
}

/// The Linear layers LoRA adapts: self- and cross-attention projections and the MLP of every block.
public let loraTargets: Set<String> = ["to_q", "to_k", "to_v", "out_proj", "fc1", "fc2"]

/// Freezes the model and swaps each targeted block Linear for a LoRALinear; only the LoRA matrices train.
/// Returns the number of adapted layers.
@discardableResult
public func applyLoRA(_ model: SparseDiT, rank: Int, alpha: Float, dtype: DType = .float32) -> Int {
    model.freeze()
    var replacements: [(String, Module)] = []
    for (path, module) in model.leafModules().flattened() {
        guard path.hasPrefix("blocks."), let linear = module as? Linear, !(module is LoRALinear),
              let leaf = path.split(separator: ".").last, loraTargets.contains(String(leaf)) else { continue }
        let lora = LoRALinear(linear, rank: rank, alpha: alpha, dtype: dtype)
        lora.freeze()
        try? lora.unfreeze(recursive: false, keys: ["lora_a", "lora_b"])
        replacements.append((path, lora))
    }
    model.update(modules: ModuleChildren.unflattened(replacements))
    return replacements.count
}

/// Parameter counts: (trainable, total).
public func parameterCounts(_ model: Module) -> (trainable: Int, total: Int) {
    let t = model.trainableParameters().flattened().reduce(0) { $0 + $1.1.size }
    let a = model.parameters().flattened().reduce(0) { $0 + $1.1.size }
    return (t, a)
}

// MARK: - Blockwise backward

/// The x0 loss and its parameter gradients, computed one segment at a time: the forward stores only each block's
/// input (evaluated block by block), then the backward walks the decoder, the blocks in reverse and the embedders,
/// taking one `vjp` per segment and evaluating it before the next. Peak memory is one segment's recompute plus the
/// stored block inputs, whatever order MLX would pick for one large graph. Same math as `x0Loss`.
/// Returns the loss and gradients keyed by the model's trainable parameter paths.
public func blockwiseX0LossAndGrad(
    model: SparseDiT, x0: MLXArray, noise: MLXArray, t: MLXArray, cond condIn: MLXArray, dropCondition: Bool,
    index: MLXArray, windows: (WindowPartition, WindowPartition), clipPrediction: Bool = true
) -> (MLXArray, [String: MLXArray]) {
    let cfg = model.config
    let cond = dropCondition ? MLX.zeros(like: condIn) : condIn
    let dtype = cond.dtype
    let x = (t * x0 + (1 - t) * noise).asType(dtype)
    let tIn = t.asType(dtype) * cfg.time_factor
    let p3 = cfg.patch_size * cfg.patch_size * cfg.patch_size
    let xr = x.reshaped([-1, p3, cfg.in_channels])
    var grads: [String: MLXArray] = [:]

    /// vjp of `f` over (inputs, the module's trainable parameters); records parameter gradients under `prefix`.
    func segment(_ module: Module, prefix: String, inputs: [MLXArray], cotangents: [MLXArray],
                 _ f: @escaping ([MLXArray]) -> [MLXArray]) -> ([MLXArray], [MLXArray]) {
        let flat = module.trainableParameters().flattened()
        let keys = flat.map(\.0)
        let n = inputs.count
        let (outs, g) = vjp({ all in
            if !keys.isEmpty { module.update(parameters: ModuleParameters.unflattened(Array(zip(keys, all[n...])))) }
            return f(Array(all[..<n]))
        }, primals: inputs + flat.map(\.1), cotangents: cotangents)
        eval(outs, g)
        for (k, gk) in zip(keys, g[n...]) { grads[prefix + k] = gk }
        return (outs, Array(g[..<n]))
    }

    // Forward, storing block inputs only.
    let c = model.tEmbedder(tIn)
    var s = model.xEmbedder(x)
    eval(c, s)
    var blockIn: [MLXArray] = [], skipIn: [MLXArray?] = [], skipSource: [Int?] = []
    var stack: [Int] = [], outs: [MLXArray] = []
    for (layer, block) in model.blocks.enumerated() {
        let src: Int? = layer <= cfg.depth / 2 ? nil : stack.removeLast()
        blockIn.append(s); skipSource.append(src); skipIn.append(src.map { outs[$0] })
        s = block(s, c: c, textStates: cond, index: index, skipValue: src.map { outs[$0] }, windowCache: windows)
        eval(s)
        outs.append(s)
        if layer < cfg.depth / 2 { stack.append(layer) }
    }

    // Decoder and loss.
    let dec = model.decoder
    let (lossOut, decIn) = segment(dec, prefix: "decoder.", inputs: [xr, s], cotangents: [MLXArray(Float(1))]) { a in
        let pred = dec(a[0], a[1], index: index, windowCache: windows).squeezed(axis: -1)
        return [x0MSE(pred, x0, clipPrediction: clipPrediction)]
    }
    // Cotangents for each block's output, accumulated from its consumers.
    var ctOut = [MLXArray?](repeating: nil, count: cfg.depth)
    ctOut[cfg.depth - 1] = decIn[1]
    var ctC: MLXArray? = nil
    func add(_ a: MLXArray?, _ b: MLXArray) -> MLXArray { a.map { $0 + b } ?? b }
    var ctS0: MLXArray = MLX.zeros(like: s)
    for layer in stride(from: cfg.depth - 1, through: 0, by: -1) {
        let block = model.blocks[layer]
        let hasSkip = skipSource[layer] != nil
        let inputs = [blockIn[layer], c] + (hasSkip ? [skipIn[layer]!] : [])
        let (_, gin) = segment(block, prefix: "blocks.\(layer).", inputs: inputs, cotangents: [ctOut[layer]!]) { a in
            [block(a[0], c: a[1], textStates: cond, index: index, skipValue: hasSkip ? a[2] : nil, windowCache: windows)]
        }
        if layer > 0 { ctOut[layer - 1] = add(ctOut[layer - 1], gin[0]) } else { ctS0 = gin[0] }
        ctC = add(ctC, gin[1])
        if let src = skipSource[layer] { ctOut[src] = add(ctOut[src], gin[2]) }
        if let pending = ctOut[layer - (layer > 0 ? 1 : 0)] { eval(pending) }
        if let ctC { eval(ctC) }
    }
    _ = segment(model.xEmbedder, prefix: "x_embedder.", inputs: [x], cotangents: [ctS0]) { a in [model.xEmbedder(a[0])] }
    _ = segment(model.tEmbedder, prefix: "t_embedder.", inputs: [tIn], cotangents: [ctC!]) { a in [model.tEmbedder(a[0])] }
    return (lossOut[0], grads)
}
