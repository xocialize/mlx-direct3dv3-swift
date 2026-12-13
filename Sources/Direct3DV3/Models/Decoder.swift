// Port of upstream direct3d/models/decoder.py: DecoderFinalLayer, PixelAttentionBlock, PixelAttentionDecoder.
// Upstream loops over 1024-token chunks and writes `compact[part] = ...` / `x[part] = ...` in place. MLX slice
// assignment copies, so each chunk's result is computed, evaluated and collected, then concatenated once. The
// per-voxel modulation ([L, 512, 6, C]) is recomputed in the second loop exactly as upstream does.

import Foundation
import MLX
import MLXNN

public final class DecoderFinalLayer: Module {
    @ModuleInfo(key: "norm_final") var normFinal: D3DLayerNorm
    @ModuleInfo(key: "linear") var linear: Linear

    init(modelChannels: Int, outChannels: Int, elementwiseAffine: Bool = false) {
        _normFinal.wrappedValue = D3DLayerNorm(modelChannels, eps: 1e-6, affine: elementwiseAffine)
        _linear.wrappedValue = Linear(modelChannels, outChannels, bias: true)
    }

    private var compiled: ((MLXArray) -> MLXArray)?

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard PixelAttentionBlock.narrowChannelOps else { return linear(normFinal(x)) }
        // Training traces gradients through the plain ops (compile with module state is not used under autograd).
        if D3DTraining.active { return narrowLinear(narrowLayerNorm(x, normFinal), linear) }
        if compiled == nil {
            compiled = compile(inputs: [self], outputs: []) { [unowned self] x in
                narrowLinear(narrowLayerNorm(x, normFinal), linear)
            }
        }
        return compiled!(x)
    }
}

/// LayerNorm over a narrow last axis written over channel slices (exact; fuses under compile).
func narrowLayerNorm(_ x: MLXArray, _ norm: D3DLayerNorm) -> MLXArray {
    let c = x.dim(-1)
    let xf = x.asType(.float32)
    let ch = (0 ..< c).map { xf[.ellipsis, $0 ..< $0 + 1] }
    let mean = ch.dropFirst().reduce(ch[0], +) / Float(c)
    let d = ch.map { $0 - mean }
    let variance = d.dropFirst().reduce(d[0] * d[0]) { $0 + $1 * $1 } / Float(c)
    var y = concatenated(d, axis: -1) * rsqrt(variance + norm.eps)
    if let w = norm.weight, let b = norm.bias { y = y * w.asType(.float32) + b.asType(.float32) }
    return y.asType(x.dtype)
}

/// Linear with a narrow input axis written as a sum over input slices (exact; fuses under compile).
func narrowLinear(_ x: MLXArray, _ layer: Linear) -> MLXArray {
    let w = layer.weight                      // [out, in]
    var y = x[.ellipsis, 0 ..< 1] * w[0..., 0]
    for i in 1 ..< w.dim(1) { y = y + x[.ellipsis, i ..< i + 1] * w[0..., i] }
    if let b = layer.bias { y = y + b }
    return y
}

/// Mix patch features with compact window attention and a per-pixel MLP.
public final class PixelAttentionBlock: Module {
    let channels: Int
    let patchSize: Int
    @ModuleInfo(key: "norm1") var norm1: D3DLayerNorm
    @ModuleInfo(key: "compact_proj") var compactProj: Linear
    @ModuleInfo(key: "compact_unproj") var compactUnproj: Linear
    @ModuleInfo(key: "attn1") var attn1: Attention
    @ModuleInfo(key: "norm2") var norm2: D3DLayerNorm
    @ModuleInfo(key: "mlp") var mlp: MLP
    /// `adaLN_modulation.1` (after SiLU), renamed at load.
    @ModuleInfo(key: "adaLN_modulation") var adaLNModulation: Linear

    /// Tokens per chunk (upstream 1024). Exact at any size; larger is faster and uses more memory.
    public nonisolated(unsafe) static var chunkSize = 1024
    /// Fuse each chunk's elementwise work with mx.compile (same math; the arrays here are [L, 512, 6, C]).
    public nonisolated(unsafe) static var useCompile = true
    private var compiledA: (([MLXArray]) -> [MLXArray])?
    private var compiledB: (([MLXArray]) -> [MLXArray])?

    /// Exact narrow-channel forms (C = 4 here): LayerNorm and the C -> 4C -> C MLP written over channel slices, so
    /// compile fuses them instead of launching row reductions and K = 4 matmuls over 512 * L rows.
    public nonisolated(unsafe) static var narrowChannelOps = true

    private func pixelMLP(_ x: MLXArray) -> MLXArray {
        Self.narrowChannelOps ? narrowLinear(geluErf(narrowLinear(x, mlp.fc1)), mlp.fc2) : mlp(x)
    }

    private func ln(_ x: MLXArray, _ norm: D3DLayerNorm) -> MLXArray {
        Self.narrowChannelOps ? narrowLayerNorm(x, norm) : norm(x)
    }

    /// First loop, one chunk: (x, y) -> compact.
    private func chunkA(_ a: [MLXArray]) -> [MLXArray] {
        let (x, y) = (a[0], a[1])
        let patches = patchSize * patchSize * patchSize
        let scaleShift = adaLNModulation(silu32(y)).reshaped([-1, patches, 6, channels])
        let shift = scaleShift[0..., 0..., 0], scale = scaleShift[0..., 0..., 1]
        let normalized = (1 + scale) * ln(x, norm1) + shift
        return [compactProj(normalized.reshaped([normalized.dim(0), patches * channels]))]
    }

    /// Second loop, one chunk: (x, y, attended) -> out.
    private func chunkB(_ a: [MLXArray]) -> [MLXArray] {
        let (x, y, att) = (a[0], a[1], a[2])
        let patches = patchSize * patchSize * patchSize
        let modulation = adaLNModulation(silu32(y)).reshaped([-1, patches, 6, channels])
        let gate = modulation[0..., 0..., 2], shift = modulation[0..., 0..., 3]
        let scale = modulation[0..., 0..., 4], mlpGate = modulation[0..., 0..., 5]
        let residual = x + gate * compactUnproj(att).reshaped([-1, patches, channels])
        return [residual + mlpGate * pixelMLP((1 + scale) * ln(residual, norm2) + shift)]
    }

    init(channels: Int, zChannels: Int, patchSize: Int, numHeads: Int, qkvBias: Bool, qkNorm: Bool) {
        self.channels = channels
        self.patchSize = patchSize
        let p3 = patchSize * patchSize * patchSize
        _norm1.wrappedValue = D3DLayerNorm(channels, eps: 1e-6, affine: true)
        _compactProj.wrappedValue = Linear(p3 * channels, zChannels)
        _compactUnproj.wrappedValue = Linear(zChannels, p3 * channels)
        _attn1.wrappedValue = Attention(dim: zChannels, numHeads: numHeads, qkvBias: qkvBias, qkNorm: qkNorm)
        _norm2.wrappedValue = D3DLayerNorm(channels, eps: 1e-6, affine: true)
        _mlp.wrappedValue = MLP(width: channels)
        _adaLNModulation.wrappedValue = Linear(zChannels, p3 * 6 * channels, bias: true)
    }

    /// x: [L, p^3, C]; y: [L, z]. Returns [L, p^3, C].
    func callAsFunction(_ x: MLXArray, _ y: MLXArray, index: MLXArray,
                        windowCache: (WindowPartition, WindowPartition)) -> MLXArray {
        let L = x.dim(0)
        let step = Self.chunkSize
        let useCompile = Self.useCompile && !D3DTraining.active
        if useCompile && compiledA == nil {
            compiledA = compile(inputs: [self], outputs: []) { [unowned self] in self.chunkA($0) }
            compiledB = compile(inputs: [self], outputs: []) { [unowned self] in self.chunkB($0) }
        }
        let fa = useCompile ? compiledA! : { [unowned self] in self.chunkA($0) }
        let fb = useCompile ? compiledB! : { [unowned self] in self.chunkB($0) }
        var compactParts: [MLXArray] = []
        for start in stride(from: 0, to: L, by: step) {
            let part = start ..< min(start + step, L)
            let c = fa([x[part], y[part]])[0]
            d3dEval(c)
            compactParts.append(c)
        }
        let compact = compactParts.count == 1 ? compactParts[0] : concatenated(compactParts, axis: 0)
        d3dEval(compact)
        D3DProfile.mark("decoder: modulate + compact_proj")
        let attended = attn1(compact, index: index, windowCache: windowCache)
        d3dEval(attended)
        D3DProfile.mark("decoder: attention")
        var outParts: [MLXArray] = []
        for start in stride(from: 0, to: L, by: step) {
            let part = start ..< min(start + step, L)
            let o = fb([x[part], y[part], attended[part]])[0]
            d3dEval(o)
            outParts.append(o)
        }
        let result = outParts.count == 1 ? outParts[0] : concatenated(outParts, axis: 0)
        d3dEval(result)
        D3DProfile.mark("decoder: unproj + pixel mlp")
        return result
    }
}

public final class PixelAttentionDecoder: Module {
    @ModuleInfo(key: "input_proj") var inputProj: Linear
    @ModuleInfo(key: "res_blocks") var resBlocks: [PixelAttentionBlock]
    @ModuleInfo(key: "final_layer") var finalLayer: DecoderFinalLayer

    init(inChannels: Int, modelChannels: Int, outChannels: Int, zChannels: Int, numResBlocks: Int, patchSize: Int,
         numHeads: Int, qkvBias: Bool, qkNorm: Bool) {
        _inputProj.wrappedValue = Linear(inChannels, modelChannels)
        _resBlocks.wrappedValue = (0 ..< numResBlocks).map { _ in
            PixelAttentionBlock(channels: modelChannels, zChannels: zChannels, patchSize: patchSize,
                                numHeads: numHeads, qkvBias: qkvBias, qkNorm: qkNorm)
        }
        _finalLayer.wrappedValue = DecoderFinalLayer(modelChannels: modelChannels, outChannels: outChannels)
    }

    /// x: [L, p^3, in_channels]; c: [L, z_channels]; index: [L, 4].
    func callAsFunction(_ xIn: MLXArray, _ c: MLXArray, index: MLXArray,
                        windowCache: (WindowPartition, WindowPartition)) -> MLXArray {
        var x = inputProj(xIn)
        d3dEval(x)
        D3DProfile.mark("decoder: input_proj")
        for block in resBlocks { x = block(x, c, index: index, windowCache: windowCache) }
        return finalLayer(x)
    }
}
