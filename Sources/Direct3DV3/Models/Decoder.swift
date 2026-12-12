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

    func callAsFunction(_ x: MLXArray) -> MLXArray { linear(normFinal(x)) }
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
        let patches = patchSize * patchSize * patchSize
        let step = Self.chunkSize
        var compactParts: [MLXArray] = []
        for start in stride(from: 0, to: L, by: step) {
            let part = start ..< min(start + step, L)
            let scaleShift = adaLNModulation(silu32(y[part])).reshaped([-1, patches, 6, channels])
            let shift = scaleShift[0..., 0..., 0], scale = scaleShift[0..., 0..., 1]
            let normalized = (1 + scale) * norm1(x[part]) + shift
            let c = compactProj(normalized.reshaped([normalized.dim(0), patches * channels]))
            eval(c)
            compactParts.append(c)
        }
        let compact = compactParts.count == 1 ? compactParts[0] : concatenated(compactParts, axis: 0)
        let attended = attn1(compact, index: index, windowCache: windowCache)
        eval(attended)
        var outParts: [MLXArray] = []
        for start in stride(from: 0, to: L, by: step) {
            let part = start ..< min(start + step, L)
            let modulation = adaLNModulation(silu32(y[part])).reshaped([-1, patches, 6, channels])
            let gate = modulation[0..., 0..., 2], shift = modulation[0..., 0..., 3]
            let scale = modulation[0..., 0..., 4], mlpGate = modulation[0..., 0..., 5]
            let residual = x[part] + gate * compactUnproj(attended[part]).reshaped([-1, patches, channels])
            let o = residual + mlpGate * mlp((1 + scale) * norm2(residual) + shift)
            eval(o)
            outParts.append(o)
        }
        return outParts.count == 1 ? outParts[0] : concatenated(outParts, axis: 0)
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
        for block in resBlocks { x = block(x, c, index: index, windowCache: windowCache) }
        return finalLayer(x)
    }
}
