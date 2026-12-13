// Port of upstream direct3d/models/sparse_dit.py. Same classes, same forward order.
// Upstream's LayerNorm / RMSNorm subclasses (normalise in fp32, cast back) are D3DLayerNorm / D3DRMSNorm here, so
// they don't shadow MLXNN's. The CamDecoder (cam_channels = 0 in every released config) is not ported.

import Foundation
import MLX
import MLXFast
import MLXNN

/// Upstream LayerNorm(dim, eps=1e-6, elementwise_affine=False) with fp32 compute.
public final class D3DLayerNorm: Module, UnaryLayer {
    let eps: Float
    let affine: Bool
    var weight: MLXArray?
    var bias: MLXArray?

    init(_ dim: Int, eps: Float = 1e-6, affine: Bool = false) {
        self.eps = eps
        self.affine = affine
        weight = affine ? MLXArray.ones([dim]) : nil
        bias = affine ? MLXArray.zeros([dim]) : nil
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray { layerNorm32(x, weight, bias, eps: eps) }
}

/// Upstream RMSNorm(dim, eps=1e-6, elementwise_affine) with fp32 compute.
public final class D3DRMSNorm: Module, UnaryLayer {
    let eps: Float
    var weight: MLXArray

    init(_ dim: Int, eps: Float = 1e-6, affine: Bool = true) {
        precondition(affine, "every released config uses an affine qk RMSNorm")
        self.eps = eps
        weight = MLXArray.ones([dim])
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x.asType(.float32), weight: weight.asType(.float32), eps: eps).asType(x.dtype)
    }
}

/// Upstream Timesteps(num_channels): [sin, cos] with max_period 10000, shift 0, scale 1.
struct Timesteps {
    let numChannels: Int
    func callAsFunction(_ timesteps: MLXArray) -> MLXArray {
        let half = numChannels / 2
        let exponent = -logf(10000) * MLXArray(0 ..< half).asType(.float32) / Float(half)
        let emb = timesteps.asType(.float32).reshaped([-1, 1]) * MLX.exp(exponent).reshaped([1, half])
        return concatenated([MLX.sin(emb), MLX.cos(emb)], axis: -1)
    }
}

/// Upstream TimestepEmbedder(hidden_size, frequency_embedding_size): mlp = Linear(h, f), GELU, Linear(f, h).
/// Weights `t_embedder.mlp.0.*` / `mlp.2.*` are renamed `mlp_0` / `mlp_2` at load (Checkpoint.swift).
public final class TimestepEmbedder: Module {
    @ModuleInfo(key: "mlp_0") var mlp0: Linear
    @ModuleInfo(key: "mlp_2") var mlp2: Linear
    let timeEmbed: Timesteps

    init(hiddenSize: Int, frequencyEmbeddingSize: Int) {
        _mlp0.wrappedValue = Linear(hiddenSize, frequencyEmbeddingSize, bias: true)
        _mlp2.wrappedValue = Linear(frequencyEmbeddingSize, hiddenSize, bias: true)
        timeEmbed = Timesteps(numChannels: hiddenSize)
    }

    /// t: [1]. Returns [1, 1, hidden].
    func callAsFunction(_ t: MLXArray) -> MLXArray {
        let tFreq = timeEmbed(t).asType(mlp0.weight.dtype)
        return mlp2(geluErf(mlp0(tFreq))).expandedDimensions(axis: 1)
    }
}

public final class SparseDiTBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: D3DLayerNorm
    @ModuleInfo(key: "attn1") var attn1: Attention
    @ModuleInfo(key: "norm2") var norm2: D3DLayerNorm
    @ModuleInfo(key: "attn2") var attn2: CrossAttention
    @ModuleInfo(key: "norm3") var norm3: D3DLayerNorm
    @ModuleInfo(key: "skip_norm") var skipNorm: D3DLayerNorm?
    @ModuleInfo(key: "skip_linear") var skipLinear: Linear?
    @ModuleInfo(key: "mlp") var mlp: MLP
    /// `adaLN_modulation.1` (after SiLU), renamed at load.
    @ModuleInfo(key: "adaLN_modulation") var adaLNModulation: Linear

    init(hiddenSize: Int, numHeads: Int, textStatesDim: Int, qkNorm: Bool, qkvBias: Bool, skipConnection: Bool) {
        _norm1.wrappedValue = D3DLayerNorm(hiddenSize, eps: 1e-6, affine: true)
        _attn1.wrappedValue = Attention(dim: hiddenSize, numHeads: numHeads, qkvBias: qkvBias, qkNorm: qkNorm)
        _norm2.wrappedValue = D3DLayerNorm(hiddenSize, eps: 1e-6, affine: true)
        _attn2.wrappedValue = CrossAttention(
            qdim: hiddenSize, kdim: textStatesDim, numHeads: numHeads, qkvBias: qkvBias, qkNorm: qkNorm)
        _norm3.wrappedValue = D3DLayerNorm(hiddenSize, eps: 1e-6, affine: true)
        if skipConnection {
            _skipNorm.wrappedValue = D3DLayerNorm(hiddenSize, eps: 1e-6, affine: true)
            _skipLinear.wrappedValue = Linear(2 * hiddenSize, hiddenSize)
        }
        _mlp.wrappedValue = MLP(width: hiddenSize)
        _adaLNModulation.wrappedValue = Linear(hiddenSize, 6 * hiddenSize, bias: true)
    }

    /// One batch (layout = [0, N)), as upstream always calls it.
    func callAsFunction(
        _ x0: MLXArray, c: MLXArray, textStates: MLXArray, index: MLXArray, skipValue: MLXArray?,
        windowCache: (WindowPartition, WindowPartition)
    ) -> MLXArray {
        var x = x0
        if let skipLinear, let skipNorm, let skipValue {
            x = skipNorm(skipLinear(concatenated([skipValue, x], axis: -1)))
        }
        D3DProfile.mark("skip+norm")
        let mod = split(adaLNModulation(silu32(c)).squeezed(axis: 1), parts: 6, axis: 1)   // each [1, hidden]
        let (shiftMSA, scaleMSA, gateMSA, shiftMLP, scaleMLP, gateMLP) = (mod[0], mod[1], mod[2], mod[3], mod[4], mod[5])
        // Self-attention
        let xNorm = norm1(x) * (1 + scaleMSA) + shiftMSA
        let attnOut = attn1(xNorm, index: index, windowCache: windowCache)
        x = x + attnOut * gateMSA
        d3dEval(x)
        D3DProfile.mark("self-attention")
        // Cross-attention
        x = x + attn2(norm2(x), textStates)
        d3dEval(x)
        D3DProfile.mark("cross-attention")
        // FFN
        let mlpInputs = norm3(x) * (1 + scaleMLP) + shiftMLP
        x = x + mlp(mlpInputs) * gateMLP
        d3dEval(x)
        D3DProfile.mark("mlp")
        return x
    }
}

public struct SparseDiTConfig: Codable, Sendable {
    public var in_channels: Int
    public var hidden_size: Int
    public var context_dim: Int
    public var depth: Int
    public var num_heads: Int
    public var patch_size: Int
    public var decoder_hidden_size: Int
    public var num_decoder_blocks: Int
    public var window_size: Int
    public var shift_window: Int
    public var time_factor: Float
    public var qk_norm: Bool
    public var qkv_bias: Bool
    public var cam_channels: Int?
}

public final class SparseDiT: Module {
    public let config: SparseDiTConfig
    @ModuleInfo(key: "x_embedder") var xEmbedder: Linear
    @ModuleInfo(key: "t_embedder") var tEmbedder: TimestepEmbedder
    @ModuleInfo(key: "blocks") var blocks: [SparseDiTBlock]
    @ModuleInfo(key: "decoder") var decoder: PixelAttentionDecoder

    public var outChannels: Int { config.in_channels }

    public init(_ config: SparseDiTConfig) {
        precondition((config.cam_channels ?? 0) == 0, "the camera head is not ported")
        self.config = config
        let p3 = config.patch_size * config.patch_size * config.patch_size
        _xEmbedder.wrappedValue = Linear(config.in_channels * p3, config.hidden_size, bias: true)
        _tEmbedder.wrappedValue = TimestepEmbedder(
            hiddenSize: config.hidden_size, frequencyEmbeddingSize: config.hidden_size * 4)
        _blocks.wrappedValue = (0 ..< config.depth).map { layer in
            SparseDiTBlock(
                hiddenSize: config.hidden_size, numHeads: config.num_heads, textStatesDim: config.context_dim,
                qkNorm: config.qk_norm, qkvBias: config.qkv_bias, skipConnection: layer > config.depth / 2)
        }
        _decoder.wrappedValue = PixelAttentionDecoder(
            inChannels: config.in_channels, modelChannels: config.decoder_hidden_size,
            outChannels: config.in_channels, zChannels: config.hidden_size,
            numResBlocks: config.num_decoder_blocks, patchSize: config.patch_size, numHeads: config.num_heads,
            qkvBias: config.qkv_bias, qkNorm: config.qk_norm)
    }

    /// Optional taps for the gate: called with (name, tensor) at upstream's dump points.
    public nonisolated(unsafe) static var tap: ((String, MLXArray) -> Void)?

    /// x: [N, p^3 * in_channels]; index: [N, 4] int32; t: [1]; cond: [1, T, context_dim]. Returns sdf [N, p^3].
    /// `windows`: the two partitions (computed once per stage by the sampler; recomputed here if nil).
    public func callAsFunction(
        _ xIn: MLXArray, index: MLXArray, t tIn: MLXArray, cond: MLXArray,
        windows: (WindowPartition, WindowPartition)? = nil
    ) -> MLXArray {
        D3DProfile.mark(nil)
        let x = xIn.asType(cond.dtype)
        let t = tEmbedder(tIn.asType(cond.dtype) * config.time_factor)
        Self.tap?("t_embed", t)
        var s = xEmbedder(x)
        Self.tap?("x_embed", s)
        let c = t
        let windowCache = windows ?? Self.partitions(index: index, config: config)
        var skipValueList: [MLXArray] = []
        for (layer, block) in blocks.enumerated() {
            let skipValue: MLXArray? = layer <= config.depth / 2 ? nil : skipValueList.removeLast()
            s = block(s, c: c, textStates: cond, index: index, skipValue: skipValue, windowCache: windowCache)
            Self.tap?("block\(String(format: "%02d", layer))", s)
            if layer < config.depth / 2 { skipValueList.append(s) }
        }
        let p3 = config.patch_size * config.patch_size * config.patch_size
        let xr = x.reshaped([-1, p3, config.in_channels])
        D3DProfile.mark("blocks (other)")
        var out = decoder(xr, s, index: index, windowCache: windowCache)
        d3dEval(out)
        D3DProfile.mark("decoder")
        Self.tap?("decoder", out)
        out = out.squeezed(axis: -1)
        return clip(out, min: -1.0, max: 1.0)
    }

    /// The two window partitions (plain, shifted) for a stage's coords.
    public static func partitions(index: MLXArray, config: SparseDiTConfig) -> (WindowPartition, WindowPartition) {
        let host = index.asType(.int32).asArray(Int32.self)
        let n = index.dim(0)
        return (calcWindowPartition(coords: host, count: n, windowSize: config.window_size, shiftWindow: 0),
                calcWindowPartition(coords: host, count: n, windowSize: config.window_size,
                                    shiftWindow: config.shift_window))
    }
}


/// Wall-time accumulator for the bench mode: mark(name) charges the time since the previous mark to `name`.
/// Each mark sits right after an eval, so the charge is the GPU work of that section. Off unless `on`.
public enum D3DProfile {
    public nonisolated(unsafe) static var on = false
    public nonisolated(unsafe) static var totals: [String: Double] = [:]
    nonisolated(unsafe) static var last = Date()
    public static func mark(_ name: String?) {
        guard on else { return }
        let now = Date()
        if let name { totals[name, default: 0] += now.timeIntervalSince(last) }
        last = now
    }
}
