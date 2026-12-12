// Port of upstream direct3d/models/image_encoder.py (DINOv3FeatureExtractor) and the HF DINOv3ViTModel it wraps,
// for facebook/dinov3-vith16plus-pretrain-lvd1689m (ViT-H/16+: 1280 wide, 32 layers, 20 heads of 64, gated SiLU MLP
// 5120, 4 registers, RoPE theta 100, LayerNorm eps 1e-5, no key bias).
//
// The ViT body is generalised from mlx-trellis2-swift's DINOv3.swift (ViT-L, golden-gated there at cosine 0.9999988):
// same patch embed, same axial-2D rotate-half RoPE on patch tokens only, same LayerScale. Differences here:
//   - the size comes from DINOv3Config (H+ by default);
//   - the MLP is gated: down(silu(gate(x)) * up(x)) when use_gated_mlp, as HF's DINOv3ViTGatedMLP;
//   - the output is upstream's: the tokens after layers 4, 8, 16 and 32 (1-based), EACH through the model's affine
//     final `norm`, concatenated on channels (4 x 1280 = 5120). Prefix tokens (CLS + 4 registers) are kept.
// The bicubic-antialias resize and ImageNet normalisation happen before this (Utils/Image.swift).

import Foundation
import MLX
import MLXFast

public struct DINOv3Config: Sendable {
    public var hiddenSize = 1280
    public var numHeads = 20
    public var numLayers = 32
    public var intermediateSize = 5120
    public var patchSize = 16
    public var numRegisterTokens = 4
    public var ropeTheta: Float = 100
    public var layerNormEps: Float = 1e-5
    public var useGatedMLP = true
    public init() {}
    public var headDim: Int { hiddenSize / numHeads }
}

/// Upstream DINO_FEATURE_LAYERS (1-based block indices).
public let DINO_FEATURE_LAYERS = [4, 8, 16, 32]

public struct DINOv3FeatureExtractor {
    public let config: DINOv3Config
    let patchW, patchB, clsToken, registerTokens: MLXArray
    let norm1W, norm1B, norm2W, norm2B: [MLXArray]
    let qW, qB, kW, vW, vB, oW, oB: [MLXArray]
    let ls1, ls2: [MLXArray]
    let gateW, gateB, upW, upB, downW, downB: [MLXArray]
    let normW, normB: MLXArray

    /// `weights`: the HF safetensors as loaded (keys `embeddings.*`, `layer.N.*`, `norm.*`). Computed in `dtype`.
    public init(weights raw: [String: MLXArray], config: DINOv3Config = DINOv3Config(), dtype: DType = .float32) {
        self.config = config
        func g(_ k: String) -> MLXArray {
            guard let a = raw[k] else { fatalError("DINOv3: missing weight \(k)") }
            return a.asType(dtype)
        }
        let D = config.hiddenSize
        // Conv weight [Cout, Cin, kH, kW] -> MLX conv2d [Cout, kH, kW, Cin].
        patchW = g("embeddings.patch_embeddings.weight").transposed(0, 2, 3, 1)
        patchB = g("embeddings.patch_embeddings.bias")
        clsToken = g("embeddings.cls_token").reshaped([1, 1, D])
        registerTokens = g("embeddings.register_tokens").reshaped([1, config.numRegisterTokens, D])
        var n1W = [MLXArray](), n1B = [MLXArray](), n2W = [MLXArray](), n2B = [MLXArray]()
        var qw = [MLXArray](), qb = [MLXArray](), kw = [MLXArray](), vw = [MLXArray](), vb = [MLXArray]()
        var ow = [MLXArray](), ob = [MLXArray](), l1 = [MLXArray](), l2 = [MLXArray]()
        var gw = [MLXArray](), gb = [MLXArray](), uw = [MLXArray](), ub = [MLXArray](), dw = [MLXArray](), db = [MLXArray]()
        for i in 0 ..< config.numLayers {
            let p = "layer.\(i)."
            n1W.append(g(p + "norm1.weight")); n1B.append(g(p + "norm1.bias"))
            n2W.append(g(p + "norm2.weight")); n2B.append(g(p + "norm2.bias"))
            qw.append(g(p + "attention.q_proj.weight")); qb.append(g(p + "attention.q_proj.bias"))
            kw.append(g(p + "attention.k_proj.weight"))                                  // key_bias = false
            vw.append(g(p + "attention.v_proj.weight")); vb.append(g(p + "attention.v_proj.bias"))
            ow.append(g(p + "attention.o_proj.weight")); ob.append(g(p + "attention.o_proj.bias"))
            l1.append(g(p + "layer_scale1.lambda1")); l2.append(g(p + "layer_scale2.lambda1"))
            if config.useGatedMLP {
                gw.append(g(p + "mlp.gate_proj.weight")); gb.append(g(p + "mlp.gate_proj.bias"))
            }
            uw.append(g(p + "mlp.up_proj.weight")); ub.append(g(p + "mlp.up_proj.bias"))
            dw.append(g(p + "mlp.down_proj.weight")); db.append(g(p + "mlp.down_proj.bias"))
        }
        norm1W = n1W; norm1B = n1B; norm2W = n2W; norm2B = n2B
        qW = qw; qB = qb; kW = kw; vW = vw; vB = vb; oW = ow; oB = ob
        ls1 = l1; ls2 = l2; gateW = gw; gateB = gb; upW = uw; upB = ub; downW = dw; downB = db
        normW = g("norm.weight"); normB = g("norm.bias")
    }

    var numPrefix: Int { 1 + config.numRegisterTokens }

    /// HF DINOv3ViTRopePositionEmbedding at eval (no jitter / rescale / shift): (cos, sin), each [nH*nW, headDim].
    func ropeCosSin(_ nH: Int, _ nW: Int) -> (MLXArray, MLXArray) {
        let headDim = config.headDim
        let nf = headDim / 4
        let step = 4.0 / Float(headDim)
        var invFreq = [Float](repeating: 0, count: nf)
        for i in 0 ..< nf { invFreq[i] = 1.0 / powf(config.ropeTheta, Float(i) * step) }
        let twoPi = Float(2.0 * Double.pi)
        var angles = [Float](repeating: 0, count: nH * nW * headDim)
        var idx = 0
        for h in 0 ..< nH {
            let cy = 2.0 * ((Float(h) + 0.5) / Float(nH)) - 1.0
            for w in 0 ..< nW {
                let cx = 2.0 * ((Float(w) + 0.5) / Float(nW)) - 1.0
                for t in 0 ..< 2 {
                    for f in 0 ..< nf { angles[idx + t * (2 * nf) + f] = twoPi * cy * invFreq[f] }
                    for f in 0 ..< nf { angles[idx + t * (2 * nf) + nf + f] = twoPi * cx * invFreq[f] }
                }
                idx += headDim
            }
        }
        let a = MLXArray(angles).reshaped([nH * nW, headDim])
        return (MLX.cos(a), MLX.sin(a))
    }

    private func applyRope(_ x: MLXArray, _ cos: MLXArray, _ sin: MLXArray) -> MLXArray {
        let L = x.dim(2), Dh = x.dim(3), half = Dh / 2
        let prefix = x[0..., 0..., 0 ..< numPrefix, 0...]
        let patches = x[0..., 0..., numPrefix ..< L, 0...]
        let c = cos.reshaped([1, 1, cos.dim(0), Dh]).asType(x.dtype)
        let s = sin.reshaped([1, 1, sin.dim(0), Dh]).asType(x.dtype)
        let x1 = patches[0..., 0..., 0..., 0 ..< half]
        let x2 = patches[0..., 0..., 0..., half...]
        let rot = MLX.concatenated([-x2, x1], axis: -1)
        return MLX.concatenated([prefix, patches * c + rot * s], axis: 2)
    }

    private func attention(_ h: MLXArray, layer i: Int, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let B = h.dim(0), L = h.dim(1), H = config.numHeads, Dh = config.headDim
        var q = matmul(h, qW[i].transposed()) + qB[i]
        var k = matmul(h, kW[i].transposed())
        let v = matmul(h, vW[i].transposed()) + vB[i]
        q = q.reshaped([B, L, H, Dh]).transposed(0, 2, 1, 3)
        k = k.reshaped([B, L, H, Dh]).transposed(0, 2, 1, 3)
        let vt = v.reshaped([B, L, H, Dh]).transposed(0, 2, 1, 3)
        q = applyRope(q, cos, sin)
        k = applyRope(k, cos, sin)
        let o = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: vt, scale: 1.0 / Float(Dh).squareRoot(), mask: .none)
        return matmul(o.transposed(0, 2, 1, 3).reshaped([B, L, config.hiddenSize]), oW[i].transposed()) + oB[i]
    }

    private func mlp(_ h: MLXArray, layer i: Int) -> MLXArray {
        let up = matmul(h, upW[i].transposed()) + upB[i]
        if config.useGatedMLP {
            let gate = matmul(h, gateW[i].transposed()) + gateB[i]
            return matmul(silu32(gate) * up, downW[i].transposed()) + downB[i]
        }
        return matmul(geluErf(up), downW[i].transposed()) + downB[i]
    }

    private func embed(_ pixels: MLXArray) -> MLXArray {
        let nH = pixels.dim(2) / config.patchSize, nW = pixels.dim(3) / config.patchSize
        let D = config.hiddenSize
        var pe = conv2d(pixels.transposed(0, 2, 3, 1), patchW, stride: IntOrPair(config.patchSize),
                        padding: IntOrPair(0))
        pe = pe.reshaped([1, nH * nW, D]) + patchB
        let cls = MLX.broadcast(clsToken, to: [1, 1, D])
        let reg = MLX.broadcast(registerTokens, to: [1, config.numRegisterTokens, D])
        return MLX.concatenated([cls, reg, pe], axis: 1)
    }

    private func block(_ h0: MLXArray, layer i: Int, cos: MLXArray, sin: MLXArray) -> MLXArray {
        var h = h0
        let a = attention(layerNorm32(h, norm1W[i], norm1B[i], eps: config.layerNormEps), layer: i, cos: cos, sin: sin)
        h = h + a * ls1[i]
        let m = mlp(layerNorm32(h, norm2W[i], norm2B[i], eps: config.layerNormEps), layer: i)
        return h + m * ls2[i]
    }

    /// Upstream forward after resize + normalise. `pixels`: [1, 3, S, S] normalised. Returns [1, 5 + (S/16)^2, 5120].
    /// Evaluates after every block so the graph stays small.
    public func callAsFunction(normalized pixels: MLXArray) -> MLXArray {
        let nH = pixels.dim(2) / config.patchSize, nW = pixels.dim(3) / config.patchSize
        var tokens = embed(pixels.asType(patchW.dtype))
        let (cos, sin) = ropeCosSin(nH, nW)
        var features: [MLXArray] = []
        for depth in 1 ... config.numLayers {
            tokens = block(tokens, layer: depth - 1, cos: cos, sin: sin)
            if DINO_FEATURE_LAYERS.contains(depth) {
                let f = layerNorm32(tokens, normW, normB, eps: config.layerNormEps)
                eval(f)
                features.append(f)
            }
            eval(tokens)
        }
        return MLX.concatenated(features, axis: -1)
    }
}

/// LayerNorm computed in fp32 and cast back (upstream and HF both normalise in fp32 under autocast).
func layerNorm32(_ x: MLXArray, _ w: MLXArray?, _ b: MLXArray?, eps: Float) -> MLXArray {
    MLXFast.layerNorm(x.asType(.float32), weight: w?.asType(.float32), bias: b?.asType(.float32), eps: eps)
        .asType(x.dtype)
}

/// Exact (erf) GELU, torch nn.GELU() default.
func geluErf(_ x: MLXArray) -> MLXArray {
    0.5 * x * (1 + MLX.erf(x / Float(2).squareRoot()))
}

func silu32(_ x: MLXArray) -> MLXArray { x * MLX.sigmoid(x) }
