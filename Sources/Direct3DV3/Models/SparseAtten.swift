// Port of upstream direct3d/models/sparse_atten.py. Same names, same order:
//   sparse_scaled_dot_product_attention        -> sparseScaledDotProductAttention (cross-attention, one batch)
//   calc_window_partition                       -> calcWindowPartition (CPU index math)
//   sparse_windowed_scaled_dot_product_self_attention -> sparseWindowedScaledDotProductSelfAttention
//   SparseRotaryPositionEmbedder, CrossAttention, Attention, MLP
//
// Upstream calls flash-attn varlen. MLX has no varlen kernel, and one shifted window holds up to 109k tokens at 1536
// (P1, AB-R-1272), so every attention here goes through `chunkedAttention`: exact attention over query-row blocks
// sized to a score-memory budget, each block evaluated before the next. Rows of the output are independent, so this
// is exact, not an approximation. `SparseAttentionOptions.padHeadDim` optionally zero-pads head_dim 96 -> 128 (exact:
// zero q/k lanes add nothing to the dot products and zero v lanes are sliced off) so MLX's fused kernel can take it.

import Foundation
import MLX
import MLXFast
import MLXNN

public enum SparseAttentionOptions {
    /// Score-matrix budget per chunk, as if the scores were fp32 (bytes). MLX's fused kernel takes head_dim 96 (on
    /// M5 GPUs the NAX kernel in bf16), so scores never materialise and whole windows run in one call by default
    /// (P3 bench, 1024 dress: 34 s vs 38 s per fp32 forward, identical output). Lower it only on a fallback path.
    public nonisolated(unsafe) static var scoreBudgetBytes = 1 << 40
    /// Zero-pad the head dim to this size before SDPA (0 = off). Exact; for the fused-kernel probe.
    public nonisolated(unsafe) static var padHeadDim = 0
    /// Chunks issued by the last forward (for reporting).
    public nonisolated(unsafe) static var chunksIssued = 0
}

/// Exact attention over query-row blocks. q: [1, H, Lq, D], k/v: [1, H, Lk, D]. Returns [1, H, Lq, D].
func chunkedAttention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray) -> MLXArray {
    let D = q.dim(3)
    let scale = 1.0 / Float(D).squareRoot()
    var (qq, kk, vv) = (q, k, v)
    let pad = SparseAttentionOptions.padHeadDim
    if pad > D {
        let widths: [IntOrPair] = [0, 0, 0, IntOrPair((0, pad - D))]
        qq = padded(q, widths: widths); kk = padded(k, widths: widths); vv = padded(v, widths: widths)
    }
    let (H, Lq, Lk) = (q.dim(1), q.dim(2), k.dim(2))
    let bytesPerRow = H * Lk * 4
    let rows = max(1, min(Lq, SparseAttentionOptions.scoreBudgetBytes / max(bytesPerRow, 1)))
    var parts: [MLXArray] = []
    var start = 0
    while start < Lq {
        let end = min(start + rows, Lq)
        var part: MLXArray
        if D3DTraining.active && (end - start <= D3DTraining.unfusedMaxQueries || H == 1) {
            D3DTraining.unfusedCalls += 1
            // Under autograd MLX asks the fused kernel for a logsumexp, which its vector kernel (<= 8 queries)
            // cannot give, and eval throws. A window that small is cheap: write the attention out.
            // One head: a window's slice is then a row-contiguous view at an offset, and MLX's fused attention
            // backward ignores the offset (wrong gradients, d3d-train --mode windows --heads 1 --lens 8,40).
            let qs = qq[0..., 0..., start ..< end, 0...]
            let w = softmax(matmul(qs * scale, kk.transposed(0, 1, 3, 2)).asType(.float32), axis: -1)
            part = matmul(w.asType(vv.dtype), vv)
        } else {
            if D3DTraining.active { D3DTraining.fusedCalls += 1 }
            part = MLXFast.scaledDotProductAttention(
                queries: qq[0..., 0..., start ..< end, 0...], keys: kk, values: vv, scale: scale, mask: .none)
        }
        if pad > D { part = part[0..., 0..., 0..., 0 ..< D] }
        d3dEval(part)
        parts.append(part)
        SparseAttentionOptions.chunksIssued += 1
        start = end
    }
    return parts.count == 1 ? parts[0] : concatenated(parts, axis: 2)
}

/// Cross-attention for one batch. q: [N, H, D]; k, v: [1, T, H, D] (layout_kv None: the whole context). Returns [N, H*D].
func sparseScaledDotProductAttention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray) -> MLXArray {
    let (N, H, D) = (q.dim(0), q.dim(1), q.dim(2))
    let qb = q.transposed(1, 0, 2).expandedDimensions(axis: 0)          // [1, H, N, D]
    let kb = k.transposed(0, 2, 1, 3)                                   // [1, H, T, D]
    let vb = v.transposed(0, 2, 1, 3)
    let out = chunkedAttention(qb, kb, vb)                              // [1, H, N, D]
    return out[0].transposed(1, 0, 2).reshaped([N, H * D])
}

/// Upstream calc_window_partition: sort sparse tokens into (shifted) spatial windows. Same key arithmetic; the sort
/// is stable (torch's is not, but attention is order-free within a window, so only membership and lengths matter).
public struct WindowPartition {
    public let fwd: MLXArray          // int32 [N]: tokens in window order
    public let bwd: MLXArray          // int32 [N]: inverse permutation
    public let seqLens: [Int]         // non-empty windows in key order
    public let fwdHost: [Int32]
}

public func calcWindowPartition(coords: [Int32], count n: Int, windowSize: Int, shiftWindow: Int) -> WindowPartition {
    // coords: [N, 4] row-major (batch, x, y, z).
    var maxC = [0, 0, 0]
    for i in 0 ..< n {
        for a in 0 ..< 3 { maxC[a] = max(maxC[a], Int(coords[i * 4 + 1 + a]) + shiftWindow) }
    }
    let numWindows = maxC.map { ($0 + 1 + windowSize - 1) / windowSize }       // ceil((mc + 1) / ws)
    // OFFSET = cumprod([1] + NUM_WINDOWS[::-1])[::-1] -> [nx*ny*nz, ny*nz, nz, 1] for (batch, x, y, z).
    let offset = [numWindows[0] * numWindows[1] * numWindows[2], numWindows[1] * numWindows[2], numWindows[2], 1]
    var keys = [Int](repeating: 0, count: n)
    for i in 0 ..< n {
        var key = Int(coords[i * 4]) * offset[0]
        for a in 0 ..< 3 { key += ((Int(coords[i * 4 + 1 + a]) + shiftWindow) / windowSize) * offset[1 + a] }
        keys[i] = key
    }
    let order = (0 ..< n).sorted { keys[$0] != keys[$1] ? keys[$0] < keys[$1] : $0 < $1 }
    var bwd = [Int32](repeating: 0, count: n)
    for (pos, tok) in order.enumerated() { bwd[tok] = Int32(pos) }
    var seqLens: [Int] = []
    var i = 0
    while i < n {
        var j = i
        while j < n && keys[order[j]] == keys[order[i]] { j += 1 }
        seqLens.append(j - i)
        i = j
    }
    let fwdHost = order.map { Int32($0) }
    return WindowPartition(fwd: MLXArray(fwdHost), bwd: MLXArray(bwd), seqLens: seqLens, fwdHost: fwdHost)
}

/// q, k, v: [N, H, C] (upstream packs them as qkv [N, 3, H, C]). Returns [N, H, C].
func sparseWindowedScaledDotProductSelfAttention(
    _ q: MLXArray, _ k: MLXArray, _ v: MLXArray, partition: WindowPartition
) -> MLXArray {
    let qf = take(q, partition.fwd, axis: 0)
    let kf = take(k, partition.fwd, axis: 0)
    let vf = take(v, partition.fwd, axis: 0)
    var outs: [MLXArray] = []
    var start = 0
    for len in partition.seqLens {
        func win(_ x: MLXArray) -> MLXArray { x[start ..< start + len].transposed(1, 0, 2).expandedDimensions(axis: 0) }
        let o = chunkedAttention(win(qf), win(kf), win(vf))            // [1, H, len, C]
        outs.append(o[0].transposed(1, 0, 2))                           // [len, H, C]
        start += len
    }
    let out = outs.count == 1 ? outs[0] : concatenated(outs, axis: 0)
    return take(out, partition.bwd, axis: 0)
}

/// Upstream SparseRotaryPositionEmbedder(head_dim, dim=3, rope_freq=(1, 10000)): interleaved complex pairs.
public struct SparseRotaryPositionEmbedder {
    let headDim: Int
    let dim: Int
    let freqDim: Int
    let freqs: [Float]

    init(headDim: Int, dim: Int = 3, ropeFreq: (Float, Float) = (1.0, 10000.0)) {
        self.headDim = headDim
        self.dim = dim
        let fd = headDim / 2 / dim
        self.freqDim = fd
        self.freqs = (0 ..< fd).map { ropeFreq.0 / powf(ropeFreq.1, Float($0) / Float(fd)) }
    }

    /// indices: [N, 3] patch coords. Returns (cos, sin), each [N, 1, headDim/2] (phases broadcast over heads).
    func phases(_ indices: MLXArray) -> (MLXArray, MLXArray) {
        let n = indices.dim(0)
        let f = MLXArray(freqs)                                         // [freqDim]
        // torch.outer(indices.reshape(-1), freqs).reshape(N, -1): per token, axis 0's freqs, then axis 1's, axis 2's.
        var ph = (indices.asType(.float32).reshaped([n * dim, 1]) * f.reshaped([1, freqDim])).reshaped([n, dim * freqDim])
        let padn = headDim / 2 - dim * freqDim
        if padn > 0 { ph = concatenated([ph, MLXArray.zeros([n, padn])], axis: 1) }   // polar(1, 0) = 1 + 0i
        return (MLX.cos(ph).expandedDimensions(axis: 1), MLX.sin(ph).expandedDimensions(axis: 1))
    }

    /// x: [N, H, D]. Rotated in fp32, cast back (upstream x.float() ... .to(x.dtype)).
    func rotaryEmbedding(_ x: MLXArray, _ cos: MLXArray, _ sin: MLXArray) -> MLXArray {
        let (n, h, d) = (x.dim(0), x.dim(1), x.dim(2))
        let xr = x.asType(.float32).reshaped([n, h, d / 2, 2])
        let re = xr[0..., 0..., 0..., 0], im = xr[0..., 0..., 0..., 1]
        let outRe = re * cos - im * sin
        let outIm = re * sin + im * cos
        return stacked([outRe, outIm], axis: -1).reshaped([n, h, d]).asType(x.dtype)
    }

    func callAsFunction(_ q: MLXArray, _ k: MLXArray, indices: MLXArray) -> (MLXArray, MLXArray) {
        let (c, s) = phases(indices)
        return (rotaryEmbedding(q, c, s), rotaryEmbedding(k, c, s))
    }
}

public final class CrossAttention: Module {
    let numHeads: Int
    let headDim: Int
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "q_norm") var qNorm: D3DRMSNorm?
    @ModuleInfo(key: "k_norm") var kNorm: D3DRMSNorm?
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(qdim: Int, kdim: Int, numHeads: Int, qkvBias: Bool, qkNorm: Bool) {
        self.numHeads = numHeads
        self.headDim = qdim / numHeads
        _toQ.wrappedValue = Linear(qdim, qdim, bias: qkvBias)
        _toK.wrappedValue = Linear(kdim, qdim, bias: qkvBias)
        _toV.wrappedValue = Linear(kdim, qdim, bias: qkvBias)
        _qNorm.wrappedValue = qkNorm ? D3DRMSNorm(headDim, eps: 1e-6, affine: true) : nil
        _kNorm.wrappedValue = qkNorm ? D3DRMSNorm(headDim, eps: 1e-6, affine: true) : nil
        _outProj.wrappedValue = Linear(qdim, qdim, bias: true)
    }

    /// x: [N, qdim]; y: [1, T, kdim]. Returns [N, qdim].
    func callAsFunction(_ x: MLXArray, _ y: MLXArray) -> MLXArray {
        var q = toQ(x).reshaped([x.dim(0), numHeads, headDim])
        var k = toK(y).reshaped([y.dim(0), y.dim(1), numHeads, headDim])
        let v = toV(y).reshaped([y.dim(0), y.dim(1), numHeads, headDim])
        if let qNorm { q = qNorm(q) }
        if let kNorm { k = kNorm(k) }
        let context = sparseScaledDotProductAttention(q, k, v)
        return outProj(context)
    }
}

/// Self-attention over regular and shifted windows, using half the heads for each.
public final class Attention: Module {
    let numHeads: Int
    let headDim: Int
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "q_norm") var qNorm: D3DRMSNorm?
    @ModuleInfo(key: "k_norm") var kNorm: D3DRMSNorm?
    @ModuleInfo(key: "out_proj") var outProj: Linear
    let rope: SparseRotaryPositionEmbedder

    init(dim: Int, numHeads: Int, qkvBias: Bool, qkNorm: Bool) {
        precondition(numHeads % 2 == 0, "Split-window attention requires an even number of heads")
        self.numHeads = numHeads
        self.headDim = dim / numHeads
        _toQ.wrappedValue = Linear(dim, dim, bias: qkvBias)
        _toK.wrappedValue = Linear(dim, dim, bias: qkvBias)
        _toV.wrappedValue = Linear(dim, dim, bias: qkvBias)
        _qNorm.wrappedValue = qkNorm ? D3DRMSNorm(headDim, eps: 1e-6, affine: true) : nil
        _kNorm.wrappedValue = qkNorm ? D3DRMSNorm(headDim, eps: 1e-6, affine: true) : nil
        _outProj.wrappedValue = Linear(dim, dim, bias: true)
        rope = SparseRotaryPositionEmbedder(headDim: headDim, dim: 3)
    }

    /// x: [N, dim]; index: [N, 4] int32 (batch, x, y, z). Returns [N, dim].
    func callAsFunction(_ x: MLXArray, index: MLXArray, windowCache: (WindowPartition, WindowPartition)) -> MLXArray {
        let n = x.dim(0)
        var q = toQ(x).reshaped([n, numHeads, headDim])
        var k = toK(x).reshaped([n, numHeads, headDim])
        let v = toV(x).reshaped([n, numHeads, headDim])
        (q, k) = rope(q, k, indices: index[0..., 1...])
        if let qNorm { q = qNorm(q) }
        if let kNorm { k = kNorm(k) }
        let half = numHeads / 2
        let x0 = sparseWindowedScaledDotProductSelfAttention(
            q[0..., 0 ..< half], k[0..., 0 ..< half], v[0..., 0 ..< half], partition: windowCache.0)
        let x1 = sparseWindowedScaledDotProductSelfAttention(
            q[0..., half...], k[0..., half...], v[0..., half...], partition: windowCache.1)
        let out = concatenated([x0, x1], axis: 1).reshaped([n, numHeads * headDim])
        return outProj(out)
    }
}

public final class MLP: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(width: Int) {
        _fc1.wrappedValue = Linear(width, width * 4)
        _fc2.wrappedValue = Linear(width * 4, width)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { fc2(geluErf(fc1(x))) }
}
