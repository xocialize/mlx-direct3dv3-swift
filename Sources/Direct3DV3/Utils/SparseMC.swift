// Port of upstream direct3d/utils/sparse_mc.py: surface_cells, get_mesh, sparse_mc_infer. CPU, same ordering, so the
// output is meant to equal upstream's exactly:
//   - samples are keyed x*V^2 + y*V + z and sorted; cells are visited in key order;
//   - triangles come out cell by cell, table slot by slot (torch's row-major nonzero over [cells, 16]);
//   - vertices are the unique undirected sample pairs in ascending (min * n + max) order (torch.unique);
//   - a vertex is lerp(pos(a), pos(b), sdf[a] / (sdf[a] - sdf[b])) with a < b, scaled to [-0.5, 0.5].

import Foundation

private let mcEdges: [(Int, Int)] = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                                    (0, 4), (1, 5), (2, 6), (3, 7)]

/// torch.lerp's formula (ATen lerp kernel): start + w * (end - start) when |w| < 0.5, else end - (end - start) * (1 - w).
@inline(__always) func torchLerp(_ a: Float, _ b: Float, _ w: Float) -> Float {
    let diff = b - a
    return abs(w) < 0.5 ? a + w * diff : b - diff * (1 - w)
}

public enum SparseMCError: Error { case empty, noSurface }

/// latentSDF: [N * p^3] (row-major [N, p^3]); latentIndex: [N * 3] patch coords (x, y, z).
/// Returns vertices in [-0.5, 0.5] and faces, before hole filling.
public func sparseMarchingCubes(latentSDF: [Float], latentIndex: [Int32], voxelSize V: Int, patchSize ps: Int,
                                mcThreshold: Float) throws -> TriangleMesh {
    let n = latentIndex.count / 3
    guard n > 0 else { throw SparseMCError.empty }
    let p3 = ps * ps * ps
    // keys + sdf for valid samples (each coord in [0, V - 1)).
    var pairs: [(Int, Float)] = []
    pairs.reserveCapacity(n * p3)
    for t in 0 ..< n {
        let ox = Int(latentIndex[t * 3]) * ps, oy = Int(latentIndex[t * 3 + 1]) * ps, oz = Int(latentIndex[t * 3 + 2]) * ps
        for i in 0 ..< p3 {
            let x = ox + i / (ps * ps), y = oy + (i / ps) % ps, z = oz + i % ps
            if x < 0 || y < 0 || z < 0 || x >= V - 1 || y >= V - 1 || z >= V - 1 { continue }
            pairs.append((x * V * V + y * V + z, latentSDF[t * p3 + i] - mcThreshold))
        }
    }
    guard !pairs.isEmpty else { throw SparseMCError.empty }
    pairs.sort { $0.0 < $1.0 }
    let keys = pairs.map(\.0)
    let sdf = pairs.map(\.1)
    pairs = []
    let count = keys.count

    @inline(__always) func find(_ key: Int) -> Int {          // searchsorted, clamped; caller checks equality
        var lo = 0, hi = count
        while lo < hi { let mid = (lo + hi) >> 1; if keys[mid] < key { lo = mid + 1 } else { hi = mid } }
        return min(lo, count - 1)
    }

    // surface_cells
    let offs = [0, 1, V + 1, V, V * V, V * V + 1, V * V + V + 1, V * V + V]
    var cubes: [Int] = []           // [M * 8] sample indices
    var cases: [Int] = []
    for a in 0 ..< count {
        var idx = [Int](repeating: 0, count: 8)
        var all = true, c = 0
        for j in 0 ..< 8 {
            let nb = keys[a] + offs[j]
            let ix = find(nb)
            idx[j] = ix
            if keys[ix] != nb { all = false }
            if sdf[ix] < 0 { c |= 1 << j }
        }
        if c != 0 && c != 255 && all {
            cubes.append(contentsOf: idx)
            cases.append(c)
        }
    }
    guard !cases.isEmpty else { throw SparseMCError.noSurface }

    // get_mesh
    var pairKeys: [Int] = []
    pairKeys.reserveCapacity(cases.count * 6)
    for (m, c) in cases.enumerated() {
        let row = CASESCLASSIC[c]
        for slot in 0 ..< 16 where row[slot] >= 0 {
            let e = mcEdges[Int(row[slot])]
            let s0 = cubes[m * 8 + e.0], s1 = cubes[m * 8 + e.1]
            pairKeys.append(min(s0, s1) * count + max(s0, s1))
        }
    }
    let unique = Array(Set(pairKeys)).sorted()
    var rank: [Int: Int32] = [:]
    rank.reserveCapacity(unique.count)
    for (i, k) in unique.enumerated() { rank[k] = Int32(i) }
    let faces = pairKeys.map { rank[$0]! }

    var vertices = [Float](repeating: 0, count: unique.count * 3)
    let denom = Float(V - 1)
    for (i, k) in unique.enumerated() {
        let a = k / count, b = k % count
        let t = sdf[a] / (sdf[a] - sdf[b])
        let ka = keys[a], kb = keys[b]
        let pa = (Float(ka / (V * V)), Float((ka / V) % V), Float(ka % V))
        let pb = (Float(kb / (V * V)), Float((kb / V) % V), Float(kb % V))
        vertices[i * 3] = torchLerp(pa.0, pb.0, t) / denom - 0.5
        vertices[i * 3 + 1] = torchLerp(pa.1, pb.1, t) / denom - 0.5
        vertices[i * 3 + 2] = torchLerp(pa.2, pb.2, t) / denom - 0.5
    }
    return TriangleMesh(vertices: vertices, faces: faces)
}

/// Upstream sparse_mc_infer: marching cubes, then hole filling with max_edge_length 0.30 (unit-cube units).
public func sparseMCInfer(latentSDF: [Float], latentIndex: [Int32], voxelSize: Int, patchSize: Int,
                          mcThreshold: Float) throws -> TriangleMesh {
    var mesh = try sparseMarchingCubes(latentSDF: latentSDF, latentIndex: latentIndex, voxelSize: voxelSize,
                                       patchSize: patchSize, mcThreshold: mcThreshold)
    D3DMemory.footprintTrace("marching cubes")
    mesh.faces = fillHoles(vertices: mesh.vertices, faces: mesh.faces, maxEdgeLength: 0.30)
    D3DMemory.footprintTrace("hole fill")
    return mesh
}
