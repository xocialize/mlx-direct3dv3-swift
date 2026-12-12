// Port of upstream direct3d/utils/voxelization.py (voxelize, mesh_patches) and third_party/voxelization's CUDA
// kernel (triangle / cube separating-axis test over 13 axes), on the CPU across all cores.
//
// Two deliberate differences from the kernel, neither of which changes the result:
//   - The kernel widens each triangle's voxel bounding box by threshold + 1 = 9 voxels on every side, then lets the
//     SAT test (whose first three axes are the cube axes) reject everything that doesn't overlap the triangle's
//     box. Only voxels within one voxel of that box can pass, so a 1-voxel margin gives the same set of voxels.
//   - The dense dim^3 voxel grid (3.6 GB at 1536) is never built: each voxel the test accepts marks its dilated
//     patches directly, which is what upstream's chunked dilation loop computes.
// The kernel's mixed float/double expressions are reproduced where they decide which voxel a vertex falls in.

import Foundation

public struct TriangleMesh {
    public var vertices: [Float]      // [V * 3]
    public var faces: [Int32]         // [F * 3]
    public init(vertices: [Float], faces: [Int32]) { self.vertices = vertices; self.faces = faces }
    public var vertexCount: Int { vertices.count / 3 }
    public var faceCount: Int { faces.count / 3 }
}

@inline(__always) private func dot3(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Float { a.x * b.x + a.y * b.y + a.z * b.z }

@inline(__always) private func overlapOnAxis(_ tv: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>), _ half: Float,
                                             _ axis: SIMD3<Float>) -> Bool {
    if axis.x == 0 && axis.y == 0 && axis.z == 0 { return true }
    let p0 = dot3(tv.0, axis), p1 = dot3(tv.1, axis), p2 = dot3(tv.2, axis)
    let mn = min(p0, min(p1, p2)), mx = max(p0, max(p1, p2))
    let r = half * abs(axis.x) + half * abs(axis.y) + half * abs(axis.z)
    return !(mn > r || mx < -r)
}

@inline(__always) private func triangleIntersectsCube(_ v0: SIMD3<Float>, _ v1: SIMD3<Float>, _ v2: SIMD3<Float>,
                                                      cubeMin: SIMD3<Float>, dim: Int) -> Bool {
    let h = 0.5 as Float / Float(dim - 1)
    let center = cubeMin + SIMD3<Float>(repeating: h)
    let tv = (v0 - center, v1 - center, v2 - center)
    let e0 = tv.1 - tv.0, e1 = tv.2 - tv.1, e2 = tv.0 - tv.2
    let n = SIMD3<Float>(e0.y * e1.z - e0.z * e1.y, e0.z * e1.x - e0.x * e1.z, e0.x * e1.y - e0.y * e1.x)
    // The 13 candidate axes in the kernel's order (no array: this runs tens of millions of times).
    return overlapOnAxis(tv, h, SIMD3(1, 0, 0)) && overlapOnAxis(tv, h, SIMD3(0, 1, 0))
        && overlapOnAxis(tv, h, SIMD3(0, 0, 1)) && overlapOnAxis(tv, h, n)
        && overlapOnAxis(tv, h, SIMD3(0, -e0.z, e0.y)) && overlapOnAxis(tv, h, SIMD3(0, -e1.z, e1.y))
        && overlapOnAxis(tv, h, SIMD3(0, -e2.z, e2.y)) && overlapOnAxis(tv, h, SIMD3(e0.z, 0, -e0.x))
        && overlapOnAxis(tv, h, SIMD3(e1.z, 0, -e1.x)) && overlapOnAxis(tv, h, SIMD3(e2.z, 0, -e2.x))
        && overlapOnAxis(tv, h, SIMD3(-e0.y, e0.x, 0)) && overlapOnAxis(tv, h, SIMD3(-e1.y, e1.x, 0))
        && overlapOnAxis(tv, h, SIMD3(-e2.y, e2.x, 0))
}

/// The kernel's grid index of a coordinate: (int)floorf((c + 0.5) * (DIM - 1)), with c + 0.5 in double.
@inline(__always) private func gridIndex(_ c: Float, _ dim: Int) -> Int {
    Int(floorf(Float((Double(c) + 0.5) * Double(dim - 1))))
}

/// Upstream voxelize(vertices, faces, dim, patch_size) after `vertices * 0.5`: occupied patch coords, each voxel
/// dilated by one positive neighbour along each axis. Returns [N, 4] (batch 0, x, y, z) in row-major (nonzero) order.
public func voxelizePatches(vertices: [Float], faces: [Int32], dim: Int, patchSize: Int) -> [Int32] {
    let grid = dim / patchSize
    let nf = faces.count / 3
    let workers = max(1, ProcessInfo.processInfo.activeProcessorCount)
    let chunk = (nf + workers - 1) / workers
    let qp: [Float] = (0 ..< dim).map { Float(Double(Float($0) / Float(dim - 1)) - 0.5) }
    var partials = [[UInt8]](repeating: [], count: workers)
    let lock = NSLock()
    DispatchQueue.concurrentPerform(iterations: workers) { w in
        var occ = [UInt8](repeating: 0, count: grid * grid * grid)
        let lo = w * chunk, hi = min(nf, lo + chunk)
        if lo < hi {
            for t in lo ..< hi {
                func vert(_ k: Int32) -> SIMD3<Float> {
                    let i = Int(k) * 3
                    return SIMD3(vertices[i] * 0.5, vertices[i + 1] * 0.5, vertices[i + 2] * 0.5)
                }
                let v0 = vert(faces[t * 3]), v1 = vert(faces[t * 3 + 1]), v2 = vert(faces[t * 3 + 2])
                let mn = pointwiseMin(v0, pointwiseMin(v1, v2)), mx = pointwiseMax(v0, pointwiseMax(v1, v2))
                let i0 = max(0, gridIndex(mn.x, dim) - 1), i1 = min(dim - 1, gridIndex(mx.x, dim) + 1)
                let j0 = max(0, gridIndex(mn.y, dim) - 1), j1 = min(dim - 1, gridIndex(mx.y, dim) + 1)
                let k0 = max(0, gridIndex(mn.z, dim) - 1), k1 = min(dim - 1, gridIndex(mx.z, dim) + 1)
                if i0 > i1 || j0 > j1 || k0 > k1 { continue }
                for i in i0 ... i1 {
                    for j in j0 ... j1 {
                        for k in k0 ... k1 where triangleIntersectsCube(v0, v1, v2, cubeMin: SIMD3(qp[i], qp[j], qp[k]), dim: dim) {
                            // Dilate: patches of (p // ps) and (min(p + 1, dim - 1) // ps) on each axis.
                            let xs = (i / patchSize, min(i + 1, dim - 1) / patchSize)
                            let ys = (j / patchSize, min(j + 1, dim - 1) / patchSize)
                            let zs = (k / patchSize, min(k + 1, dim - 1) / patchSize)
                            occ[(xs.0 * grid + ys.0) * grid + zs.0] = 1; occ[(xs.0 * grid + ys.0) * grid + zs.1] = 1
                            occ[(xs.0 * grid + ys.1) * grid + zs.0] = 1; occ[(xs.0 * grid + ys.1) * grid + zs.1] = 1
                            occ[(xs.1 * grid + ys.0) * grid + zs.0] = 1; occ[(xs.1 * grid + ys.0) * grid + zs.1] = 1
                            occ[(xs.1 * grid + ys.1) * grid + zs.0] = 1; occ[(xs.1 * grid + ys.1) * grid + zs.1] = 1
                        }
                    }
                }
            }
        }
        lock.lock(); partials[w] = occ; lock.unlock()
    }
    var merged = [UInt8](repeating: 0, count: grid * grid * grid)
    for p in partials where !p.isEmpty { for i in 0 ..< merged.count where p[i] != 0 { merged[i] = 1 } }
    var coords: [Int32] = []
    for idx in 0 ..< merged.count where merged[idx] != 0 {
        let x = idx / (grid * grid), y = (idx / grid) % grid, z = idx % grid
        coords += [0, Int32(x), Int32(y), Int32(z)]
    }
    return coords
}

public enum VoxelizationError: Error { case zeroExtent, noPatches(Int), tooManyTokens(Int, Int) }

/// Upstream mesh_patches: centre the mesh, scale its largest extent to 1.9, voxelize, and shrink by 0.99 until the
/// patch count fits max_tokens. Returns [N, 4] int32 coords and the scale that was used.
public func meshPatches(_ mesh: TriangleMesh, resolution: Int, patchSize: Int, maxTokens: Int) throws -> ([Int32], Float) {
    var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
    for v in 0 ..< mesh.vertexCount {
        let p = SIMD3(mesh.vertices[v * 3], mesh.vertices[v * 3 + 1], mesh.vertices[v * 3 + 2])
        lo = pointwiseMin(lo, p); hi = pointwiseMax(hi, p)
    }
    let extent = max(hi.x - lo.x, max(hi.y - lo.y, hi.z - lo.z))
    guard extent > 0 else { throw VoxelizationError.zeroExtent }
    let mid = (lo + hi) / 2
    let s = 1.9 as Float / extent
    var centered = [Float](repeating: 0, count: mesh.vertices.count)
    for v in 0 ..< mesh.vertexCount {
        for a in 0 ..< 3 { centered[v * 3 + a] = (mesh.vertices[v * 3 + a] - mid[a]) * s }
    }
    var scale: Double = 1.0
    while true {
        let scaled = scale == 1.0 ? centered : centered.map { $0 * Float(scale) }
        let coords = voxelizePatches(vertices: scaled, faces: mesh.faces, dim: resolution, patchSize: patchSize)
        let n = coords.count / 4
        if n == 0 { throw VoxelizationError.noPatches(resolution) }
        if n <= maxTokens { return (coords, Float(scale)) }
        if scale < 1.0 / Double(resolution - 1) { throw VoxelizationError.tooManyTokens(resolution, n) }
        scale *= 0.99
    }
}
