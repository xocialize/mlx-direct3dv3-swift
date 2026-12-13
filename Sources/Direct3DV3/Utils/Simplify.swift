// Port of pyfqmr 0.5.0's Simplify.h (Kramer84/pyfqmr-Fast-Quadric-Mesh-Reduction @ 5aee5c3, MIT; itself Sven
// Forstmann's Fast-Quadric-Mesh-Simplification, MIT), the path upstream's export_mesh takes:
//   simplify_mesh(target_count, update_rate=5, aggressiveness=5, max_iterations=100, alpha=1e-9, K=3,
//                 lossless=False, preserve_border=True)
// Same data flow and order (sequential edge collapses, refs list appended in place, compact at the end), in double
// precision as pyfqmr does after astype(float64). Not ported: UVs, attributes, materials, lossless mode (unused).

import Foundation

struct SymmetricMatrix {
    var m0 = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0, m4 = 0.0, m5 = 0.0, m6 = 0.0, m7 = 0.0, m8 = 0.0, m9 = 0.0

    /// Plane (a, b, c, d).
    @inline(__always) init(plane a: Double, _ b: Double, _ c: Double, _ d: Double) {
        m0 = a * a; m1 = a * b; m2 = a * c; m3 = a * d
        m4 = b * b; m5 = b * c; m6 = b * d
        m7 = c * c; m8 = c * d
        m9 = d * d
    }
    init() {}

    @inline(__always) static func + (a: SymmetricMatrix, n: SymmetricMatrix) -> SymmetricMatrix {
        var r = SymmetricMatrix()
        r.m0 = a.m0 + n.m0; r.m1 = a.m1 + n.m1; r.m2 = a.m2 + n.m2; r.m3 = a.m3 + n.m3; r.m4 = a.m4 + n.m4
        r.m5 = a.m5 + n.m5; r.m6 = a.m6 + n.m6; r.m7 = a.m7 + n.m7; r.m8 = a.m8 + n.m8; r.m9 = a.m9 + n.m9
        return r
    }
}

/// SymmetricMatrix::det with its term order.
@inline(__always) private func det3(_ a11: Double, _ a12: Double, _ a13: Double, _ a21: Double, _ a22: Double,
                                    _ a23: Double, _ a31: Double, _ a32: Double, _ a33: Double) -> Double {
    a11 * a22 * a33 + a13 * a21 * a32 + a12 * a23 * a31 - a13 * a22 * a31 - a11 * a23 * a32 - a12 * a21 * a33
}

@inline(__always) private func vertexError(_ q: SymmetricMatrix, _ x: Double, _ y: Double, _ z: Double) -> Double {
    q.m0 * x * x + 2 * q.m1 * x * y + 2 * q.m2 * x * z + 2 * q.m3 * x + q.m4 * y * y
        + 2 * q.m5 * y * z + 2 * q.m6 * y + q.m7 * z * z + 2 * q.m8 * z + q.m9
}

@inline(__always) private func normalized(_ v: SIMD3<Double>) -> SIMD3<Double> {
    let s = (v.x * v.x + v.y * v.y + v.z * v.z).squareRoot()
    return SIMD3(v.x / s, v.y / s, v.z / s)
}

@inline(__always) private func cross(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> SIMD3<Double> {
    SIMD3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
}

@inline(__always) private func dot(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> Double { b.x * a.x + b.y * a.y + b.z * a.z }

private struct Tri {
    var v: (Int32, Int32, Int32)
    var err: (Double, Double, Double, Double) = (0, 0, 0, 0)
    var deleted = false, dirty = false
    var n = SIMD3<Double>(0, 0, 0)
    @inline(__always) func vertex(_ j: Int) -> Int { j == 0 ? Int(v.0) : (j == 1 ? Int(v.1) : Int(v.2)) }
    @inline(__always) mutating func setVertex(_ j: Int, _ x: Int32) { if j == 0 { v.0 = x } else if j == 1 { v.1 = x } else { v.2 = x } }
    @inline(__always) func errAt(_ j: Int) -> Double { j == 0 ? err.0 : (j == 1 ? err.1 : err.2) }
}

private struct Vert {
    var p: SIMD3<Double>
    var tstart: Int32 = 0, tcount: Int32 = 0
    var q = SymmetricMatrix()
    var border = false
}

private struct Ref { var tid: Int32; var tvertex: Int32 }

public struct SimplifyOptions {
    public var updateRate = 5
    public var aggressiveness = 5.0          // upstream export_mesh passes 5 (pyfqmr's own default is 7)
    public var maxIterations = 100
    public var alpha = 1e-9
    public var K = 3
    public var preserveBorder = true
    public init() {}
}

/// pyfqmr Simplify.setMesh + simplify_mesh + getMesh. Returns the reduced mesh (vertices cast back to Float).
public func simplifyMesh(_ mesh: TriangleMesh, targetCount: Int, options o: SimplifyOptions = SimplifyOptions()) -> TriangleMesh {
    // The working arrays live in mmap memory (MappedBuffer): at ~54M faces they total several GB, and freed through
    // malloc they would stay resident in libmalloc's large cache after the run (AB-T-0756 follow-up 1).
    let vertices = MappedBuffer<Vert>(count: mesh.vertexCount) {
        Vert(p: SIMD3(Double(mesh.vertices[$0 * 3]), Double(mesh.vertices[$0 * 3 + 1]), Double(mesh.vertices[$0 * 3 + 2])))
    }
    let triangles = MappedBuffer<Tri>(count: mesh.faceCount) {
        Tri(v: (mesh.faces[$0 * 3], mesh.faces[$0 * 3 + 1], mesh.faces[$0 * 3 + 2]))
    }
    let refs = MappedBuffer<Ref>(capacity: mesh.faceCount * 3)
    D3DMemory.footprintTrace("simplify: arrays built")

    func calculateError(_ id1: Int, _ id2: Int, _ pResult: inout SIMD3<Double>) -> Double {
        let q = vertices[id1].q + vertices[id2].q
        let border = vertices[id1].border && vertices[id2].border
        var error = 0.0
        let det = det3(q.m0, q.m1, q.m2, q.m1, q.m4, q.m5, q.m2, q.m5, q.m7)
        if det != 0 && !border {
            pResult.x = -1 / det * det3(q.m1, q.m2, q.m3, q.m4, q.m5, q.m6, q.m5, q.m7, q.m8)
            pResult.y = 1 / det * det3(q.m0, q.m2, q.m3, q.m1, q.m5, q.m6, q.m2, q.m7, q.m8)
            pResult.z = -1 / det * det3(q.m0, q.m1, q.m3, q.m1, q.m4, q.m6, q.m2, q.m5, q.m8)
            error = vertexError(q, pResult.x, pResult.y, pResult.z)
        } else {
            let p1 = vertices[id1].p, p2 = vertices[id2].p
            let p3 = (p1 + p2) / 2
            let e1 = vertexError(q, p1.x, p1.y, p1.z)
            let e2 = vertexError(q, p2.x, p2.y, p2.z)
            let e3 = vertexError(q, p3.x, p3.y, p3.z)
            error = fmin(e1, fmin(e2, e3))
            if e1 == error { pResult = p1 }
            if e2 == error { pResult = p2 }
            if e3 == error { pResult = p3 }
        }
        return error
    }

    func flipped(_ p: SIMD3<Double>, _ i1: Int, _ v0: Int, _ deleted: inout [Bool]) -> Bool {
        let tstart = Int(vertices[v0].tstart)
        for k in 0 ..< Int(vertices[v0].tcount) {
            let r = refs[tstart + k]
            let t = triangles[Int(r.tid)]
            if t.deleted { continue }
            let s = Int(r.tvertex)
            let id1 = t.vertex((s + 1) % 3), id2 = t.vertex((s + 2) % 3)
            if id1 == i1 || id2 == i1 { deleted[k] = true; continue }
            let d1 = normalized(vertices[id1].p - p)
            let d2 = normalized(vertices[id2].p - p)
            if abs(dot(d1, d2)) > 0.999 { return true }
            let n = normalized(cross(d1, d2))
            deleted[k] = false
            if dot(n, t.n) < 0.2 { return true }
        }
        return false
    }

    func updateTriangles(_ i0: Int, _ v: Int, _ deleted: [Bool], _ deletedTriangles: inout Int) {
        var p = SIMD3<Double>(0, 0, 0)
        let tstart = Int(vertices[v].tstart)
        for k in 0 ..< Int(vertices[v].tcount) {
            let r = refs[tstart + k]
            let tid = Int(r.tid)
            if triangles[tid].deleted { continue }
            if deleted[k] { triangles[tid].deleted = true; deletedTriangles += 1; continue }
            triangles[tid].setVertex(Int(r.tvertex), Int32(i0))
            triangles[tid].dirty = true
            let t = triangles[tid]
            let e0 = calculateError(t.vertex(0), t.vertex(1), &p)
            let e1 = calculateError(t.vertex(1), t.vertex(2), &p)
            let e2 = calculateError(t.vertex(2), t.vertex(0), &p)
            triangles[tid].err = (e0, e1, e2, fmin(e0, fmin(e1, e2)))
            refs.append(r)
        }
    }

    func updateMesh(_ iteration: Int) {
        if iteration > 0 {
            var dst = 0
            for i in 0 ..< triangles.count where !triangles[i].deleted { triangles[dst] = triangles[i]; dst += 1 }
            triangles.removeLast(triangles.count - dst)
        }
        for i in 0 ..< vertices.count { vertices[i].tstart = 0; vertices[i].tcount = 0 }
        for i in 0 ..< triangles.count { let t = triangles[i]; for j in 0 ..< 3 { vertices[t.vertex(j)].tcount += 1 } }
        var tstart: Int32 = 0
        for i in 0 ..< vertices.count { vertices[i].tstart = tstart; tstart += vertices[i].tcount; vertices[i].tcount = 0 }
        refs.refill(count: triangles.count * 3, repeating: Ref(tid: 0, tvertex: 0))
        for i in 0 ..< triangles.count {
            for j in 0 ..< 3 {
                let vi = triangles[i].vertex(j)
                refs[Int(vertices[vi].tstart + vertices[vi].tcount)] = Ref(tid: Int32(i), tvertex: Int32(j))
                vertices[vi].tcount += 1
            }
        }
        if iteration == 0 {
            // Border: a vertex seen exactly once among the vertices of a vertex's triangles.
            for i in 0 ..< vertices.count { vertices[i].border = false }
            var vcount: [Int] = [], vids: [Int] = []
            for i in 0 ..< vertices.count {
                vcount.removeAll(keepingCapacity: true); vids.removeAll(keepingCapacity: true)
                let ts = Int(vertices[i].tstart)
                for j in 0 ..< Int(vertices[i].tcount) {
                    let t = triangles[Int(refs[ts + j].tid)]
                    for k in 0 ..< 3 {
                        let id = t.vertex(k)
                        if let ofs = vids.firstIndex(of: id) { vcount[ofs] += 1 } else { vcount.append(1); vids.append(id) }
                    }
                }
                for j in 0 ..< vcount.count where vcount[j] == 1 { vertices[vids[j]].border = true }
            }
            for i in 0 ..< vertices.count { vertices[i].q = SymmetricMatrix() }
            for i in 0 ..< triangles.count {
                let t = triangles[i]
                let p0 = vertices[t.vertex(0)].p, p1 = vertices[t.vertex(1)].p, p2 = vertices[t.vertex(2)].p
                let n = normalized(cross(p1 - p0, p2 - p0))
                triangles[i].n = n
                let plane = SymmetricMatrix(plane: n.x, n.y, n.z, -dot(n, p0))
                for j in 0 ..< 3 { vertices[t.vertex(j)].q = vertices[t.vertex(j)].q + plane }
            }
            var p = SIMD3<Double>(0, 0, 0)
            for i in 0 ..< triangles.count {
                let t = triangles[i]
                let e0 = calculateError(t.vertex(0), t.vertex(1), &p)
                let e1 = calculateError(t.vertex(1), t.vertex(2), &p)
                let e2 = calculateError(t.vertex(2), t.vertex(0), &p)
                triangles[i].err = (e0, e1, e2, fmin(e0, fmin(e1, e2)))
            }
        }
    }

    var deletedTriangles = 0
    var deleted0: [Bool] = [], deleted1: [Bool] = []
    let triangleCount = triangles.count
    iterations: for iteration in 0 ..< o.maxIterations {
        if triangleCount - deletedTriangles <= targetCount { break }
        if iteration % o.updateRate == 0 { updateMesh(iteration) }
        for i in 0 ..< triangles.count { triangles[i].dirty = false }
        let threshold = o.alpha * pow(Double(iteration + o.K), o.aggressiveness)
        for i in 0 ..< triangles.count {
            let t = triangles[i]
            if t.err.3 > threshold || t.deleted || t.dirty { continue }
            for j in 0 ..< 3 where t.errAt(j) < threshold {
                let i0 = t.vertex(j), i1 = t.vertex((j + 1) % 3)
                if o.preserveBorder {
                    if vertices[i0].border || vertices[i1].border { continue }
                } else if vertices[i0].border != vertices[i1].border { continue }
                var p = SIMD3<Double>(0, 0, 0)
                _ = calculateError(i0, i1, &p)
                resize(&deleted0, Int(vertices[i0].tcount))
                resize(&deleted1, Int(vertices[i1].tcount))
                if flipped(p, i1, i0, &deleted0) { continue }
                if flipped(p, i0, i1, &deleted1) { continue }
                vertices[i0].p = p
                vertices[i0].q = vertices[i1].q + vertices[i0].q
                let tstart = refs.count
                updateTriangles(i0, i0, deleted0, &deletedTriangles)
                updateTriangles(i0, i1, deleted1, &deletedTriangles)
                let tcount = refs.count - tstart
                if tcount <= Int(vertices[i0].tcount) {
                    let dst = Int(vertices[i0].tstart)
                    for k in 0 ..< tcount { refs[dst + k] = refs[tstart + k] }
                } else {
                    vertices[i0].tstart = Int32(tstart)
                }
                vertices[i0].tcount = Int32(tcount)
                break
            }
            if triangleCount - deletedTriangles <= targetCount { break }
        }
    }

    // compact_mesh
    var dst = 0
    for i in 0 ..< vertices.count { vertices[i].tcount = 0 }
    for i in 0 ..< triangles.count where !triangles[i].deleted {
        let t = triangles[i]
        triangles[dst] = t; dst += 1
        for j in 0 ..< 3 { vertices[t.vertex(j)].tcount = 1 }
    }
    triangles.removeLast(triangles.count - dst)
    dst = 0
    for i in 0 ..< vertices.count where vertices[i].tcount != 0 {
        vertices[i].tstart = Int32(dst)
        vertices[dst].p = vertices[i].p
        dst += 1
    }
    var faces = [Int32](repeating: 0, count: triangles.count * 3)
    for i in 0 ..< triangles.count {
        let t = triangles[i]
        for j in 0 ..< 3 { faces[i * 3 + j] = vertices[t.vertex(j)].tstart }
    }
    var verts = [Float](repeating: 0, count: dst * 3)
    for i in 0 ..< dst {
        verts[i * 3] = Float(vertices[i].p.x); verts[i * 3 + 1] = Float(vertices[i].p.y); verts[i * 3 + 2] = Float(vertices[i].p.z)
    }
    D3DMemory.footprintTrace("simplify: result built")
    return TriangleMesh(vertices: verts, faces: faces)
}

/// std::vector::resize: keeps existing values, new ones false.
@inline(__always) private func resize(_ a: inout [Bool], _ n: Int) {
    if a.count < n { a.append(contentsOf: repeatElement(false, count: n - a.count)) } else if a.count > n { a.removeLast(a.count - n) }
}

/// Upstream export_mesh: reduce to target_faces with pyfqmr when the mesh is larger.
public func exportMesh(_ mesh: TriangleMesh, targetFaces: Int? = 4_000_000) -> TriangleMesh {
    guard let targetFaces, mesh.faceCount > targetFaces else { return mesh }
    return simplifyMesh(mesh, targetCount: targetFaces)
}
