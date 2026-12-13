// Port of upstream direct3d/utils/mesh.py (load_coarse; export_mesh lives in Simplify.swift with the pyfqmr port).
// load_coarse is trimesh.load(path, force="mesh", process=False): every triangle primitive of the default scene, node
// transforms applied, concatenated, no vertex merging. Only GLB is read here (the TRELLIS.2 and Pixal3D output).

import Foundation
import simd

public enum MeshIOError: Error, CustomStringConvertible {
    case notGLB, badChunk(String), unsupported(String), empty
    public var description: String {
        switch self {
        case .notGLB: return "not a binary glTF (GLB) file"
        case let .badChunk(s): return "malformed GLB: \(s)"
        case let .unsupported(s): return "unsupported GLB content: \(s)"
        case .empty: return "the coarse mesh must contain triangles"
        }
    }
}

private func u32(_ d: Data, _ o: Int) -> Int {
    Int(d[o]) | Int(d[o + 1]) << 8 | Int(d[o + 2]) << 16 | Int(d[o + 3]) << 24
}

public func loadCoarse(_ url: URL) throws -> TriangleMesh {
    try loadCoarse(data: try Data(contentsOf: url))
}

/// Positions and triangles of every mesh node of a GLB (node transforms applied), as one triangle soup.
/// The bytes come from a caller (an engine request), so every offset, index and count is checked: malformed
/// input throws `MeshIOError`, it never traps.
public func loadCoarse(data raw: Data) throws -> TriangleMesh {
    let data = Data(raw)   // rebase a slice to index 0
    guard data.count >= 20, u32(data, 0) == 0x4654_6C67 else { throw MeshIOError.notGLB }
    var off = 12
    var json: [String: Any] = [:]
    var bin = Data()
    while off + 8 <= data.count {
        let len = u32(data, off), type = u32(data, off + 4)
        guard len <= data.count - off - 8 else { throw MeshIOError.badChunk("chunk length \(len) runs past the file") }
        let body = data.subdata(in: (off + 8) ..< (off + 8 + len))
        if type == 0x4E4F_534A {
            guard let j = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] else {
                throw MeshIOError.badChunk("JSON chunk")
            }
            json = j
        }
        if type == 0x004E_4942 { bin = body }
        off += 8 + len
    }
    let accessors = json["accessors"] as? [[String: Any]] ?? []
    let views = json["bufferViews"] as? [[String: Any]] ?? []
    let meshes = json["meshes"] as? [[String: Any]] ?? []
    let nodes = json["nodes"] as? [[String: Any]] ?? []

    func accessor(_ i: Int) throws -> (count: Int, comps: Int, read: (Int, Int) -> Double) {
        guard accessors.indices.contains(i) else { throw MeshIOError.badChunk("accessor \(i) out of range") }
        let a = accessors[i]
        guard let vi = a["bufferView"] as? Int else { throw MeshIOError.unsupported("sparse accessor") }
        guard views.indices.contains(vi) else { throw MeshIOError.badChunk("bufferView \(vi) out of range") }
        let v = views[vi]
        guard let count = a["count"] as? Int, count >= 0,
              let type = a["type"] as? String, let comps = ["SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4][type],
              let ct = a["componentType"] as? Int, let size = [5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4][ct]
        else { throw MeshIOError.badChunk("accessor \(i) count, type or componentType") }
        if a["normalized"] as? Bool == true { throw MeshIOError.unsupported("normalized accessor") }
        let viewOffset = v["byteOffset"] as? Int ?? 0, accOffset = a["byteOffset"] as? Int ?? 0
        let stride = v["byteStride"] as? Int ?? comps * size
        guard viewOffset >= 0, accOffset >= 0, stride >= comps * size, stride <= 252 else {
            throw MeshIOError.badChunk("accessor \(i) offsets or stride")
        }
        let base = viewOffset + accOffset
        // The last element's last component must lie inside the binary chunk (overflow-checked).
        if count > 0 {
            let (span, o1) = (count - 1).multipliedReportingOverflow(by: stride)
            let (end, o2) = base.addingReportingOverflow(span)
            guard !o1, !o2, end <= bin.count - comps * size else { throw MeshIOError.badChunk("accessor \(i) runs past the binary chunk") }
        }
        let b = bin
        return (count, comps, { e, c in
            let o = base + e * stride + c * size
            return b.withUnsafeBytes { p -> Double in
                switch ct {
                case 5126: return Double(p.loadUnaligned(fromByteOffset: o, as: Float.self))
                case 5125: return Double(p.loadUnaligned(fromByteOffset: o, as: UInt32.self))
                case 5123: return Double(p.loadUnaligned(fromByteOffset: o, as: UInt16.self))
                case 5121: return Double(p.loadUnaligned(fromByteOffset: o, as: UInt8.self))
                case 5122: return Double(p.loadUnaligned(fromByteOffset: o, as: Int16.self))
                default: return Double(p.loadUnaligned(fromByteOffset: o, as: Int8.self))
                }
            }
        })
    }

    func local(_ n: [String: Any]) throws -> simd_double4x4 {
        if let m = n["matrix"] as? [Double] {
            guard m.count == 16 else { throw MeshIOError.badChunk("node matrix") }
            return simd_double4x4(columns: (SIMD4(m[0], m[1], m[2], m[3]), SIMD4(m[4], m[5], m[6], m[7]),
                                            SIMD4(m[8], m[9], m[10], m[11]), SIMD4(m[12], m[13], m[14], m[15])))
        }
        let t = n["translation"] as? [Double] ?? [0, 0, 0]
        let r = n["rotation"] as? [Double] ?? [0, 0, 0, 1]
        let s = n["scale"] as? [Double] ?? [1, 1, 1]
        guard t.count == 3, r.count == 4, s.count == 3 else { throw MeshIOError.badChunk("node transform") }
        let q = simd_quatd(ix: r[0], iy: r[1], iz: r[2], r: r[3])
        var m = simd_double4x4(q)
        m.columns.0 *= s[0]; m.columns.1 *= s[1]; m.columns.2 *= s[2]
        m.columns.3 = SIMD4(t[0], t[1], t[2], 1)
        return m
    }

    var vertices: [Float] = [], faces: [Int32] = []
    func emit(mesh mi: Int, _ world: simd_double4x4) throws {
        guard meshes.indices.contains(mi) else { throw MeshIOError.badChunk("mesh \(mi) out of range") }
        for prim in meshes[mi]["primitives"] as? [[String: Any]] ?? [] {
            if (prim["mode"] as? Int ?? 4) != 4 { continue }
            guard let pi = (prim["attributes"] as? [String: Any])?["POSITION"] as? Int else { continue }
            let pos = try accessor(pi)
            guard pos.comps >= 3 else { throw MeshIOError.badChunk("POSITION is not VEC3") }
            guard vertices.count / 3 + pos.count <= Int(Int32.max) else { throw MeshIOError.unsupported("too many vertices") }
            let start = Int32(vertices.count / 3)
            vertices.reserveCapacity(vertices.count + pos.count * 3)
            for e in 0 ..< pos.count {
                let p = world * SIMD4(pos.read(e, 0), pos.read(e, 1), pos.read(e, 2), 1)
                vertices += [Float(p.x), Float(p.y), Float(p.z)]
            }
            if let ii = prim["indices"] as? Int {
                let idx = try accessor(ii)
                for e in 0 ..< (idx.count / 3) * 3 {
                    let k = idx.read(e, 0)
                    guard k >= 0, k < Double(pos.count) else { throw MeshIOError.badChunk("index \(Int(k)) past \(pos.count) vertices") }
                    faces.append(start + Int32(k))
                }
            } else {
                for e in 0 ..< (pos.count / 3) * 3 { faces.append(start + Int32(e)) }
            }
        }
    }
    var onPath = Set<Int>()   // a node graph with a cycle is malformed; without this it would recurse forever
    func walk(_ ni: Int, _ parent: simd_double4x4) throws {
        guard nodes.indices.contains(ni) else { throw MeshIOError.badChunk("node \(ni) out of range") }
        guard onPath.insert(ni).inserted, onPath.count <= 256 else { throw MeshIOError.badChunk("node graph has a cycle or is too deep") }
        defer { onPath.remove(ni) }
        let n = nodes[ni]
        let world = parent * (try local(n))
        if let mi = n["mesh"] as? Int { try emit(mesh: mi, world) }
        for c in n["children"] as? [Int] ?? [] { try walk(c, world) }
    }
    let scenes = json["scenes"] as? [[String: Any]] ?? []
    if !scenes.isEmpty {
        let si = json["scene"] as? Int ?? 0
        guard scenes.indices.contains(si) else { throw MeshIOError.badChunk("scene \(si) out of range") }
        for root in scenes[si]["nodes"] as? [Int] ?? [] { try walk(root, matrix_identity_double4x4) }
    } else {
        for mi in 0 ..< meshes.count { try emit(mesh: mi, matrix_identity_double4x4) }
    }
    guard !faces.isEmpty, !vertices.isEmpty, vertices.allSatisfy(\.isFinite) else { throw MeshIOError.empty }
    return TriangleMesh(vertices: vertices, faces: faces)
}

/// Writes positions + uint32 indices as a single-primitive GLB.
public func writeGLB(_ mesh: TriangleMesh, to url: URL) throws {
    try glbData(mesh).write(to: url)
}

/// Positions + uint32 indices as single-primitive GLB bytes.
public func glbData(_ mesh: TriangleMesh) -> Data {
    var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
    for v in 0 ..< mesh.vertexCount {
        let p = SIMD3(mesh.vertices[v * 3], mesh.vertices[v * 3 + 1], mesh.vertices[v * 3 + 2])
        lo = pointwiseMin(lo, p); hi = pointwiseMax(hi, p)
    }
    let posBytes = mesh.vertices.count * 4, idxBytes = mesh.faces.count * 4
    let json: [String: Any] = [
        "asset": ["version": "2.0", "generator": "mlx-direct3dv3-swift"],
        "scene": 0, "scenes": [["nodes": [0]]], "nodes": [["mesh": 0]],
        "meshes": [["primitives": [["attributes": ["POSITION": 0], "indices": 1, "mode": 4]]]],
        "buffers": [["byteLength": posBytes + idxBytes]],
        "bufferViews": [["buffer": 0, "byteOffset": 0, "byteLength": posBytes, "target": 34962],
                        ["buffer": 0, "byteOffset": posBytes, "byteLength": idxBytes, "target": 34963]],
        "accessors": [["bufferView": 0, "componentType": 5126, "count": mesh.vertexCount, "type": "VEC3",
                       "min": [lo.x, lo.y, lo.z], "max": [hi.x, hi.y, hi.z]],
                      ["bufferView": 1, "componentType": 5125, "count": mesh.faces.count, "type": "SCALAR"]],
    ]
    var j = (try? JSONSerialization.data(withJSONObject: json)) ?? Data()
    while j.count % 4 != 0 { j.append(0x20) }
    var out = Data()
    func put(_ v: Int) { withUnsafeBytes(of: UInt32(v).littleEndian) { out.append(contentsOf: $0) } }
    put(0x4654_6C67); put(2); put(12 + 8 + j.count + 8 + posBytes + idxBytes)
    put(j.count); put(0x4E4F_534A); out.append(j)
    put(posBytes + idxBytes); put(0x004E_4942)
    mesh.vertices.withUnsafeBytes { out.append(contentsOf: $0) }
    mesh.faces.withUnsafeBytes { out.append(contentsOf: $0) }
    return out
}

/// Vertex-based F-score and Chamfer between two dense meshes (marching-cubes vertices sample the surface at the
/// voxel pitch, so vertex distances approximate surface distances to within half a voxel).
public func meshAgreement(_ a: TriangleMesh, _ b: TriangleMesh, tau: Float) -> (precision: Double, recall: Double, fscore: Double, chamfer: Double) {
    func nearest(from p: [Float], to q: [Float]) -> (within: Int, sum: Double) {
        let cell = tau
        var grid: [SIMD3<Int32>: [Int32]] = [:]
        for i in 0 ..< q.count / 3 {
            let k = SIMD3(Int32(floor(q[i * 3] / cell)), Int32(floor(q[i * 3 + 1] / cell)), Int32(floor(q[i * 3 + 2] / cell)))
            grid[k, default: []].append(Int32(i))
        }
        var within = 0, sum = 0.0
        for i in 0 ..< p.count / 3 {
            let x = SIMD3(p[i * 3], p[i * 3 + 1], p[i * 3 + 2])
            let k = SIMD3(Int32(floor(x.x / cell)), Int32(floor(x.y / cell)), Int32(floor(x.z / cell)))
            var best = Float.infinity
            for dx in -1 ... 1 { for dy in -1 ... 1 { for dz in -1 ... 1 {
                for j in grid[k &+ SIMD3(Int32(dx), Int32(dy), Int32(dz))] ?? [] {
                    let y = SIMD3(q[Int(j) * 3], q[Int(j) * 3 + 1], q[Int(j) * 3 + 2])
                    best = min(best, simd_distance(x, y))
                }
            } } }
            if best <= tau { within += 1 }
            sum += Double(min(best, tau))           // distances beyond tau are capped at tau
        }
        return (within, sum)
    }
    let ab = nearest(from: a.vertices, to: b.vertices), ba = nearest(from: b.vertices, to: a.vertices)
    let p = Double(ab.within) / Double(a.vertexCount), r = Double(ba.within) / Double(b.vertexCount)
    let f = p + r > 0 ? 2 * p * r / (p + r) : 0
    return (p, r, f, ab.sum / Double(a.vertexCount) + ba.sum / Double(b.vertexCount))
}
