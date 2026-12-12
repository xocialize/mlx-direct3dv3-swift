// Port of upstream direct3d/utils/fill_holes.py (fill_holes_torch, _group_edges) and third_party/fill_holes
// (build_boundary_loops1, fill_hole_cuda1, the ear-clipping kernel), on the CPU. Same ordering throughout:
//   - edges are concatenated side by side ([0,1] of every face, then [1,2], then [2,0]); edge e belongs to face e % F;
//   - undirected keys min * V + max are grouped in ascending order (torch.unique); `first` is the lowest edge index;
//   - faces with two boundary edges, and the first face of every edge used more than twice, are dropped;
//   - boundary edges of faces with three boundary edges are skipped; the rest are reversed and walked into loops in
//     ascending start-vertex order (std::map), with the kernel's edge_stat alternation at branching vertices;
//   - each loop is ear-clipped by smallest interior angle (+10 when the diagonal already exists), and a loop that
//     has an edge or diagonal longer than max_edge_length, or cannot finish, contributes no triangles.

import Foundation

private struct EdgeGroups {
    var edges: [(Int32, Int32)]       // directed, side-major
    var unique: [Int]                 // sorted undirected keys
    var counts: [Int]
    var first: [Int]
}

private func groupEdges(_ faces: [Int32], _ nv: Int) -> EdgeGroups {
    let f = faces.count / 3
    var edges = [(Int32, Int32)](repeating: (0, 0), count: 3 * f)
    for i in 0 ..< f {
        let a = faces[i * 3], b = faces[i * 3 + 1], c = faces[i * 3 + 2]
        edges[i] = (a, b); edges[f + i] = (b, c); edges[2 * f + i] = (c, a)
    }
    let keyed = edges.enumerated().map { (e, uv) in (min(Int(uv.0), Int(uv.1)) * nv + max(Int(uv.0), Int(uv.1)), e) }
    let sorted = keyed.sorted { $0.0 != $1.0 ? $0.0 < $1.0 : $0.1 < $1.1 }
    var unique: [Int] = [], counts: [Int] = [], first: [Int] = []
    for (k, e) in sorted {
        if unique.last == k { counts[counts.count - 1] += 1 } else { unique.append(k); counts.append(1); first.append(e) }
    }
    return EdgeGroups(edges: edges, unique: unique, counts: counts, first: first)
}

/// Returns the faces after cleanup with the filled triangles appended (upstream's return value).
public func fillHoles(vertices: [Float], faces facesIn: [Int32], maxEdgeLength: Double?) -> [Int32] {
    guard !facesIn.isEmpty else { return facesIn }
    let nv = vertices.count / 3
    var faces = facesIn
    var g = groupEdges(faces, nv)
    var f = faces.count / 3
    var boundaryFaceCount: [Int: Int] = [:]
    for (i, c) in g.counts.enumerated() where c == 1 { boundaryFaceCount[g.first[i] % f, default: 0] += 1 }
    var keep = [Bool](repeating: true, count: f)
    for (face, number) in boundaryFaceCount where number == 2 { keep[face] = false }
    for (i, c) in g.counts.enumerated() where c > 2 { keep[g.first[i] % f] = false }
    if keep.contains(false) {
        var kept: [Int32] = []
        kept.reserveCapacity(faces.count)
        for i in 0 ..< f where keep[i] { kept += [faces[i * 3], faces[i * 3 + 1], faces[i * 3 + 2]] }
        faces = kept
        if faces.isEmpty { return faces }
        g = groupEdges(faces, nv)
        f = faces.count / 3
    }
    let boundary = g.first.enumerated().filter { g.counts[$0.offset] == 1 }.map(\.element)
    if boundary.isEmpty { return faces }
    var perFace: [Int: Int] = [:]
    for e in boundary { perFace[e % f, default: 0] += 1 }
    let boundaryEdges = boundary.filter { perFace[$0 % f]! < 3 }.map { (g.edges[$0].1, g.edges[$0].0) }
    if boundaryEdges.isEmpty { return faces }
    let edgeKeys = g.unique.map { k -> Int64 in
        let u = Int32(k / nv), v = Int32(k % nv)
        return (Int64(min(u, v)) << 32) | Int64(max(u, v))
    }.sorted()
    let loops = buildBoundaryLoops(boundaryEdges)
    if loops.isEmpty { return faces }
    let filled = triangulateLoops(loops, vertices: vertices, edgeKeys: edgeKeys, maxEdgeLength: maxEdgeLength ?? .infinity)
    return faces + filled
}

/// build_boundary_loops1, literally.
func buildBoundaryLoops(_ boundaryEdges: [(Int32, Int32)]) -> [[Int32]] {
    var edgeMap: [Int32: [Int32]] = [:]
    var edgeStat: [Int32: Int] = [:]
    for (v0, v1) in boundaryEdges {
        edgeMap[v0, default: []].append(v1)
        edgeStat[v0] = 0
        edgeStat[v1] = 0
    }
    var visited = Set<Int32>()
    var loops: [[Int32]] = []
    for start in edgeMap.keys.sorted() {
        if visited.contains(start) { continue }
        var loop: [Int32] = [start]
        var tempVisited: Set<Int32> = [start]
        var curr = start
        var prev: Int32 = -1
        visited.insert(curr)
        var nextV: Int32 = -1
        while true {
            let neighbors = edgeMap[curr] ?? []
            if neighbors.isEmpty { break }
            if neighbors.count == 1 || prev == -1 {
                nextV = neighbors[0]
            } else {
                nextV = neighbors[(edgeStat[curr] ?? 0) % 2]
            }
            if nextV == -1 || tempVisited.contains(nextV) { break }
            loop.append(nextV)
            tempVisited.insert(nextV)
            prev = curr
            curr = nextV
        }
        if nextV != loop[0] {
            edgeStat[nextV, default: 0] += 1
            continue
        }
        if loop.count >= 3 {
            for v in loop { edgeStat[v, default: 0] += 1; visited.insert(v) }
            loops.append(loop)
        }
    }
    return loops
}

private func triangulateLoops(_ loops: [[Int32]], vertices: [Float], edgeKeys: [Int64], maxEdgeLength: Double) -> [Int32] {
    let limited = maxEdgeLength.isFinite
    let limitSq = maxEdgeLength * maxEdgeLength
    func p(_ i: Int32) -> SIMD3<Float> {
        let k = Int(i) * 3
        return SIMD3(vertices[k], vertices[k + 1], vertices[k + 2])
    }
    func within(_ a: Int32, _ b: Int32) -> Bool {
        let pa = p(a), pb = p(b)
        let dx = Double(pa.x) - Double(pb.x), dy = Double(pa.y) - Double(pb.y), dz = Double(pa.z) - Double(pb.z)
        return dx * dx + dy * dy + dz * dz <= limitSq
    }
    func edgeExists(_ u: Int32, _ v: Int32) -> Bool {
        let key = (Int64(min(u, v)) << 32) | Int64(max(u, v))
        var lo = 0, hi = edgeKeys.count - 1
        while lo <= hi {
            let mid = lo + (hi - lo) / 2
            if edgeKeys[mid] == key { return true } else if edgeKeys[mid] < key { lo = mid + 1 } else { hi = mid - 1 }
        }
        return false
    }
    func angleScore(_ prev: SIMD3<Float>, _ curr: SIMD3<Float>, _ next: SIMD3<Float>, _ normal: SIMD3<Float>) -> Float {
        let v1 = curr - prev, v2 = next - curr
        let len1 = (v1.x * v1.x + v1.y * v1.y + v1.z * v1.z).squareRoot() + 1e-8
        let len2 = (v2.x * v2.x + v2.y * v2.y + v2.z * v2.z).squareRoot() + 1e-8
        var d = -(v1.x * v2.x + v1.y * v2.y + v1.z * v2.z) / (len1 * len2)
        d = max(-1, min(1, d))
        var theta = acosf(d)
        let cross = SIMD3(v1.y * v2.z - v1.z * v2.y, v1.z * v2.x - v1.x * v2.z, v1.x * v2.y - v1.y * v2.x)
        if cross.x * normal.x + cross.y * normal.y + cross.z * normal.z < 0 {
            theta = Float(2.0 * Double.pi - Double(theta))
        }
        return theta
    }
    var out: [Int32] = []
    for loopIn in loops {
        var loop = loopIn
        let len = loop.count
        if limited && (0 ..< len).contains(where: { !within(loop[$0], loop[($0 + 1) % len]) }) { continue }
        var normal = SIMD3<Float>(0, 0, 0)
        for i in 0 ..< len {
            let v0 = p(loop[i]), v1 = p(loop[(i + 1) % len])
            normal += SIMD3(v0.y * v1.z - v0.z * v1.y, v0.z * v1.x - v0.x * v1.z, v0.x * v1.y - v0.y * v1.x)
        }
        let nl = (normal.x * normal.x + normal.y * normal.y + normal.z * normal.z).squareRoot() + 1e-12
        normal /= nl
        var tris: [Int32] = []
        var remain = len
        var completed = true
        while remain > 2 {
            var minAngle: Float = 1e9
            var minIdx = -1
            for i in 0 ..< remain {
                let ip = loop[(i - 1 + remain) % remain], ic = loop[i], inx = loop[(i + 1) % remain]
                if limited && !within(ip, inx) { continue }
                var angle = angleScore(p(ip), p(ic), p(inx), normal)
                if edgeExists(ip, inx) { angle += 10 }
                if angle < minAngle { minAngle = angle; minIdx = i }
            }
            if minIdx < 0 { completed = false; break }
            tris += [loop[(minIdx - 1 + remain) % remain], loop[minIdx], loop[(minIdx + 1) % remain]]
            loop.remove(at: minIdx)
            remain -= 1
        }
        if completed { out += tris }
    }
    return out
}
