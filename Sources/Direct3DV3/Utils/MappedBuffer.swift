// A growable buffer of trivial (POD) elements in anonymous mmap memory instead of malloc.
//
// Why: the mesh export frees multi-GB working arrays (the simplifier's vertices, triangles and refs on a ~54M-face
// mesh). Freed through malloc, libmalloc keeps those blocks in its large-allocation cache: resident, dirty, counted in
// phys_footprint and by the engine governor, and released by no public call (malloc_zone_pressure_relief frees
// nothing). After a run the host sat at 13–20 GB of freed memory (AB-T-0756 follow-up 1, AB-L-0422). munmap returns
// the pages to the kernel at once, whatever the host's launch environment.
//
// Semantics follow the subset of Array the simplifier uses: indexed get/set in place, append with doubling growth,
// removeLast keeping capacity, and a refill that reuses capacity. Reference type: copies share storage.

import Darwin

final class MappedBuffer<Element> {
    private(set) var count = 0
    private(set) var capacity: Int
    private var base: UnsafeMutablePointer<Element>
    private var mappedBytes: Int

    init(capacity: Int) {
        precondition(_isPOD(Element.self), "MappedBuffer holds trivial types only (no retain/release, memcpy-safe)")
        self.capacity = max(capacity, 1)
        (base, mappedBytes) = Self.map(self.capacity)
    }

    /// `count` elements, element `i` = `make(i)`.
    convenience init(count: Int, _ make: (Int) -> Element) {
        self.init(capacity: count)
        for i in 0 ..< count { (base + i).initialize(to: make(i)) }
        self.count = count
    }

    /// `count` copies of `value`.
    convenience init(count: Int, repeating value: Element) {
        self.init(capacity: count)
        refill(count: count, repeating: value)
    }

    deinit { munmap(base, mappedBytes) }

    var isEmpty: Bool { count == 0 }
    var last: Element? { count > 0 ? base[count - 1] : nil }

    @inline(__always) func withUnsafeMutableBufferPointer<R>(_ body: (UnsafeMutableBufferPointer<Element>) throws -> R) rethrows -> R {
        try body(UnsafeMutableBufferPointer(start: base, count: count))
    }

    /// A Swift array copy, for results that leave the package (TriangleMesh fields).
    func toArray() -> [Element] { Array(UnsafeBufferPointer(start: base, count: count)) }

    // _read/_modify rather than unsafeAddress/unsafeMutableAddress: the addressors crash Swift 6.4.2's CopyPropagation
    // ("leaked owned value") when the buffer is captured by the simplifier's nested functions.
    @inline(__always) subscript(i: Int) -> Element {
        _read {
            precondition(i >= 0 && i < count, "MappedBuffer index out of range")
            yield base[i]
        }
        _modify {
            precondition(i >= 0 && i < count, "MappedBuffer index out of range")
            yield &base[i]
        }
    }

    @inline(__always) func append(_ element: Element) {
        if count == capacity { reallocate(capacity * 2, keeping: count) }
        (base + count).initialize(to: element)
        count += 1
    }

    /// Array.removeLast(_:): drops the last `k` elements and keeps the capacity.
    func removeLast(_ k: Int) {
        precondition(k >= 0 && k <= count, "MappedBuffer removeLast out of range")
        count -= k
    }

    /// `self = Array(repeating: value, count: n)`, reusing the mapping when it is large enough.
    func refill(count n: Int, repeating value: Element) {
        if n > capacity { reallocate(n, keeping: 0) }
        base.update(repeating: value, count: n)
        count = n
    }

    private func reallocate(_ newCapacity: Int, keeping keep: Int) {
        let (newBase, newBytes) = Self.map(newCapacity)
        if keep > 0 { newBase.update(from: base, count: keep) }
        munmap(base, mappedBytes)
        base = newBase
        mappedBytes = newBytes
        capacity = newCapacity
    }

    private static func map(_ n: Int) -> (UnsafeMutablePointer<Element>, Int) {
        let bytes = max(n * MemoryLayout<Element>.stride, 1)
        guard let p = mmap(nil, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0), p != MAP_FAILED else {
            fatalError("MappedBuffer: mmap of \(bytes) bytes failed (errno \(errno))")
        }
        return (p.bindMemory(to: Element.self, capacity: n), bytes)
    }
}
