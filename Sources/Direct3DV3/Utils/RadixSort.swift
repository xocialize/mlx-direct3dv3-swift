// Stable LSD radix sort of (key, value) records in mmap memory, scratch included.
//
// Why not Array.sort: the mesh steps sort up to ~160M records, and the standard library's merge sort takes a
// scratch buffer of half the input from malloc, which then stays in libmalloc's large cache after the run
// (AB-T-0756 follow-up 1). This sort keeps both buffers in mmap memory. Stable, so records with equal keys keep their
// input order: sorting (key, index) records in index order gives the (key, index) lexicographic order.

struct KeyedRecord {
    var key: UInt64
    var value: UInt64
}

/// Sorts `records` by `key`, stably, in place.
func radixSortByKey(_ records: MappedBuffer<KeyedRecord>) {
    let n = records.count
    guard n > 1 else { return }
    var maxKey: UInt64 = 0
    records.withUnsafeMutableBufferPointer { for r in $0 { maxKey = max(maxKey, r.key) } }
    let bits = max(1, 64 - maxKey.leadingZeroBitCount)
    let passes = (bits + 15) / 16
    let digitBits = (bits + passes - 1) / passes          // balanced digits, at most 16 bits
    let buckets = 1 << digitBits
    let mask = UInt64(buckets - 1)
    let scratch = MappedBuffer<KeyedRecord>(count: n, repeating: KeyedRecord(key: 0, value: 0))
    let counts = UnsafeMutablePointer<Int>.allocate(capacity: buckets)   // ≤ 512 KB: small, not a large block
    defer { counts.deallocate() }
    records.withUnsafeMutableBufferPointer { a in
        scratch.withUnsafeMutableBufferPointer { b in
            var src = a.baseAddress!, dst = b.baseAddress!
            for pass in 0 ..< passes {
                let shift = UInt64(pass * digitBits)
                counts.initialize(repeating: 0, count: buckets)
                for i in 0 ..< n { counts[Int((src[i].key >> shift) & mask)] += 1 }
                var sum = 0
                for d in 0 ..< buckets { let c = counts[d]; counts[d] = sum; sum += c }
                for i in 0 ..< n {
                    let d = Int((src[i].key >> shift) & mask)
                    dst[counts[d]] = src[i]
                    counts[d] += 1
                }
                swap(&src, &dst)
            }
            if src != a.baseAddress! { a.baseAddress!.update(from: src, count: n) }
        }
    }
}
