import Darwin
import Foundation

/// Bounded O(1) fixed-block-size LRU cache (external lock required).
/// The blocks live in one anonymous mapping and the index is reserved up front,
/// so the cache never allocates after `init` and holds no more than
/// ``allocatedBytes(capacity:blockBytes:)``. `malloc` cannot promise that: it
/// takes 5 KiB for a 4 KiB array and may hand out a slab a page too large.
final class ByteBlockLRUCache<Key: Hashable> {
    private struct Node {
        var key: Key
        var prev: Int
        var next: Int
    }

    let capacity: Int
    let blockBytes: Int
    private let slab: UnsafeMutableRawPointer?
    private var nodes: [Node] = []
    private var indexByKey: [Key: Int] = [:]
    private var head: Int = -1
    private var tail: Int = -1

    var count: Int { nodes.count }
    var residentBytes: Int { nodes.count * blockBytes }

    init(capacity: Int, blockBytes: Int) {
        var mapped: UnsafeMutableRawPointer?
        if capacity > 0, blockBytes > 0 {
            mapped = mmap(
                nil, Self.slabBytes(capacity: capacity, blockBytes: blockBytes),
                PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0)
            if mapped == MAP_FAILED { mapped = nil }
        }
        // Without a slab the cache is off and every lookup misses.
        self.slab = mapped
        self.capacity = mapped == nil ? 0 : capacity
        self.blockBytes = mapped == nil ? 0 : blockBytes
        if mapped != nil {
            nodes.reserveCapacity(capacity)
            indexByKey.reserveCapacity(capacity)
        }
    }

    deinit {
        if let slab {
            munmap(slab, Self.slabBytes(capacity: capacity, blockBytes: blockBytes))
        }
    }

    /// Bytes a cache of this shape allocates: whole pages for the slab, and the
    /// index as the allocator rounds it.
    static func allocatedBytes(capacity: Int, blockBytes: Int) -> Int {
        guard capacity > 0, blockBytes > 0 else { return 0 }
        return slabBytes(capacity: capacity, blockBytes: blockBytes)
            + malloc_good_size(arrayHeaderBytes + capacity * MemoryLayout<Node>.stride)
            + indexBytes(entries: capacity)
    }

    /// Bytes this instance holds now: the mapping, the node array as measured,
    /// and the dictionary from its live capacity.
    var measuredAllocatedBytes: Int {
        guard slab != nil else { return 0 }
        let nodeBytes = nodes.withUnsafeBufferPointer { (buffer: UnsafeBufferPointer<Node>) -> Int in
            guard let base = buffer.baseAddress else { return 0 }
            return malloc_size(UnsafeRawPointer(base) - Self.arrayHeaderBytes)
        }
        return Self.slabBytes(capacity: capacity, blockBytes: blockBytes)
            + nodeBytes + Self.indexBytes(entries: indexByKey.capacity)
    }

    private static var pageBytes: Int { Int(getpagesize()) }
    private static var arrayHeaderBytes: Int { 32 }

    private static func slabBytes(capacity: Int, blockBytes: Int) -> Int {
        (capacity * blockBytes + pageBytes - 1) / pageBytes * pageBytes
    }

    /// A Swift dictionary holds a power-of-two bucket count at a load of at
    /// most 3/4, one occupancy bit per bucket, and a header under 128 bytes.
    private static func indexBytes(entries: Int) -> Int {
        var buckets = 1
        while buckets * 3 < entries * 4 { buckets *= 2 }
        let bucketBytes = MemoryLayout<Key>.stride + MemoryLayout<Int>.stride
        return malloc_good_size(128 + buckets / 8 + buckets * bucketBytes)
    }

    func copyIfHit(key: Key, into dst: UnsafeMutableRawPointer) -> Bool {
        guard let slab, let idx = indexByKey[key] else { return false }
        moveToHead(idx)
        memcpy(dst, slab + idx * blockBytes, blockBytes)
        return true
    }

    func insert(key: Key, from src: UnsafeRawPointer) {
        guard let slab else { return }
        let idx: Int
        if let existing = indexByKey[key] {
            idx = existing
            moveToHead(idx)
        } else if nodes.count < capacity {
            idx = nodes.count
            nodes.append(Node(key: key, prev: -1, next: head))
            if head >= 0 {
                nodes[head].prev = idx
            } else {
                tail = idx
            }
            head = idx
            indexByKey[key] = idx
        } else {
            // Evict the least recently used entry and reuse its block.
            idx = tail
            indexByKey.removeValue(forKey: nodes[idx].key)
            nodes[idx].key = key
            indexByKey[key] = idx
            moveToHead(idx)
        }
        memcpy(slab + idx * blockBytes, src, blockBytes)
    }

    private func moveToHead(_ idx: Int) {
        guard idx != head else { return }
        let p = nodes[idx].prev
        let n = nodes[idx].next
        if p >= 0 { nodes[p].next = n }
        if n >= 0 { nodes[n].prev = p }
        if idx == tail { tail = p }
        nodes[idx].prev = -1
        nodes[idx].next = head
        if head >= 0 {
            nodes[head].prev = idx
        } else {
            tail = idx
        }
        head = idx
    }
}
