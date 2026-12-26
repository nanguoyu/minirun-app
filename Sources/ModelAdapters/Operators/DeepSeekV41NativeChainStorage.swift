import Foundation
import MLX
import Metal

/// Page-aligned memory that a Metal buffer and MLX views share.
///
/// The layer chain (``DeepSeekV41NativeChain``) keeps a decode's caches here.
/// The generation state carries MLX views of the same bytes, so a snapshot,
/// a later block or a pass left to MLX reads what the chain wrote without a
/// copy, and the chain sees whether the state still holds its views.
final class DeepSeekV41NativeChainStorage: @unchecked Sendable {
    /// Explicitly reference-counted owner of the `posix_memalign` allocation
    /// shared by this storage and every zero-copy `MLXArray` created by
    /// ``view(_:dtype:)``.
    ///
    /// Uses an explicit thread-safe refcount rather than relying on Swift
    /// closure-capture `deinit`, because `mlx-swift 0.31.4`'s `MLXArray(rawPointer:)`
    /// finalizer trampoline runs the closure body without releasing the closure
    /// box. Calling ``release()`` inside each `finalizer` closure and in
    /// ``DeepSeekV41NativeChainStorage/deinit`` (strictly after destroying
    /// `_buffer`) guarantees `MTLBuffer(bytesNoCopy: deallocator: nil)` never
    /// outlives `pointer` and `free(pointer)` runs promptly once both storage
    /// and every view are gone.
    private final class Backing: @unchecked Sendable {
        let pointer: UnsafeMutableRawPointer
        private let lock = NSLock()
        private var holds: Int
        private var freed = false

        init(pointer: UnsafeMutableRawPointer) {
            self.pointer = pointer
            self.holds = 1
        }

        var isFreed: Bool { lock.withLock { freed } }

        func retain() {
            lock.lock()
            precondition(holds > 0 && !freed, "DeepSeekV41NativeChainStorage.Backing retained after free")
            holds += 1
            lock.unlock()
        }

        func release() {
            let shouldFree: Bool = lock.withLock {
                guard holds > 0 else { return false }
                holds -= 1
                guard holds == 0, !freed else { return false }
                freed = true
                return true
            }
            if shouldFree {
                free(pointer)
            }
        }

        deinit {
            let shouldFree: Bool = lock.withLock {
                guard !freed else { return false }
                freed = true
                return true
            }
            if shouldFree {
                free(pointer)
            }
        }
    }

    let pointer: UnsafeMutableRawPointer
    /// Bytes held, a whole number of pages.
    let length: Int
    private let backing: Backing
    /// Owned `bytesNoCopy` Metal buffer; cleared in `deinit` strictly before
    /// `backing.release()` so the Metal buffer never outlives `pointer`.
    private var _buffer: MTLBuffer?

    var buffer: MTLBuffer { _buffer! }

    /// Whether the underlying `posix_memalign` allocation has been freed (for tests).
    internal var backingIsFreed: () -> Bool {
        let backing = self.backing
        return { backing.isFreed }
    }

    /// Page-aligned allocation size matching ``init(device:bytes:label:)``.
    static func allocatedBytes(for bytes: Int) -> Int {
        let page = Int(getpagesize())
        return Swift.max(page, (bytes + page - 1) / page * page)
    }

    init(device: MTLDevice, bytes: Int, label: String) throws {
        let page = Int(getpagesize())
        let length = Self.allocatedBytes(for: bytes)
        var raw: UnsafeMutableRawPointer?
        guard posix_memalign(&raw, page, length) == 0, let raw else {
            throw NativeMetalRuntimeError.allocation(label, length)
        }
        memset(raw, 0, length)
        guard
            let buffer = device.makeBuffer(
                bytesNoCopy: raw, length: length, options: .storageModeShared, deallocator: nil)
        else {
            free(raw)
            throw NativeMetalRuntimeError.allocation(label, length)
        }
        buffer.label = label
        self.pointer = raw
        self.length = length
        self.backing = Backing(pointer: raw)
        self._buffer = buffer
    }

    deinit {
        // Destroy the `bytesNoCopy` Metal buffer strictly before releasing our
        // hold on `backing` so `MTLBuffer` never outlives `free(pointer)`.
        _buffer = nil
        backing.release()
    }

    /// The leading `shape` of the storage as an MLX array, without a copy:
    /// MLX adopts the whole page run and the view is a slice of it. The array
    /// retains the backing allocation until its finalizer runs.
    func view(_ shape: [Int], dtype: DType) -> MLXArray {
        let backing = self.backing
        backing.retain()
        let whole = MLXArray(
            rawPointer: pointer, [length / dtype.size], dtype: dtype,
            finalizer: { backing.release() })
        let count = shape.reduce(1, *)
        return whole[0..<count].reshaped(shape)
    }

    /// Copies `array`'s bytes to `offset`.
    func copy(from array: MLXArray, offset: Int = 0) throws {
        let data = array.asData(access: .copy).data
        guard offset + data.count <= length else {
            throw NativeMetalRuntimeError.wrap(
                "a \(data.count)-byte cache does not fit \(length - offset) bytes of storage")
        }
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress, raw.count > 0 else { return }
            (pointer + offset).copyMemory(from: base, byteCount: raw.count)
        }
    }

    func fill(_ value: Float, count: Int) {
        let floats = pointer.bindMemory(to: Float.self, capacity: count)
        for index in 0..<count { floats[index] = value }
    }
}
