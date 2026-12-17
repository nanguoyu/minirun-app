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
    let pointer: UnsafeMutableRawPointer
    /// Bytes held, a whole number of pages.
    let length: Int
    let buffer: MTLBuffer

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
        self.buffer = buffer
    }

    deinit { free(pointer) }

    /// The leading `shape` of the storage as an MLX array, without a copy:
    /// MLX adopts the whole page run and the view is a slice of it. The array
    /// keeps the storage alive.
    func view(_ shape: [Int], dtype: DType) -> MLXArray {
        let whole = MLXArray(
            rawPointer: pointer, [length / dtype.size], dtype: dtype,
            finalizer: { withExtendedLifetime(self) {} })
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
