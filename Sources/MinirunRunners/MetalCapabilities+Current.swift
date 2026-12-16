import Foundation
import Metal
import MinirunKit

extension MetalCapabilities {
    /// Queries the system default Metal device for telemetry metadata.
    /// Returns `nil` when no Metal device is available.
    public static func current() -> MetalCapabilities? {
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        return from(device: device)
    }

    /// Reads telemetry metadata from an explicit `MTLDevice`.
    public static func from(device: any MTLDevice) -> MetalCapabilities {
        let arch = device.architecture.name
        return MetalCapabilities(
            gpuName: device.name,
            supportsApple9: device.supportsFamily(.apple9),
            supportsApple10: device.supportsFamily(.apple10),
            recommendedMaxWorkingSetBytes: UInt64(device.recommendedMaxWorkingSetSize),
            architectureName: arch.isEmpty ? nil : arch)
    }
}
