import Foundation

/// What a resident Qwen4 model maps clean and read-only from its container
/// (``Qwen4CleanMapping``) instead of reading into memory of its own, by
/// class, when the container is on internal non-removable storage and
/// ``Qwen4ModelOptions/mapsCleanResidentTensors`` is on.
///
/// Computed from the manifest alone, by the rule and the groups the loader
/// uses (``Qwen4CleanMapping/stitchable(_:pageSize:)``,
/// ``Qwen4Model/mergeGroups(_:behaviour:)``), so a memory plan prices
/// exactly the bytes a model built from the container maps. The model
/// reports what it did map (``Qwen4Model/mappedResidentBytes``); a run holds
/// the two equal.
public struct Qwen4CleanMappingCensus: Codable, Equatable, Sendable {
    /// Every decoder layer's resident dense weights.
    public var layerDenseBytes: UInt64
    public var finalMixerBytes: UInt64
    public var headBytes: UInt64
    /// The MTP head's dense weights.
    public var mtpDenseBytes: UInt64

    public init(
        layerDenseBytes: UInt64 = 0, finalMixerBytes: UInt64 = 0, headBytes: UInt64 = 0,
        mtpDenseBytes: UInt64 = 0
    ) {
        self.layerDenseBytes = layerDenseBytes
        self.finalMixerBytes = finalMixerBytes
        self.headBytes = headBytes
        self.mtpDenseBytes = mtpDenseBytes
    }

    /// Nothing mapped: a container on removable or external storage, or a
    /// run with the mapping off.
    public static let none = Qwen4CleanMappingCensus()
}

extension Qwen4Model {
    /// What a model of `container` maps clean at each class, were it on
    /// internal non-removable storage: the caller decides whether it is.
    public static func cleanMappingCensus(
        container: Qwen4Container, pageSize: Int = Qwen4CleanMapping.pageSize
    ) throws -> Qwen4CleanMappingCensus {
        let manifest = container.manifest
        let config = container.config
        func whole(_ tensor: Qwen4Manifest.Tensor) -> Int {
            guard case .stream(_, let offset) = tensor.placement,
                Qwen4CleanMapping.stitchable(
                    [Qwen4CleanMapping.Segment(offset: offset, bytes: tensor.bytes)],
                    pageSize: pageSize)
            else { return 0 }
            return tensor.bytes
        }
        // One resident layer as ``loadLayer`` reads it: its merge groups, then
        // every other tensor alone.
        func layer(_ spec: Qwen4LayerSpec, names: [String]) throws -> Int {
            let prefix = spec.modulePrefix(config.layout)
            let allowed = Set(names)
            var merged = Set<String>()
            var bytes = 0
            for group in mergeGroups(spec, behaviour: container.behaviour) {
                let modules = group.map { prefix + $0 }
                guard container.canMergeAffineModules(modules, within: allowed) else { continue }
                bytes += try container.mergedAffineMappableBytes(modules, pageSize: pageSize)
                for module in modules {
                    let parts = try manifest.module(module)
                    merged.formUnion([parts.weight.name, parts.scales.name, parts.biases.name])
                }
            }
            for name in names where !merged.contains(name) {
                bytes += whole(try manifest.tensor(name))
            }
            return bytes
        }

        var census = Qwen4CleanMappingCensus()
        var dense = 0
        for spec in config.layerPlan(includingMTP: false).layers {
            let names = manifest.streamTensors(unit: Qwen4Manifest.layerUnit(spec.index))
                .filter { $0.family == "layer_dense" && !isUnreadConstant($0) }.map(\.name)
            dense += try layer(spec, names: names)
        }
        census.layerDenseBytes = UInt64(dense)
        census.finalMixerBytes = UInt64(
            manifest.streamTensors(unit: "global00").filter { $0.family == "final_mixer" }
                .reduce(0) { $0 + whole($1) })
        census.headBytes = UInt64(try container.pinnedHeadMappableBytes(pageSize: pageSize))
        if let unit = container.mtpExpertUnits.first {
            let names = manifest.streamTensors(unit: unit).filter { $0.family == "mtp_dense" }
            let spec = Qwen4LayerSpec(index: 0, kind: .sparseAttention, hasPLE: false, isMTP: true)
            let layerPrefix = spec.modulePrefix(config.layout)
            let layerNames = names.map(\.name).filter { $0.hasPrefix(layerPrefix) }
            let others = names.filter { !$0.name.hasPrefix(layerPrefix) }.reduce(0) { $0 + whole($1) }
            census.mtpDenseBytes = UInt64(try layer(spec, names: layerNames) + others)
        }
        return census
    }
}
