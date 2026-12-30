import Foundation
import StorageCore

/// Stable identity for a model, independent of which repository publishes it.
public struct ModelID: RawRepresentable, Hashable, Codable, Sendable, CustomStringConvertible {
    public let rawValue: String

    public init(rawValue: String) { self.rawValue = rawValue }
    public init(_ rawValue: String) { self.rawValue = rawValue }
    public var description: String { rawValue }

    public static let kimiK3 = ModelID("kimi-k3")
    public static let deepseekV4Flash = ModelID("deepseek-v4-flash")
    public static let deepseekV41Flash = ModelID("deepseek-v41-flash")
    /// DeepSeek-V4.1-Flash-1214 GSQ-RCO (`IQ1_M` + `Engram-IQ4_NL`) in a
    /// verbatim GGML Minirun container (`format_version: 2`, `layout: "gguf"`).
    public static let deepseekV41Flash_GSQRCO = ModelID("deepseek-v41-flash-gsq-rco")
    /// Qwen4-35B-A3B in a Minirun container built from
    /// `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (ADR 0026, artifact A).
    public static let qwen4_35BA3B = ModelID("qwen4-35b-a3b")
    /// Qwen4-35B-A3B in a Minirun v2 container built from
    /// `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` (3-bit affine routed experts,
    /// mixed-bit dense layers, and MTP draft head).
    public static let qwen4_35BA3B_oQ3e = ModelID("qwen4-35b-a3b-oq3e")
    /// Qwen4-35B-A3B GSQ-RCO (`IQ3_XXS` + `ngram-Q8_0`, `mtp00` included) in a
    /// verbatim GGML Minirun container (`format_version: 3`, `source.layout: "gguf"`).
    public static let qwen4_35BA3B_GSQRCO = ModelID("qwen4-35b-a3b-gsq-rco")
    public static let minimaxH3 = ModelID("minimax-h3")

    /// Stable identity for a repository discovered after this build shipped.
    ///
    /// The namespace keeps an observed repository id from colliding with the
    /// product ids above. The spelling is deliberately preserved: changing
    /// case or normalising a publisher's name would invent an identity the
    /// catalogue did not observe.
    public static func discoveredHuggingFaceRepository(_ repoID: String) -> ModelID {
        ModelID("hf:\(repoID)")
    }
}

public enum ModelArchitecture: String, Codable, Sendable, CaseIterable {
    case kimiK3MoE
    case deepseekV4FlashMoE
    /// V4.1's MoE stack plus two conditional-memory tables read by row, which
    /// is a different thing to page than a matrix and so a different
    /// architecture to this catalog, not a version of the one above.
    case deepseekV41FlashMoE
    /// Qwen4's hybrid trunk: Gated DeltaNet and sparse-attention layers,
    /// routed experts in every layer, the hashed n-gram layer and four
    /// hyper-connection streams (ADR 0026).
    case qwen4MoE
    /// Retained only so a catalogue cached by an older build still decodes. No
    /// model of this architecture is published or offered by this build.
    case qwen3MoE
    case minimaxH3Video
    /// The repository is visible, but this build has no architecture adapter
    /// for it. This is a statement of missing knowledge, not an architecture.
    case unrecognized
}

/// How the published bytes are arranged on disk.
///
/// The layout is what a downloader has to know and a runner has to agree with;
/// it is not the architecture. Two models can share an architecture family and
/// still be laid out differently, and it is the layout that decides whether a
/// directory a user picked is the thing the runner expects.
public enum ArtifactLayout: String, Codable, Sendable, CaseIterable {
    /// `layerNN/` plus `global/`; `.mxfp4tile` and `-deterministic.bin`.
    case k3FlagshipLayerStreams
    /// `layersNN/`, `mtpNN/`, `global00/`; `.fp8tile`, `.mxfp4tile`, `.bin`.
    case v4FlashUnitBundle
    /// The same unit shape plus `.engrampage`: a conditional-memory table
    /// split into parts of fixed 4 KiB row pages, addressed by row number
    /// from the geometry in each unit's `manifest.json`.
    case v41FlashUnitBundle
    /// `layerNN/`, `engramNN/`, `global00/`: verbatim GGML `-deterministic.bin`
    /// streams, `EXPB` v3 expert bundles (`.expb`), and split `MNRNENG1` v3
    /// `.engrampage` tables, described by the container's `manifest.json`
    /// (`format_version: 2`, `layout: "gguf"`).
    case v41FlashGGMLContainer
    /// `layerNN/`, `ple01/`, `global00/`, `mtp00/`: affine `.tile` files of
    /// one tile per routed expert projection, the n-gram table as affine
    /// `.rowpage`s, and `-deterministic.bin` streams, described by the
    /// container's `manifest.json` (`docs/design/qwen4-35b-a3b.md` section 5).
    case qwen4Container
    /// `layerNN/`, `ple01/`, `global00/`, `mtp00/`: verbatim GGML
    /// `-deterministic.bin` streams, `EXPB` v3 expert bundles (`.expb`), and
    /// `MNRNENG1` v3 n-gram `.rowpage`s, described by the container's
    /// `manifest.json` (`format_version: 3`, `source.layout: "gguf"`).
    case qwen4GGMLContainer
    /// `dit-block-NN/`, `vae-*`, `adaln-cache/`; `.h3tile`, `.qstream`.
    case h3UnitBundle
    /// A locally built container set. Retained only so a catalogue cached by an
    /// older build still decodes; no published artifact uses this layout.
    case qwenContainerSet
    /// The repository is visible, but this build has no declared layout for
    /// it. Callers must not infer one from filenames.
    case unrecognized
}

/// A repository at one commit.
///
/// The revision is a commit and never a branch, and that is a correctness
/// property rather than a preference: every download URL embeds it, and a
/// branch name would let the bytes under a half-finished 1.5 TB transfer change
/// without a single response looking wrong.
public struct HuggingFaceRepoRef: Codable, Sendable, Hashable {
    public let repoID: String
    public let revision: String

    public init(repoID: String, revision: String) {
        self.repoID = repoID
        self.revision = revision
    }

    public var isPinnedCommit: Bool {
        revision.count == 40 && revision.allSatisfy { $0.isHexDigit && !$0.isUppercase }
    }

    /// Whether `repoID` is exactly the two-component Hugging Face spelling
    /// this package can safely place into URL paths and persisted plans.
    ///
    /// Percent escapes, backslashes, Unicode lookalikes, whitespace and
    /// controls are rejected rather than left to different URL/filesystem
    /// layers to interpret differently.
    public static func isCanonicalRepositoryID(_ repoID: String) -> Bool {
        let components = repoID.split(separator: "/", omittingEmptySubsequences: false)
        guard components.count == 2 else { return false }
        return components.allSatisfy { component in
            guard !component.isEmpty, component != ".", component != ".." else { return false }
            return component.utf8.allSatisfy { byte in
                (48...57).contains(byte)
                    || (65...90).contains(byte)
                    || (97...122).contains(byte)
                    || byte == 45 || byte == 46 || byte == 95
            }
        }
    }

    public func resolveURL(path: String, endpoint: URL = HuggingFaceEndpoint.default) -> URL {
        HuggingFaceRepoRef.url(endpoint, segments: [repoID, "resolve", revision, path])
    }

    public func treeURL(endpoint: URL = HuggingFaceEndpoint.default) -> URL {
        var components = URLComponents(
            url: HuggingFaceRepoRef.url(
                endpoint, segments: ["api", "models", repoID, "tree", revision]),
            resolvingAgainstBaseURL: false)!
        components.queryItems = [
            URLQueryItem(name: "recursive", value: "1"),
            URLQueryItem(name: "expand", value: "1"),
        ]
        return components.url!
    }

    /// Join path segments onto an endpoint without a trailing slash.
    ///
    /// `URL.appendingPathComponent(_:isDirectory:)` is not used because the
    /// pieces being joined already contain separators — `repoID` is
    /// `owner/name`, `path` is `layer01/layer01-w1.mxfp4tile` — and the
    /// directory form leaves a trailing `/` that the tree API answers with a
    /// 404. Splitting on `/` and percent-encoding each piece keeps separators
    /// as separators and everything else escaped.
    static func url(_ endpoint: URL, segments: [String]) -> URL {
        var components = URLComponents(url: endpoint, resolvingAgainstBaseURL: false)!
        let existing = components.percentEncodedPath.split(separator: "/").map(String.init)
        let pieces = (existing + segments.flatMap { $0.split(separator: "/").map(String.init) })
            .map { $0.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? $0 }
        components.percentEncodedPath = "/" + pieces.joined(separator: "/")
        return components.url!
    }

    private enum CodingKeys: String, CodingKey { case repoID = "repoId", revision }
}

public enum ModelSource: Codable, Sendable, Equatable {
    case huggingFaceRepo(HuggingFaceRepoRef)
    /// No repository: the artifact is produced on the machine that runs it.
    case locallyBuilt(tool: String)

    public var repo: HuggingFaceRepoRef? {
        if case .huggingFaceRepo(let ref) = self { return ref }
        return nil
    }

    private enum CodingKeys: String, CodingKey { case kind, repo, tool }
    private enum Kind: String, Codable { case huggingFaceRepo, locallyBuilt }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        switch try container.decode(Kind.self, forKey: .kind) {
        case .huggingFaceRepo:
            self = .huggingFaceRepo(try container.decode(HuggingFaceRepoRef.self, forKey: .repo))
        case .locallyBuilt:
            self = .locallyBuilt(tool: try container.decode(String.self, forKey: .tool))
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .huggingFaceRepo(let ref):
            try container.encode(Kind.huggingFaceRepo, forKey: .kind)
            try container.encode(ref, forKey: .repo)
        case .locallyBuilt(let tool):
            try container.encode(Kind.locallyBuilt, forKey: .kind)
            try container.encode(tool, forKey: .tool)
        }
    }
}

/// Whether this build can run the model, as opposed to merely fetch it.
public enum RunnerAvailability: String, Codable, Sendable {
    /// A `RunnerFacade` for this model is registered in this build.
    case decodeRunner
    /// The artifact is published and downloadable; nothing here runs it.
    case none
}

public enum Platform: String, Codable, Sendable { case macOS, iOS }

/// What the machine asking the question can offer.
public struct DeviceProfile: Codable, Sendable, Equatable {
    public let platform: Platform
    /// `os_proc_available_memory()` on iOS — the number jetsam judges against,
    /// not physical RAM. Physical memory on macOS, where nothing enforces a
    /// per-process ceiling.
    public let processMemoryBudgetBytes: UInt64
    public let hasMLXGPU: Bool
    public let hasIncreasedMemoryLimitEntitlement: Bool
    /// The per-process memory limit the system enforces on this process:
    /// `os_proc_available_memory()` plus `phys_footprint`, read together.
    /// Nil where the system enforces none, which is a Mac and an iPhone or
    /// iPad app running on a Mac (`os_proc_available_memory()` returns 0
    /// there).
    ///
    /// The sum is the limit, not a moment's headroom: as the footprint grows
    /// the available figure falls by the same bytes. On the owner's iPad mini
    /// (A20 Pro) two launches read 12,878,231,928 + 6,669,960 and
    /// 12,878,215,544 + 6,686,344, both 12,884,901,888 B. It can be read from
    /// the first line of the process, and it already includes what the
    /// `com.apple.developer.kernel.increased-memory-limit` entitlement grants.
    public let processLimitBytes: UInt64?

    public init(
        platform: Platform, processMemoryBudgetBytes: UInt64,
        hasMLXGPU: Bool, hasIncreasedMemoryLimitEntitlement: Bool,
        processLimitBytes: UInt64? = nil
    ) {
        self.platform = platform
        self.processMemoryBudgetBytes = processMemoryBudgetBytes
        self.hasMLXGPU = hasMLXGPU
        self.hasIncreasedMemoryLimitEntitlement = hasIncreasedMemoryLimitEntitlement
        self.processLimitBytes = processLimitBytes
    }

    /// `available + footprint`, or nil when either is missing or the sum
    /// does not fit.
    public static func processLimitBytes(
        availableBytes: UInt64?, footprintBytes: UInt64?
    ) -> UInt64? {
        guard let availableBytes, let footprintBytes else { return nil }
        let sum = availableBytes.addingReportingOverflow(footprintBytes)
        return sum.overflow ? nil : sum.partialValue
    }

    public static func current() -> DeviceProfile {
        #if os(iOS)
            let footprint = ProcessFootprint.current()
            let available = footprint?.availableBytes ?? ProcessFootprint.availableMemory()
            return DeviceProfile(
                platform: .iOS,
                processMemoryBudgetBytes: available ?? ProcessInfo.processInfo.physicalMemory,
                hasMLXGPU: true,
                // Read from the built app's entitlements, which this package
                // cannot see; the app target overrides this when it knows.
                hasIncreasedMemoryLimitEntitlement: false,
                processLimitBytes: processLimitBytes(
                    availableBytes: available, footprintBytes: footprint?.footprintBytes))
        #else
            return DeviceProfile(
                platform: .macOS,
                processMemoryBudgetBytes: ProcessInfo.processInfo.physicalMemory,
                hasMLXGPU: true,
                hasIncreasedMemoryLimitEntitlement: false)
        #endif
    }
}

/// Whether a given device can run a given model, and why.
public struct PlatformFitness: Codable, Sendable, Equatable {
    public enum Verdict: String, Codable, Sendable {
        case runnable
        case runnableWithCaveats
        case refused
        case noRunner
    }

    public let verdict: Verdict
    /// One sentence, shown verbatim. Not a code the UI switches on.
    public let reason: String
    /// Bytes of volume the artifact needs. The storage picker filters on this;
    /// iPhone internal storage cannot hold K3 under any setting.
    public let requiredFreeBytes: UInt64
    /// `processMemoryBudgetBytes - minimumBudgetBytes`. Nil when the model has
    /// no measured minimum, because a headroom computed from a guess is a guess
    /// wearing a number's clothes.
    public let headroomBytes: Int64?

    public init(
        verdict: Verdict, reason: String, requiredFreeBytes: UInt64, headroomBytes: Int64?
    ) {
        self.verdict = verdict
        self.reason = reason
        self.requiredFreeBytes = requiredFreeBytes
        self.headroomBytes = headroomBytes
    }
}

/// Formatting and ordering helpers for structured model presentation names.
///
/// Every published model carries a clean base title (`baseName`, stored as
/// `displayName`, e.g. `"Qwen4 35B-A3B"`, `"DeepSeek V4.1 Flash 1214"`,
/// `"Kimi K3"`) and an optional uniform precision tag (`precisionTag`, e.g.
/// `"4-bit"`, `"4-bit (oQ4e-mtp)"`, `"3-bit (GSQ-RCO IQ3_XXS)"`). Single-line
/// surfaces without file size use `compactName`, which keeps official native
/// builds clean (`"DeepSeek V4.1 Flash 1214"`) and appends the parenthesized
/// quantization tag for third-party or specialized variants
/// (`"Qwen4 35B-A3B (oQ4e-mtp)"`).
public enum ModelNameFormatting {
    /// The parenthesized quantization or variant tag inside a precision tag,
    /// e.g. `"4-bit (oQ4e-mtp)"` -> `"oQ4e-mtp"`, `"4-bit"` -> `nil`.
    public static func quantTag(from precisionTag: String?) -> String? {
        guard let precisionTag,
            let open = precisionTag.firstIndex(of: "("),
            let close = precisionTag.lastIndex(of: ")"),
            open < close
        else { return nil }
        let inner = precisionTag[precisionTag.index(after: open)..<close]
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return inner.isEmpty ? nil : inner
    }

    /// Leading bit width parsed from a precision tag, e.g. `"4-bit"` -> `4`,
    /// `"3-bit (GSQ-RCO IQ3_XXS)"` -> `3`, `nil` -> `nil`.
    public static func bitWidth(from precisionTag: String?) -> Int? {
        guard let precisionTag else { return nil }
        let trimmed = precisionTag.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let range = trimmed.range(of: "-bit", options: [.caseInsensitive]) else {
            return nil
        }
        let digits = trimmed[..<range.lowerBound]
        guard !digits.isEmpty, digits.allSatisfy({ $0.isASCII && $0.isNumber }) else {
            return nil
        }
        return Int(digits)
    }

    /// Whether a precision tag denotes an official native build (declared
    /// precision with no parenthesized quantization qualifier).
    public static func isOfficialNative(precisionTag: String?) -> Bool {
        guard let precisionTag, !precisionTag.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { return false }
        return quantTag(from: precisionTag) == nil
    }

    /// Compact variant-aware name for single-line surfaces without file size.
    public static func compactName(baseName: String, precisionTag: String?) -> String {
        guard let quantTag = quantTag(from: precisionTag) else { return baseName }
        return "\(baseName) (\(quantTag))"
    }

    /// Whether a precision tag denotes a GSQ-RCO GGML quantization variant
    /// (for example `"3-bit (GSQ-RCO IQ3_XXS)"` or `"2-bit (GSQ-RCO IQ1_M)"`),
    /// which sorts after native affine builds at the same bit width.
    public static func isGSQRCOVariant(precisionTag: String?) -> Bool {
        guard let quant = quantTag(from: precisionTag) else { return false }
        return quant.lowercased().hasPrefix("gsq-rco")
    }

    /// Catalog sort comparator: `(baseName, officialFirst, bitWidth descending,
    /// nativeAffineBeforeGSQRCO, quantTag, id)` so same-release variants stack
    /// in natural quality order (4-bit before 3-bit before 2-bit; official
    /// native before third-party, and native affine before GSQ-RCO at the same
    /// bit width).
    public static func areInCatalogOrder(
        lhsBaseName: String, lhsPrecisionTag: String?, lhsID: ModelID,
        rhsBaseName: String, rhsPrecisionTag: String?, rhsID: ModelID
    ) -> Bool {
        let nameOrder = lhsBaseName.localizedStandardCompare(rhsBaseName)
        if nameOrder != .orderedSame {
            return nameOrder == .orderedAscending
        }
        let lhsOfficial = isOfficialNative(precisionTag: lhsPrecisionTag)
        let rhsOfficial = isOfficialNative(precisionTag: rhsPrecisionTag)
        if lhsOfficial != rhsOfficial {
            return lhsOfficial
        }
        let lhsBits = bitWidth(from: lhsPrecisionTag)
        let rhsBits = bitWidth(from: rhsPrecisionTag)
        switch (lhsBits, rhsBits) {
        case (let left?, let right?) where left != right:
            return left > right
        case (_?, nil):
            return true
        case (nil, _?):
            return false
        default:
            break
        }
        let lhsGSQRCO = isGSQRCOVariant(precisionTag: lhsPrecisionTag)
        let rhsGSQRCO = isGSQRCOVariant(precisionTag: rhsPrecisionTag)
        if lhsGSQRCO != rhsGSQRCO {
            return !lhsGSQRCO
        }
        let lhsQuant = quantTag(from: lhsPrecisionTag) ?? ""
        let rhsQuant = quantTag(from: rhsPrecisionTag) ?? ""
        let quantOrder = lhsQuant.localizedStandardCompare(rhsQuant)
        if quantOrder != .orderedSame {
            return quantOrder == .orderedAscending
        }
        return lhsID.rawValue < rhsID.rawValue
    }
}

/// Everything known about one publishable model before a byte is fetched.
public struct ModelDescriptor: Codable, Sendable, Equatable, Identifiable {
    public let id: ModelID
    /// Clean model and release title (`baseName`), e.g. `"Qwen4 35B-A3B"`,
    /// `"DeepSeek V4.1 Flash 1214"`, `"Kimi K3"`.
    public let displayName: String
    /// Uniform precision label shown beside file size, e.g. `"4-bit"`,
    /// `"4-bit (oQ4e-mtp)"`, `"3-bit (GSQ-RCO IQ3_XXS)"`, or `nil` when no
    /// format is declared (MiniMax H3, unrecognized repositories).
    public let precisionTag: String?
    public let architecture: ModelArchitecture
    public let layout: ArtifactLayout
    public let source: ModelSource
    /// Files a run reads.
    public let payloadBytes: UInt64
    /// Manifests and root documents.
    public let metadataBytes: UInt64
    public var totalBytes: UInt64 {
        let (total, overflow) = payloadBytes.addingReportingOverflow(metadataBytes)
        return overflow ? .max : total
    }
    public let payloadFileCount: Int
    public let metadataFileCount: Int
    /// The largest single file, which is what sizes the download chunker's
    /// buffers and what decides whether a filesystem can hold the artifact at
    /// all.
    public let largestFileBytes: UInt64
    /// The smallest budget under which this model is *on record* as having run.
    ///
    /// A smaller request is refused with ``RunError/budgetBelowMinimum(declared:minimum:model:)``
    /// — never clamped, never waved through. Spec §5.3 asks for a stated
    /// budget, and a budget nobody has ever run under is not a statement about
    /// anything.
    public let minimumBudgetBytes: UInt64?
    public let runner: RunnerAvailability
    public let licenseName: String
    public let licenseAcknowledgementRequired: Bool
    /// Verbatim operator-facing sentences. Shown, never parsed.
    public let notes: [String]

    public init(
        id: ModelID, displayName: String, precisionTag: String? = nil,
        architecture: ModelArchitecture,
        layout: ArtifactLayout, source: ModelSource,
        payloadBytes: UInt64, metadataBytes: UInt64,
        payloadFileCount: Int, metadataFileCount: Int, largestFileBytes: UInt64,
        minimumBudgetBytes: UInt64?, runner: RunnerAvailability,
        licenseName: String, licenseAcknowledgementRequired: Bool, notes: [String]
    ) {
        self.id = id
        self.displayName = displayName
        self.precisionTag = precisionTag
        self.architecture = architecture
        self.layout = layout
        self.source = source
        self.payloadBytes = payloadBytes
        self.metadataBytes = metadataBytes
        self.payloadFileCount = payloadFileCount
        self.metadataFileCount = metadataFileCount
        self.largestFileBytes = largestFileBytes
        self.minimumBudgetBytes = minimumBudgetBytes
        self.runner = runner
        self.licenseName = licenseName
        self.licenseAcknowledgementRequired = licenseAcknowledgementRequired
        self.notes = notes
    }

    /// Clean model and release title without quantization suffix.
    public var baseName: String { displayName }

    /// Parenthesized quantization or variant qualifier extracted from
    /// ``precisionTag``, or `nil` for official native builds.
    public var quantTag: String? { ModelNameFormatting.quantTag(from: precisionTag) }

    /// Leading bit width parsed from ``precisionTag``, or `nil` when undeclared.
    public var bitWidth: Int? { ModelNameFormatting.bitWidth(from: precisionTag) }

    /// Whether this descriptor represents an official native precision build.
    public var isOfficialNative: Bool {
        ModelNameFormatting.isOfficialNative(precisionTag: precisionTag)
    }

    /// Compact variant-aware name for single-line surfaces without file size.
    public var compactName: String {
        ModelNameFormatting.compactName(baseName: displayName, precisionTag: precisionTag)
    }

    /// Catalog sort comparator: `(baseName, officialFirst, bitWidth descending,
    /// quantTag, id)`.
    public static func areInCatalogOrder(_ lhs: ModelDescriptor, _ rhs: ModelDescriptor) -> Bool {
        ModelNameFormatting.areInCatalogOrder(
            lhsBaseName: lhs.baseName, lhsPrecisionTag: lhs.precisionTag, lhsID: lhs.id,
            rhsBaseName: rhs.baseName, rhsPrecisionTag: rhs.precisionTag, rhsID: rhs.id)
    }

    /// Promote a previously-unrecognized cached descriptor when this build now
    /// recognizes its Hugging Face repository in ``ModelCatalog/bundled``.
    ///
    /// A catalog cached by an older build can carry a newly published model as
    /// `.unrecognized` (with a discovered `hf:`/`hf-` identifier, `.none`
    /// runner, and `"unstated"` license). Upgrading on load restores this
    /// build's model identity, architecture, layout, runner, license, and notes
    /// while preserving the cached snapshot's pinned `source` and tree-derived
    /// byte/file counts.
    public func carryingThisBuildsRecognition() -> ModelDescriptor {
        guard let repositoryID = source.repo?.repoID else { return self }
        guard architecture == .unrecognized || layout == .unrecognized
            || id.rawValue.hasPrefix("hf:") || id.rawValue.hasPrefix("hf-")
        else { return self }
        guard
            let recognizedID = HuggingFaceCatalogSource.recognizedRepos.first(where: {
                $0.key.caseInsensitiveCompare(repositoryID) == .orderedSame
            })?.value,
            let bundled = ModelCatalog.bundled.descriptor(recognizedID)
        else { return self }
        return ModelDescriptor(
            id: bundled.id,
            displayName: bundled.displayName,
            precisionTag: bundled.precisionTag,
            architecture: bundled.architecture,
            layout: bundled.layout,
            source: source,
            payloadBytes: payloadBytes,
            metadataBytes: metadataBytes,
            payloadFileCount: payloadFileCount,
            metadataFileCount: metadataFileCount,
            largestFileBytes: largestFileBytes,
            minimumBudgetBytes: bundled.minimumBudgetBytes,
            runner: bundled.runner,
            licenseName: bundled.licenseName,
            licenseAcknowledgementRequired: bundled.licenseAcknowledgementRequired,
            notes: bundled.notes)
    }

    /// The same model under the name and precision tag this build gives it. A
    /// list saved by an earlier build carries that build's names and may omit
    /// `precisionTag`.
    public func carryingThisBuildsName() -> ModelDescriptor {
        let repositoryID = source.repo?.repoID
        let retained = RetainedPublications.all.first {
            guard let repositoryID else { return false }
            return $0.isRepository(repositoryID)
        }
        let target: (name: String, precisionTag: String?)?
        if let retained {
            target = (retained.descriptor.displayName, retained.descriptor.precisionTag)
        } else if repositoryID.map(Qwen4Publication.isQwen4Repository) == true {
            target = (Qwen4Publication.displayName, Qwen4Publication.precisionTag)
        } else if repositoryID.map(Qwen4OQ3EPublication.isRepository) == true {
            target = (Qwen4OQ3EPublication.displayName, Qwen4OQ3EPublication.precisionTag)
        } else if let bundled = ModelCatalog.bundled.descriptor(id) {
            target = (bundled.displayName, bundled.precisionTag)
        } else {
            target = nil
        }
        guard let target, target.name != displayName || target.precisionTag != precisionTag else {
            return self
        }
        return ModelDescriptor(
            id: id, displayName: target.name, precisionTag: target.precisionTag,
            architecture: architecture, layout: layout, source: source,
            payloadBytes: payloadBytes, metadataBytes: metadataBytes,
            payloadFileCount: payloadFileCount, metadataFileCount: metadataFileCount,
            largestFileBytes: largestFileBytes, minimumBudgetBytes: minimumBudgetBytes,
            runner: runner, licenseName: licenseName,
            licenseAcknowledgementRequired: licenseAcknowledgementRequired, notes: notes)
    }

    public var totalFileCount: Int {
        let (total, overflow) = payloadFileCount.addingReportingOverflow(metadataFileCount)
        return overflow ? .max : total
    }

    public func fitness(on device: DeviceProfile) -> PlatformFitness {
        let required = totalBytes
        let modelLabel = compactName
        guard runner == .decodeRunner else {
            return PlatformFitness(
                verdict: .noRunner,
                reason:
                    "\(modelLabel) is published and downloadable, but no runner for it ships in this build.",
                requiredFreeBytes: required, headroomBytes: nil)
        }
        guard let minimum = minimumBudgetBytes else {
            return PlatformFitness(
                verdict: .runnableWithCaveats,
                reason:
                    "\(modelLabel) has a runner but no measured minimum budget, so no fit can be stated.",
                requiredFreeBytes: required, headroomBytes: nil)
        }
        let headroom = Self.saturatingSignedDifference(
            device.processMemoryBudgetBytes, minimum)
        guard device.processMemoryBudgetBytes >= minimum else {
            return PlatformFitness(
                verdict: .refused,
                reason:
                    "\(modelLabel) has only ever run at \(minimum) bytes, and this device offers \(device.processMemoryBudgetBytes).",
                requiredFreeBytes: required, headroomBytes: headroom)
        }
        if device.platform == .iOS && !device.hasIncreasedMemoryLimitEntitlement {
            return PlatformFitness(
                verdict: .runnableWithCaveats,
                reason:
                    "\(modelLabel) fits the reported budget, but without the increased-memory-limit entitlement iOS may lower it mid-run.",
                requiredFreeBytes: required, headroomBytes: headroom)
        }
        return PlatformFitness(
            verdict: .runnable,
            reason: "\(modelLabel) has run at \(minimum) bytes and this device reports more.",
            requiredFreeBytes: required, headroomBytes: headroom)
    }

    private static func saturatingSignedDifference(_ lhs: UInt64, _ rhs: UInt64) -> Int64 {
        if lhs >= rhs {
            let difference = lhs - rhs
            return difference > UInt64(Int64.max) ? .max : Int64(difference)
        }
        let difference = rhs - lhs
        return difference > UInt64(Int64.max) ? .min : -Int64(difference)
    }
}
