import Foundation
import MinirunKit
import MinirunRunners

/// The evidence attached to a tokenizer before it may enter the product
/// runtime registry.
///
/// A type conforming to `PromptTokenizing` proves only that it can return
/// integers. It does not prove that those integers belong to this model, that
/// the vocabulary is the pinned one, or that the model's chat template was
/// applied. Product preparation therefore records the current catalog's
/// immutable artifact revision plus the tokenizer source revision and SHA-256
/// which were verified together. None of these are compiled version locks.
struct VerifiedTokenizerIdentity: Equatable, Sendable {
    let model: ModelID
    let artifactRepository: String
    let artifactRevision: String
    let sourceRepository: String
    let sourceRevision: String
    let sha256: String

    init(
        model: ModelID, artifactRepository: String, artifactRevision: String,
        sourceRepository: String, sourceRevision: String, sha256: String
    ) {
        precondition(!artifactRepository.isEmpty, "a verified tokenizer needs an artifact repository")
        precondition(
            artifactRevision.count == 40,
            "a verified tokenizer needs a pinned artifact revision")
        precondition(!sourceRepository.isEmpty, "a verified tokenizer needs a source repository")
        precondition(sourceRevision.count == 40, "a verified tokenizer needs a pinned source revision")
        precondition(
            sha256.count == 64 && sha256.allSatisfy(\.isHexDigit),
            "a verified tokenizer needs a complete SHA-256")
        self.model = model
        self.artifactRepository = artifactRepository
        self.artifactRevision = artifactRevision
        self.sourceRepository = sourceRepository
        self.sourceRevision = sourceRevision
        self.sha256 = sha256.lowercased()
    }
}

/// A tokenizer that is eligible for the launched product. PreviewTokenizer does
/// not conform: attaching evidence to the implementation that consumes the
/// vocabulary makes it impossible to pass the stand-in to `verified(...)` by
/// accident and provide unrelated evidence beside it.
protocol VerifiedPromptTokenizing: PromptTokenizing {
    var verifiedIdentity: VerifiedTokenizerIdentity { get }
}

/// Marker for a runner integration intended to execute real model code.
/// `MockDecodeRunner` deliberately does not conform, so the verified runtime
/// constructor cannot accept it without an explicit, review-visible violation.
protocol ProductRunnerFacade: RunnerFacade {}

/// One complete execution binding for one model.
///
/// Runner and tokenizer are deliberately inseparable here. Registering only a
/// runner would invite a caller to fall back to `PreviewTokenizer`; registering
/// only a tokenizer would make catalogue metadata look executable. Neither is
/// a runtime, so neither can make a model available.
struct ModelRuntime {
    enum Trust: Equatable, Sendable {
        case verified
        #if DEBUG
            case preview
        #endif

        var isVerified: Bool {
            if self == .verified { return true }
            return false
        }
    }

    let capabilities: RunnerCapabilities
    let trust: Trust
    private let artifactCompatibility: @Sendable (ArtifactIndexIdentity) -> Bool
    private let preparation: @MainActor (
        ArtifactReference, Conversation, URL?
    ) throws -> PreparedModelRuntime

    static func verified(
        capabilities: RunnerCapabilities,
        acceptsArtifact: @escaping @Sendable (ArtifactIndexIdentity) -> Bool = { _ in true },
        inspectArtifact: @escaping @MainActor (
            ArtifactReference
        ) throws -> PreparedArtifactRuntimeInspection = { _ in
            PreparedArtifactRuntimeInspection(census: nil)
        },
        makeTokenizer: @escaping @MainActor (
            ArtifactReference
        ) throws -> any VerifiedPromptTokenizing,
        makeRunner: @escaping @MainActor (Conversation) -> any ProductRunnerFacade
    ) -> ModelRuntime {
        verified(
            capabilities: capabilities, acceptsArtifact: acceptsArtifact,
            inspectArtifact: inspectArtifact, makeTokenizer: makeTokenizer,
            makeConversationRunner: { conversation, _ in makeRunner(conversation) })
    }

    /// A runtime whose runner depends on the conversation it answers: V4.1's
    /// runner is built with that conversation's first-turn length and the file
    /// its generation state lives in (ADR 0023).
    static func verified(
        capabilities: RunnerCapabilities,
        acceptsArtifact: @escaping @Sendable (ArtifactIndexIdentity) -> Bool = { _ in true },
        inspectArtifact: @escaping @MainActor (
            ArtifactReference
        ) throws -> PreparedArtifactRuntimeInspection = { _ in
            PreparedArtifactRuntimeInspection(census: nil)
        },
        makeTokenizer: @escaping @MainActor (
            ArtifactReference
        ) throws -> any VerifiedPromptTokenizing,
        makeConversationRunner: @escaping @MainActor (
            Conversation, RunnerContext
        ) throws -> any ProductRunnerFacade
    ) -> ModelRuntime {
        verified(
            capabilities: capabilities, acceptsArtifact: acceptsArtifact,
            inspectArtifact: inspectArtifact,
            makeConversationTokenizer: { artifact, _ in try makeTokenizer(artifact) },
            makeConversationRunner: makeConversationRunner)
    }

    /// A runtime whose tokenizer also depends on the conversation: Qwen4's
    /// chat template takes the conversation's thinking setting.
    static func verified(
        capabilities: RunnerCapabilities,
        acceptsArtifact: @escaping @Sendable (ArtifactIndexIdentity) -> Bool = { _ in true },
        inspectArtifact: @escaping @MainActor (
            ArtifactReference
        ) throws -> PreparedArtifactRuntimeInspection = { _ in
            PreparedArtifactRuntimeInspection(census: nil)
        },
        makeConversationTokenizer: @escaping @MainActor (
            ArtifactReference, Conversation
        ) throws -> any VerifiedPromptTokenizing,
        makeConversationRunner: @escaping @MainActor (
            Conversation, RunnerContext
        ) throws -> any ProductRunnerFacade
    ) -> ModelRuntime {
        return ModelRuntime(
            capabilities: capabilities,
            trust: .verified,
            artifactCompatibility: acceptsArtifact,
            preparation: { artifact, conversation, sessionFile in
                let tokenizer = try makeConversationTokenizer(artifact, conversation)
                precondition(
                    tokenizer.verifiedIdentity.model == capabilities.model,
                    "tokenizer and runner must name the same model")
                let inspection = try inspectArtifact(artifact)
                return PreparedModelRuntime(
                    tokenizer: tokenizer,
                    runner: try makeConversationRunner(
                        conversation,
                        RunnerContext(tokenizer: tokenizer, sessionFile: sessionFile)),
                    artifactCensus: inspection.census,
                    deepSeekLadder: inspection.deepSeekLadder,
                    qwen4Ladder: inspection.qwen4Ladder,
                    ggmlLadder: inspection.ggmlLadder,
                    progressLayerCount: inspection.progressLayerCount,
                    workingSetReserveBytes: inspection.workingSetReserveBytes,
                    promptTokenCeiling: inspection.promptTokenCeiling,
                    responseTokenCeiling: inspection.responseTokenCeiling)
            })
    }

    #if DEBUG
        /// Preview/test construction is separate and named. A preview runtime
        /// can never enter a verified registry, and this constructor does not
        /// exist in a Release binary.
        static func preview(
            capabilities: RunnerCapabilities,
            tokenizer: any PromptTokenizing,
            inspectArtifact: @escaping @MainActor (
                ArtifactReference
            ) throws -> PreparedArtifactRuntimeInspection = { _ in
                PreparedArtifactRuntimeInspection(census: nil)
            },
            makeRunner: @escaping @MainActor (Conversation) -> any RunnerFacade
        ) -> ModelRuntime {
            ModelRuntime(
                capabilities: capabilities,
                trust: .preview,
                artifactCompatibility: { _ in true },
                preparation: { artifact, conversation, _ in
                    let inspection = try inspectArtifact(artifact)
                    return PreparedModelRuntime(
                        tokenizer: tokenizer, runner: makeRunner(conversation),
                        artifactCensus: inspection.census,
                        deepSeekLadder: inspection.deepSeekLadder,
                        qwen4Ladder: inspection.qwen4Ladder,
                        ggmlLadder: inspection.ggmlLadder,
                        progressLayerCount: inspection.progressLayerCount,
                        workingSetReserveBytes: inspection.workingSetReserveBytes,
                        promptTokenCeiling: inspection.promptTokenCeiling,
                        responseTokenCeiling: inspection.responseTokenCeiling)
                })
        }
    #endif

    /// - Parameter sessionFile: where this conversation's generation state
    ///   lives, for a runtime that carries one. Nil when the app keeps no
    ///   files, or for a preparation that will not run (a prompt preview).
    @MainActor
    func prepare(
        artifact: ArtifactReference, for conversation: Conversation, sessionFile: URL? = nil
    ) throws -> PreparedModelRuntime {
        try preparation(artifact, conversation, sessionFile)
    }

    /// A cheap structural gate used before the product offers a model as
    /// runnable. Byte-level authority is still established by full artifact
    /// verification and repeated by `prepare`; this prevents an older copy
    /// which lacks newly required runtime files from looking ready first.
    func accepts(_ artifact: DiscoveredArtifact) -> Bool {
        artifactCompatibility(artifact.index)
    }
}

struct PreparedArtifactRuntimeInspection {
    let census: ArtifactCensus?
    /// The streamed DeepSeek ladder's input, for a runtime whose planner needs
    /// the kit's second census rather than `ArtifactCensus`. V4 and V4.1 are
    /// both such runtimes and both fill this field.
    ///
    /// A separate field and not a second `ArtifactCensus`, for the reason
    /// `docs/design/v4-memory-dial.md` §3.1 gives: that type derives resident
    /// and saved from one array, and a plan built through it is wrong by ~3% in
    /// whichever direction the caller picks.
    let deepSeekLadder: DeepSeekV4MemoryDialInputs.ArtifactProfile?
    /// Qwen4's rung ladder, read from the verified container's census and
    /// configuration. Nil for every other model.
    let qwen4Ladder: Qwen4DialLadder?
    /// GGML rung ladder for Qwen4 or DeepSeek V4.1 GSQ-RCO containers.
    let ggmlLadder: GGMLDialLadder?
    /// Exact execution layers from the verified model configuration.
    ///
    /// This is separate from `census`: a runtime can report honest progress
    /// without claiming the per-layer residency geometry required by the
    /// memory planner. V4 and V4.1 are such runtimes; K3 derives both from one
    /// census.
    let progressLayerCount: Int?
    let workingSetReserveBytes: (@Sendable (_ promptTokens: Int, _ maximumNewTokens: Int) throws
        -> UInt64)?
    /// The most ids a turn's prompt may have, for a runtime whose prompt is
    /// the whole conversation and whose verified boundary is a number. A turn
    /// past it is refused in a sentence before the transcript changes. Nil
    /// for runtimes with no such ceiling here.
    let promptTokenCeiling: Int?
    /// The largest reply a declared budget holds for a prompt of this many
    /// ids, from the same opened configuration, for a runtime whose reply
    /// ceiling is computed from the budget. 0 when not even one token fits.
    /// Nil for runtimes whose ceiling is a stated count.
    let responseTokenCeiling: (@Sendable (_ budgetBytes: UInt64, _ promptTokens: Int) throws
        -> Int)?

    init(
        census: ArtifactCensus?,
        deepSeekLadder: DeepSeekV4MemoryDialInputs.ArtifactProfile? = nil,
        qwen4Ladder: Qwen4DialLadder? = nil,
        ggmlLadder: GGMLDialLadder? = nil,
        progressLayerCount: Int? = nil,
        workingSetReserveBytes: (@Sendable (Int, Int) throws -> UInt64)? = nil,
        promptTokenCeiling: Int? = nil,
        responseTokenCeiling: (@Sendable (UInt64, Int) throws -> Int)? = nil
    ) {
        self.census = census
        self.deepSeekLadder = deepSeekLadder
        self.qwen4Ladder = qwen4Ladder
        self.ggmlLadder = ggmlLadder
        self.progressLayerCount = progressLayerCount
        self.workingSetReserveBytes = workingSetReserveBytes
        self.promptTokenCeiling = promptTokenCeiling
        self.responseTokenCeiling = responseTokenCeiling
    }
}

/// What a conversation-dependent runner is built from, beside the
/// conversation itself.
struct RunnerContext {
    let tokenizer: any PromptTokenizing
    /// Where this conversation's generation state lives. Nil when the app
    /// keeps no files.
    let sessionFile: URL?
}

struct PreparedModelRuntime {
    let tokenizer: any PromptTokenizing
    let runner: any RunnerFacade
    /// Exact metadata from the rooted artifact this prepared runtime will
    /// consume. Nil for models whose planner has no artifact-specific census.
    let artifactCensus: ArtifactCensus?
    /// The same, for the streamed DeepSeek planner. Nil for every other model.
    let deepSeekLadder: DeepSeekV4MemoryDialInputs.ArtifactProfile?
    /// Qwen4's rung ladder. Nil for every other model.
    var qwen4Ladder: Qwen4DialLadder? = nil
    /// GGML rung ladder. Nil for every non-GGML model.
    var ggmlLadder: GGMLDialLadder? = nil
    /// Exact layer count used by live progress, when it is independently
    /// available without a planner census.
    let progressLayerCount: Int?
    /// Request-specific reserve arithmetic derived from the same opened model
    /// configuration. Nil for runtimes whose state does not grow with prompt
    /// or generation length.
    let workingSetReserveBytes: (@Sendable (Int, Int) throws -> UInt64)?
    /// See ``PreparedArtifactRuntimeInspection/promptTokenCeiling``.
    let promptTokenCeiling: Int?
    /// See ``PreparedArtifactRuntimeInspection/responseTokenCeiling``.
    var responseTokenCeiling: (@Sendable (UInt64, Int) throws -> Int)? = nil
}

/// One independently reviewable product runtime contribution.
///
/// The registry is intentionally assembled from providers rather than from a
/// switch over known ModelIDs. Adding V4 or a future model therefore means
/// supplying one complete verified binding; it cannot require weakening K3's
/// evidence gate or teaching the catalogue about executable code.
struct ProductModelRuntimeProvider {
    let model: ModelID
    private let makeRuntime: () -> ModelRuntime

    init(model: ModelID, makeRuntime: @escaping () -> ModelRuntime) {
        self.model = model
        self.makeRuntime = makeRuntime
    }

    fileprivate func resolve() -> ModelRuntime {
        let runtime = makeRuntime()
        precondition(runtime.trust.isVerified, "a product provider must supply a verified runtime")
        precondition(
            runtime.capabilities.model == model,
            "a product provider's declared model must match its runner")
        return runtime
    }
}

/// The sole authority for whether this app build can execute a model.
///
/// Catalogue `descriptor.runner` is descriptive metadata and may outlive or
/// precede an actual integration. It must never turn into executable capability
/// on its own. The product-safe default is therefore an empty verified registry;
/// previews and tests opt into a separately constructed preview registry.
struct ModelRuntimeRegistry {
    private let runtimes: [ModelID: ModelRuntime]

    /// Product registry. Every supplied binding must carry tokenizer evidence;
    /// an empty registry remains the fail-closed default for tests and for
    /// product builds which deliberately omit all runtime integrations.
    init(verified runtimes: [ModelRuntime] = []) {
        precondition(
            runtimes.allSatisfy { $0.trust.isVerified },
            "preview runtimes cannot enter the product registry")
        self.runtimes = Self.index(runtimes)
    }

    init(providers: [ProductModelRuntimeProvider]) {
        self.init(verified: providers.map { $0.resolve() })
    }

    #if DEBUG
        /// Preview/test registry. It is absent from Release, so a product
        /// binary has no constructor that can admit a stand-in runtime.
        init(preview runtimes: [ModelRuntime]) {
            precondition(
                runtimes.allSatisfy { !$0.trust.isVerified },
                "verified and preview runtimes belong in different registries")
            self.runtimes = Self.index(runtimes)
        }
    #endif

    func runtime(for id: ModelID) -> ModelRuntime? { runtimes[id] }

    var registeredModelIDs: Set<ModelID> { Set(runtimes.keys) }

    private static func index(_ runtimes: [ModelRuntime]) -> [ModelID: ModelRuntime] {
        var result: [ModelID: ModelRuntime] = [:]
        for runtime in runtimes {
            let model = runtime.capabilities.model
            precondition(result[model] == nil, "duplicate runtime for \(model.rawValue)")
            result[model] = runtime
        }
        return result
    }
}
