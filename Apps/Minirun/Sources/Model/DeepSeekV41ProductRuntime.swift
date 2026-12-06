import Foundation
import MinirunKit
import MinirunRunners
import ModelAdapters
import StorageCore

/// The product-side half of DeepSeek V4.1's runtime binding.
///
/// ``DeepSeekV4ProductRuntime`` for V4.1, with the same rule and the same order:
/// repository identity discovers a possible artifact and never authorizes a
/// compiled revision; the live catalog resolves an immutable publication;
/// complete verification binds that exact tree; and this loader accepts only
/// the configuration, tokenizer and licence the verified index declares. The
/// runner repeats every one of those checks before it yields `accepted`.
///
/// Two things are V4.1's own. The configuration is a **pair** of documents —
/// `inference-config.json` is the authority the reference runner reads and
/// `config.json` is the cross-check (ADR 0020) — so this loader opens both and
/// a disagreement between them is a refusal. And the chat controls are V4's
/// four plus `<｜System｜>`, which V4.1's `encoding.py` uses for a
/// mid-conversation system message.
final class DeepSeekV41ProductTokenizer: VerifiedPromptTokenizing, @unchecked Sendable {
    let verifiedIdentity: VerifiedTokenizerIdentity
    let provenance: String
    let appliesChatTemplate = true

    private let vocabulary: DeepSeekV4Vocabulary
    private let terminalTokenIDs: Set<Int>

    init(artifact: ArtifactReference) throws {
        guard let authority = artifact.runtimeAuthority else {
            throw RunError.artifactNotReady(
                "DeepSeek V4.1 tokenizer loading requires complete rooted verification "
                    + "authority")
        }
        let evidence = authority.evidence
        guard evidence.model == .deepseekV41Flash,
            DeepSeekV41ProductArtifact.release(
                publishedBy: evidence.repository, index: evidence.index) != nil,
            let source = evidence.index.repositories.first,
            let sourceRevision = source.revision,
            let tokenizerIdentity = evidence.index.tokenizer
        else {
            throw RunError.artifactNotReady(
                "the verified artifact does not publish a supported DeepSeek V4.1 chat "
                    + "identity")
        }

        let configuration = try DeepSeekV41ProductArtifact.loadConfiguration(from: artifact)
        let tokenizerData = try DeepSeekV41ProductArtifact.verifiedData(
            file: tokenizerIdentity.file,
            expectedBytes: tokenizerIdentity.bytes,
            expectedSHA256: tokenizerIdentity.sha256,
            beneath: authority,
            maximumBytes: 32 << 20)
        let licence = try authority.openFile(tokenizerIdentity.license)
        try licence.validateCurrentIdentity()

        let vocabulary = try DeepSeekV4Vocabulary(data: tokenizerData)
        guard vocabulary.vocabularySize == configuration.vocabularySize else {
            throw RunError.artifactNotReady(
                "the V4.1 tokenizer and model configuration declare different vocabulary "
                    + "sizes")
        }

        var controlIDs = Set<Int>()
        for control in DeepSeekV41ChatControl.allCases {
            controlIDs.insert(try vocabulary.id(for: control.rawValue))
        }
        let beginning = try vocabulary.id(
            for: DeepSeekV41ChatControl.beginningOfSentence.rawValue)
        let end = try vocabulary.id(for: DeepSeekV41ChatControl.endOfSentence.rawValue)
        guard beginning == configuration.bosTokenID, end == configuration.eosTokenID else {
            throw RunError.artifactNotReady(
                "the V4.1 chat controls do not match the configuration's bos/eos token ids")
        }
        try authority.validateCurrentBinding()

        self.vocabulary = vocabulary
        self.terminalTokenIDs = controlIDs
        self.verifiedIdentity = VerifiedTokenizerIdentity(
            model: .deepseekV41Flash,
            artifactRepository: evidence.repository.repoID,
            artifactRevision: evidence.repository.revision,
            sourceRepository: source.repoID,
            sourceRevision: sourceRevision,
            sha256: tokenizerIdentity.sha256)
        self.provenance =
            "DeepSeek V4.1 no-thinking chat, artifact \(evidence.repository.repoID)@"
            + "\(evidence.repository.revision.prefix(12)), tokenizer \(source.repoID)@"
            + "\(sourceRevision.prefix(12)), SHA-256 "
            + "\(tokenizerIdentity.sha256.prefix(12))…"
    }

    func encode(turns: [PromptTurn]) throws -> [Int] {
        let messages = turns.map { turn in
            DeepSeekV41NoThinkingChatPrompt.Message(
                role: turn.role == .user ? .user : .assistant, content: turn.text)
        }
        return try DeepSeekV41NoThinkingChatPrompt(
            messages: messages, addAssistantGenerationPrefix: true
        ).encode(using: vocabulary)
    }

    func decode(tokenIDs: [Int]) -> String {
        vocabulary.decode(Array(tokenIDs.prefix { !terminalTokenIDs.contains($0) }))
    }
}

/// Cheap structural compatibility, checked before expensive preparation.
///
/// A container is accepted for what it states about itself: its `index.json`
/// names one source repository and revision, and that pair must be a
/// ``DeepSeekV41Release`` (the original or 1017, ADR 0024), with the
/// configuration and tokenizer carried from the same source. A verified
/// publication must also come from that release's own repository, so a 1017
/// container republished under the original's name, or the original's under
/// 1017's, is refused rather than run under the other's identity.
enum DeepSeekV41ProductArtifact {
    static func accepts(_ index: ArtifactIndexIdentity) -> Bool {
        release(of: index) != nil
    }

    /// The release this index states, or nil when the index is not a complete
    /// V4.1 unit bundle from one known release.
    static func release(of index: ArtifactIndexIdentity) -> DeepSeekV41Release? {
        guard index.shape == .singleSourceUnits,
            index.relationship == "byte-preserving repack",
            (index.declaredFileCount ?? 0) > 0,
            (index.declaredBytes ?? 0) > 0,
            let release = DeepSeekV41Release.identify(index),
            let source = index.repositories.first,
            let sourceRevision = source.revision,
            isImmutableRevision(sourceRevision),
            let configuration = index.configuration,
            let tokenizer = index.tokenizer,
            configuration.sourceRepo.caseInsensitiveCompare(source.repoID) == .orderedSame,
            configuration.sourceRevision == sourceRevision,
            tokenizer.sourceRepo.caseInsensitiveCompare(source.repoID) == .orderedSame,
            tokenizer.sourceRevision == sourceRevision
        else { return nil }
        return release
    }

    /// The release a verified publication carries: the index's release,
    /// published at an immutable revision of that release's own repository.
    static func release(
        publishedBy repository: HuggingFaceRepoRef, index: ArtifactIndexIdentity
    ) -> DeepSeekV41Release? {
        guard isImmutableRevision(repository.revision),
            let release = release(of: index),
            repository.repoID.caseInsensitiveCompare(release.publicationRepository)
                == .orderedSame
        else { return nil }
        return release
    }

    /// Both configuration documents, decoded together.
    ///
    /// `index.json` names the Transformers `config.json` under `configuration`
    /// and the flat `inference-config.json` under `arguments`. ADR 0020 made
    /// the second the authority — it is the file DeepSeek's own runner reads —
    /// and every value both state is compared, so a publication whose two files
    /// disagree is refused here rather than run.
    static func loadConfiguration(
        from artifact: ArtifactReference
    ) throws -> DeepSeekV41Config {
        guard let authority = artifact.runtimeAuthority else {
            throw RunError.artifactNotReady(
                "DeepSeek V4.1 configuration loading requires rooted verification authority")
        }
        let evidence = authority.evidence
        guard evidence.model == .deepseekV41Flash,
            release(publishedBy: evidence.repository, index: evidence.index) != nil,
            let identity = evidence.index.configuration
        else {
            throw RunError.artifactNotReady(
                "the verified artifact does not publish a supported DeepSeek V4.1 "
                    + "configuration")
        }
        let huggingFace = try verifiedData(
            file: identity.file, expectedBytes: identity.bytes,
            expectedSHA256: identity.sha256, beneath: authority, maximumBytes: 1 << 20)
        let index = try DeepSeekV41ArtifactIndex(
            json: try authority.openFile("index.json").readAll(maximumBytes: 8 << 20))
        let inference = try authority.openFile(index.argumentsFile).readAll(
            maximumBytes: 1 << 20)
        return try DeepSeekV41Config(
            inferenceJSON: inference, huggingFaceJSON: huggingFace)
    }

    static func verifiedData(
        file: String, expectedBytes: UInt64, expectedSHA256: String,
        beneath authority: ArtifactRuntimeAuthority, maximumBytes: UInt64
    ) throws -> Data {
        let verified = try authority.openFile(file)
        guard verified.expectedSizeBytes == expectedBytes else {
            throw RunError.artifactNotReady(
                "\(file) has a different size from the identity published by index.json")
        }
        let data = try verified.readAll(maximumBytes: maximumBytes)
        guard UInt64(data.count) == expectedBytes,
            FileDigestComputer.sha256(of: data) == expectedSHA256
        else {
            throw RunError.artifactNotReady(
                "\(file) does not match the size and SHA-256 published by index.json")
        }
        return data
    }

    static func isImmutableRevision(_ value: String) -> Bool {
        value.count == 40 && value.utf8.allSatisfy {
            (48...57).contains($0) || (97...102).contains($0)
        }
    }
}

extension DeepSeekV41DecodeRunner: ProductRunnerFacade {}

enum DeepSeekV41ProductRuntimeProvider {
    /// The runner scale follows the conversation's stated budget, exactly as
    /// V4's does and for the same reason: the dial is a statement about memory
    /// and it has to reach the *runner*, not only the request.
    ///
    /// The token ceiling stays the product ceiling at either scale. The dial
    /// states memory; it is not an authorization to generate past the boundary
    /// this product path has evidence for.
    ///
    /// ## What a stated scale gives up, and why a phone may not give it up
    ///
    /// `.stated` is not "the same run with a bigger number". It turns the
    /// product memory policy **off**: `DeepSeekV41RunEngine` prices its
    /// requirement as the pool plus the MLX cache plus whatever the ladder
    /// pinned, the product plan's prompt and reply limits are not consulted
    /// (the reply ceiling stays the runner's capability, passed below, and the
    /// conversation ceiling stays the app's), and the
    /// budget sentry's ceiling becomes the stated number rather than the
    /// platform floor. On a Mac that is the whole point: a stated budget buys
    /// resident blocks and the envelope the plan would have charged is
    /// measured, not guessed.
    ///
    /// On the owner's iPhone 16 Pro it was the kill. A conversation carrying
    /// the **Mac** floor of 3.4 GB — seeded by a build from before the iPhone
    /// policy existed — was above the iOS floor, so this function promoted it;
    /// the run then admitted itself against a 465 MB requirement, asked the
    /// device nothing it could refuse, and let the sentry allow 3.4 GB *above*
    /// a post-verification entry footprint. Jetsam took the app in prefill at
    /// 5,234 MB resident, `vm-pageshortage`.
    ///
    /// So where the platform states a per-process limit, a stated budget has to
    /// clear two gates rather than one:
    ///
    /// 1. **it must buy a rung.** Below ``DeepSeekV41MemoryDialInputs/smallestPinningBudgetBytes(policy:)``
    ///    nothing can be pinned at any census, so the stated scale would buy
    ///    nothing at all and cost the product policy;
    /// 2. **the device must be able to give it.** `os_proc_available_memory()`
    ///    is what the runner's own pre-flight refusal consults, and the promise
    ///    a stated budget makes is "this run may add this much, plus the stated
    ///    overshoot". A device that cannot fund that cannot fund the promise.
    ///
    /// A phone's entire process allowance, about 5.0 GB on the owner's
    /// iPhone 16 Pro, holds the first gate's 4.8 GB plus the stated overshoot
    /// only just (it was a gigabyte short of 6.0 GB with the 5.2 GB envelope
    /// before 2026-12-05), so almost every such budget resolves to `.product`:
    /// the fully gated path, with
    /// the 1.9 GB floor, the MLX cache at zero and the plan enforced. On macOS
    /// `availableMemoryBytes` is nil, both gates are absent by construction, and
    /// nothing about the Mac's behaviour changes.
    static func runnerScale(
        statedBudgetBytes: UInt64,
        policy: DeepSeekV41ProductMemoryBudget.Policy = DeepSeekV41ProductMemoryBudget
            .currentPolicy,
        availableMemoryBytes: UInt64? = ProcessFootprint.availableMemory(),
        smallestPinningBudgetBytes: UInt64? = nil
    ) -> DeepSeekV41DecodeRunner.Scale {
        guard statedBudgetBytes > policy.minimumBudgetBytes else { return .product }
        if let available = availableMemoryBytes {
            let pinFloor = smallestPinningBudgetBytes
                ?? DeepSeekV41MemoryDialInputs.smallestPinningBudgetBytes(policy: policy)
            let needed = statedBudgetBytes.addingReportingOverflow(
                policy.budgetOvershootAllowanceBytes)
            guard statedBudgetBytes >= pinFloor, !needed.overflow,
                needed.partialValue <= available
            else { return .product }
        }
        return .stated(
            minimumBudgetBytes: statedBudgetBytes,
            maximumNewTokens: DeepSeekV41ProductMemoryBudget.replyCeiling(
                declaredBudgetBytes: statedBudgetBytes, policy: policy))
    }

    static let registration = ProductModelRuntimeProvider(model: .deepseekV41Flash) {
        let capabilities = DeepSeekV41DecodeRunner(scale: .product).capabilities
        return ModelRuntime.verified(
            capabilities: capabilities,
            acceptsArtifact: { DeepSeekV41ProductArtifact.accepts($0) },
            inspectArtifact: { artifact in
                let configuration = try DeepSeekV41ProductArtifact.loadConfiguration(
                    from: artifact)
                let ladder = try? DeepSeekV41MemoryDialInputs.inspect(artifact)
                return PreparedArtifactRuntimeInspection(
                    // Nil for the reason V4's is nil: V4.1's residency is not
                    // derivable from one stored-byte column either — a pinned
                    // block holds the loaded `BlockFP8Weights` form, whose
                    // scale grid is expanded — so it has no `ArtifactCensus`
                    // and must not be given a misleading one.
                    census: nil,
                    // The ladder the memory dial ranks, read from the block
                    // manifests this artifact publishes. It was nil until the
                    // dial reached V4.1, and nil here is not "no ladder yet" to
                    // a plan — it is K3's residency rules applied to a census of
                    // one zero-sized layer, which is how every V4.1 preset came
                    // out at the 3.4 GB floor. A failure here is still not a
                    // failure to run: V4.1 runs at that floor with nothing
                    // pinned, and a dial with no ladder offers no pinned tier.
                    deepSeekLadder: ladder,
                    progressLayerCount: configuration.numberOfLayers,
                    // The checkpoint's own positions. How much of that a
                    // conversation can use is what the run's memory plan
                    // admits at its budget, and the runner refuses past it
                    // with the budget that would hold it.
                    promptTokenCeiling: configuration.maximumPositionCount - 1,
                    // The reply the conversation's budget holds, priced with
                    // the same plan the run admits against.
                    responseTokenCeiling: ladder.map {
                        ladder -> @Sendable (UInt64, Int) throws -> Int in
                        let policy = DeepSeekV41ProductMemoryBudget.currentPolicy
                        let stride = ladder.expertPoolBytes / UInt64(max(1, policy.expertPoolSlots))
                        return { budget, promptTokens in
                            try DeepSeekV41DecodeRunner.replyCeiling(
                                scale: runnerScale(statedBudgetBytes: budget),
                                declaredBudgetBytes: budget, config: configuration,
                                promptTokenCount: promptTokens,
                                expertPoolBytes: ladder.expertPoolBytes,
                                expertTileStrideBytes: stride,
                                retainedHostBytes: DeepSeekV41MemoryDialInputs
                                    .publishedRetainedHostBytes(policy: policy),
                                policy: policy)
                        }
                    })
            },
            makeTokenizer: { try DeepSeekV41ProductTokenizer(artifact: $0) },
            makeConversationRunner: { conversation, context in
                let scale = runnerScale(
                    statedBudgetBytes: conversation.settings.memoryBudgetBytes)
                guard
                    let options = try sessionOptions(
                        for: conversation, tokenizer: context.tokenizer,
                        sessionFile: context.sessionFile)
                else { return DeepSeekV41DecodeRunner(scale: scale) }
                return DeepSeekV41DecodeRunner(scale: scale, session: options)
            })
    }

    /// The session a conversation's turn runs with (ADR 0023).
    ///
    /// The first turn's length is the encoding of the first user message
    /// alone, with its generation prefix: the block every computation of this
    /// conversation opens with. Every later user message goes in as one block
    /// at its offset (ADR 0023, amendment of 2026-12-05), and its block is
    /// named here from the transcript
    /// (``DeepSeekV41SessionOptions/laterTurnBlocks(isUser:encodedLength:)``),
    /// so a turn with no saved state replays in the conversation's own shape
    /// rather than prefilling the whole transcript at once. Both are passed
    /// whether or not a file exists. The file is read and written at the same
    /// path, at the platform's cadence: every pass on a phone, at the end of
    /// the turn on a Mac.
    ///
    /// Nil for a conversation with no user message, which has no first turn.
    static func sessionOptions(
        for conversation: Conversation, tokenizer: any PromptTokenizing, sessionFile: URL?,
        checkpoint: DeepSeekV41SessionOptions.Checkpoint = .platformDefault
    ) throws -> DeepSeekV41SessionOptions? {
        guard let first = conversation.messages.first(where: { $0.role == .user }) else {
            return nil
        }
        let firstTurn = try tokenizer.encode(turns: [PromptTurn(role: .user, text: first.text)])
        let turns = conversation.messages.map { PromptTurn(role: $0.role, text: $0.text) }
        let blocks = try DeepSeekV41SessionOptions.laterTurnBlocks(
            isUser: turns.map { $0.role == .user }
        ) { count in try tokenizer.encode(turns: Array(turns.prefix(count))).count }
        let file = sessionFile.flatMap {
            ConversationSessionStore.ensureDirectory(for: $0) ? $0 : nil
        }
        return DeepSeekV41SessionOptions(
            restoreFrom: file, writeTo: file, firstTurnTokenCount: firstTurn.count,
            checkpoint: checkpoint, laterTurns: .block, laterTurnBlocks: blocks)
    }
}

extension DeepSeekV41ProductRuntimeProvider {
    /// The budget a turn runs at when the device cannot give the one its chat
    /// states.
    ///
    /// ``runnerScale(statedBudgetBytes:policy:availableMemoryBytes:smallestPinningBudgetBytes:)``
    /// sends a stated budget the device cannot fund (the budget plus the stated
    /// overshoot, above what the device reports still available) to the product
    /// scale: the floor plan, nothing pinned. A smaller rung of the same ladder
    /// usually still fits, and it holds most of what the chat asked for. So the
    /// turn steps down the ladder one rung at a time and runs at the largest
    /// rung under the stated budget that the device can fund.
    ///
    /// The stated budget comes back unchanged when it fits, when the platform
    /// reports no per-process limit (a Mac: `availableMemoryBytes` is nil), and
    /// when no pinning rung fits, where the product scale runs the turn as
    /// before. The chat's own setting is never rewritten; only the turn's
    /// request carries the rung.
    static func admittedBudgetBytes(
        statedBudgetBytes: UInt64, rungs: [UInt64],
        policy: DeepSeekV41ProductMemoryBudget.Policy = DeepSeekV41ProductMemoryBudget
            .currentPolicy,
        availableMemoryBytes: UInt64? = ProcessFootprint.availableMemory(),
        smallestPinningBudgetBytes: UInt64? = nil
    ) -> UInt64 {
        guard let available = availableMemoryBytes else { return statedBudgetBytes }
        func fits(_ budget: UInt64) -> Bool {
            let needed = budget.addingReportingOverflow(policy.budgetOvershootAllowanceBytes)
            return !needed.overflow && needed.partialValue <= available
        }
        if fits(statedBudgetBytes) { return statedBudgetBytes }
        let pinFloor = smallestPinningBudgetBytes
            ?? DeepSeekV41MemoryDialInputs.smallestPinningBudgetBytes(policy: policy)
        let stepped = rungs.filter {
            $0 < statedBudgetBytes && $0 > policy.minimumBudgetBytes && $0 >= pinFloor
                && fits($0)
        }.max()
        return stepped ?? statedBudgetBytes
    }
}
