import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// The opt-in, real-artifact exit gate for DeepSeek V4.1 product registration.
///
/// Ordinary test runs skip before touching the network or the drive. An armed
/// run performs complete repository verification of all 517 GB, then makes the
/// same rooted authority feed the tokenizer and the production runner. Reference
/// output is supplied alongside the arm rather than compiled into the App, for
/// the reason ``DeepSeekV4ProductGateTests`` gives: the owner may publish a
/// newer compatible artifact, and an observation from one immutable
/// source/publication pair cannot silently authorize the next pair.
///
/// The gate runs at either runner scale. `MINIRUN_V41_SCALE=product` is the
/// default — the 2.9 GB floor, the complete bounded plan, and no pinned
/// weights. `MINIRUN_V41_SCALE=stated` runs the same arms against a declared
/// budget above that floor, so the memory dial's residency plan and the per-pass
/// phase decomposition are recorded for a run that actually pins.
///
/// Build the Release test bundle, then invoke this through `xcrun xctest` so the
/// environment reaches the process. `Tools/v41_flash/run_stated_arm.sh` is the
/// script that does it.
final class DeepSeekV41ProductGateTests: XCTestCase {
    func testCurrentVerifiedArtifactMatchesReferenceAndStopsSafely() async throws {
        #if !arch(arm64)
            throw XCTSkip("the V4.1 MLX runtime requires Apple silicon")
        #else
            let configuration = try DeepSeekV41ProductGateConfiguration.load()
            let verified = try await DeepSeekV41GateArtifact.verify(
                configuration, label: "v41-product-gate")
            let authority = verified.authority
            let vocabulary = verified.vocabulary
            let expectedTokenIDs = try configuration.expectedTokenIDs(for: verified.release)

            let promptIDs = try DeepSeekV41NoThinkingChatPrompt(
                messages: [.init(role: .user, content: configuration.prompt)]
            ).encode(using: vocabulary)
            print("[v41-product-gate] prompt ids \(promptIDs)")

            let completed = try await runToCompletion(
                authority: authority, promptIDs: promptIDs,
                maximumNewTokens: configuration.newTokenCount,
                configuration: configuration)
            print(
                "[v41-product-gate] generated \(completed.summary.tokenIDs); text "
                    + "\"\(productText(completed.summary.tokenIDs, vocabulary: vocabulary))\"; "
                    + "digest \(completed.summary.logitsDigest?.hex ?? "none")")

            // The ids are the gate. An arm that states them asserts them; one
            // that does not is a *recording* arm and says so by refusing to
            // pretend otherwise — it still writes the run record, which is what
            // an auditor compares against the cluster reference.
            if let expected = expectedTokenIDs {
                XCTAssertEqual(
                    Array(completed.summary.tokenIDs.prefix(expected.count)), expected,
                    "the run diverged from the reference prefix")
            }
            if let expectedText = configuration.expectedText {
                XCTAssertEqual(
                    productText(completed.summary.tokenIDs, vocabulary: vocabulary),
                    expectedText)
            }
            let endOfSentence = try vocabulary.id(
                for: DeepSeekV41ChatControl.endOfSentence.rawValue)
            if completed.summary.tokenIDs.count < configuration.newTokenCount {
                XCTAssertEqual(
                    completed.summary.tokenIDs.last, endOfSentence,
                    "the arm stopped short without ending at end-of-sentence")
            }
            XCTAssertLessThanOrEqual(
                completed.summary.peakFootprintBytes, configuration.memoryBudgetBytes)
            XCTAssertTrue(completed.summary.budgetRespected)
            try assertScaleMemoryContract(
                completed.resultJSON, arm: "completion", configuration: configuration)
            try verified.assertRecordNamesItsSources(completed.resultJSON)
            try configuration.write(
                completed.resultJSON, filename: configuration.resultFilename("completion"))

            let stopped = try await runUntilFirstCompletedBlockThenStop(
                authority: authority, promptIDs: promptIDs, configuration: configuration)
            XCTAssertTrue(stopped.sawCompletedBlock)
            XCTAssertEqual(stopped.terminalEventCount, 1)
            let cancelled = try XCTUnwrap(stopped.summary)
            XCTAssertLessThanOrEqual(
                cancelled.peakFootprintBytes, configuration.memoryBudgetBytes)
            XCTAssertTrue(cancelled.budgetRespected)
            let stopJSON = try XCTUnwrap(cancelled.resultJSON)
            try assertReleasedBeforeTerminal(stopJSON)
            try assertScaleMemoryContract(
                stopJSON, arm: "stop", configuration: configuration)
            try configuration.write(
                stopJSON, filename: configuration.resultFilename("stop"))
        #endif
    }

    #if arch(arm64)
        private func runToCompletion(
            authority: ArtifactRuntimeAuthority, promptIDs: [Int],
            maximumNewTokens: Int,
            configuration: DeepSeekV41ProductGateConfiguration
        ) async throws -> (summary: RunSummary, resultJSON: Data, telemetry: [RunTelemetry]) {
            // A measurement arm: the `MINIRUN_V41_*` instruments the arm scripts
            // set are allowed here, and only here (``DeepSeekV41Instruments``).
            let runner = DeepSeekV41DecodeRunner(
                scale: configuration.runnerScale, session: nil,
                prefillsFirstBlockInOnePass: false, instruments: .fromEnvironment)
            let session = try runner.start(
                request(
                    authority: authority, promptIDs: promptIDs,
                    maximumNewTokens: maximumNewTokens, configuration: configuration))
            var accepted = false
            var tokens: [Int] = []
            var finished: RunSummary?
            var terminalEvents = 0
            var telemetry: [RunTelemetry] = []
            // The GPU's clock a pass, when the arm asks for it: no verdict on
            // a native pass without it (`docs/experiments/2026-12-16-wave4-v41-native-metal-engine.md`).
            let clock = try DeepSeekV41PassClock.load(outputDirectory: configuration.outputDirectory)
            clock?.begin()
            defer {
                if let clock {
                    for line in clock.finish() { print("[v41-perf-states] \(line)") }
                }
            }
            for try await event in session.events {
                switch event {
                case .accepted:
                    XCTAssertFalse(accepted)
                    accepted = true
                case .token(let token):
                    tokens.append(token.tokenID)
                    clock?.passEnded(tokens.count - 1)
                case .finished(let summary):
                    terminalEvents += 1
                    finished = summary
                case .cancelled:
                    terminalEvents += 1
                    XCTFail("the completion arm was cancelled")
                case .telemetry(let sample):
                    telemetry.append(sample)
                case .log(let line):
                    print("[v41-product-gate] \(line)")
                case .phase, .phaseSummary:
                    break
                }
            }
            XCTAssertTrue(accepted)
            XCTAssertEqual(terminalEvents, 1)
            let summary = try XCTUnwrap(finished)
            XCTAssertEqual(tokens, summary.tokenIDs)
            return (summary, try XCTUnwrap(summary.resultJSON), telemetry)
        }

        private func runUntilFirstCompletedBlockThenStop(
            authority: ArtifactRuntimeAuthority, promptIDs: [Int],
            configuration: DeepSeekV41ProductGateConfiguration
        ) async throws -> (summary: RunSummary?, sawCompletedBlock: Bool, terminalEventCount: Int)
        {
            // A measurement arm: the `MINIRUN_V41_*` instruments the arm scripts
            // set are allowed here, and only here (``DeepSeekV41Instruments``).
            let runner = DeepSeekV41DecodeRunner(
                scale: configuration.runnerScale, session: nil,
                prefillsFirstBlockInOnePass: false, instruments: .fromEnvironment)
            let session = try runner.start(
                request(
                    authority: authority, promptIDs: promptIDs,
                    maximumNewTokens: max(2, configuration.newTokenCount),
                    configuration: configuration))
            var sawCompletedBlock = false
            var didRequestStop = false
            var cancelled: RunSummary?
            var terminalEvents = 0
            for try await event in session.events {
                switch event {
                case .phase(let phase):
                    if phase.fraction.map({ $0 > 0 }) == true {
                        sawCompletedBlock = true
                        if !didRequestStop {
                            didRequestStop = true
                            session.cancel()
                        }
                    }
                case .cancelled(let summary):
                    terminalEvents += 1
                    cancelled = summary
                case .finished:
                    terminalEvents += 1
                    XCTFail("Stop arrived too late; the cancellation arm finished")
                case .accepted, .token, .telemetry, .log, .phaseSummary:
                    break
                }
            }
            XCTAssertTrue(didRequestStop)
            return (cancelled, sawCompletedBlock, terminalEvents)
        }

        private func request(
            authority: ArtifactRuntimeAuthority, promptIDs: [Int],
            maximumNewTokens: Int,
            configuration: DeepSeekV41ProductGateConfiguration
        ) -> RunRequest {
            RunRequest(
                model: .deepseekV41Flash,
                artifact: ArtifactReference(
                    root: configuration.artifactRoot, runtimeAuthority: authority),
                prompt: .tokenIDs(promptIDs),
                memoryBudgetBytes: configuration.memoryBudgetBytes,
                maximumNewTokens: maximumNewTokens,
                knobs: configuration.knobs,
                workingDirectory: configuration.outputDirectory)
        }

        private func productText(
            _ tokenIDs: [Int], vocabulary: DeepSeekV4Vocabulary
        ) -> String {
            let terminalIDs = Set(
                DeepSeekV41ChatControl.allCases.compactMap {
                    try? vocabulary.id(for: $0.rawValue)
                })
            return vocabulary.decode(Array(tokenIDs.prefix { !terminalIDs.contains($0) }))
        }

        /// The memory contract of whichever scale this arm ran, read back from
        /// the run's own JSON — each scale against its own promise.
        private func assertScaleMemoryContract(
            _ data: Data, arm: String,
            configuration: DeepSeekV41ProductGateConfiguration
        ) throws {
            let record = try JSONDecoder().decode(GateRunRecord.self, from: data)
            XCTAssertEqual(
                record.declaredBudgetBytes, configuration.memoryBudgetBytes,
                "\(arm) recorded a budget other than the one it was given")
            XCTAssertTrue(record.budgetRespected, "\(arm) crossed its declared budget")
            // A digest is only attributable to the code it reproduces, and the
            // weights' source revision does not name that code (ADR 0022).
            XCTAssertEqual(
                record.inferenceRevision, DeepSeekV41UpstreamInference.revision,
                "\(arm) recorded a different upstream inference revision")
            XCTAssertEqual(record.inferenceRepository, DeepSeekV41UpstreamInference.repository)
            // The weights are the container's own release (ADR 0024), which for
            // 1017 and 1214 is a different repository from the inference code's.
            XCTAssertEqual(record.sourceRevision, configuration.sourceRevision)
            XCTAssertNotNil(
                DeepSeekV41Release.identify(
                    sourceRepository: record.sourceRepository,
                    sourceRevision: record.sourceRevision),
                "\(arm) recorded weights that are not a known release")
            XCTAssertLessThanOrEqual(
                record.peakFootprintBytes, record.declaredBudgetBytes)

            switch configuration.scale {
            case .product:
                XCTAssertNil(
                    record.pinPlan, "the product scale must not reach the memory dial")
                XCTAssertEqual(record.pinnedBlockCount, 0, "the product scale pins nothing")
                let plan = try XCTUnwrap(
                    record.productMemoryPlan, "the product arm recorded no bounded plan")
                XCTAssertEqual(plan.pinnedDeterministicBytes, 0)
                XCTAssertTrue(plan.isAdmitted)
                XCTAssertTrue(
                    plan.accountsForDeclaredBudget,
                    "the eight-term identity does not partition the declared budget")
            case .stated:
                XCTAssertNil(
                    record.productMemoryPlan,
                    "a stated run must not be admitted against the product floor")
                let plan = try XCTUnwrap(record.pinPlan, "\(arm) produced no residency plan")
                XCTAssertEqual(plan.budgetBytes, configuration.memoryBudgetBytes)
                XCTAssertTrue(
                    plan.isResidencyBalanced,
                    "floor + pinned + hot set + unused does not equal the budget")
                XCTAssertEqual(
                    record.pinnedBlockCount, plan.pinnedLayers.count,
                    "the tier held a different number of blocks than the dial planned")
                XCTAssertEqual(
                    record.pinnedOutputHead, plan.pinnedGlobals?.unit == .outputHead)
            }
            print(
                "[v41-\(configuration.scale.rawValue)-gate] \(arm): peak "
                    + "\(record.peakFootprintBytes) B of \(record.declaredBudgetBytes) B; "
                    + "\(record.pinnedBlockCount) blocks pinned; tiles "
                    + "\(record.expertTileReads) read / \(record.expertTileHits) resident")
        }

        private func assertReleasedBeforeTerminal(_ data: Data) throws {
            let record = try JSONDecoder().decode(GateRunRecord.self, from: data)
            XCTAssertTrue(record.teardown.workloadWasPrepared)
            XCTAssertTrue(record.teardown.workloadReleased)
        }

        /// The subset of the run record this gate reads back. Deliberately not
        /// the engine's own `Payload` type: a gate that decoded the writer's
        /// struct would pass whatever the writer emitted.
        private struct GateRunRecord: Decodable {
            let declaredBudgetBytes: UInt64
            let peakFootprintBytes: UInt64
            let budgetRespected: Bool
            let requestedNewTokens: Int
            let generatedTokenIDs: [Int]
            let logitsSHA256: String?
            let sourceRepository: String
            let sourceRevision: String
            let inferenceRepository: String
            let inferenceRevision: String
            let productMemoryPlan: DeepSeekV41ProductMemoryPlan?
            let pinPlan: PinPlan?
            let pinnedBlockCount: Int
            let pinnedOutputHead: Bool
            let expertTileReads: Int
            let expertTileHits: Int
            let teardown: DeepSeekV41RunEngine.TeardownRecord
        }
    #endif
}

enum DeepSeekV41GateScale: String {
    case product
    case stated
}

enum V41ProductGateConfigurationError: Error, CustomStringConvertible {
    case missing(String)
    case invalid(String, String)

    var description: String {
        switch self {
        case .missing(let name): "the V4.1 product gate needs \(name)"
        case .invalid(let name, let value): "\(name)=\(value) is not usable"
        }
    }
}

/// Everything the armed gate reads from the environment.
///
/// | variable | meaning |
/// | --- | --- |
/// | `MINIRUN_V41_PRODUCT_GATE` | `1`, and nothing else arms the gate |
/// | `MINIRUN_V41_PRODUCT_ARTIFACT` | the container root |
/// | `MINIRUN_V41_PRODUCT_OUT` | where the run records are written |
/// | `MINIRUN_V41_PRODUCT_PUBLICATION_REVISION` | the immutable publication revision |
/// | `MINIRUN_V41_PRODUCT_UNPUBLISHED_TREE` | instead of a publication revision: the digest table an unpublished container is verified against |
/// | `MINIRUN_V41_PRODUCT_CATALOG` | `live` (default) or `bundled`, the app's own pin |
/// | `MINIRUN_V41_PRODUCT_SOURCE_REVISION` | the immutable weights revision the container states |
/// | `MINIRUN_V41_PRODUCT_PROMPT` | the user turn |
/// | `MINIRUN_V41_PRODUCT_BUDGET_BYTES` | the declared memory ceiling |
/// | `MINIRUN_V41_PRODUCT_NEW_TOKENS` | tokens to ask for, default 40 |
/// | `MINIRUN_V41_PRODUCT_EXPECTED_TOKEN_IDS` | optional ids, or `reference`; asserted when stated |
/// | `MINIRUN_V41_PRODUCT_EXPECTED_TEXT` | optional; asserted when stated |
/// | `MINIRUN_V41_SCALE` | `product` (default) or `stated` |
/// | `MINIRUN_V41_VERIFY_DEPTH` | `full` (default) or `metadata` |
/// | `MINIRUN_V41_EXPERT_READ_AHEAD` / `_QUEUE_DEPTH` / `_SLOTS` | pool knobs |
/// | `MINIRUN_V41_EXPERT_TILE_ADOPTION` | `1`/`0`; the gather's transfer mode |
/// | `MINIRUN_V41_EXPERT_SLAB_POOL` | `1`/`0`; gather from a slab in place instead of copied stacks |
/// | `MINIRUN_V41_EXPERT_SLAB_SLOTS` | slab slots per projection; only with the slab |
/// | `MINIRUN_V41_LOGIT_CHUNK_ROWS` | output-head window |
/// | `MINIRUN_V41_MLX_CACHE_BYTES` | MLX cache limit; unset is the scale's default |
/// | `MINIRUN_V41_PERF_STATES` | `1`: the GPU's clock a pass, into `perf/` (``DeepSeekV41PassClock``) |
///
/// The expected ids are **optional**, which V4's are not, and that is the whole
/// difference between a gate and the arm that produces one: the first V4.1 run
/// has nothing to be held to, and ADR 0021 says how the digest it produces
/// becomes the thing the next run is held to.
///
/// Which release the container is, the original, 1017 or 1214 (ADR 0024), is read
/// from the container's own `index.json` and looked up in
/// ``DeepSeekV41Release/known``; the stated source revision has to agree with
/// it. `reference` as the expected ids holds the run to that release's own
/// ``DeepSeekV41StandingReference``, and explicit ids on the standing prompt
/// must be a prefix of it, so a run is never held to another release's answer.
///
/// A container that has no publication yet is run with
/// `MINIRUN_V41_PRODUCT_UNPUBLISHED_TREE` in place of the publication revision:
/// see ``DeepSeekV41UnpublishedTree``. The two are exclusive, the original
/// and 1214 are always run against their publications, and a record from such an arm
/// names the unpublished stand-in as its publication and carries `-unpublished`
/// in its file name.
struct DeepSeekV41ProductGateConfiguration {
    let scale: DeepSeekV41GateScale
    let artifactRoot: URL
    let outputDirectory: URL
    let publication: DeepSeekV41GatePublication
    let sourceRevision: String
    let prompt: String
    let newTokenCount: Int
    let expectation: DeepSeekV41GateExpectation
    let expectedText: String?
    let memoryBudgetBytes: UInt64
    let huggingFaceToken: String?
    /// The shipped catalogue instead of a live fetch.
    let usesBundledCatalog: Bool
    let knobs: RunKnobs
    let verificationRequest: ArtifactVerificationRequest
    /// Whether a stated run's reply is held to what its budget holds.
    /// `MINIRUN_V41_PRODUCT_TOKEN_CEILINGS=off` lets an arm ask for a longer
    /// one; on is the default and what every gate uses. No prompt or first
    /// block is held to a length either way: the plan prices the pass it is
    /// prefilled in.
    var enforcesTokenCeilings = true
    /// Whether the first block goes in one pass, the reference's shape.
    /// `MINIRUN_V41_PRODUCT_PREFILL_PASS=block` asks for it; `plan`, the
    /// default, takes the longest pass the run's budget holds.
    var prefillsFirstBlockInOnePass = false

    static func load(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> DeepSeekV41ProductGateConfiguration {
        guard environment["MINIRUN_V41_PRODUCT_GATE"] == "1" else {
            throw XCTSkip(
                "set MINIRUN_V41_PRODUCT_GATE=1 only for the explicit 517 GB product gate")
        }
        func required(_ name: String) throws -> String {
            guard let value = environment[name], !value.isEmpty else {
                throw V41ProductGateConfigurationError.missing(name)
            }
            return value
        }
        let artifactRoot = URL(
            fileURLWithPath: try required("MINIRUN_V41_PRODUCT_ARTIFACT"),
            isDirectory: true).standardizedFileURL
        let outputDirectory = URL(
            fileURLWithPath: try required("MINIRUN_V41_PRODUCT_OUT"),
            isDirectory: true).standardizedFileURL
        // A publication revision, or the unpublished digest table, never both.
        // An empty value is unset: a shell passes an unset variable as empty.
        func stated(_ name: String) -> String? {
            guard let value = environment[name], !value.isEmpty else { return nil }
            return value
        }
        let publication: DeepSeekV41GatePublication
        switch (
            stated("MINIRUN_V41_PRODUCT_PUBLICATION_REVISION"),
            stated("MINIRUN_V41_PRODUCT_UNPUBLISHED_TREE")
        ) {
        case (let revision?, nil):
            guard isImmutableRevision(revision) else {
                throw V41ProductGateConfigurationError.invalid(
                    "MINIRUN_V41_PRODUCT_PUBLICATION_REVISION", revision)
            }
            publication = .published(revision: revision)
        case (nil, let tree?):
            publication = .unpublished(tree: URL(fileURLWithPath: tree).standardizedFileURL)
        case (_?, let tree?):
            throw V41ProductGateConfigurationError.invalid(
                "MINIRUN_V41_PRODUCT_UNPUBLISHED_TREE with a publication revision", tree)
        case (nil, nil):
            throw V41ProductGateConfigurationError.missing(
                "MINIRUN_V41_PRODUCT_PUBLICATION_REVISION")
        }
        let sourceRevision = try required("MINIRUN_V41_PRODUCT_SOURCE_REVISION")
        let prompt = try required("MINIRUN_V41_PRODUCT_PROMPT")
        let rawBudget = try required("MINIRUN_V41_PRODUCT_BUDGET_BYTES")
        guard let memoryBudgetBytes = UInt64(rawBudget), memoryBudgetBytes > 0 else {
            throw V41ProductGateConfigurationError.invalid(
                "MINIRUN_V41_PRODUCT_BUDGET_BYTES", rawBudget)
        }
        var newTokens = 40
        if let raw = environment["MINIRUN_V41_PRODUCT_NEW_TOKENS"], !raw.isEmpty {
            guard let value = Int(raw), value >= 1 else {
                throw V41ProductGateConfigurationError.invalid(
                    "MINIRUN_V41_PRODUCT_NEW_TOKENS", raw)
            }
            newTokens = value
        }
        var expectation = DeepSeekV41GateExpectation.unstated
        if let raw = environment["MINIRUN_V41_PRODUCT_EXPECTED_TOKEN_IDS"], raw == "reference" {
            expectation = .releaseReference
        } else if let raw = environment["MINIRUN_V41_PRODUCT_EXPECTED_TOKEN_IDS"], !raw.isEmpty {
            let parsed = raw.split(separator: ",").compactMap {
                Int($0.trimmingCharacters(in: .whitespaces))
            }
            guard parsed.count == raw.split(separator: ",").count,
                parsed.allSatisfy({ $0 >= 0 })
            else {
                throw V41ProductGateConfigurationError.invalid(
                    "MINIRUN_V41_PRODUCT_EXPECTED_TOKEN_IDS", raw)
            }
            expectation = .ids(parsed)
        }
        let rawCatalog = environment["MINIRUN_V41_PRODUCT_CATALOG"] ?? "live"
        guard rawCatalog == "live" || rawCatalog == "bundled" else {
            throw V41ProductGateConfigurationError.invalid(
                "MINIRUN_V41_PRODUCT_CATALOG", rawCatalog)
        }
        // The shipped catalogue pins a publication, and an unpublished arm has
        // none to pin.
        if case .unpublished = publication, rawCatalog == "bundled" {
            throw V41ProductGateConfigurationError.invalid(
                "MINIRUN_V41_PRODUCT_CATALOG with MINIRUN_V41_PRODUCT_UNPUBLISHED_TREE",
                rawCatalog)
        }
        let rawScale = environment["MINIRUN_V41_SCALE"] ?? DeepSeekV41GateScale.product.rawValue
        guard let scale = DeepSeekV41GateScale(rawValue: rawScale) else {
            throw V41ProductGateConfigurationError.invalid("MINIRUN_V41_SCALE", rawScale)
        }
        // The App refuses to turn a sub-floor budget into a stated minimum, and
        // this harness derives its scale the same way.
        guard scale == .product
            || memoryBudgetBytes > DeepSeekV41ProductMemoryBudget.minimumBudgetBytes
        else {
            throw V41ProductGateConfigurationError.invalid(
                "MINIRUN_V41_SCALE=stated with MINIRUN_V41_PRODUCT_BUDGET_BYTES", rawBudget)
        }
        guard isImmutableRevision(sourceRevision) else {
            throw V41ProductGateConfigurationError.invalid(
                "MINIRUN_V41_PRODUCT_SOURCE_REVISION", sourceRevision)
        }
        func optionalPositive(_ name: String) throws -> Int? {
            guard let raw = environment[name], !raw.isEmpty else { return nil }
            guard let value = Int(raw) else {
                throw V41ProductGateConfigurationError.invalid(name, raw)
            }
            return value
        }
        // Refused rather than coerced, for the reason every other knob here is:
        // an arm recorded under a transfer mode it did not use is worse than an
        // arm that did not start.
        func optionalFlag(_ name: String) throws -> Bool? {
            guard let raw = environment[name], !raw.isEmpty else { return nil }
            switch raw {
            case "1", "true", "on": return true
            case "0", "false", "off": return false
            default: throw V41ProductGateConfigurationError.invalid(name, raw)
            }
        }
        var knobs = RunKnobs()
        knobs.expertReadAhead = try optionalPositive("MINIRUN_V41_EXPERT_READ_AHEAD")
        knobs.queueDepth = try optionalPositive("MINIRUN_V41_EXPERT_QUEUE_DEPTH")
        knobs.expertPoolSlots = try optionalPositive("MINIRUN_V41_EXPERT_SLOTS")
        knobs.logitChunkRows = try optionalPositive("MINIRUN_V41_LOGIT_CHUNK_ROWS")
        knobs.expertTileAdoption = try optionalFlag("MINIRUN_V41_EXPERT_TILE_ADOPTION")
        knobs.expertSlabPool = try optionalFlag("MINIRUN_V41_EXPERT_SLAB_POOL")
        knobs.expertSlabSlots = try optionalPositive("MINIRUN_V41_EXPERT_SLAB_SLOTS")
        // A stated budget below the dial's 6.14 GB floor pins nothing at the
        // default 512 MiB cache; stating a smaller cache is how an arm at a
        // small stated budget still pins a block.
        if let cache = try optionalPositive("MINIRUN_V41_MLX_CACHE_BYTES") {
            guard cache >= 0 else {
                throw V41ProductGateConfigurationError.invalid(
                    "MINIRUN_V41_MLX_CACHE_BYTES", "\(cache)")
            }
            knobs.mlxCacheLimitBytes = cache
        }

        // Full is the default and the only request a *gate* may use: it digests
        // every published file, which for V4.1 is 517 GB. A `spot` arm reads a
        // couple of gigabytes and is for iterating on the runner, never for
        // producing a reference -- the record's name carries the depth it used,
        // so an arm that spot-checked cannot be mistaken for one that verified.
        let rawDepth = environment["MINIRUN_V41_VERIFY_DEPTH"] ?? "full"
        let request: ArtifactVerificationRequest
        switch rawDepth {
        case "full": request = .full
        case "spot": request = .spotCheck()
        default:
            throw V41ProductGateConfigurationError.invalid(
                "MINIRUN_V41_VERIFY_DEPTH", rawDepth)
        }

        let rawCeilings = environment["MINIRUN_V41_PRODUCT_TOKEN_CEILINGS"] ?? "on"
        guard rawCeilings == "on" || rawCeilings == "off" else {
            throw V41ProductGateConfigurationError.invalid(
                "MINIRUN_V41_PRODUCT_TOKEN_CEILINGS", rawCeilings)
        }
        let rawPass = environment["MINIRUN_V41_PRODUCT_PREFILL_PASS"] ?? "plan"
        guard rawPass == "plan" || rawPass == "block" else {
            throw V41ProductGateConfigurationError.invalid(
                "MINIRUN_V41_PRODUCT_PREFILL_PASS", rawPass)
        }

        try FileManager.default.createDirectory(
            at: outputDirectory, withIntermediateDirectories: true)
        var configuration = DeepSeekV41ProductGateConfiguration(
            scale: scale, artifactRoot: artifactRoot, outputDirectory: outputDirectory,
            publication: publication, sourceRevision: sourceRevision,
            prompt: prompt, newTokenCount: newTokens,
            expectation: expectation,
            // Empty is *unstated*, not "expect the empty string". A shell
            // passes an unset variable through as an empty one, and an arm that
            // read that as an expectation would fail every recording run
            // against the text it had just produced.
            expectedText: environment["MINIRUN_V41_PRODUCT_EXPECTED_TEXT"]
                .flatMap { $0.isEmpty ? nil : $0 },
            memoryBudgetBytes: memoryBudgetBytes,
            huggingFaceToken: environment["HF_TOKEN"],
            usesBundledCatalog: rawCatalog == "bundled",
            knobs: knobs, verificationRequest: request)
        configuration.enforcesTokenCeilings = rawCeilings == "on"
        configuration.prefillsFirstBlockInOnePass = rawPass == "block"
        return configuration
    }

    var runnerScale: DeepSeekV41DecodeRunner.Scale {
        switch scale {
        case .product:
            return .product
        case .stated:
            return .stated(
                minimumBudgetBytes: memoryBudgetBytes,
                maximumNewTokens: enforcesTokenCeilings
                    ? DeepSeekV41ProductMemoryBudget.replyCeiling(
                        declaredBudgetBytes: memoryBudgetBytes)
                    : max(
                        newTokenCount,
                        DeepSeekV41ProductMemoryBudget.replyCeiling(
                            declaredBudgetBytes: memoryBudgetBytes)))
        }
    }

    func resultFilename(_ arm: String) -> String {
        let depth: String
        switch verificationRequest {
        case .full: depth = ""
        case .spotCheck: depth = "-spotcheck"
        }
        let published: String
        switch publication {
        case .published: published = ""
        case .unpublished: published = "-unpublished"
        }
        return "deepseek-v41-product-\(arm)-\(scale.rawValue)\(depth)\(published).json"
    }

    /// The release the container states, checked against everything this arm
    /// was told: a known release, the stated weights revision, and a
    /// publication that release can have.
    func release(statedBy index: ArtifactIndexIdentity) throws -> DeepSeekV41Release {
        let stated = index.repositories.map { "\($0.repoID)@\($0.revision ?? "?")" }
            .joined(separator: ", ")
        guard let release = DeepSeekV41Release.identify(index) else {
            throw V41ProductGateConfigurationError.invalid(
                "the container's index.json source", stated.isEmpty ? "none" : stated)
        }
        guard release.sourceRevision == sourceRevision else {
            throw V41ProductGateConfigurationError.invalid(
                "MINIRUN_V41_PRODUCT_SOURCE_REVISION (the container states \(stated))",
                sourceRevision)
        }
        switch publication {
        case .published:
            // This build pins a publication of each release: the bundled V4.1
            // entry is 1214's, and the original and 1017 are retained.
            break
        case .unpublished(let tree):
            // The stand-in is 1017's name; the original and 1214 are gated
            // against their publications.
            guard release == .release1017 else {
                throw V41ProductGateConfigurationError.invalid(
                    "MINIRUN_V41_PRODUCT_UNPUBLISHED_TREE for the published "
                        + "\(release.name) release",
                    tree.path)
            }
        }
        return release
    }

    /// The ids this arm holds `release`'s run to, or nil for a recording arm.
    func expectedTokenIDs(for release: DeepSeekV41Release) throws -> [Int]? {
        let reference = prompt == DeepSeekV41StandingReference.prompt
            ? DeepSeekV41StandingReference.of(release) : nil
        switch expectation {
        case .unstated:
            return nil
        case .releaseReference:
            guard let reference else {
                throw V41ProductGateConfigurationError.invalid(
                    "MINIRUN_V41_PRODUCT_EXPECTED_TOKEN_IDS for release \(release.name) "
                        + "and this prompt", "reference")
            }
            return reference.tokenIDs
        case .ids(let ids):
            if let reference, !reference.tokenIDs.starts(with: ids) {
                throw V41ProductGateConfigurationError.invalid(
                    "MINIRUN_V41_PRODUCT_EXPECTED_TOKEN_IDS (not release \(release.name)'s "
                        + "reference)", ids.map(String.init).joined(separator: ","))
            }
            return ids
        }
    }

    func write(_ data: Data, filename: String) throws {
        try data.write(
            to: outputDirectory.appendingPathComponent(filename), options: .atomic)
    }

    /// A 40-hex-character commit. A branch name would let the gate's evidence
    /// describe a moving target.
    static func isImmutableRevision(_ value: String) -> Bool {
        value.count == 40
            && value.allSatisfy { $0.isHexDigit && ($0.isNumber || $0.isLowercase) }
    }
}

#if os(macOS) && arch(arm64)
    /// ``Qwen4PerfStateSampler`` over a V4.1 arm: one interval a pass, pass 0
    /// the prefill, closed when the pass's token arrives. Armed by
    /// `MINIRUN_V41_PERF_STATES=1`; writes `perf/perf-states.json` under the
    /// arm's output and ends with the steady passes' (`p>=4`) medians, the
    /// figures the arm's record quotes.
    final class DeepSeekV41PassClock {
        private let sampler: Qwen4PerfStateSampler
        /// The last pass that gave a token: the interval opened after it is
        /// the run's teardown, not a pass.
        private var lastPass = -1

        private init(sampler: Qwen4PerfStateSampler) { self.sampler = sampler }

        static func load(
            outputDirectory: URL,
            environment: [String: String] = ProcessInfo.processInfo.environment
        ) throws -> DeepSeekV41PassClock? {
            switch environment["MINIRUN_V41_PERF_STATES"] ?? "0" {
            case "0": return nil
            case "1":
                return DeepSeekV41PassClock(
                    sampler: Qwen4PerfStateSampler(
                        output: outputDirectory.appendingPathComponent("perf")))
            case let other:
                throw V41ProductGateConfigurationError.invalid("MINIRUN_V41_PERF_STATES", other)
            }
        }

        func begin() { sampler.begin("pass 0") }

        /// Pass `index` gave its token: its interval closes, the next opens.
        func passEnded(_ index: Int) {
            lastPass = index
            sampler.mark("pass \(index + 1)")
        }

        func finish() -> [String] {
            var lines = sampler.finish()
            lines.append(Self.steadySummary(sampler.closed, lastPass: lastPass))
            return lines
        }

        /// The medians over passes 4 to `lastPass`, the steady passes of the
        /// arm's decode median (`2026-12-16-wave4-v41-flash-operators.md`).
        static func steadySummary(
            _ intervals: [Qwen4PerfStateSampler.Interval], lastPass: Int
        ) -> String {
            let steady = intervals.filter {
                guard $0.pass.hasPrefix("pass "), let index = Int($0.pass.dropFirst(5)) else {
                    return false
                }
                return index >= 4 && index <= lastPass
            }
            func median(_ values: [Double]) -> Double? {
                let sorted = values.filter { $0.isFinite }.sorted()
                guard !sorted.isEmpty else { return nil }
                let middle = sorted.count / 2
                return sorted.count.isMultiple(of: 2)
                    ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle]
            }
            let share = median(steady.compactMap(\.gpuActiveShare)).map {
                String(format: "%.1f%%", 100 * $0)
            } ?? "not read"
            let mhz = median(steady.compactMap(\.gpuActiveMHz)).map {
                String(format: "%.0f MHz", $0)
            } ?? "not read"
            return "steady p>=4 over \(steady.count) passes: GPU active \(share) at \(mhz) (medians)"
        }
    }
#endif

