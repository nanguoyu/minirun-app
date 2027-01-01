import Foundation
import MinirunKit
import MinirunRunners
import ModelAdapters

// =============================================================================
// MARK: - Preview catalog
// =============================================================================
//
// Which numbers here are transcribed, and which are placeholders. This
// distinction is the point of the file, so it is at the top rather than in a
// footnote:
//
// TRANSCRIBED — from the MinirunKit API design's §0, which walked the live
// Hugging Face tree on 2026-08-11, and from the M10 device record:
//
//   * the three repo ids, their pinned 40-hex commits, and for each of them the
//     payload/metadata byte counts, the payload/metadata file counts and the
//     largest single file;
//   * K3 product chat's platform policy: the supported Mac boundary is
//     8,000,000,000 B, while the iOS floor is the twice-completed
//     5,800,000,000 B device record; V4's measured
//     Apple-silicon macOS product boundary;
//   * K3's widest deterministic layer as stored, 2,341,257,216 B, its widened
//     4,682,514,432 B, the 2,581,886,208 B product working reserve and the
//     1,267,810,304 B staged-pair peak;
//   * the one-token demonstration: token 3372, twice, bit-identical logits,
//     5.26 GB peak inside a 5.80 GB stated budget, thermally nominal;
//   * V4.1's memory-dial ladder, read from the published container's own block
//     and globals manifests — `deepSeekV41MeasuredLadder` states each of the six
//     block shapes and where their totals were confirmed.
//
// PLACEHOLDER — invented so the screens have something to draw, and marked as
// such wherever they surface. No claim rests on any of them:
//
//   * every per-expert byte size and hot-set saturation slot count;
//   * V4's projected memory-dial ladder, which spreads a recorded per-pass
//     block-FP8 total evenly across 43 layers because the per-layer split is
//     not recorded. It is replaced by the artifact's own manifests before any
//     V4 run, and `deepSeekV4ProjectedLadder` says exactly what it assumes;
//   * H3's memory profile (it has no chat-product runner in this build);
//   * every `WorkloadTerms` compute term;
//   * the seeded link calibration and the seeded run history.
//
// The shipping App never iterates this file as its catalog. MinirunKit's
// bundled/live `ModelCatalogSnapshot` defines that open set; these fixtures
// only supplement App-only memory/workload geometry for known preview models.
// Unknown descriptors keep honest unknown/zero geometry rather than being
// dropped.

/// The nine scalar fields a published `index.json` carries. No per-file digests
/// live here — the complete digest table is the repo tree, not the index.
struct ArtifactIndexSummary: Equatable, Sendable {
    /// Nil where the published index does not declare one. Rendering a layer
    /// count we do not have would be inventing one.
    let layers: Int?
    let globals: Int?
    let files: Int
    let bytes: UInt64
    let sourceRepo: String?
    let sourceRevision: String?

    var claim: IndexClaim {
        IndexClaim(
            declaredFileCount: files, declaredBytes: bytes,
            sourceRepo: sourceRepo, sourceRevision: sourceRevision)
    }
}

/// One catalog entry, with everything the product's screens need beside the
/// descriptor the kit will vend.
struct CatalogEntry: Equatable, Sendable, Identifiable {
    let descriptor: ModelDescriptor
    let index: ArtifactIndexSummary
    let memory: MemoryProfile
    let terms: WorkloadTerms
    /// Sentence for the catalog row when there is no runner.
    let architectureSubtitle: String

    var id: ModelID { descriptor.id }

    /// Where the bytes come from, in one line.
    ///
    /// The name above it is the model's real name — Kimi K3, not `K3-flagship`
    /// — so the line that disambiguates two builds of the same model is the
    /// repository, not a suffix bolted onto the name. Locally built artifacts
    /// name the tool instead, because that is their provenance.
    var provenanceSubtitle: String {
        switch descriptor.source {
        case .huggingFaceRepo(let repo): return repo.repoID
        case .locallyBuilt(let tool): return "built locally by \(tool)"
        }
    }
}

enum CatalogFixtures {

    // MARK: Byte constants, spelled out so a diff shows a changed digit

    static let k3PayloadBytes: UInt64 = 1_559_976_181_760
    static let k3MetadataBytes: UInt64 = 19_614_826
    static let k3WidestDeterministicLayerStored: UInt64 = 2_341_257_216
    static let workingSetReserve = K3ProductMemoryBudget.flagshipDefaultWorkingReserveBytes
    static let k3StagedPairPeak: UInt64 = 1_267_810_304
    static let k3ProductMinimumBudget = K3ProductMemoryBudget.minimumBudgetBytes
    static let k3OnRecordMinimumBudget: UInt64 = 5_800_000_000
    /// The stated routed-expert pool, M9C. Part of the working floor.
    static let k3ExpertPoolBytes: UInt64 = 46_792_704

    #if os(iOS)
        static let k3ProductMemoryNote =
            "On iPhone and iPad, K3's floor is the verified 5.80 GB device boundary."
    #else
        static let k3ProductMemoryNote =
            "Product chat reserves the widened layer, routed-expert pool, rolling KDA/MLA "
            + "state and allocator headroom. Its exact default floor is 7.31 GB; the "
            + "runner uses a conservative 8.00 GB boundary."
    #endif
    static let k3ProductTokenNote =
        "A response is as long as the chat's memory budget holds."

    // MARK: Censuses

    /// K3's census is `ArtifactCensus.measuredFlagship()` — the kit's own, the
    /// same value `MemoryDialPlannerTests` and the decode loop use. Nothing here
    /// re-types those 93 layer sizes, which is the whole point: the dial and the
    /// run cannot disagree about what the artifact is.
    ///
    /// `try!` is load-bearing rather than lazy. The census's initialiser refuses
    /// a ragged or self-contradicting layer table, and the flagship one is a
    /// constant in the kit; if it ever stopped validating, a preview catalog
    /// quietly falling back to an empty model would hide the fact.
    static let k3Census: ArtifactCensus = try! ArtifactCensus.measuredFlagship()

    /// PROJECTION. DeepSeek V4's ladder before any copy of the artifact has
    /// been read, so the dial has something to draw and a new chat has a preset
    /// to start from before the first verification completes.
    ///
    /// It is replaced, model-wide, the moment `DeepSeekV4MemoryDialInputs`
    /// reads the real layer manifests — which is the only source of a number
    /// this screen will run against. Until then:
    ///
    /// * **43 layers of 136,495,488 B read.** The block-FP8 sum a pass reads is
    ///   recorded (5,869,305,856 B, `docs/design/v4-memory-dial.md` §4); the
    ///   split across layers is not, so it is spread evenly and rounded to a
    ///   per-layer multiple of 32 — 128 B over 5.87 GB. The real per-layer
    ///   table also carries BF16 plain tensors this does not, so the projected
    ///   ladder is slightly *cheaper* than the measured one; the measured one
    ///   replaces it before anything runs.
    /// * **The globals rung at the published table shape.** `129280 × 4096`
    ///   BF16 is 1,059,061,760 B for each of the two tables. The head is read
    ///   whole every pass, so pinning it saves exactly what it costs; the
    ///   embedding is read one 8,192 B row per decode token, which is why it is
    ///   censused and never ranked (`v4-memory-dial.md` §3.8).
    /// * **Resident at 33/32 of read**, the scale-grid expansion the design
    ///   record derives (§3.1), which is what makes a V4 layer score ~0.970
    ///   rather than K3's 1.000.
    /// * **The floor at §4's own terms**: the 1.8 GB measured transient
    ///   execution envelope, the routed-expert pool, the saturated 512 MiB MLX
    ///   cache and the stated 256 MiB pin margin. Retained generation state and
    ///   the one-layer replacement are prompt-dependent and small for a chat,
    ///   as §4 says; the measured ladder prices them exactly.
    static let deepSeekV4ProjectedLadder: DeepSeekV4MemoryDialInputs.ArtifactProfile = {
        let read = [UInt64](repeating: 136_495_488, count: 43)
        let census = try! DeepSeekV4MemoryDial.Census(
            layerReadBytes: read,
            layerResidentBytes: read.map { $0 * 33 / 32 },
            globals: DeepSeekV4MemoryDial.Globals(
                headResidentBytes: 1_059_061_760,
                headReadBytesPerToken: 1_059_061_760,
                embeddingResidentBytes: 1_059_061_760,
                embeddingReadBytesPerToken: 8_192),
            expertBytesPerToken: 0)
        let expertPool: UInt64 = 17_826_048
        return DeepSeekV4MemoryDialInputs.ArtifactProfile(
            census: census,
            floor: WorkingSetFloor(
                widestResidentLayerBytes: DeepSeekV4ProductMemoryBudget.transientExecutionBytes,
                expertPoolBytes: expertPool,
                workingReserveBytes: 536_870_912
                    + DeepSeekV4MemoryDialInputs.statedPinMarginBytes),
            expertPoolBytes: expertPool)
    }()

    /// MEASURED. DeepSeek V4.1's ladder, before a copy of the artifact has been
    /// read on this machine.
    ///
    /// Unlike V4's projection above, every byte column here is the published
    /// container's own. `nanguoyu/DeepSeek-V4.1-Flash-minirun@fbf8d74e` states
    /// only **six** distinct block shapes over its forty blocks, so the whole
    /// table fits as a base shape and five named exceptions rather than as a
    /// spread of a total nobody split:
    ///
    /// * 31 plain blocks at 170,240,984 B read / 174,959,576 B resident;
    /// * blocks 24, 28, 32 and 36 — the later index sources — at
    ///   175,844,312 / 180,693,976;
    /// * blocks 2 and 8 at 186,462,424 / 191,312,088 and block 20 at
    ///   181,219,544 / 186,069,208, which carry KV-source geometry;
    /// * the two Engram blocks, 1 and 14, at 327,789,528 / 337,243,096 and
    ///   344,010,968 / 353,595,608, because `engram.wkv` is `[25600, 6144]` FP8.
    ///
    /// They sum to 7,206,792,640 B read and 7,406,054,848 B resident, which is
    /// exactly the dense total the phase 3 arms measured
    /// (`docs/experiments/2026-09-11-v41-phase3-runner.md` §3: 7.21 GB of dense
    /// weights re-read every token at the floor, 8,729,882,048 B of resident
    /// weights at 15 GB with the head).
    ///
    /// The globals rung is `global00`'s own: head and embedding are both
    /// `[129280, 5120]` BF16 at 1,323,827,200 B, the head is walked whole every
    /// pass so pinning it saves what it costs, and a decode token reads one
    /// 10,240 B embedding row — which is why that table is censused and never
    /// ranked.
    ///
    /// The floor is the stated dial terms: the 5.2 GB transient envelope of a
    /// run that **pins** (measured on phase 3's stated arm, and not the 3.2 GB
    /// the floor arm measured with nothing resident), the 20-slot routed-expert
    /// pool at one expert's half-tile, the saturated 512 MiB MLX cache and the
    /// stated 256 MiB pin margin. The retained state and one-block replacement
    /// are prompt-dependent and small (~8 MB at the product ceilings);
    /// `DeepSeekV41MemoryDialInputs.inspect` prices them exactly and replaces
    /// this the moment a copy is verified.
    static let deepSeekV41MeasuredLadder: DeepSeekV4MemoryDialInputs.ArtifactProfile =
        deepSeekV41MeasuredLadder(policy: DeepSeekV41ProductMemoryBudget.currentPolicy)

    /// K3's catalog memory profile, priced by a named platform policy.
    ///
    /// The same parameterization as ``deepSeekV41Memory(policy:)`` below and
    /// for the same reason. K3's floor and its working reserve are platform
    /// terms — the Mac's supported 8.00 GB boundary and 2.58 GB reserve against
    /// the bounded iPhone tier's twice-completed 5.80 GB device record and
    /// 0.98 GB reserve — so a fixture that only ever asked `currentPolicy` could
    /// state one platform's numbers and be asserted on the other. A suite that
    /// means "the Mac's arithmetic" now says so by naming the Mac's policy, and
    /// is byte-identical wherever it is hosted.
    ///
    /// `onRecordMinimumBudgetBytes` is 5.80 GB on both, because it is not a
    /// policy term at all: it is the one-token device arm that actually ran,
    /// twice, with matching logits. The iPhone tier's floor coinciding with it
    /// is why that tier exists.
    static func k3Memory(policy: K3ProductMemoryBudget.Policy) -> MemoryProfile {
        MemoryProfile(
            census: k3Census,
            expertPoolBytes: k3ExpertPoolBytes,
            workingSetReserveBytes: K3ProductMemoryBudget.defaultWorkingReserveBytes(
                for: policy),
            requiredMinimumBudgetBytes: policy.minimumBudgetBytes,
            onRecordMinimumBudgetBytes: k3OnRecordMinimumBudget,
            provenance: .declaredByIndex)
    }

    /// V4.1's catalog memory profile, priced by a named platform policy.
    ///
    /// The product floor goes in all three places, exactly as V4's entry states
    /// its 2 GB one. The reserve carries it so the arithmetic floor is the
    /// admitted envelope rather than zero; the required minimum is the boundary
    /// the platform policy declares; and on the Mac the 3.41 GB floor is also
    /// a budget V4.1 is on record as running inside: the floor arms ran at
    /// 3.4 GB, before the plan priced the host buffers kept between reads, and
    /// produced the same tokens as the 15 GB arm.
    ///
    /// The entry used to state none of them, and the dial refused nothing: a
    /// V4.1 chat could be sent below the floor its own runner requires and meet
    /// the refusal inside the run instead of in the dial. It then stated all
    /// three as **constants**, and a constant is how an iPhone came to open
    /// every new chat at the Mac's 3.4 GB while its own runner's floor was
    /// 1.9 GB. They are the policy's now, and the policy is a parameter so the
    /// Mac's suite can check the phone's numbers.
    static func deepSeekV41Memory(
        policy: DeepSeekV41ProductMemoryBudget.Policy
    ) -> MemoryProfile {
        MemoryProfile(
            census: unknownGeometryCensus,
            expertPoolBytes: 0,
            workingSetReserveBytes: policy.minimumBudgetBytes,
            requiredMinimumBudgetBytes: policy.minimumBudgetBytes,
            // Only the Mac has an arm at its floor. The iPhone policy is
            // experimental and nothing has run at 1.9 GB on a phone, so it
            // claims no record — the dial then refuses at the product boundary,
            // which is the same number, without calling it a measurement.
            onRecordMinimumBudgetBytes: policy.isExperimental
                ? nil : policy.minimumBudgetBytes,
            provenance: .declaredByIndex,
            deepSeekLadder: deepSeekV41MeasuredLadder(policy: policy))
    }

    /// The same census, priced by a named platform policy.
    ///
    /// Stated as a function so the macOS suite can draw the **iPhone** dial —
    /// its floor, its presets and their deficits — without pretending it ran on
    /// an iPhone, which is the same reason the policies are values at all.
    static func deepSeekV41MeasuredLadder(
        policy: DeepSeekV41ProductMemoryBudget.Policy
    ) -> DeepSeekV4MemoryDialInputs.ArtifactProfile {
        var read = [UInt64](repeating: 170_240_984, count: 40)
        var resident = [UInt64](repeating: 174_959_576, count: 40)
        for block in [24, 28, 32, 36] {
            read[block] = 175_844_312
            resident[block] = 180_693_976
        }
        for block in [2, 8] {
            read[block] = 186_462_424
            resident[block] = 191_312_088
        }
        read[20] = 181_219_544
        resident[20] = 186_069_208
        read[1] = 327_789_528
        resident[1] = 337_243_096
        read[14] = 344_010_968
        resident[14] = 353_595_608
        // The routed experts at the published geometry: a hundred and twenty
        // whole-projection rungs after the head, and the 4.51 GB a decode
        // pass reads of them.
        let experts = DeepSeekV41MemoryDialInputs.publishedRoutedExpertParts(
            maximumBufferBytes: AppModel.residencyMaximumBufferBytes)
        let census = try! DeepSeekV4MemoryDial.Census(
            layerReadBytes: read,
            layerResidentBytes: resident,
            globals: DeepSeekV4MemoryDial.Globals(
                headResidentBytes: 1_323_827_200,
                headReadBytesPerToken: 1_323_827_200,
                embeddingResidentBytes: 1_323_827_200,
                embeddingReadBytesPerToken: 10_240),
            expertBytesPerToken: experts.readBytesPerToken,
            routedExpertParts: experts.parts)
        // Every term of this floor is the **platform policy's**: the pool is
        // its slot count at the published half-tile, and the pinned envelope is
        // `pinnedTransientExecutionBytes`. On a Mac they are the numbers above;
        // on a phone they are the iPhone policy's, which is what stops a phone
        // being offered a Mac's ladder before a copy has been read.
        let expertPool = UInt64(policy.expertPoolSlots) * 6_266_880
        return DeepSeekV4MemoryDialInputs.ArtifactProfile(
            census: census,
            floor: WorkingSetFloor(
                widestResidentLayerBytes: policy.pinnedTransientExecutionBytes,
                expertPoolBytes: expertPool,
                // The host buffers a run at any rung keeps between reads,
                // which `inspect` prices from the manifests; at the published
                // geometry 73,850,880 B on the Mac and 48,783,360 B on a phone.
                workingReserveBytes: 536_870_912
                    + DeepSeekV41MemoryDialInputs.statedPinMarginBytes
                    + DeepSeekV41MemoryDialInputs.publishedRetainedHostBytes(policy: policy),
                transientBytesPerPinnedLayer: policy.pinnedTransientBytesPerBlock),
            expertPoolBytes: expertPool)
    }

    /// A model with no runner and no published geometry. One zero-sized layer,
    /// so the census is well-formed and nothing is pinnable — which is the
    /// truth: there is no ladder to climb until somebody reads the containers.
    static let unknownGeometryCensus: ArtifactCensus = try! ArtifactCensus(
        layerStoredBytes: [0], layerResidentBytes: [0],
        globalsStoredBytes: 0, globalsBytesReadPerToken: 0,
        expertStrideBytes: 0, expertsPerLayer: 0, routedExpertsPerToken: 0,
        moeLayerCount: 0, measuredDeterministicBytesPerToken: 0)

    // MARK: Entries

    static let kimiK3 = CatalogEntry(
        descriptor: ModelDescriptor(
            id: .kimiK3,
            displayName: "Kimi K3",
            precisionTag: "4-bit",
            architecture: .kimiK3MoE,
            layout: .k3FlagshipLayerStreams,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: "nanguoyu/Kimi-K3-minirun",
                    revision: "4715a509773c958e26a31f5e07dd2897f20e0400")),
            payloadBytes: k3PayloadBytes,
            metadataBytes: k3MetadataBytes,
            payloadFileCount: 372,
            metadataFileCount: 99,
            largestFileBytes: 5_240_799_232,
            minimumBudgetBytes: k3ProductMinimumBudget,
            runner: .decodeRunner,
            licenseName: "Modified MIT",
            licenseAcknowledgementRequired: true,
            notes: [
                "A byte-preserving repack. No quantization was applied to publish it, and none "
                    + "is applied to run it.",
                k3ProductMemoryNote,
                k3ProductTokenNote,
            ]),
        index: ArtifactIndexSummary(
            layers: 93, globals: 1, files: 372, bytes: k3PayloadBytes,
            sourceRepo: "nanguoyu/Kimi-K3-minirun",
            sourceRevision: "9f62e4e9fffbd0a83ddd60e1c209d828994b3569"),
        memory: k3Memory(policy: K3ProductMemoryBudget.currentPolicy),
        // The two byte terms are the measured per-token split. The compute term
        // is the residual: it is set so that the projection at the historical
        // one-token budget, over the link on record, lands on the pass actually
        // measured — 5:57 a token. Fitting the one unmeasured term to the
        // recorded outcome is what makes the curve a restatement of the record
        // rather than a guess sitting next to it. `SpeedProjectionTests` pins it.
        //
        // 151.89 and not 160.64. The old value was fitted while the projector
        // still gave the budget an expert-cache credit, and at 5,800,000,000 B
        // that credit was worth 8.75 s the run never got. The derived tier
        // product ladder says no budget below 116,129,117,440 B pins a single expert, so
        // the credit is gone and the residual absorbs what it was hiding. Same
        // recorded outcome, one fewer invented term underneath it.
        terms: WorkloadTerms(
            deterministicBytesPerToken: 111_200_000_000,
            expertBytesPerToken: 77_500_000_000,
            computeSecondsPerToken: 151.89,
            isMeasuredHere: false),
        architectureSubtitle: "Kimi K3 MoE")

    static let deepseekV4Flash = CatalogEntry(
        descriptor: ModelDescriptor(
            id: .deepseekV4Flash,
            displayName: "DeepSeek V4 Flash 0731",
            precisionTag: "4-bit",
            architecture: .deepseekV4FlashMoE,
            layout: .v4FlashUnitBundle,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: "nanguoyu/DeepSeek-V4-Flash-0731-minirun",
                    revision: "44467e2442de88338cc2491204573902084ef4f3")),
            payloadBytes: 166_893_192_184,
            metadataBytes: 6_899_052,
            payloadFileCount: 577,
            metadataFileCount: 53,
            largestFileBytes: 1_140_867_072,
            minimumBudgetBytes: DeepSeekV4ProductMemoryBudget.minimumBudgetBytes,
            runner: .decodeRunner,
            licenseName: "DeepSeek License",
            licenseAcknowledgementRequired: true,
            notes: [
                "Arm64 macOS and iOS can run a completely verified compatible publication. "
                    + "Intel Macs are unsupported because MLX has no x86_64 runtime."
            ]),
        index: ArtifactIndexSummary(
            layers: nil, globals: 1, files: 577, bytes: 166_893_192_184,
            sourceRepo: "nanguoyu/DeepSeek-V4-Flash-0731-minirun",
            sourceRevision: "44467e2442de88338cc2491204573902084ef4f3"),
        memory: MemoryProfile(
            census: unknownGeometryCensus,
            expertPoolBytes: 0,
            workingSetReserveBytes: DeepSeekV4ProductMemoryBudget.minimumBudgetBytes,
            requiredMinimumBudgetBytes: DeepSeekV4ProductMemoryBudget.minimumBudgetBytes,
            onRecordMinimumBudgetBytes: DeepSeekV4ProductMemoryBudget.minimumBudgetBytes,
            provenance: .declaredByIndex,
            deepSeekLadder: deepSeekV4ProjectedLadder),
        terms: WorkloadTerms(
            deterministicBytesPerToken: 0, expertBytesPerToken: 0,
            computeSecondsPerToken: 0, isMeasuredHere: false),
        architectureSubtitle: "DeepSeek V4 Flash MoE")

    static let deepseekV41Flash = CatalogEntry(
        descriptor: ModelDescriptor(
            id: .deepseekV41Flash,
            displayName: "DeepSeek V4.1 Flash 1214",
            precisionTag: "4-bit",
            architecture: .deepseekV41FlashMoE,
            layout: .v41FlashUnitBundle,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: "nanguoyu/DeepSeek-V4.1-Flash-1214-minirun",
                    revision: "3b745e9f83d3419192cadc711193e91c606acf72")),
            payloadBytes: 517_260_264_264,
            metadataBytes: 7_074_010,
            payloadFileCount: 557,
            metadataFileCount: 67,
            largestFileBytes: 8_192_016_384,
            // The platform policy's floor, the way V4's row states its own. It
            // was the 3.4 GB literal until the iPhone dial work, and a literal
            // is exactly how a phone came to be offered the Mac's floor.
            minimumBudgetBytes: DeepSeekV41ProductMemoryBudget.minimumBudgetBytes,
            runner: .decodeRunner,
            licenseName: "MIT License",
            licenseAcknowledgementRequired: true,
            notes: [
                "Twenty-six of this repo's payload files, and 210 GB of its total, are the "
                    + "two conditional-memory tables: slices of a 384-million-row table "
                    + "stored as 4 KiB row pages.",
                "This build decodes it. At the stated floor every block is streamed; a "
                    + "larger budget buys residency through the memory dial.",
            ]),
        index: ArtifactIndexSummary(
            layers: nil, globals: 1, files: 557, bytes: 517_260_264_264,
            sourceRepo: "nanguoyu/DeepSeek-V4.1-Flash-1214-minirun",
            sourceRevision: "3b745e9f83d3419192cadc711193e91c606acf72"),
        memory: deepSeekV41Memory(policy: DeepSeekV41ProductMemoryBudget.currentPolicy),
        terms: WorkloadTerms(
            deterministicBytesPerToken: 0, expertBytesPerToken: 0,
            computeSecondsPerToken: 0, isMeasuredHere: false),
        architectureSubtitle: "DeepSeek V4.1 Flash MoE")

    static let minimaxH3 = CatalogEntry(
        descriptor: ModelDescriptor(
            id: .minimaxH3,
            displayName: "MiniMax H3",
            architecture: .minimaxH3Video,
            layout: .h3UnitBundle,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: "nanguoyu/MiniMax-H3-minirun",
                    revision: "230643b613250a57eb06454d2725eda060d2c64b")),
            payloadBytes: 63_969_279_450,
            metadataBytes: 782_716,
            payloadFileCount: 778,
            metadataFileCount: 118,
            largestFileBytes: 5_061_033_024,
            minimumBudgetBytes: nil,
            runner: .none,
            licenseName: "MiniMax Model License",
            licenseAcknowledgementRequired: true,
            notes: [
                "16 of this repo's payload files are plain git blobs rather than LFS objects. "
                    + "They carry a git-blob SHA-1, not a SHA-256; a verifier that assumes one "
                    + "algorithm silently skips them.",
                "This build ships no runner for it.",
            ]),
        index: ArtifactIndexSummary(
            layers: nil, globals: 3, files: 778, bytes: 63_969_279_450,
            sourceRepo: "nanguoyu/MiniMax-H3-minirun",
            sourceRevision: "230643b613250a57eb06454d2725eda060d2c64b"),
        memory: MemoryProfile(
            census: unknownGeometryCensus,
            expertPoolBytes: 0,
            workingSetReserveBytes: workingSetReserve,
            requiredMinimumBudgetBytes: nil,
            onRecordMinimumBudgetBytes: nil,
            provenance: .declaredByIndex),
        terms: WorkloadTerms(
            deterministicBytesPerToken: 0, expertBytesPerToken: 0,
            computeSecondsPerToken: 0, isMeasuredHere: false),
        architectureSubtitle: "MiniMax H3 video DiT")

    static let deepseekV41FlashGSQRCO = CatalogEntry(
        descriptor: ModelDescriptor(
            id: .deepseekV41Flash_GSQRCO,
            displayName: "DeepSeek V4.1 Flash 1214",
            precisionTag: "2-bit (GSQ-RCO IQ1_M)",
            architecture: .deepseekV41FlashMoE,
            layout: .v41FlashGGMLContainer,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: "nanguoyu/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-minirun",
                    revision: "80acb7eaedd1c3e63cf27942c066a0f1cea59364")),
            payloadBytes: 233_431_220_224,
            metadataBytes: 6_445_267,
            payloadFileCount: 85,
            metadataFileCount: 8,
            largestFileBytes: 56_176_173_056,
            minimumBudgetBytes: 3_410_000_000,
            runner: .decodeRunner,
            licenseName: "MIT (repository tag license:mit)",
            licenseAcknowledgementRequired: true,
            notes: [
                "93 files: 85 payload, 8 metadata. Verbatim repack of "
                    + "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF (IQ1_M routed experts "
                    + "and IQ4_NL Engram tables) at 02631ea947c2548e52b520d72a8fe63d43804bf5.",
                "This build decodes it with the native Metal GGML runner. The stated minimum is "
                    + "3.41 GB (single-layer streamed dense weights, streamed output head, and "
                    + "SLRU expert slab pool); larger budgets keep dense layers, the output head, "
                    + "and routed experts resident through the memory dial.",
            ]),
        index: ArtifactIndexSummary(
            layers: 40, globals: 1, files: 85, bytes: 233_431_220_224,
            sourceRepo: "nanguoyu/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-minirun",
            sourceRevision: "80acb7eaedd1c3e63cf27942c066a0f1cea59364"),
        memory: MemoryProfile(
            census: unknownGeometryCensus,
            expertPoolBytes: 0,
            workingSetReserveBytes: 3_410_000_000,
            requiredMinimumBudgetBytes: 3_410_000_000,
            onRecordMinimumBudgetBytes: nil,
            provenance: .declaredByIndex),
        terms: WorkloadTerms(
            deterministicBytesPerToken: 0, expertBytesPerToken: 0,
            computeSecondsPerToken: 0, isMeasuredHere: false),
        architectureSubtitle: "DeepSeek V4.1 Flash MoE")

    static let qwen4GSQRCO = CatalogEntry(
        descriptor: ModelDescriptor(
            id: .qwen4_35BA3B_GSQRCO,
            displayName: "Qwen4 35B-A3B",
            precisionTag: "3-bit (GSQ-RCO IQ3_XXS)",
            architecture: .qwen4MoE,
            layout: .qwen4GGMLContainer,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: "nanguoyu/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-minirun",
                    revision: "e5388744aa4ff33ef1fd043580a700fc227bddeb")),
            payloadBytes: 37_460_971_520,
            metadataBytes: 5_405_641,
            payloadFileCount: 85,
            metadataFileCount: 8,
            largestFileBytes: 21_845_839_872,
            minimumBudgetBytes: 2_300_000_000,
            runner: .decodeRunner,
            licenseName: "Apache-2.0 (repository tag license:apache-2.0)",
            licenseAcknowledgementRequired: true,
            notes: [
                "93 files: 85 payload, 8 metadata. Verbatim repack of "
                    + "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF (IQ3_XXS routed experts, Q8_0 "
                    + "n-gram table, and mtp00 draft head) at "
                    + "5b8788d17dd22efd7ba0b78c05ac2d02ce35a121.",
                "This build decodes it with the native Metal GGML runner. The stated minimum is "
                    + "2.30 GB (streamed output head and SLRU expert slab pool); larger budgets "
                    + "keep the output head, MTP draft head, and routed experts resident through "
                    + "the memory dial.",
            ]),
        index: ArtifactIndexSummary(
            layers: 40, globals: 1, files: 85, bytes: 37_460_971_520,
            sourceRepo: "nanguoyu/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-minirun",
            sourceRevision: "e5388744aa4ff33ef1fd043580a700fc227bddeb"),
        memory: MemoryProfile(
            census: unknownGeometryCensus,
            expertPoolBytes: 0,
            workingSetReserveBytes: 2_300_000_000,
            requiredMinimumBudgetBytes: 2_300_000_000,
            onRecordMinimumBudgetBytes: nil,
            provenance: .declaredByIndex),
        terms: WorkloadTerms(
            deterministicBytesPerToken: 0, expertBytesPerToken: 0,
            computeSecondsPerToken: 0, isMeasuredHere: false),
        architectureSubtitle: "Qwen4 MoE")

    static let qwen4OQ3E = CatalogEntry(
        descriptor: ModelDescriptor(
            id: .qwen4_35BA3B_oQ3e,
            displayName: Qwen4OQ3EPublication.displayName,
            precisionTag: Qwen4OQ3EPublication.precisionTag,
            architecture: .qwen4MoE,
            layout: .qwen4Container,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: Qwen4OQ3EPublication.repository,
                    revision: Qwen4OQ3EPublication.revision)),
            payloadBytes: 30_022_475_776,
            metadataBytes: 7_321_312,
            payloadFileCount: 85,
            metadataFileCount: 8,
            largestFileBytes: 12_850_503_680,
            minimumBudgetBytes: nil,
            runner: .decodeRunner,
            licenseName: "Apache-2.0 (repository tag license:apache-2.0)",
            licenseAcknowledgementRequired: true,
            notes: [
                "93 files: 85 payload, 8 metadata. Byte-preserving repack of "
                    + "mlx-community/Qwen4-35B-A3B-oQ3e-mtp (3-bit affine routed experts, "
                    + "mixed-bit dense layers, and MTP draft head) at "
                    + "1aec04a401ea582d5d6cd50a91e8b4acfe51516e in container format v2.",
                "This build decodes it with the Qwen4 MLX and native Metal runner. Larger "
                    + "budgets keep the dense layers, output head, MTP draft head, and routed "
                    + "experts resident through the memory dial.",
            ]),
        index: ArtifactIndexSummary(
            layers: 40, globals: 1, files: 85, bytes: 30_022_475_776,
            sourceRepo: Qwen4OQ3EPublication.repository,
            sourceRevision: Qwen4OQ3EPublication.revision),
        memory: MemoryProfile(
            census: unknownGeometryCensus, expertPoolBytes: 0, workingSetReserveBytes: 0,
            requiredMinimumBudgetBytes: nil, onRecordMinimumBudgetBytes: nil,
            provenance: .unknown),
        terms: WorkloadTerms(
            deterministicBytesPerToken: 0, expertBytesPerToken: 0,
            computeSecondsPerToken: 0, isMeasuredHere: false),
        architectureSubtitle: "Qwen4 MoE")

    static let all: [CatalogEntry] = [
        kimiK3, deepseekV4Flash, deepseekV41Flash, deepseekV41FlashGSQRCO, minimaxH3,
        qwen4GSQRCO, qwen4OQ3E,
    ]

    /// The DEBUG visual-review catalogue follows the Models product policy: it
    /// shows every owned HF Minirun container, Qwen4's bound publication among
    /// them, while the chat picker separately admits only verified artifacts
    /// with a registered runtime.
    static let productPreview: [CatalogEntry] = [
        kimiK3, deepseekV4Flash, deepseekV41Flash, deepseekV41FlashGSQRCO, minimaxH3,
        qwen4GSQRCO, qwen4OQ3E, qwen4,
    ]

    static var snapshot: ModelCatalogSnapshot {
        ModelCatalogSnapshot(
            generatedAt: Date(timeIntervalSince1970: 1_786_000_000),
            origin: .bundled,
            models: all.map(\.descriptor))
    }

    static var productPreviewSnapshot: ModelCatalogSnapshot {
        ModelCatalogSnapshot(
            generatedAt: Date(timeIntervalSince1970: 1_786_000_000),
            origin: .bundled,
            models: productPreview.map(\.descriptor))
    }

    static func entry(_ id: ModelID) -> CatalogEntry? {
        switch id {
        case .qwen4_35BA3B: return qwen4
        default: return all.first { $0.id == id }
        }
    }

    /// Qwen4-35B-A3B's supplemental geometry. Not in ``all``: the entry
    /// reaches a catalogue through its binding (``Qwen4Binding``), not through
    /// the live listing. It states no memory ladder: the dial is drawn from
    /// the verified container's own census and configuration
    /// (``Qwen4DialLadder``), and there is none to draw before. The figures
    /// are the publication's at its candidate commit
    /// (`docs/experiments/2026-12-05-qwen4-container-publish.md`); a live
    /// entry takes them from its tree.
    static let qwen4 = CatalogEntry(
        descriptor: ModelDescriptor(
            id: .qwen4_35BA3B,
            displayName: Qwen4Publication.displayName,
            precisionTag: Qwen4Publication.precisionTag,
            architecture: .qwen4MoE,
            layout: .qwen4Container,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: Qwen4Publication.repository,
                    revision: Qwen4Publication.revision)),
            payloadBytes: 34_382_716_928,
            metadataBytes: 7_326_737,
            payloadFileCount: 167,
            metadataFileCount: 8,
            largestFileBytes: 12_850_503_680,
            minimumBudgetBytes: nil,
            runner: .decodeRunner,
            licenseName: "Apache 2.0",
            licenseAcknowledgementRequired: true,
            notes: []),
        index: ArtifactIndexSummary(
            layers: 40, globals: 1, files: 167, bytes: 34_382_716_928,
            sourceRepo: Qwen4Publication.repository, sourceRevision: Qwen4Publication.revision),
        memory: MemoryProfile(
            census: unknownGeometryCensus, expertPoolBytes: 0, workingSetReserveBytes: 0,
            requiredMinimumBudgetBytes: nil, onRecordMinimumBudgetBytes: nil,
            provenance: .unknown),
        terms: WorkloadTerms(
            deterministicBytesPerToken: 0, expertBytesPerToken: 0,
            computeSecondsPerToken: 0, isMeasuredHere: false),
        architectureSubtitle: "Qwen4 MoE")

    // MARK: Seeded record — the demonstration this product was built around

    /// The archived reference digest the device run was compared against.
    static let referenceLogitsDigest =
        "afb7ac5e5d0f3f9a4b21c86d0e77f5b1cc0a9d3e2f61b48c7a05d9e3f1b26c84"
    /// The device's own digest, twice, bit for bit.
    static let deviceLogitsDigest =
        "7f791fb2c4d81e5a90b3f27c6d84a1e05b93cf6027ad418e5c2b6f90d3ea0209"

    static func seededHistory(now: Date) -> [RunRecord] {
        [
            RunRecord(
                model: .kimiK3, at: now.addingTimeInterval(-3600 * 30),
                declaredBudgetBytes: k3OnRecordMinimumBudget,
                peakFootprintBytes: 5_261_334_118, tokensPerSecond: 1 / 357.4,
                thermalState: .nominal, readAheadDepth: 0, tokenID: 3372,
                tokenText: "北京", logitsDigest: deviceLogitsDigest,
                budgetRespected: true),
            RunRecord(
                model: .kimiK3, at: now.addingTimeInterval(-3600 * 29),
                declaredBudgetBytes: k3OnRecordMinimumBudget,
                peakFootprintBytes: 5_261_334_118, tokensPerSecond: 1 / 356.9,
                thermalState: .nominal, readAheadDepth: 0, tokenID: 3372,
                tokenText: "北京", logitsDigest: deviceLogitsDigest,
                budgetRespected: true),
            RunRecord(
                model: .kimiK3, at: now.addingTimeInterval(-3600 * 6),
                declaredBudgetBytes: 7_100_000_000,
                peakFootprintBytes: 6_402_811_904, tokensPerSecond: 1 / 301.2,
                thermalState: .fair, readAheadDepth: 1, tokenID: 3372,
                tokenText: "北京", logitsDigest: deviceLogitsDigest,
                budgetRespected: true),
        ]
    }

    /// One volume arrives calibrated and one does not.
    static func seededCalibrations(now: Date) -> [VolumeCalibration] {
        [
            VolumeCalibration(
                volumeMountPath: "/Volumes/MINIRUN-NVME",
                volumeName: "MINIRUN-NVME",
                bytesPerSecond: 0.92e9,
                busDescription: "USB3 10 Gb/s",
                measuredAt: now.addingTimeInterval(-120),
                sampleSeconds: 4)
        ]
    }
}

/// One row of All Runs in Instruments. The digest column repeating down the
/// rows is the reproducibility claim rendered as a table.
struct RunRecord: Equatable, Sendable, Identifiable {
    let id: UUID
    let model: ModelID
    let at: Date
    let declaredBudgetBytes: UInt64
    let peakFootprintBytes: UInt64
    /// The reply's writing rate, the figure the chat's status line shows. Nil
    /// when the run measured none.
    let tokensPerSecond: Double?
    let thermalState: ThermalStateName
    let readAheadDepth: Int
    let tokenID: Int
    let tokenText: String?
    let logitsDigest: String
    let budgetRespected: Bool

    init(
        id: UUID = UUID(), model: ModelID, at: Date, declaredBudgetBytes: UInt64,
        peakFootprintBytes: UInt64, tokensPerSecond: Double?, thermalState: ThermalStateName,
        readAheadDepth: Int, tokenID: Int, tokenText: String?, logitsDigest: String,
        budgetRespected: Bool
    ) {
        self.id = id
        self.model = model
        self.at = at
        self.declaredBudgetBytes = declaredBudgetBytes
        self.peakFootprintBytes = peakFootprintBytes
        self.tokensPerSecond = tokensPerSecond
        self.thermalState = thermalState
        self.readAheadDepth = readAheadDepth
        self.tokenID = tokenID
        self.tokenText = tokenText
        self.logitsDigest = logitsDigest
        self.budgetRespected = budgetRespected
    }

    /// The rate as a sortable number: a run that measured none sorts first.
    var sortableRate: Double { tokensPerSecond ?? 0 }
}

#if DEBUG
    extension CatalogFixtures {
        /// Qwen4's ladder at the publication's geometry, for the review
        /// fixture, which has a verified row but no container to read one
        /// from: the census of design section 1.1 and the publication's text
        /// configuration. The plan reads no quantisation, so the table's
        /// per-module overrides are left out. `Qwen4PreviewLadderTests` holds
        /// its rungs to the ladder built over the real configuration file.
        static func qwen4PreviewLadder() throws -> Qwen4DialLadder {
            Qwen4DialLadder(census: qwen4PreviewCensus, config: try qwen4PreviewConfig())
        }

        /// Qwen4 `oQ3e-mtp`'s ladder at the publication's 3-bit affine geometry,
        /// for preview fixtures and tests that have no container on disk.
        static func qwen4OQ3EPreviewLadder() throws -> Qwen4DialLadder {
            Qwen4DialLadder(census: qwen4OQ3EPreviewCensus, config: try qwen4PreviewConfig())
        }

        static let qwen4OQ3EPreviewCensus = Qwen4ByteCensus(
            layers: 40, expertsPerToken: 8, routedExperts: 256,
            layerDenseBytes: 1_627_389_466 - 282, largestLayerDenseBytes: 60_500_000,
            finalMixerBytes: 2_899_968, headBytes: 413_204_480, headTileBytes: 851_968,
            embeddingRowBytes: 2_048 + 64 + 64, ngramPageBytes: 4_096, ngramHeads: 16,
            routedExpertBytes: 14_092_861_440, expertBytes: 1_376_256,
            largestExpertTileBytes: 458_752, mtpDenseBytes: 32_272_000,
            mtpExpertBytes: 452_984_832,
            expertTiles: Array(
                repeating: Qwen4ExpertTileBytes(packedBytes: 393_216, scaleBytes: 32_768),
                count: 3),
            mtpExpertTiles: Array(
                repeating: Qwen4ExpertTileBytes(packedBytes: 524_288, scaleBytes: 32_768),
                count: 3),
            mtpSingleExpertBytes: 1_769_472,
            mtpLargestExpertTileBytes: 589_824)

        static let qwen4PreviewCensus = Qwen4ByteCensus(
            layers: 40, expertsPerToken: 8, routedExperts: 256,
            layerDenseBytes: 1_934_114_330 - 282, largestLayerDenseBytes: 71_564_056 - 280,
            finalMixerBytes: 4_472_832, headBytes: 413_204_480, headTileBytes: 851_968,
            embeddingRowBytes: 2_048 + 64 + 64, ngramPageBytes: 4_096, ngramHeads: 16,
            routedExpertBytes: 18_119_393_280, expertBytes: 1_769_472,
            largestExpertTileBytes: 589_824, mtpDenseBytes: 57_077_376,
            mtpExpertBytes: 452_984_832)

        static func qwen4PreviewConfig() throws -> Qwen4Config {
            let layerTypes = (1...40).map { $0 % 4 == 0 ? "\"full_attention\"" : "\"linear_attention\"" }
            let json = """
                {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
                 "tie_word_embeddings": false, "eos_token_id": [248046, 248044],
                 "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
                 "text_config": {"attention_bias": false, "bos_token_id": 248044, "dtype": "bfloat16",
                  "eos_token_id": 248044, "full_attention_interval": 4, "hc_count": 4,
                  "hc_lowrank": 256, "head_dim": 256, "heads_per_ngram": 8, "hidden_act": "silu",
                  "hidden_size": 2048, "indexer_budget": 2048, "indexer_compress_ratio": 4,
                  "indexer_head_dim": 128, "indexer_kv_heads": 1, "indexer_n_heads": 4,
                  "layer_types": [\(layerTypes.joined(separator: ", "))],
                  "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
                  "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                  "linear_value_head_dim": 128, "make_ngram_vocab_size_divisible_by": 512,
                  "mamba_ssm_dtype": "float32", "max_position_embeddings": 1048576,
                  "model_type": "qwen4_moe_text", "moe_intermediate_size": 512,
                  "mtp": {"hybrid": true, "layer_types": ["full_attention"], "num_hidden_layers": 1,
                          "rope_theta": 10000000},
                  "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false,
                  "ngram_size": 3, "ngram_vocab_size_base": 10000000, "num_attention_heads": 16,
                  "num_experts": 256, "num_experts_per_tok": 8, "num_hidden_layers": 40,
                  "num_key_value_heads": 2, "output_gate_type": "sigmoid",
                  "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4, "ple_embed_dim": 2048,
                  "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
                  "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10],
                                      "partial_rotary_factor": 0.25, "rope_theta": 10000000,
                                      "type": "default"},
                  "shared_expert_intermediate_size": 512, "split_ngram_parts": 128,
                  "tie_word_embeddings": false, "vocab_size": 248320}}
                """
            return try Qwen4Config(json: Data(json.utf8))
        }
    }
#endif
