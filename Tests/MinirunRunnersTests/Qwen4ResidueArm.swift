import Darwin
import Foundation
import MLX
import Metal
import StorageCore
import XCTest

@testable import MinirunKit
@testable import MinirunRunners
@testable import ModelAdapters

/// New Qwen4 chats one after another through the entry the App calls, and
/// what each released conversation leaves in the process.
///
/// Each conversation is a first turn of its own (a new conversation id) run
/// by ``Qwen4DecodeRunner`` with a ``Qwen4ChatContext``, MTP on where its plan
/// drafts, over a rooted authority, as ``Qwen4ProductChatArm`` builds one.
/// Before each start the held conversation is released exactly as
/// `AppModel.startPreparedTurn` does it
/// (`Qwen4HeldConversations.release(except:)` with the new id), and after
/// each release the arm samples the process: `phys_footprint` and the rest of
/// `TASK_VM_INFO` (ledger fields included), MLX's active, cache and peak
/// bytes, the bytes the Metal device has allocated for the process, the
/// malloc zones' bytes in use and reserved, and whether the released
/// conversation's model, state, container and expert store, and its native
/// pass with that pass's kernels, queue and state pool, are still alive.
/// On macOS it also writes `vmmap -summary`, `footprint -w` and `heap -s`
/// of its own process beside the record (`residue/`): at the start and after
/// the last release by default, after every release when asked. A capture
/// takes seconds, so between conversations it is asked for only when the
/// next start may wait; by default the next conversation starts at once
/// after its release, as the App's does.
///
/// Armed from `Qwen4StatedRunTests/testARealContainerRun` by
/// `MINIRUN_QWEN4_RESIDUE=<n>` in place of the stated run:
///
/// | variable | meaning |
/// | --- | --- |
/// | `MINIRUN_QWEN4_RESIDUE` | conversations, 2 to 8 |
/// | `MINIRUN_QWEN4_ARTIFACT` | container root (a model cache's, which is not written) |
/// | `MINIRUN_QWEN4_PROMPT_IDS` | every conversation's first-turn ids |
/// | `MINIRUN_QWEN4_NEW_TOKENS` | each turn's limit, default 64 |
/// | `MINIRUN_QWEN4_RUNG` | the rung whose budget the chats state: its plan, with room for MTP at depth 3 |
/// | `MINIRUN_QWEN4_PRODUCT_BUDGET_BYTES` | a budget to state instead |
/// | `MINIRUN_QWEN4_RESIDUE_LOCK` | `1` (default) locks the resident weights, as an iPhone does; `0` does not |
/// | `MINIRUN_QWEN4_RESIDUE_HOLD` | `1` holds routed experts where the budget allows, as an iPhone does; `0` (default) streams them |
/// | `MINIRUN_QWEN4_RESIDUE_HELD_EXPERTS` | a held width set by hand (the Development page's), which holds routed experts |
/// | `MINIRUN_QWEN4_RESIDUE_NATIVE` | `1` decodes through the native pass as the App's switch asks, with the read probe after each reply and the FMA sample after each pass; `0` (default) through MLX |
/// | `MINIRUN_QWEN4_RESIDUE_MTP` | `1` (default) drafts with the MTP head where the plan holds it; `0` drafts nothing |
/// | `MINIRUN_QWEN4_RESIDUE_POLICY` | the memory policy the chats are priced by: `mac` (default, the running Mac's), `iphone` or `ipad` |
/// | `MINIRUN_QWEN4_RESIDUE_TOOLS` | `ends` (default) captures `vmmap`, `footprint` and `heap` on macOS at the start and after the last release, `every` after every release too, `0` never |
/// | `MINIRUN_QWEN4_RESIDUE_TOLERANCE_BYTES` | how far a later conversation's entry footprint may stand above the first one's, default 128 MiB |
/// | `MINIRUN_QWEN4_OUT` | where the record lands |
enum Qwen4ResidueArm {
    struct Configuration {
        var container: URL
        var prompt: [Int]
        var newTokens: Int
        var conversations: Int
        var rung: Qwen4MemoryRung
        var budgetBytes: UInt64?
        var locksResidentWeights: Bool
        var holdsRoutedExperts: Bool
        var heldExpertsByHand: Int?
        var nativeDecode: Bool
        var draftsWithMTP: Bool
        var policy: Qwen4MemoryPolicy
        var policyName: String
        var capturesTools: Bool
        var capturesToolsEveryRelease: Bool
        var toleranceBytes: UInt64
        var out: URL?
    }

    static func load(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> Configuration? {
        guard let text = environment["MINIRUN_QWEN4_RESIDUE"], !text.isEmpty, text != "0" else {
            return nil
        }
        guard let conversations = Int(text), (2...8).contains(conversations) else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_RESIDUE '\(text)': 2 to 8 conversations")
        }
        guard let root = environment["MINIRUN_QWEN4_ARTIFACT"], !root.isEmpty else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_ARTIFACT is required")
        }
        guard let promptText = environment["MINIRUN_QWEN4_PROMPT_IDS"], !promptText.isEmpty else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_PROMPT_IDS is required")
        }
        let parsed = promptText.split(separator: ",").map {
            Int($0.trimmingCharacters(in: .whitespaces))
        }
        guard parsed.allSatisfy({ $0 != nil }) else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_PROMPT_IDS is not a comma-separated list of ids")
        }
        guard let newTokens = Int(environment["MINIRUN_QWEN4_NEW_TOKENS"] ?? "64"), newTokens >= 1
        else { throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_NEW_TOKENS must be a positive integer") }
        let rungName = environment["MINIRUN_QWEN4_RUNG"] ?? "layer-dense-and-head"
        guard let rung = Qwen4MemoryRung(rawValue: rungName), rung != .mtpDense else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_RUNG '\(rungName)'")
        }
        func flag(_ key: String, default value: Bool) throws -> Bool {
            switch environment[key] {
            case nil, "": return value
            case "1": return true
            case "0": return false
            case let other?: throw Qwen4ModelFixture.Failure("\(key) '\(other)'")
            }
        }
        var budget: UInt64?
        if let text = environment["MINIRUN_QWEN4_PRODUCT_BUDGET_BYTES"], !text.isEmpty {
            guard let value = UInt64(text) else {
                throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_PRODUCT_BUDGET_BYTES '\(text)'")
            }
            budget = value
        }
        let tools = environment["MINIRUN_QWEN4_RESIDUE_TOOLS"].flatMap { $0.isEmpty ? nil : $0 } ?? "ends"
        guard ["0", "ends", "every"].contains(tools) else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_RESIDUE_TOOLS '\(tools)': 0, ends or every")
        }
        var heldByHand: Int?
        if let text = environment["MINIRUN_QWEN4_RESIDUE_HELD_EXPERTS"], !text.isEmpty {
            guard let value = Int(text), value >= 1 else {
                throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_RESIDUE_HELD_EXPERTS '\(text)'")
            }
            heldByHand = value
        }
        let policyName = environment["MINIRUN_QWEN4_RESIDUE_POLICY"].flatMap { $0.isEmpty ? nil : $0 } ?? "mac"
        let policy: Qwen4MemoryPolicy
        switch policyName {
        case "mac": policy = .mac
        case "iphone": policy = .iPhone8GB
        case "ipad": policy = .iPadMini
        default:
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_RESIDUE_POLICY '\(policyName)': mac, iphone or ipad")
        }
        var tolerance: UInt64 = 128 << 20
        if let text = environment["MINIRUN_QWEN4_RESIDUE_TOLERANCE_BYTES"], !text.isEmpty {
            guard let value = UInt64(text) else {
                throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_RESIDUE_TOLERANCE_BYTES '\(text)'")
            }
            tolerance = value
        }
        return Configuration(
            container: URL(fileURLWithPath: root, isDirectory: true), prompt: parsed.map { $0! },
            newTokens: newTokens, conversations: conversations, rung: rung, budgetBytes: budget,
            locksResidentWeights: try flag("MINIRUN_QWEN4_RESIDUE_LOCK", default: true),
            holdsRoutedExperts: try heldByHand != nil || flag("MINIRUN_QWEN4_RESIDUE_HOLD", default: false),
            heldExpertsByHand: heldByHand,
            nativeDecode: try flag("MINIRUN_QWEN4_RESIDUE_NATIVE", default: false),
            draftsWithMTP: try flag("MINIRUN_QWEN4_RESIDUE_MTP", default: true),
            policy: policy, policyName: policyName,
            capturesTools: tools != "0", capturesToolsEveryRelease: tools == "every",
            toleranceBytes: tolerance,
            out: environment["MINIRUN_QWEN4_OUT"].map { URL(fileURLWithPath: $0, isDirectory: true) })
    }

    /// Weak references to a held conversation's objects: what is still alive
    /// after its release.
    final class Survivors {
        weak var model: Qwen4Model?
        weak var session: Qwen4ChatSession?
        weak var container: Qwen4Container?
        weak var experts: Qwen4ExpertStore?
        weak var nativePass: Qwen4NativePass?
        weak var nativeKernels: Qwen4NativeLayer.Kernels?
        weak var nativeQueue: (any MTLCommandQueue)?
        weak var nativePool: Qwen4NativePass.StatePool?
        /// What the native pass held while the conversation was: bytes
        /// beside the model's arrays, allocated so far, its state buffers
        /// the model's state wraps, and its rows buffers.
        var nativeBytes: [String: Int] = [:]

        /// The conversation held now, if any.
        static func ofHeld() -> Survivors {
            let survivors = Survivors()
            if let held = Qwen4HeldConversations.heldForInspection {
                survivors.model = held.model
                survivors.session = held.session
                survivors.container = held.container
                survivors.experts = held.model.experts
                if let pass = held.model.nativePass {
                    survivors.nativePass = pass
                    survivors.nativeKernels = pass.kernels
                    survivors.nativeQueue = pass.kernels.queue
                    survivors.nativePool = pass.pool
                }
                survivors.nativeBytes = [
                    "added": held.model.nativeDecodeBytes,
                    "allocated": held.model.nativeDecodeAllocatedBytes,
                    "state": held.model.nativeDecodeStateBytes,
                    "rows": held.model.nativeVerifyBytes,
                ]
            }
            return survivors
        }

        var record: [String: Bool] {
            [
                "model": model != nil, "session": session != nil, "container": container != nil,
                "experts": experts != nil, "nativePass": nativePass != nil,
                "nativeKernels": nativeKernels != nil, "nativeQueue": nativeQueue != nil,
                "nativePool": nativePool != nil,
            ]
        }
    }

    /// The device MLX and the native pass allocate on.
    static let device = MTLCreateSystemDefaultDevice()

    /// `TASK_VM_INFO`, every byte field, by its header's name.
    static func taskVMInfo() -> [String: Int64] {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let status = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard status == KERN_SUCCESS else { return [:] }
        func v(_ value: UInt64) -> Int64 { Int64(bitPattern: value) }
        return [
            "virtual_size": v(info.virtual_size), "resident_size": v(info.resident_size),
            "resident_size_peak": v(info.resident_size_peak), "device": v(info.device),
            "internal": v(info.internal), "internal_peak": v(info.internal_peak),
            "external": v(info.external), "reusable": v(info.reusable),
            "purgeable_volatile_pmap": v(info.purgeable_volatile_pmap),
            "purgeable_volatile_resident": v(info.purgeable_volatile_resident),
            "purgeable_volatile_virtual": v(info.purgeable_volatile_virtual),
            "compressed": v(info.compressed), "phys_footprint": v(info.phys_footprint),
            "ledger_phys_footprint_peak": info.ledger_phys_footprint_peak,
            "ledger_purgeable_nonvolatile": info.ledger_purgeable_nonvolatile,
            "ledger_purgeable_novolatile_compressed": info.ledger_purgeable_novolatile_compressed,
            "ledger_purgeable_volatile": info.ledger_purgeable_volatile,
            "ledger_purgeable_volatile_compressed": info.ledger_purgeable_volatile_compressed,
            "ledger_tag_network_nonvolatile": info.ledger_tag_network_nonvolatile,
            "ledger_tag_network_volatile": info.ledger_tag_network_volatile,
            "ledger_tag_media_footprint": info.ledger_tag_media_footprint,
            "ledger_tag_media_nofootprint": info.ledger_tag_media_nofootprint,
            "ledger_tag_graphics_footprint": info.ledger_tag_graphics_footprint,
            "ledger_tag_graphics_footprint_compressed": info.ledger_tag_graphics_footprint_compressed,
            "ledger_tag_graphics_nofootprint": info.ledger_tag_graphics_nofootprint,
            "ledger_tag_neural_footprint": info.ledger_tag_neural_footprint,
            "ledger_tag_neural_nofootprint": info.ledger_tag_neural_nofootprint,
        ]
    }

    /// Every malloc zone's bytes, summed.
    static func mallocStatistics() -> [String: Int] {
        var stats = malloc_statistics_t()
        malloc_zone_statistics(nil, &stats)
        return [
            "blocksInUse": Int(stats.blocks_in_use), "sizeInUse": stats.size_in_use,
            "maxSizeInUse": stats.max_size_in_use, "sizeAllocated": stats.size_allocated,
        ]
    }

    /// `tool arguments` on this process, its output written to `file`;
    /// what happened, in a line.
    static func capture(_ tool: String, _ arguments: [String], to file: URL) -> String {
        #if os(macOS)
            let process = Process()
            process.executableURL = URL(fileURLWithPath: tool)
            process.arguments = arguments
            FileManager.default.createFile(atPath: file.path, contents: nil)
            guard let handle = try? FileHandle(forWritingTo: file) else { return "cannot write \(file.path)" }
            defer { try? handle.close() }
            process.standardOutput = handle
            process.standardError = handle
            let exited = DispatchSemaphore(value: 0)
            process.terminationHandler = { _ in exited.signal() }
            do { try process.run() } catch { return "\(tool) did not start: \(error)" }
            if exited.wait(timeout: .now() + .seconds(180)) == .timedOut {
                process.terminate()
                return "\(tool) stopped after 180 s"
            }
            process.waitUntilExit()
            return "\(tool) exit \(process.terminationStatus)"
        #else
            return "not on this platform"
        #endif
    }

    /// One sample of the process, and on macOS the tools' views beside it.
    static func sample(
        _ label: String, survivors: Survivors?, tools: URL?
    ) -> [String: Any] {
        let footprint = ProcessFootprint.current()
        var record: [String: Any] = [
            "label": label,
            "footprintBytes": footprint?.footprintBytes ?? 0,
            "peakFootprintBytes": footprint?.peakFootprintBytes ?? 0,
            "mlxActiveBytes": MLX.Memory.activeMemory,
            "mlxCacheBytes": MLX.Memory.cacheMemory,
            "mlxPeakBytes": MLX.Memory.peakMemory,
            "metalAllocatedBytes": device?.currentAllocatedSize ?? 0,
            "taskVMInfo": taskVMInfo(),
            "malloc": mallocStatistics(),
        ]
        if let survivors {
            record["alive"] = survivors.record
            record["nativeBytes"] = survivors.nativeBytes
        }
        if let tools {
            let pid = "\(ProcessInfo.processInfo.processIdentifier)"
            record["vmmap"] = capture(
                "/usr/bin/vmmap", ["-summary", pid],
                to: tools.appendingPathComponent("\(label)-vmmap.txt"))
            record["footprint"] = capture(
                "/usr/bin/footprint", ["-w", pid],
                to: tools.appendingPathComponent("\(label)-footprint.txt"))
            record["heap"] = capture(
                "/usr/bin/heap", ["-s", "-q", pid],
                to: tools.appendingPathComponent("\(label)-heap.txt"))
        }
        print(
            "qwen4-residue: \(label) footprint \(footprint?.footprintBytes ?? 0) B, MLX active "
                + "\(MLX.Memory.activeMemory) B, cache \(MLX.Memory.cacheMemory) B, Metal "
                + "\(device?.currentAllocatedSize ?? 0) B, alive \(survivors?.record ?? [:])")
        return record
    }

    @discardableResult
    static func run(_ configuration: Configuration) throws -> [String: Any] {
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent(
            "qwen4-residue-\(ProcessInfo.processInfo.processIdentifier)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let opened = MonotonicClock.now()
        let container = try Qwen4ProductChatArm.cloneContainer(configuration.container, into: scratch)
        let source = try Qwen4AuthorityFixture.source(of: container)
        XCTAssertEqual(source, .artifactA, "the product runs artifact A only")
        let index = try Qwen4AuthorityFixture.identity(of: container, source: source)
        let authority = try Qwen4AuthorityFixture.authority(
            for: container, beneath: scratch, index: index,
            sealed: try Qwen4AuthorityFixture.sealedDigests(of: container))
        let publication = Qwen4AuthorityFixture.publication(of: authority)
        let tokenizer = try Qwen4ProductArtifact.loadTokenizer(authority, publication: publication)
        let stops = Set(Qwen4Conversation.endOfTurnTokenIDs)
        let decode: @Sendable ([Int]) -> String = {
            tokenizer.decode(Array($0.prefix { !stops.contains($0) }))
        }
        let budget: UInt64
        do {
            let product = try Qwen4ProductArtifact.openContainer(authority, publication: publication)
            let ladder = try Qwen4DialLadder(
                container: product,
                residencyCeilingBytes: GPUResidencyLimits.current().residencyCeilingBytes)
            let positions = configuration.prompt.count + configuration.newTokens - 1
            let plan = ladder.plan(configuration.rung, positions: positions)
            let mtp = Qwen4MTPPlan.terms(
                depth: 3, plan: plan,
                census: try Qwen4ByteCensus(manifest: product.manifest, config: product.config),
                config: product.config)
            budget = configuration.budgetBytes ?? (plan.requiredBytes + mtp.bytes + (64 << 20))
        }
        let openSeconds = MonotonicClock.seconds(since: opened)
        let tools = configuration.capturesTools && configuration.out != nil
            ? configuration.out!.appendingPathComponent("residue", isDirectory: true) : nil
        if let tools {
            try FileManager.default.createDirectory(at: tools, withIntermediateDirectories: true)
        }
        print(
            "qwen4-residue: \(configuration.conversations) conversations, budget \(budget) B, policy "
                + "\(configuration.policyName), native \(configuration.nativeDecode), MTP "
                + "\(configuration.draftsWithMTP), held by hand "
                + (configuration.heldExpertsByHand.map(String.init) ?? "none"))

        func request() -> RunRequest {
            RunRequest(
                model: .qwen4_35BA3B,
                artifact: ArtifactReference(root: container, runtimeAuthority: authority),
                prompt: .tokenIDs(configuration.prompt), memoryBudgetBytes: budget,
                maximumNewTokens: configuration.newTokens, workingDirectory: scratch)
        }
        let start = Qwen4ChatHistory.start(template: "off")
        let through = Qwen4ChatHistory.adding(role: "user", text: "residue", to: start)

        var samples = [sample("start", survivors: nil, tools: tools)]
        var conversations = [[String: Any]]()
        var previous: Survivors?
        var firstTurn: Qwen4ProductChatArm.Turn?
        for number in 1...configuration.conversations {
            let id = "residue-\(number)-\(UUID().uuidString)"
            // AppModel.startPreparedTurn's release, before the turn starts.
            Qwen4HeldConversations.release(except: id)
            if let previous {
                samples.append(
                    sample(
                        "released-\(number - 1)", survivors: previous,
                        tools: configuration.capturesToolsEveryRelease ? tools : nil))
            }
            let turn = Qwen4ProductChatArm.drive(
                try Qwen4DecodeRunner(
                    chat: Qwen4ChatContext(
                        conversationID: id, historyKeyBeforeUser: start,
                        historyKeyThroughUser: through, continuationTokenIDs: [],
                        decodeAnswer: decode),
                    policy: configuration.policy, publication: publication,
                    holdsRoutedExperts: configuration.holdsRoutedExperts,
                    draftsWithMTP: configuration.draftsWithMTP,
                    locksResidentWeights: configuration.locksResidentWeights,
                    // An iPhone keeps its held pool's slabs in memory too.
                    locksHeldExperts: configuration.locksResidentWeights && configuration.holdsRoutedExperts,
                    heldExpertsByHand: configuration.heldExpertsByHand,
                    nativeDecode: configuration.nativeDecode
                ).start(request()))
            if let error = turn.error { throw error }
            if firstTurn == nil { firstTurn = turn }
            let telemetry = turn.summary?.finalTelemetry
            let residency = turn.accepted?.residency
            var entry: [String: Any] = [
                "number": number,
                "generatedTokenIDs": turn.tokens,
                "prefillSeconds": turn.seconds.first ?? 0,
                "decodeSeconds": Array(turn.seconds.dropFirst()),
                "entryFootprintBytes": telemetry?.entryFootprintBytes ?? 0,
                "addedPeakBytes": telemetry?.peakFootprintBytes ?? 0,
                "plan": residency?.plan ?? "",
                "residentBytes": residency?.residentBytes ?? [:],
                "mtpDepth": residency?.mtpDepth ?? 0,
                "mtpBytes": residency?.mtpBytes ?? 0,
                "heldExpertsPerLayer": residency?.heldExpertsPerLayer ?? 0,
                "weightLock": residency?.weightLock.map { "\($0)" } ?? "",
                "lines": turn.summary?.lines ?? [],
            ]
            let pass = turn.summary?.decodePass
            entry["decodePass"] = pass?.pass.rawValue ?? ""
            entry["nativeSteps"] = pass?.nativeSteps ?? 0
            entry["verifyPasses"] = pass?.verifyPasses ?? 0
            entry["readProbe"] = pass?.readProbe != nil
            conversations.append(entry)
            previous = Survivors.ofHeld()
            samples.append(sample("held-\(number)", survivors: previous, tools: nil))
        }
        // The last conversation's release, as a turn of another model would
        // make it; then what the allocators give back when asked.
        Qwen4HeldConversations.releaseAll()
        let released = MonotonicClock.now()
        // The first 0.2 s after the release, every 2 ms: footprint and the
        // graphics ledger, milliseconds first.
        var decay = [[Double]]()
        while MonotonicClock.seconds(since: released) < 0.2 {
            let info = taskVMInfo()
            decay.append([
                MonotonicClock.seconds(since: released) * 1000,
                Double(info["phys_footprint"] ?? 0), Double(info["ledger_tag_graphics_footprint"] ?? 0),
            ])
            Thread.sleep(forTimeInterval: 0.002)
        }
        samples.append(sample("released-\(configuration.conversations)", survivors: previous, tools: nil))
        // How the footprint settles with nothing done: the samples a next
        // turn's entry would see had it started that long after the release.
        for seconds in [0.1, 0.25, 0.5, 1, 2, 4, 8] {
            let wait = seconds - MonotonicClock.seconds(since: released)
            if wait > 0 { Thread.sleep(forTimeInterval: wait) }
            samples.append(
                sample(
                    "released-\(configuration.conversations)-after-\(seconds)s", survivors: previous,
                    tools: nil))
        }
        samples.append(
            sample(
                "released-\(configuration.conversations)-settled", survivors: previous, tools: tools))
        MLX.Memory.clearCache()
        malloc_zone_pressure_relief(nil, 0)
        samples.append(
            sample("relieved-\(configuration.conversations)", survivors: previous, tools: tools))

        let entries = conversations.map { $0["entryFootprintBytes"] as? UInt64 ?? 0 }
        let residues = zip(entries.dropFirst(), entries).map { Int64($0) - Int64($1) }
        print("qwen4-residue: entry footprints \(entries), each above the one before by \(residues)")
        let first = try XCTUnwrap(firstTurn)
        let peak = ProcessFootprint.current()?.peakFootprintBytes ?? 0
        var record: [String: Any] = [
            "arm": "residue",
            "codeRevision": BuildInfo.gitRevision,
            "containerPath": configuration.container.path,
            "sourceRepository": source.repository,
            "sourceRevision": source.revision,
            "rung": configuration.rung.rawValue,
            "device": "gpu",
            "activationDType": "bfloat16",
            "declaredBudgetBytes": budget,
            "locksResidentWeights": configuration.locksResidentWeights,
            "holdsRoutedExperts": configuration.holdsRoutedExperts,
            "heldExpertsByHand": configuration.heldExpertsByHand ?? 0,
            "nativeDecode": configuration.nativeDecode,
            "draftsWithMTP": configuration.draftsWithMTP,
            "policy": configuration.policyName,
            "promptTokenIDs": configuration.prompt,
            "generatedTokenIDs": first.tokens,
            "decodeSeconds": Array(first.seconds.dropFirst()),
            "prefillSeconds": first.seconds.first ?? 0,
            "openSeconds": openSeconds,
            "conversations": conversations,
            "samples": samples,
            "decayAfterLastRelease": decay,
            "entryFootprintBytes": entries,
            "entryResidueBytes": residues,
            "toleranceBytes": configuration.toleranceBytes,
            "peakFootprintBytes": peak,
            "mlxPeakBytes": max(0, MLX.Memory.peakMemory),
        ]
        // The check: after a conversation is released the next one starts
        // where the first did, within the tolerance: what the first turn
        // leaves for good (MLX's kernels and the Metal device's state, 96 MB
        // on the M1 Max, which did not grow from the second chat to the
        // fourth) and room above it.
        var within = true
        for (offset, entry) in entries.enumerated().dropFirst()
        where entry > entries[0] + configuration.toleranceBytes {
            within = false
            XCTFail(
                "conversation \(offset + 1) started at \(entry) B, "
                    + "\(entry - entries[0]) B above conversation 1's \(entries[0]) B; "
                    + "tolerance \(configuration.toleranceBytes) B")
        }
        record["entriesWithinTolerance"] = within
        let data = try JSONSerialization.data(
            withJSONObject: record, options: [.prettyPrinted, .sortedKeys])
        if let out = configuration.out {
            try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
            try data.write(
                to: out.appendingPathComponent(
                    "qwen4-residue-\(configuration.rung.rawValue)-\(configuration.conversations)chats-"
                        + "\(configuration.newTokens)tok.json"))
        }
        print(String(decoding: data, as: UTF8.self))
        return record
    }
}
