#if os(macOS)
    import Foundation
    import MinirunKit
    import MinirunRunners
    import MinirunServer
    import Network
    import StorageCore
    import XCTest
    import iOSBench

    @testable import MinirunApp

    // MARK: - Test doubles

    private final class ServerTestStorage: StorageManaging, @unchecked Sendable {
        private let lock = NSLock()
        private var remembered: [StorageKey: URL] = [:]
        private let coding = PassthroughScopeCoding()

        func volumes() throws -> [VolumeDescriptor] { [] }
        func describe(_ url: URL) -> StorageInfo { StorageInfo.describing(path: url.path) }
        func freeSpace(at url: URL) -> FreeSpace { FreeSpace(describe(url)) }
        func canHold(bytes: UInt64, at url: URL, headroomBytes: UInt64) -> SpaceVerdict {
            .fits(spareBytes: 0)
        }
        func scope(for url: URL) throws -> StorageScope {
            StorageScope(url: url, coding: coding)
        }

        @discardableResult
        func remember(_ url: URL, as key: StorageKey) throws -> StorageBookmark {
            lock.withLock { remembered[key] = url }
            return StorageBookmark(
                key: key, createdAt: Date(), recordedPath: url.path, byteCount: 0)
        }

        func resolve(_ key: StorageKey) throws -> StorageScope {
            guard let url = lock.withLock({ remembered[key] }) else {
                throw StorageError.noBookmark(key)
            }
            return StorageScope(url: url, coding: coding)
        }

        func bookmark(_ key: StorageKey) -> StorageBookmark? {
            lock.withLock { remembered[key] }.map {
                StorageBookmark(key: key, createdAt: Date(), recordedPath: $0.path, byteCount: 0)
            }
        }

        func forget(_ key: StorageKey) {
            lock.withLock { _ = remembered.removeValue(forKey: key) }
        }

        func knownLocations() -> [StorageKey] {
            lock.withLock { remembered.keys.sorted { $0.rawValue < $1.rawValue } }
        }

        func bookmarkData(for url: URL) throws -> Data { Data(url.path.utf8) }
    }

    private final class PassthroughScopeCoding: SecurityScopedURLCoding, @unchecked Sendable {
        func bookmarkData(for url: URL) throws -> Data { Data(url.path.utf8) }
        func resolve(_ data: Data) throws -> ResolvedBookmark {
            guard let path = String(data: data, encoding: .utf8) else {
                throw CocoaError(.fileReadCorruptFile)
            }
            return ResolvedBookmark(
                url: URL(fileURLWithPath: path, isDirectory: true), isStale: false)
        }
        func startAccessing(_ url: URL) -> Bool { true }
        func stopAccessing(_ url: URL) {}
    }

    @MainActor
    private final class RecordingProcessLifecycle: AppProcessLifecycle {
        private(set) var workActivityActive = false
        private(set) var idleTimerDisabled = false

        func setWorkActivityActive(_ active: Bool) {
            workActivityActive = active
        }

        func setIdleTimerDisabled(_ disabled: Bool) {
            idleTimerDisabled = disabled
        }

        func beginBackgroundDrainTask(
            name: String,
            onExpiration: @escaping @MainActor () -> Void
        ) -> (@MainActor () -> Void)? {
            nil
        }
    }

    private final class ControlledAPIBackend: LocalAPIBackend, @unchecked Sendable {
        private let lock = NSLock()
        private var models: [OpenAIModelObject]
        private var holdGate: AsyncStream<Void>?
        private var startedContinuation: AsyncStream<Void>.Continuation?
        private var cancelledContinuation: AsyncStream<Void>.Continuation?
        private var _completedCount = 0
        private var _cancelledCount = 0

        init(models: [OpenAIModelObject] = [OpenAIModelObject(id: "qwen4-35b-a3b")]) {
            self.models = models
        }

        var completedCount: Int { lock.withLock { _completedCount } }
        var cancelledCount: Int { lock.withLock { _cancelledCount } }

        func configure(
            started: AsyncStream<Void>.Continuation? = nil,
            cancelled: AsyncStream<Void>.Continuation? = nil,
            holdGate: AsyncStream<Void>? = nil
        ) {
            lock.withLock {
                self.startedContinuation = started
                self.cancelledContinuation = cancelled
                self.holdGate = holdGate
            }
        }

        func listModels() async -> [OpenAIModelObject] {
            lock.withLock { models }
        }

        func executeChatCompletion(
            _ request: ValidatedChatCompletionRequest,
            cancellation: LocalAPICancellationToken,
            onAccepted: @escaping @Sendable () -> Void,
            onTextDelta: @escaping @Sendable (String) -> Void
        ) async throws -> LocalAPIChatCompletionResult {
            let (started, cancelled, gate) = lock.withLock {
                (startedContinuation, cancelledContinuation, holdGate)
            }
            onAccepted()
            started?.yield(())

            if let gate {
                var iterator = gate.makeAsyncIterator()
                while !cancellation.isCancelled {
                    // Poll cancellation alongside the gate so Stop interrupts promptly.
                    let released = await withTaskGroup(of: Bool.self) { group in
                        group.addTask {
                            _ = await iterator.next()
                            return true
                        }
                        group.addTask {
                            while !cancellation.isCancelled && !Task.isCancelled {
                                try? await Task.sleep(nanoseconds: 10_000_000)
                            }
                            return false
                        }
                        let first = await group.next() ?? false
                        group.cancelAll()
                        return first
                    }
                    if released { break }
                    if cancellation.isCancelled {
                        lock.withLock { _cancelledCount += 1 }
                        cancelled?.yield(())
                        throw CancellationError()
                    }
                }
            }

            if cancellation.isCancelled {
                lock.withLock { _cancelledCount += 1 }
                cancelled?.yield(())
                throw CancellationError()
            }

            onTextDelta("ok")
            lock.withLock { _completedCount += 1 }
            return LocalAPIChatCompletionResult(
                finishReason: "stop", promptTokens: 4, completionTokens: 1)
        }
    }

    // MARK: - Tests

    @MainActor
    final class LocalAPIServerControllerTests: XCTestCase {

        private var tempRoot: URL!
        private var suiteName: String!
        private var defaults: UserDefaults!

        override func setUpWithError() throws {
            tempRoot = URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("minirun-local-api-tests-\(UUID().uuidString)")
            try FileManager.default.createDirectory(
                at: tempRoot, withIntermediateDirectories: true)
            suiteName = "minirun.tests.localServer.\(UUID().uuidString)"
            defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
        }

        override func tearDownWithError() throws {
            if let suiteName {
                defaults?.removePersistentDomain(forName: suiteName)
            }
            if let tempRoot {
                try? FileManager.default.removeItem(at: tempRoot)
            }
        }

        // MARK: 1. Defaults, start/stop, port persistence, port-in-use

        func testDefaultsOffPortPersistenceAndPortInUseClassification() async throws {
            let keyStore = InMemoryLocalAPIServerKeyStore()
            let controller = LocalAPIServerController(
                userDefaults: defaults,
                persistsDefaults: true,
                keyStore: keyStore,
                backend: ControlledAPIBackend())

            XCTAssertFalse(controller.isReviewMode)
            XCTAssertFalse(controller.isEnabled)
            XCTAssertEqual(controller.state, .stopped)
            XCTAssertEqual(controller.port, 11435)
            XCTAssertFalse(controller.allowLocalNetwork)
            XCTAssertFalse(controller.requireAccessKey)
            XCTAssertEqual(controller.endpointAddress, "http://127.0.0.1:11435/v1")

            // Privileged ports (< 1024) are rejected.
            controller.setPort(80)
            XCTAssertEqual(controller.port, 11435)

            // Valid port persists across launches.
            controller.setPort(18435)
            XCTAssertEqual(controller.port, 18435)
            XCTAssertEqual(defaults.integer(forKey: LocalAPIServerDefaults.portKey), 18435)

            // Ephemeral start and stop.
            controller.setPort(0)
            let boundPort = await controller.start()
            let port = try XCTUnwrap(boundPort)
            XCTAssertGreaterThan(port, 0)
            XCTAssertEqual(controller.state, .running(port: port))
            XCTAssertEqual(controller.boundPort, port)
            XCTAssertTrue(controller.isRunning)

            // A second controller binding the same occupied port classifies `.portInUse`.
            let conflictSuite = "minirun.tests.localServer.conflict.\(UUID().uuidString)"
            let conflictDefaults = try XCTUnwrap(UserDefaults(suiteName: conflictSuite))
            defer { conflictDefaults.removePersistentDomain(forName: conflictSuite) }
            let conflicting = LocalAPIServerController(
                userDefaults: conflictDefaults,
                persistsDefaults: true,
                keyStore: InMemoryLocalAPIServerKeyStore(),
                backend: ControlledAPIBackend())
            conflicting.setPort(port)
            let conflictingBound = await conflicting.start()
            XCTAssertNil(conflictingBound)
            XCTAssertEqual(conflicting.state, .portInUse(port: port))
            XCTAssertFalse(conflicting.isRunning)

            await controller.stop()
            XCTAssertEqual(controller.state, .stopped)
            XCTAssertNil(controller.boundPort)
            XCTAssertFalse(controller.isRunning)

            // Re-instantiating loads persisted port and enabled flag.
            let freshDefaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
            freshDefaults.set(true, forKey: LocalAPIServerDefaults.enabledKey)
            let reloaded = LocalAPIServerController(
                userDefaults: freshDefaults,
                persistsDefaults: true,
                keyStore: keyStore,
                backend: ControlledAPIBackend())
            XCTAssertTrue(reloaded.isEnabled)
            XCTAssertEqual(reloaded.port, 18435)
        }

        // MARK: 2. Loopback /health + /v1/models against live catalog readiness

        func testLoopbackHealthAndModelsReflectLiveVerifiedCatalogReadiness() async throws {
            let fixture = try await makeVerifiedQwen4AppModel(defaults: defaults)
            let appModel = fixture.model

            // Verify existing chat memory is preserved when default budget changes (DESIGN.md 12.3).
            let chatID = try XCTUnwrap(appModel.newConversation(modelID: .qwen4_35BA3B))
            let originalChatBudget = try XCTUnwrap(
                appModel.conversation(chatID)?.settings.memoryBudgetBytes)

            appModel.localAPIServer.setPort(0)
            let startedPort = await appModel.localAPIServer.start()
            let boundPort = try XCTUnwrap(startedPort)
            defer { Task { await appModel.localAPIServer.stop() } }

            // 1. GET /health
            let healthResponse = try await httpRequest(
                port: boundPort, method: "GET", path: "/health")
            XCTAssertEqual(healthResponse.statusCode, 200)
            let healthJSON = try XCTUnwrap(
                JSONSerialization.jsonObject(with: healthResponse.body) as? [String: Any])
            XCTAssertEqual(healthJSON["status"] as? String, "ok")
            XCTAssertEqual(healthJSON["busy"] as? Bool, false)
            XCTAssertEqual(healthJSON["queued"] as? Int, 0)

            // 2. GET /v1/models reflects live verified Qwen4 model from AppModel catalog.
            let modelsResponse = try await httpRequest(
                port: boundPort, method: "GET", path: "/v1/models")
            XCTAssertEqual(modelsResponse.statusCode, 200)
            let modelsJSON = try XCTUnwrap(
                JSONSerialization.jsonObject(with: modelsResponse.body) as? [String: Any])
            let modelRows = try XCTUnwrap(modelsJSON["data"] as? [[String: Any]])
            let ids = modelRows.compactMap { $0["id"] as? String }
            XCTAssertEqual(ids, [ModelID.qwen4_35BA3B.rawValue])

            // 3. Registered model carries AppModel.defaultBudget(for:) and tracks updates
            //    without mutating any saved chat memory.
            let initialRegistered = appModel.buildRegisteredOpenAIModels()
            XCTAssertEqual(initialRegistered.count, 1)
            XCTAssertEqual(
                initialRegistered[0].memoryBudgetBytes,
                appModel.defaultBudget(for: .qwen4_35BA3B))

            let updatedDefaultBudget: UInt64 = 12_000_000_000
            appModel.setDefaultBudget(updatedDefaultBudget, for: .qwen4_35BA3B)
            let updatedRegistered = appModel.buildRegisteredOpenAIModels()
            XCTAssertEqual(updatedRegistered.first?.memoryBudgetBytes, updatedDefaultBudget)
            XCTAssertEqual(
                appModel.conversation(chatID)?.settings.memoryBudgetBytes,
                originalChatBudget,
                "changing the default budget must never rewrite an existing chat")
        }

        // MARK: 3. SingleRunArbiter mutual exclusion, Remove Download guard, App Nap

        func testSingleRunArbiterMutualExclusionRemoveDownloadGuardAndAppNap() async throws {
            let fixture = try await makeVerifiedQwen4AppModel(defaults: defaults)
            let appModel = fixture.model
            let lifecycle = RecordingProcessLifecycle()
            appModel.processLifecycle = lifecycle

            let backend = ControlledAPIBackend()
            appModel.replaceLocalAPIServerForTesting(
                keyStore: InMemoryLocalAPIServerKeyStore(), backend: backend)
            appModel.localAPIServer.setPort(0)

            let chatID = try XCTUnwrap(appModel.newConversation(modelID: .qwen4_35BA3B))
            let installedArtifact = try XCTUnwrap(
                appModel.installed.installations(of: .qwen4_35BA3B).first)

            XCTAssertFalse(appModel.hasActiveProcessWork)
            XCTAssertTrue(appModel.canRemoveDownload(.installation(installedArtifact)))

            let startedPort = await appModel.localAPIServer.start()
            let boundPort = try XCTUnwrap(startedPort)
            defer { Task { await appModel.localAPIServer.stop() } }

            // App Nap / automatic termination is prevented while server is listening.
            XCTAssertTrue(appModel.hasActiveProcessWork)
            XCTAssertTrue(lifecycle.workActivityActive)

            // Hold an API request mid-flight to verify all guards.
            let started = AsyncStream<Void>.makeStream()
            let cancelled = AsyncStream<Void>.makeStream()
            let holdGate = AsyncStream<Void>.makeStream()
            backend.configure(
                started: started.continuation,
                cancelled: cancelled.continuation,
                holdGate: holdGate.stream)

            let apiTask = Task {
                let body = Data(
                    """
                    {"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}]}
                    """.utf8)
                let head =
                    "POST /v1/chat/completions HTTP/1.1\r\n"
                    + "Host: 127.0.0.1:\(boundPort)\r\n"
                    + "Connection: close\r\n"
                    + "Content-Type: application/json\r\n"
                    + "Content-Length: \(body.count)\r\n\r\n"
                var payload = Data(head.utf8)
                payload.append(body)
                return try await self.sendRawTCP(port: boundPort, payload: payload)
            }

            // Wait until backend has acquired SingleRunArbiter and entered execution.
            for await _ in started.stream { break }
            try await waitUntilTrue("localAPIServer.isGenerating becomes true") {
                appModel.isLocalAPIServerGenerating
            }

            // App chat is blocked while API run is active.
            XCTAssertFalse(appModel.canStartTurn(in: chatID))
            XCTAssertEqual(appModel.runBusyNotice(for: chatID)?.text, "Local server is busy.")
            XCTAssertEqual(appModel.runBusyNotice(for: chatID)?.action, .stop)
            let countBeforeSend = appModel.conversation(chatID)?.messages.count ?? 0
            appModel.send("blocked message", in: chatID)
            XCTAssertEqual(
                appModel.conversation(chatID)?.messages.count,
                countBeforeSend,
                "App chat send must not start while an API run holds SingleRunArbiter")

            // Remove Download is blocked while API run is active (DESIGN.md 12.12).
            XCTAssertFalse(appModel.canRemoveDownload(.installation(installedArtifact)))
            XCTAssertEqual(
                appModel.localCopyRemovalRefusal(for: installedArtifact),
                "Stop the reply first.")

            // AppModel.stopTurn() cancels the active API run cleanly without stopping the server.
            appModel.stopTurn()
            for await _ in cancelled.stream { break }
            _ = try? await apiTask.value

            try await waitUntilTrue("localAPIServer.isGenerating clears after stop") {
                !appModel.isLocalAPIServerGenerating
            }
            XCTAssertTrue(appModel.localAPIServer.isRunning)
            XCTAssertTrue(appModel.canStartTurn(in: chatID))
            XCTAssertTrue(appModel.canRemoveDownload(.installation(installedArtifact)))

            await appModel.localAPIServer.stop()
            XCTAssertFalse(appModel.hasActiveProcessWork)
            XCTAssertFalse(lifecycle.workActivityActive)
        }

        func testArbiterQueuesAPIRequestsFIFOBehindAppRunAndEvictsCancelledWaiters() async throws {
            let arbiter = SingleRunArbiter()
            let appToken = try XCTUnwrap(arbiter.tryAcquireForApp())
            XCTAssertTrue(arbiter.isAppActive)
            XCTAssertNil(arbiter.tryAcquireForApp(), "second App acquire must fail while active")

            let orderLock = NSLock()
            var acquiredOrder: [Int] = []

            let cancel1 = LocalAPICancellationToken()
            let cancel2 = LocalAPICancellationToken()
            let cancel3 = LocalAPICancellationToken()

            let waiter1 = Task {
                let release = try await arbiter.acquire(cancellation: cancel1)
                orderLock.withLock { acquiredOrder.append(1) }
                await release()
            }
            try await waitUntilTrue("waiter 1 is queued") {
                arbiter.queuedAPICount == 1
            }
            let waiter2 = Task {
                let release = try await arbiter.acquire(cancellation: cancel2)
                orderLock.withLock { acquiredOrder.append(2) }
                await release()
            }
            try await waitUntilTrue("waiter 2 is queued") {
                arbiter.queuedAPICount == 2
            }
            let waiter3 = Task {
                let release = try await arbiter.acquire(cancellation: cancel3)
                orderLock.withLock { acquiredOrder.append(3) }
                await release()
            }

            try await waitUntilTrue("three API waiters are queued") {
                arbiter.queuedAPICount == 3
            }

            // Disconnect waiter #2 while waiting behind App run -> immediate eviction.
            cancel2.cancel()
            do {
                try await waiter2.value
                XCTFail("cancelled waiter should throw CancellationError")
            } catch is CancellationError {
                // Expected.
            }
            XCTAssertEqual(arbiter.queuedAPICount, 2)

            // Release App chat -> waiter #1 runs first, then waiter #3 in FIFO order.
            arbiter.releaseForApp(appToken)
            try await waiter1.value
            try await waiter3.value

            XCTAssertEqual(orderLock.withLock { acquiredOrder }, [1, 3])
            XCTAssertEqual(arbiter.ownerKind, .idle)
        }

        // MARK: 4. Keychain Bearer access key & LAN auto-protection

        func testKeychainAccessKeyNeverInUserDefaultsAndLANAutoRequiresKey() async throws {
            let keyStore = InMemoryLocalAPIServerKeyStore()
            let controller = LocalAPIServerController(
                userDefaults: defaults,
                persistsDefaults: true,
                keyStore: keyStore,
                backend: ControlledAPIBackend())

            XCTAssertFalse(controller.allowLocalNetwork)
            XCTAssertFalse(controller.requireAccessKey)
            XCTAssertTrue(controller.accessKey.isEmpty)

            // Enabling LAN automatically enables Require access key and generates a strong key.
            controller.setAllowLocalNetwork(true)
            XCTAssertTrue(controller.allowLocalNetwork)
            XCTAssertTrue(controller.requireAccessKey)
            let generatedKey = controller.accessKey
            XCTAssertGreaterThanOrEqual(generatedKey.count, 40)
            XCTAssertEqual(keyStore.loadKey(), generatedKey)

            // Secret key MUST NEVER appear anywhere in UserDefaults.
            assertSecretAbsentFromUserDefaults(generatedKey, in: defaults)

            // Bind on loopback with Bearer key enforced.
            controller.setAllowLocalNetwork(false)
            controller.setPort(0)
            let startedPort = await controller.start()
            let boundPort = try XCTUnwrap(startedPort)
            defer { Task { await controller.stop() } }

            // Missing Bearer header -> 401.
            let unauth = try await httpRequest(port: boundPort, method: "GET", path: "/v1/models")
            XCTAssertEqual(unauth.statusCode, 401)

            // Valid Bearer header -> 200.
            let auth = try await httpRequest(
                port: boundPort,
                method: "GET",
                path: "/v1/models",
                headers: ["Authorization": "Bearer \(generatedKey)"])
            XCTAssertEqual(auth.statusCode, 200)

            // Regenerate rotates key in KeyStore, never in UserDefaults.
            let rotated = controller.regenerateAccessKey()
            XCTAssertNotEqual(rotated, generatedKey)
            XCTAssertEqual(keyStore.loadKey(), rotated)
            assertSecretAbsentFromUserDefaults(rotated, in: defaults)
        }

        // MARK: 5. Memory-pressure release of idle held API models

        func testMemoryPressureReleasesIdleAPIModelsOnlyWhenNotGenerating() async throws {
            let fixture = try await makeVerifiedQwen4AppModel(defaults: defaults)
            let appModel = fixture.model

            var cleanupCalls = 0
            appModel.memoryPressureCleanup = { cleanupCalls += 1 }

            // When idle, memory pressure triggers cleanup (ActiveHeldModelStore.releaseAll).
            appModel.handleMemoryPressure()
            XCTAssertEqual(cleanupCalls, 1)

            // While an API request holds SingleRunArbiter, memory pressure must NOT run cleanup.
            let cancel = LocalAPICancellationToken()
            let release = try await appModel.singleRunArbiter.acquire(cancellation: cancel)
            try await waitUntilTrue("appModel observes API generating") {
                appModel.isLocalAPIServerGenerating
            }
            appModel.handleMemoryPressure()
            XCTAssertEqual(cleanupCalls, 1, "must not release held models mid API generation")

            await release()
            try await waitUntilTrue("appModel observes API idle") {
                !appModel.isLocalAPIServerGenerating
            }
            appModel.handleMemoryPressure()
            XCTAssertEqual(cleanupCalls, 2)
        }

        // MARK: 6. Review-build isolation (DESIGN.md 12.21)

        func testReviewBuildIsolationNeverBindsSocketOrPersistsDefaults() async throws {
            let reviewModel = AppModel.visualReviewPreview(
                arguments: ["-MinirunReviewPreview", "YES"], userDefaults: defaults)
            let refusedModel = AppModel.refusingUnsafeReviewLaunch(userDefaults: defaults)

            for model in [reviewModel, refusedModel] {
                XCTAssertTrue(model.localAPIServer.isReviewMode)
                XCTAssertFalse(model.localAPIServer.isEnabled)
                XCTAssertEqual(model.localAPIServer.state, .stopped)

                model.localAPIServer.setPort(19435)
                model.localAPIServer.setAllowLocalNetwork(true)
                model.localAPIServer.setEnabled(true)
                let bound = await model.localAPIServer.start()

                XCTAssertNil(bound, "review build must never bind a real socket")
                XCTAssertNil(model.localAPIServer.boundPort)
                XCTAssertEqual(model.localAPIServer.state, .stopped)
                XCTAssertFalse(model.localAPIServer.isRunning)
            }

            let persistedKeys = defaults.dictionaryRepresentation().keys.filter {
                $0.hasPrefix("minirun.localServer.")
            }
            XCTAssertTrue(
                persistedKeys.isEmpty,
                "review builds must not persist any local server defaults: \(persistedKeys)")
        }

        // MARK: 7. Copy constants check

        func testLocalServerCopyStringsMatchDesignSpec() {
            XCTAssertEqual(LocalServerCopy.sectionTitle, "Local Server")
            XCTAssertEqual(LocalServerCopy.runToggle, "Run local server")
            XCTAssertEqual(LocalServerCopy.running, "Running")
            XCTAssertEqual(LocalServerCopy.stopped, "Stopped")
            XCTAssertEqual(LocalServerCopy.portInUse, "Port in use")
            XCTAssertEqual(LocalServerCopy.port, "Port")
            XCTAssertEqual(LocalServerCopy.address, "Address")
            XCTAssertEqual(LocalServerCopy.copy, "Copy")
            XCTAssertEqual(LocalServerCopy.serverOptions, "Server Options")
            XCTAssertEqual(LocalServerCopy.allowLocalNetwork, "Allow local network")
            XCTAssertEqual(LocalServerCopy.requireAccessKey, "Require access key")
        }

        // MARK: 8. Rework Round 1 regression tests (A1-A4)

        func testStopNoticeActionIsEnabledWhileLocalAPIServerIsGenerating() async throws {
            let fixture = try await makeVerifiedQwen4AppModel(defaults: defaults)
            let appModel = fixture.model

            // Idle: Stop notice action is disabled.
            XCTAssertFalse(
                ConversationView.stopNoticeActionEnabled(
                    isRunning: false,
                    isStopping: false,
                    isLocalAPIServerGenerating: appModel.isLocalAPIServerGenerating))

            // App chat running (not stopping): enabled; stopping: disabled.
            XCTAssertTrue(
                ConversationView.stopNoticeActionEnabled(
                    isRunning: true,
                    isStopping: false,
                    isLocalAPIServerGenerating: false))
            XCTAssertFalse(
                ConversationView.stopNoticeActionEnabled(
                    isRunning: true,
                    isStopping: true,
                    isLocalAPIServerGenerating: false))

            // API server generating while App chat is idle: Stop button on "Local server is busy."
            // MUST be enabled so the user can cancel the active API request.
            let cancel = LocalAPICancellationToken()
            let release = try await appModel.singleRunArbiter.acquire(cancellation: cancel)
            try await waitUntilTrue("appModel observes API generating") {
                appModel.isLocalAPIServerGenerating
            }
            XCTAssertTrue(
                ConversationView.stopNoticeActionEnabled(
                    isRunning: false,
                    isStopping: false,
                    isLocalAPIServerGenerating: appModel.isLocalAPIServerGenerating))

            await release()
            try await waitUntilTrue("appModel observes API idle") {
                !appModel.isLocalAPIServerGenerating
            }
            XCTAssertFalse(
                ConversationView.stopNoticeActionEnabled(
                    isRunning: false,
                    isStopping: false,
                    isLocalAPIServerGenerating: appModel.isLocalAPIServerGenerating))
        }

        func testRapidStopStartInterleavingPreservesNewerRunningStateAndModels() async throws {
            let fixture = try await makeVerifiedQwen4AppModel(defaults: defaults)
            let appModel = fixture.model
            appModel.localAPIServer.setPort(0)

            let initialPort = await appModel.localAPIServer.start()
            XCTAssertNotNil(initialPort)
            XCTAssertEqual(
                appModel.localAPIServer.registeredModelIDs, [ModelID.qwen4_35BA3B.rawValue])

            // Track the lifecycle transition triggered by the interleaved toggles so we
            // wait for the newer start to actually pass through `.starting` and settle in
            // `.running`, rather than matching the stale `initialPort` before the scheduled
            // task begins.
            let originalOnLifecycleChanged = appModel.localAPIServer.onLifecycleChanged
            var sawStartingTransition = false
            var sawRunningAfterStarting = false
            appModel.localAPIServer.onLifecycleChanged = { [weak appModel] in
                originalOnLifecycleChanged?()
                guard let server = appModel?.localAPIServer else { return }
                switch server.state {
                case .starting:
                    sawStartingTransition = true
                case .running:
                    if sawStartingTransition {
                        sawRunningAfterStarting = true
                    }
                default:
                    break
                }
            }
            defer {
                appModel.localAPIServer.onLifecycleChanged = originalOnLifecycleChanged
            }

            // Rapidly toggle OFF then ON before the stop task finishes unwinding,
            // repeating several times to exercise MainActor re-entrancy across awaits.
            for _ in 0..<5 {
                appModel.localAPIServer.setEnabled(false)
                appModel.localAPIServer.setEnabled(true)
            }

            try await waitUntilTrue("newer start settles in running state with models intact") {
                sawRunningAfterStarting
                    && appModel.localAPIServer.boundPort != nil
                    && appModel.localAPIServer.registeredModelIDs
                        == [ModelID.qwen4_35BA3B.rawValue]
            }

            // Allow any older suspended stop tasks to finish draining and verify they
            // did not clobber the newer running state or registered models.
            try await Task.sleep(for: .milliseconds(100))
            let activePort = try XCTUnwrap(appModel.localAPIServer.boundPort)
            XCTAssertTrue(appModel.localAPIServer.isRunning)
            XCTAssertEqual(
                appModel.localAPIServer.registeredModelIDs, [ModelID.qwen4_35BA3B.rawValue])

            let modelsResponse = try await httpRequest(
                port: activePort, method: "GET", path: "/v1/models")
            XCTAssertEqual(modelsResponse.statusCode, 200)
            let modelsJSON = try XCTUnwrap(
                JSONSerialization.jsonObject(with: modelsResponse.body) as? [String: Any])
            let rows = try XCTUnwrap(modelsJSON["data"] as? [[String: Any]])
            XCTAssertEqual(rows.compactMap { $0["id"] as? String }, [ModelID.qwen4_35BA3B.rawValue])

            await appModel.localAPIServer.stop()
        }

        func testStoppingServerMidGenerationReleasesHeldModelsWhenAPITurnUnwinds() async throws {
            let fixture = try await makeVerifiedQwen4AppModel(defaults: defaults)
            let appModel = fixture.model
            var releaseCalls = 0
            appModel.localAPIServer.releaseHeldModels = { releaseCalls += 1 }
            appModel.localAPIServer.setPort(0)

            let startedPort = await appModel.localAPIServer.start()
            XCTAssertNotNil(startedPort)

            // Simulate an API turn holding the arbiter while the server stops.
            let cancel = LocalAPICancellationToken()
            let release = try await appModel.singleRunArbiter.acquire(cancellation: cancel)
            try await waitUntilTrue("controller observes active API turn") {
                appModel.localAPIServer.isGenerating
            }

            // Stopping mid-turn must NOT release held models while the API turn is still active.
            await appModel.localAPIServer.stop()
            XCTAssertEqual(appModel.localAPIServer.state, .stopped)
            XCTAssertEqual(releaseCalls, 0, "must not release held models mid-turn")

            // Once the unwinding API turn releases the arbiter, the stopped server must
            // immediately release any held model left behind.
            await release()
            try await waitUntilTrue("held models released after stopped server API turn unwinds") {
                releaseCalls == 1 && !appModel.localAPIServer.isGenerating
            }

            // Verify a normal App chat finishing while the server is stopped does NOT trigger
            // the server's held-model release hook (preserving warm App Qwen4 sessions).
            let appToken = try XCTUnwrap(appModel.singleRunArbiter.tryAcquireForApp())
            appModel.singleRunArbiter.releaseForApp(appToken)
            try await Task.sleep(for: .milliseconds(50))
            XCTAssertEqual(
                releaseCalls, 1,
                "App chat release while server is stopped must not drop warm App held state")
        }

        func testBuildRegisteredOpenAIModelsRefusesOverCeilingAndBelowMinimumDefaultBudgets()
            async throws
        {
            let fixture = try await makeVerifiedQwen4AppModel(defaults: defaults)
            let appModel = fixture.model
            let ceiling = appModel.device.processMemoryBudgetBytes
            XCTAssertEqual(
                appModel.buildRegisteredOpenAIModels().map(\.id), [ModelID.qwen4_35BA3B.rawValue])

            // 1. Over-ceiling stored default budget: refused/omitted without clamping stored value.
            let overCeiling = ceiling + 4_000_000_000
            appModel.setDefaultBudget(overCeiling, for: .qwen4_35BA3B)
            XCTAssertEqual(
                appModel.defaults.budget(for: .qwen4_35BA3B), overCeiling,
                "stored default budget must never be silently clamped")
            XCTAssertTrue(
                appModel.buildRegisteredOpenAIModels().isEmpty,
                "over-ceiling default budget must refuse model registration (DESIGN.md 12.2)")

            // Loopback /v1/models reflects the refusal (empty model list).
            appModel.localAPIServer.setPort(0)
            let startedPort = await appModel.localAPIServer.start()
            let boundPort = try XCTUnwrap(startedPort)
            defer { Task { await appModel.localAPIServer.stop() } }
            let refusedResponse = try await httpRequest(
                port: boundPort, method: "GET", path: "/v1/models")
            XCTAssertEqual(refusedResponse.statusCode, 200)
            let refusedJSON = try XCTUnwrap(
                JSONSerialization.jsonObject(with: refusedResponse.body) as? [String: Any])
            let refusedRows = try XCTUnwrap(refusedJSON["data"] as? [[String: Any]])
            XCTAssertTrue(refusedRows.isEmpty)

            // 2. Below-minimum stored default budget: also refused/omitted.
            let belowMinimum: UInt64 = 512_000_000
            appModel.setDefaultBudget(belowMinimum, for: .qwen4_35BA3B)
            XCTAssertEqual(appModel.defaults.budget(for: .qwen4_35BA3B), belowMinimum)
            XCTAssertTrue(appModel.buildRegisteredOpenAIModels().isEmpty)

            // 3. Restoring a valid in-range budget re-admits the model immediately.
            let validBudget = min(ceiling, 12_000_000_000)
            appModel.setDefaultBudget(validBudget, for: .qwen4_35BA3B)
            let admitted = appModel.buildRegisteredOpenAIModels()
            XCTAssertEqual(admitted.map(\.id), [ModelID.qwen4_35BA3B.rawValue])
            XCTAssertEqual(admitted.first?.memoryBudgetBytes, validBudget)
        }

        // MARK: - Helpers

        private struct VerifiedQwen4Fixture {
            let model: AppModel
            let artifactRoot: URL
        }

        private struct StubTreeTransport: HTTPTransport {
            let treeBody: Data
            let paths: [String]

            func data(for request: HTTPRequest) async throws -> HTTPResponse {
                if request.url.path.contains("/revision/") {
                    let revision = request.url.path.split(separator: "/").last.map(String.init) ?? ""
                    let siblings = paths.map { ["rfilename": $0] }
                    let body = try JSONSerialization.data(withJSONObject: [
                        "sha": revision, "siblings": siblings,
                    ])
                    return HTTPResponse(statusCode: 200, headers: [:], body: body)
                }
                return HTTPResponse(statusCode: 200, headers: [:], body: treeBody)
            }

            func download(_ request: HTTPRequest, into sink: HTTPDownloadSink) async throws
                -> HTTPResponse
            {
                throw HTTPTransportError.notHTTP(url: request.url.absoluteString)
            }
        }

        private func makeVerifiedQwen4AppModel(defaults: UserDefaults) async throws
            -> VerifiedQwen4Fixture
        {
            let base = try XCTUnwrap(
                CatalogFixtures.productPreviewSnapshot.descriptor(.qwen4_35BA3B))
            let revision = String(repeating: "a", count: 40)
            let repo = HuggingFaceRepoRef(
                repoID: "fixture/Qwen4-35B-A3B-oQ4e-mtp-minirun",
                revision: revision)
            let locationDir = tempRoot.appendingPathComponent("Models", isDirectory: true)
            let artifactDir = locationDir.appendingPathComponent(
                "Qwen4-35B-A3B-oQ4e-mtp-minirun", isDirectory: true)
            try FileManager.default.createDirectory(
                at: artifactDir, withIntermediateDirectories: true)

            let configData = Data("{}".utf8)
            let configDigest = FileDigestComputer.sha256(of: configData)
            let tokData = Data("tok".utf8)
            let tokDigest = FileDigestComputer.sha256(of: tokData)
            let payloadData = Data("weights".utf8)
            let payloadDigest = FileDigestComputer.sha256(of: payloadData)

            try FileManager.default.createDirectory(
                at: artifactDir.appendingPathComponent("payload", isDirectory: true),
                withIntermediateDirectories: true)
            try configData.write(to: artifactDir.appendingPathComponent("config.json"))
            try tokData.write(to: artifactDir.appendingPathComponent("tiktoken.model"))
            try payloadData.write(to: artifactDir.appendingPathComponent("payload/weights.bin"))

            let manifestJSON = """
                {
                  "format": "qwen4_moe_container",
                  "source": {
                    "repo": "\(repo.repoID)",
                    "revision": "\(revision)"
                  },
                  "files": {
                    "payload/weights.bin": { "bytes": \(payloadData.count) }
                  },
                  "metadata_files": {
                    "config.json": { "bytes": \(configData.count), "sha256": "\(configDigest)" },
                    "tiktoken.model": { "bytes": \(tokData.count), "sha256": "\(tokDigest)" }
                  }
                }
                """
            let manifestData = Data(manifestJSON.utf8)
            try manifestData.write(to: artifactDir.appendingPathComponent("manifest.json"))
            let manifestDigest = FileDigestComputer.sha256(of: manifestData)

            let treeFiles: [(path: String, data: Data, sha256: String)] = [
                ("manifest.json", manifestData, manifestDigest),
                ("config.json", configData, configDigest),
                ("tiktoken.model", tokData, tokDigest),
                ("payload/weights.bin", payloadData, payloadDigest),
            ]
            let treeBody = try JSONSerialization.data(
                withJSONObject: treeFiles.map { item -> [String: Any] in
                    [
                        "type": "file",
                        "path": item.path,
                        "size": NSNumber(value: item.data.count),
                        "lfs": ["oid": item.sha256, "size": NSNumber(value: item.data.count)],
                    ]
                },
                options: [.sortedKeys])

            let metadataBytes = UInt64(manifestData.count + configData.count + tokData.count)
            let payloadBytes = UInt64(payloadData.count)
            let descriptor = ModelDescriptor(
                id: .qwen4_35BA3B,
                displayName: base.displayName,
                architecture: base.architecture,
                layout: base.layout,
                source: .huggingFaceRepo(repo),
                payloadBytes: payloadBytes,
                metadataBytes: metadataBytes,
                payloadFileCount: 1,
                metadataFileCount: 3,
                largestFileBytes: max(payloadBytes, UInt64(manifestData.count)),
                minimumBudgetBytes: base.minimumBudgetBytes,
                runner: base.runner,
                licenseName: base.licenseName,
                licenseAcknowledgementRequired: base.licenseAcknowledgementRequired,
                notes: [])

            let snapshot = ModelCatalogSnapshot(
                generatedAt: Date(), origin: .live, models: [descriptor])
            let entries = AppCatalogAdapter.entries(from: snapshot)
            let storage = ServerTestStorage()
            let key = StorageKey(InstalledModels.locationKeyPrefix + "test-qwen4")
            _ = try storage.remember(locationDir, as: key)

            let ledger = InMemoryVerificationLedger()
            let installed = InstalledModels(
                storage: storage,
                catalog: snapshot,
                ledger: ledger,
                checkpoints: InMemoryVerificationCheckpointStore())
            installed.refresh()
            try await waitUntilTrue("initial scan detects Qwen4 folder") {
                !installed.isScanning && installed.scanCount > 0
                    && !installed.installations(of: .qwen4_35BA3B).isEmpty
            }

            let discovered = try XCTUnwrap(installed.installations(of: .qwen4_35BA3B).first)
            let authority = try ArtifactVerificationRoot.open(
                relativeComponents: [artifactDir.lastPathComponent],
                beneath: locationDir)
            let verifier = ArtifactVerifier(
                tree: HuggingFaceTreeClient(
                    transport: StubTreeTransport(
                        treeBody: treeBody, paths: treeFiles.map(\.path)),
                    endpoint: URL(string: "https://verification.invalid")!),
                catalog: snapshot,
                ledger: ledger)
            let verifyReport = try await verifier.verify(discovered, .full, rootedAt: authority)
            XCTAssertTrue(verifyReport.isComplete)

            installed.refresh()
            try await waitUntilTrue("second scan marks Qwen4 fully verified") {
                !installed.isScanning
                    && installed.installations(of: .qwen4_35BA3B).first?.verification
                        == .fullyVerified
            }

            let model = AppModel(
                catalogSnapshot: snapshot,
                catalogService: ModelCatalog(bundled: snapshot, cache: nil),
                allowsLiveCatalogRefresh: false,
                runtimes: .preview(entries: entries),
                store: .ephemeral(),
                userDefaults: defaults,
                persistsDefaults: true,
                storage: storage,
                verificationLedger: ledger,
                downloadServices: .unavailable("test"),
                installed: installed,
                assessments: VolumeAssessments(
                    storage: storage, ledger: InMemoryAssessmentLedger()),
                seedRecordedRuns: false,
                startDiscovery: false)
            if let ladder = try? CatalogFixtures.qwen4PreviewLadder() {
                model.previewQwen4Ladder(ladder)
            }
            XCTAssertTrue(
                model.modelAvailability(for: .qwen4_35BA3B).isAvailable,
                "fixture Qwen4 model should be available")
            return VerifiedQwen4Fixture(model: model, artifactRoot: artifactDir)
        }

        private func assertSecretAbsentFromUserDefaults(
            _ secret: String, in defaults: UserDefaults,
            file: StaticString = #filePath, line: UInt = #line
        ) {
            for (key, value) in defaults.dictionaryRepresentation() {
                XCTAssertFalse(
                    key.contains(secret), "secret leaked into defaults key \(key)",
                    file: file, line: line)
                let rendered = String(describing: value)
                XCTAssertFalse(
                    rendered.contains(secret), "secret leaked into defaults value for \(key)",
                    file: file, line: line)
            }
        }

        private struct LoopbackHTTPResponse {
            let statusCode: Int
            let body: Data
        }

        private func httpRequest(
            port: UInt16,
            method: String,
            path: String,
            headers: [String: String] = [:],
            body: Data? = nil
        ) async throws -> LoopbackHTTPResponse {
            var requestText = "\(method) \(path) HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nConnection: close\r\n"
            for (k, v) in headers {
                requestText += "\(k): \(v)\r\n"
            }
            if let body {
                requestText += "Content-Type: application/json\r\nContent-Length: \(body.count)\r\n"
            }
            requestText += "\r\n"
            var payload = Data(requestText.utf8)
            if let body { payload.append(body) }

            let raw = try await sendRawTCP(port: port, payload: payload)
            let separator = Data("\r\n\r\n".utf8)
            guard let range = raw.range(of: separator) else {
                XCTFail("Malformed HTTP response: \(String(decoding: raw, as: UTF8.self))")
                return LoopbackHTTPResponse(statusCode: 0, body: Data())
            }
            let head = String(decoding: raw[..<range.lowerBound], as: UTF8.self)
            let statusLine = head.split(separator: "\r\n").first ?? ""
            let parts = statusLine.split(separator: " ")
            let code = parts.count >= 2 ? (Int(parts[1]) ?? 0) : 0
            return LoopbackHTTPResponse(statusCode: code, body: Data(raw[range.upperBound...]))
        }

        private func sendRawTCP(port: UInt16, payload: Data) async throws -> Data {
            let conn = NWConnection(
                host: .ipv4(.loopback), port: NWEndpoint.Port(rawValue: port)!, using: .tcp)
            let queue = DispatchQueue(label: "minirun.test.raw-tcp.\(UUID().uuidString)")
            conn.start(queue: queue)
            defer { conn.cancel() }

            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
                conn.send(content: payload, completion: .contentProcessed { err in
                    if let err { cont.resume(throwing: err) } else { cont.resume() }
                })
            }

            var received = Data()
            while true {
                let (chunk, done): (Data?, Bool) = try await withCheckedThrowingContinuation { cont in
                    conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) {
                        data, _, isComplete, error in
                        if let error {
                            cont.resume(throwing: error)
                        } else {
                            cont.resume(returning: (data, isComplete))
                        }
                    }
                }
                if let chunk { received.append(chunk) }
                if done { break }
            }
            return received
        }

        private func waitUntilTrue(
            _ message: String, timeout: TimeInterval = 10,
            _ condition: @MainActor () -> Bool,
            file: StaticString = #filePath, line: UInt = #line
        ) async throws {
            let deadline = Date().addingTimeInterval(timeout)
            while Date() < deadline {
                if condition() { return }
                try await Task.sleep(for: .milliseconds(10))
            }
            XCTFail(message, file: file, line: line)
        }
    }
#endif
