#if os(macOS)
    import Darwin
    import Foundation
    import MinirunKit
    import MinirunRunners
    import MinirunServer
    import Observation
    import Security

    // MARK: - Process-wide single-run arbiter

    /// Enforces strictly one active inference run process-wide across interactive
    /// App chats and the local OpenAI-compatible HTTP server.
    ///
    /// App chats acquire synchronously via ``tryAcquireForApp()`` so `AppModel.send`
    /// cannot race with an arriving HTTP request. API requests acquire asynchronously
    /// via ``acquire(cancellation:)`` (`ExternalRunArbiter`), waiting in FIFO order
    /// behind an active App chat and evicting immediately on client disconnect.
    final class SingleRunArbiter: ExternalRunArbiter, @unchecked Sendable {
        enum OwnerKind: Equatable, Sendable {
            case idle
            case app
            case api
        }

        private enum Owner: Equatable {
            case idle
            case app(UUID)
            case api(UUID)

            var kind: OwnerKind {
                switch self {
                case .idle: return .idle
                case .app: return .app
                case .api: return .api
                }
            }
        }

        private final class Waiter {
            let id: UUID
            let continuation: CheckedContinuation<UUID, Error>
            let cancellation: LocalAPICancellationToken
            var cancelHandlerID: UUID?

            init(
                id: UUID,
                continuation: CheckedContinuation<UUID, Error>,
                cancellation: LocalAPICancellationToken
            ) {
                self.id = id
                self.continuation = continuation
                self.cancellation = cancellation
            }
        }

        private let lock = NSLock()
        private var owner: Owner = .idle
        private var activeAPICancellation: LocalAPICancellationToken?
        private var waiters: [Waiter] = []
        private var ownerKindObserver: (@Sendable (OwnerKind) -> Void)?

        init() {}

        var ownerKind: OwnerKind {
            lock.withLock { owner.kind }
        }

        var isAPIActive: Bool {
            lock.withLock {
                if case .api = owner { return true }
                return false
            }
        }

        var isAppActive: Bool {
            lock.withLock {
                if case .app = owner { return true }
                return false
            }
        }

        var isBusy: Bool {
            lock.withLock { owner != .idle }
        }

        var queuedAPICount: Int {
            lock.withLock { waiters.count }
        }

        func setOwnerKindObserver(_ observer: (@Sendable (OwnerKind) -> Void)?) {
            lock.withLock { ownerKindObserver = observer }
        }

        /// Synchronously claim exclusive ownership for an interactive App chat turn.
        /// Returns a release token on success, or `nil` if another run is active.
        func tryAcquireForApp() -> UUID? {
            let token = UUID()
            let observer: (@Sendable (OwnerKind) -> Void)? = lock.withLock {
                guard owner == .idle else { return nil }
                owner = .app(token)
                activeAPICancellation = nil
                return ownerKindObserver
            }
            guard isAppOwned(token) else { return nil }
            observer?(.app)
            return token
        }

        /// Release App chat ownership and hand off directly to the next queued
        /// API waiter in FIFO order if one is waiting.
        func releaseForApp(_ token: UUID) {
            let outcome: (
                resumed: [(Waiter, Result<UUID, Error>)],
                observer: (@Sendable (OwnerKind) -> Void)?,
                newKind: OwnerKind?
            ) = lock.withLock {
                guard owner == .app(token) else { return ([], nil, nil) }
                return handOffLocked()
            }
            finishTransitions(outcome)
        }

        /// Cancel the currently executing API request (if any) without stopping
        /// the HTTP listener.
        func cancelActiveAPIRun() {
            let token = lock.withLock { activeAPICancellation }
            token?.cancel()
        }

        // MARK: ExternalRunArbiter

        func acquire(cancellation: LocalAPICancellationToken) async throws
            -> @Sendable () async -> Void
        {
            if cancellation.isCancelled {
                throw CancellationError()
            }

            let id = try await withCheckedThrowingContinuation {
                (continuation: CheckedContinuation<UUID, Error>) in
                let waiterID = UUID()
                let immediateObserver: (@Sendable (OwnerKind) -> Void)?
                let acquiredImmediately: Bool

                lock.lock()
                if owner == .idle {
                    owner = .api(waiterID)
                    activeAPICancellation = cancellation
                    immediateObserver = ownerKindObserver
                    acquiredImmediately = true
                    lock.unlock()
                } else {
                    let waiter = Waiter(
                        id: waiterID,
                        continuation: continuation,
                        cancellation: cancellation)
                    waiters.append(waiter)
                    immediateObserver = nil
                    acquiredImmediately = false
                    lock.unlock()

                    // Register cancellation outside `lock` so an already-cancelled
                    // token cannot re-enter `lock` synchronously and deadlock.
                    let handlerID = cancellation.onCancel { [weak self] in
                        self?.evictWaiter(id: waiterID)
                    }
                    let shouldRemoveImmediately: Bool = lock.withLock {
                        if let stillWaiting = waiters.first(where: { $0.id == waiterID }) {
                            stillWaiting.cancelHandlerID = handlerID
                            return false
                        }
                        return true
                    }
                    if shouldRemoveImmediately {
                        cancellation.removeCancelHandler(handlerID)
                    }
                }

                if acquiredImmediately {
                    immediateObserver?(.api)
                    continuation.resume(returning: waiterID)
                }
            }

            if cancellation.isCancelled {
                releaseForAPI(id)
                throw CancellationError()
            }

            return { [weak self] in
                self?.releaseForAPI(id)
            }
        }

        // MARK: Private helpers

        private func isAppOwned(_ token: UUID) -> Bool {
            lock.withLock { owner == .app(token) }
        }

        private func releaseForAPI(_ id: UUID) {
            let outcome: (
                resumed: [(Waiter, Result<UUID, Error>)],
                observer: (@Sendable (OwnerKind) -> Void)?,
                newKind: OwnerKind?
            ) = lock.withLock {
                guard owner == .api(id) else { return ([], nil, nil) }
                activeAPICancellation = nil
                return handOffLocked()
            }
            finishTransitions(outcome)
        }

        private func evictWaiter(id: UUID) {
            let evicted: (Waiter, UUID?)? = lock.withLock {
                guard let index = waiters.firstIndex(where: { $0.id == id }) else {
                    return nil
                }
                let waiter = waiters.remove(at: index)
                let handlerID = waiter.cancelHandlerID
                waiter.cancelHandlerID = nil
                return (waiter, handlerID)
            }
            guard let (waiter, handlerID) = evicted else { return }
            if let handlerID {
                waiter.cancellation.removeCancelHandler(handlerID)
            }
            waiter.continuation.resume(throwing: CancellationError())
        }

        /// Must be called with `lock` held.
        private func handOffLocked() -> (
            resumed: [(Waiter, Result<UUID, Error>)],
            observer: (@Sendable (OwnerKind) -> Void)?,
            newKind: OwnerKind?
        ) {
            var resumed: [(Waiter, Result<UUID, Error>)] = []
            while !waiters.isEmpty {
                let next = waiters.removeFirst()
                if next.cancellation.isCancelled {
                    resumed.append((next, .failure(CancellationError())))
                    continue
                }
                owner = .api(next.id)
                activeAPICancellation = next.cancellation
                resumed.append((next, .success(next.id)))
                return (resumed, ownerKindObserver, .api)
            }
            owner = .idle
            activeAPICancellation = nil
            return (resumed, ownerKindObserver, .some(.idle))
        }

        private func finishTransitions(
            _ outcome: (
                resumed: [(Waiter, Result<UUID, Error>)],
                observer: (@Sendable (OwnerKind) -> Void)?,
                newKind: OwnerKind?
            )
        ) {
            for (waiter, result) in outcome.resumed {
                if let handlerID = waiter.cancelHandlerID {
                    waiter.cancellation.removeCancelHandler(handlerID)
                }
                waiter.continuation.resume(with: result)
            }
            if let newKind = outcome.newKind {
                outcome.observer?(newKind)
            }
        }
    }

    // MARK: - Keychain access key storage

    /// Abstraction for storing the local server's optional Bearer access key
    /// outside `UserDefaults`. Production uses macOS Keychain; tests and review
    /// launches inject ``InMemoryLocalAPIServerKeyStore``.
    protocol LocalAPIServerKeyStore: Sendable {
        func loadKey() -> String?
        func saveKey(_ key: String) throws
        func deleteKey() throws
    }

    enum LocalAPIServerKeyStoreError: Error, Equatable, Sendable {
        case keychainStatus(OSStatus)
    }

    /// Stores the Bearer access key as a macOS login Keychain generic password.
    /// Never writes the key to `UserDefaults` and never logs its value.
    struct KeychainLocalAPIServerKeyStore: LocalAPIServerKeyStore {
        let service: String
        let account: String

        init(
            service: String =
                (Bundle.main.bundleIdentifier ?? "wang.wangdongdong.minirun")
                + ".local-api-server",
            account: String = "bearer-access-key"
        ) {
            self.service = service
            self.account = account
        }

        func loadKey() -> String? {
            let query: [CFString: Any] = [
                kSecClass: kSecClassGenericPassword,
                kSecAttrService: service,
                kSecAttrAccount: account,
                kSecReturnData: true,
                kSecMatchLimit: kSecMatchLimitOne,
            ]
            var result: AnyObject?
            let status = SecItemCopyMatching(query as CFDictionary, &result)
            guard status == errSecSuccess, let data = result as? Data else {
                return nil
            }
            return String(data: data, encoding: .utf8)
        }

        func saveKey(_ key: String) throws {
            let encoded = Data(key.utf8)
            let baseQuery: [CFString: Any] = [
                kSecClass: kSecClassGenericPassword,
                kSecAttrService: service,
                kSecAttrAccount: account,
            ]
            let attributesToUpdate: [CFString: Any] = [
                kSecValueData: encoded
            ]
            let updateStatus = SecItemUpdate(
                baseQuery as CFDictionary,
                attributesToUpdate as CFDictionary)
            if updateStatus == errSecSuccess {
                return
            }
            if updateStatus == errSecItemNotFound {
                var addQuery = baseQuery
                addQuery[kSecValueData] = encoded
                addQuery[kSecAttrAccessible] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
                let addStatus = SecItemAdd(addQuery as CFDictionary, nil)
                guard addStatus == errSecSuccess else {
                    throw LocalAPIServerKeyStoreError.keychainStatus(addStatus)
                }
                return
            }
            throw LocalAPIServerKeyStoreError.keychainStatus(updateStatus)
        }

        func deleteKey() throws {
            let query: [CFString: Any] = [
                kSecClass: kSecClassGenericPassword,
                kSecAttrService: service,
                kSecAttrAccount: account,
            ]
            let status = SecItemDelete(query as CFDictionary)
            guard status == errSecSuccess || status == errSecItemNotFound else {
                throw LocalAPIServerKeyStoreError.keychainStatus(status)
            }
        }
    }

    /// Ephemeral process-local store for tests and review launches.
    final class InMemoryLocalAPIServerKeyStore: LocalAPIServerKeyStore, @unchecked Sendable {
        private let lock = NSLock()
        private var stored: String?

        init(initialKey: String? = nil) {
            self.stored = initialKey
        }

        func loadKey() -> String? {
            lock.withLock { stored }
        }

        func saveKey(_ key: String) throws {
            lock.withLock { stored = key }
        }

        func deleteKey() throws {
            lock.withLock { stored = nil }
        }
    }

    /// Cryptographically random Bearer access key generator (32 bytes, URL-safe base64).
    enum LocalAPIServerKeyGenerator {
        static func generate() -> String {
            var bytes = [UInt8](repeating: 0, count: 32)
            let status = SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes)
            if status == errSecSuccess {
                return Data(bytes)
                    .base64EncodedString()
                    .replacingOccurrences(of: "+", with: "-")
                    .replacingOccurrences(of: "/", with: "_")
                    .replacingOccurrences(of: "=", with: "")
            }
            return UUID().uuidString.replacingOccurrences(of: "-", with: "")
                + UUID().uuidString.replacingOccurrences(of: "-", with: "")
        }
    }

    // MARK: - Persisted settings

    enum LocalAPIServerDefaults {
        static let enabledKey = "minirun.localServer.enabled"
        static let portKey = "minirun.localServer.port"
        static let allowLocalNetworkKey = "minirun.localServer.allowLocalNetwork"
        static let requireAccessKeyKey = "minirun.localServer.requireAccessKey"

        static let defaultPort: UInt16 = 11435
        static let userPortRange: ClosedRange<Int> = 1024...65535
    }

    // MARK: - Local network interface discovery

    enum LocalNetworkInterfaceResolver {
        /// Preferred local IPv4 address for display when local-network binding
        /// (`0.0.0.0`) is enabled. Prefers `en0`, then other `en*` interfaces,
        /// excluding loopback and link-local addresses.
        static func preferredLANIPv4Address() -> String? {
            var addresses: UnsafeMutablePointer<ifaddrs>?
            guard getifaddrs(&addresses) == 0, let first = addresses else {
                return nil
            }
            defer { freeifaddrs(addresses) }

            var candidates: [(name: String, ip: String)] = []
            var pointer: UnsafeMutablePointer<ifaddrs>? = first
            while let current = pointer {
                let flags = Int32(current.pointee.ifa_flags)
                let isUp = (flags & IFF_UP) != 0
                let isLoopback = (flags & IFF_LOOPBACK) != 0
                if isUp, !isLoopback, let addr = current.pointee.ifa_addr,
                    addr.pointee.sa_family == UInt8(AF_INET)
                {
                    var hostBuffer = [CChar](repeating: 0, count: Int(NI_MAXHOST))
                    let result = getnameinfo(
                        addr,
                        socklen_t(addr.pointee.sa_len),
                        &hostBuffer,
                        socklen_t(hostBuffer.count),
                        nil,
                        0,
                        NI_NUMERICHOST)
                    if result == 0 {
                        let ip = String(cString: hostBuffer)
                        if !ip.hasPrefix("169.254."), ip != "127.0.0.1" {
                            let name = String(cString: current.pointee.ifa_name)
                            candidates.append((name: name, ip: ip))
                        }
                    }
                }
                pointer = current.pointee.ifa_next
            }
            if let en0 = candidates.first(where: { $0.name == "en0" }) {
                return en0.ip
            }
            if let en = candidates.first(where: { $0.name.hasPrefix("en") }) {
                return en.ip
            }
            return candidates.first?.ip
        }
    }

    // MARK: - Controller

    /// Owns the macOS local OpenAI-compatible HTTP server lifecycle, settings,
    /// Keychain Bearer key, and model registry synchronization.
    ///
    /// In review builds (`!persistsDefaults`), runs completely inert: never binds
    /// a socket, never reads or writes `UserDefaults`, and never touches Keychain.
    @MainActor
    @Observable
    final class LocalAPIServerController {
        enum State: Equatable {
            case stopped
            case starting
            case running(port: UInt16)
            case portInUse(port: UInt16)
            case unavailable(diagnostic: String)

            var isRunning: Bool {
                switch self {
                case .starting, .running:
                    return true
                case .stopped, .portInUse, .unavailable:
                    return false
                }
            }
        }

        let isReviewMode: Bool
        private(set) var isEnabled: Bool
        private(set) var port: UInt16
        private(set) var allowLocalNetwork: Bool
        private(set) var requireAccessKey: Bool
        private(set) var accessKey: String
        private(set) var state: State = .stopped
        private(set) var isGenerating: Bool = false
        private(set) var registeredModelIDs: [String] = []

        @ObservationIgnored private let userDefaults: UserDefaults
        @ObservationIgnored private let persistsDefaults: Bool
        @ObservationIgnored private let keyStore: any LocalAPIServerKeyStore
        @ObservationIgnored let arbiter: SingleRunArbiter
        @ObservationIgnored private let coordinator: OpenAIRunnerCoordinator?
        @ObservationIgnored private let backend: any LocalAPIBackend
        @ObservationIgnored private var server: LocalAPIServer?
        @ObservationIgnored private var lifecycleTask: Task<Void, Never>?
        @ObservationIgnored private var lifecycleGeneration: UInt64 = 0
        @ObservationIgnored private var pendingHeldModelReleaseAfterStop = false

        @ObservationIgnored var modelProvider: (() -> [OpenAIRegisteredModel])?
        @ObservationIgnored var onLifecycleChanged: (() -> Void)?
        @ObservationIgnored var releaseHeldModels: @MainActor () -> Void = {
            ActiveHeldModelStore.releaseAll()
        }

        init(
            userDefaults: UserDefaults = .standard,
            persistsDefaults: Bool = true,
            arbiter: SingleRunArbiter = SingleRunArbiter(),
            keyStore: (any LocalAPIServerKeyStore)? = nil,
            backend: (any LocalAPIBackend)? = nil
        ) {
            self.userDefaults = userDefaults
            self.persistsDefaults = persistsDefaults
            self.isReviewMode = !persistsDefaults
            self.arbiter = arbiter
            if let keyStore {
                self.keyStore = keyStore
            } else if persistsDefaults
                && !MinirunProcessContext.isUnitTestHost(
                    environment: ProcessInfo.processInfo.environment)
            {
                self.keyStore = KeychainLocalAPIServerKeyStore()
            } else {
                self.keyStore = InMemoryLocalAPIServerKeyStore()
            }

            if let backend {
                self.coordinator = backend as? OpenAIRunnerCoordinator
                self.backend = backend
            } else {
                let created = OpenAIRunnerCoordinator(models: [])
                self.coordinator = created
                self.backend = created
            }

            if persistsDefaults {
                self.isEnabled = userDefaults.bool(forKey: LocalAPIServerDefaults.enabledKey)
                let storedPort = userDefaults.integer(forKey: LocalAPIServerDefaults.portKey)
                if LocalAPIServerDefaults.userPortRange.contains(storedPort) {
                    self.port = UInt16(storedPort)
                } else {
                    self.port = LocalAPIServerDefaults.defaultPort
                }
                self.allowLocalNetwork = userDefaults.bool(
                    forKey: LocalAPIServerDefaults.allowLocalNetworkKey)
                self.requireAccessKey = userDefaults.bool(
                    forKey: LocalAPIServerDefaults.requireAccessKeyKey)
                self.accessKey = self.keyStore.loadKey() ?? ""
            } else {
                self.isEnabled = false
                self.port = LocalAPIServerDefaults.defaultPort
                self.allowLocalNetwork = false
                self.requireAccessKey = false
                self.accessKey = ""
            }

            self.arbiter.setOwnerKindObserver { [weak self] _ in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    let wasGenerating = self.isGenerating
                    let apiActive = self.arbiter.isAPIActive
                    if wasGenerating != apiActive {
                        self.isGenerating = apiActive
                        self.onLifecycleChanged?()
                    }
                    if (wasGenerating || self.pendingHeldModelReleaseAfterStop),
                        !apiActive, !self.isRunning, !self.arbiter.isAppActive,
                        !self.arbiter.isAPIActive
                    {
                        self.pendingHeldModelReleaseAfterStop = false
                        self.releaseHeldModels()
                    }
                }
            }
        }

        var isRunning: Bool { state.isRunning }

        var boundPort: UInt16? {
            if case .running(let bound) = state { return bound }
            return nil
        }

        var activePort: UInt16 {
            boundPort ?? port
        }

        var bindHost: String {
            allowLocalNetwork ? "0.0.0.0" : "127.0.0.1"
        }

        var displayHost: String {
            guard allowLocalNetwork else { return "127.0.0.1" }
            return LocalNetworkInterfaceResolver.preferredLANIPv4Address() ?? "0.0.0.0"
        }

        var endpointAddress: String {
            "http://\(displayHost):\(activePort)/v1"
        }

        // MARK: Controls

        func setEnabled(_ enabled: Bool) {
            guard isEnabled != enabled || (enabled && !isRunning) || (!enabled && isRunning)
            else { return }
            isEnabled = enabled
            if persistsDefaults {
                userDefaults.set(enabled, forKey: LocalAPIServerDefaults.enabledKey)
            }
            if isReviewMode {
                state = .stopped
                return
            }
            scheduleLifecycleTransition(shouldRun: enabled)
        }

        func startIfEnabled() {
            guard isEnabled, !isReviewMode else { return }
            scheduleLifecycleTransition(shouldRun: true)
        }

        func setPort(_ newPort: UInt16) {
            guard newPort == 0 || LocalAPIServerDefaults.userPortRange.contains(Int(newPort))
            else { return }
            guard port != newPort else { return }
            port = newPort
            if persistsDefaults, newPort != 0 {
                userDefaults.set(Int(newPort), forKey: LocalAPIServerDefaults.portKey)
            }
            if isEnabled, !isReviewMode {
                scheduleLifecycleTransition(shouldRun: true)
            }
        }

        func setAllowLocalNetwork(_ allow: Bool) {
            let changed = allowLocalNetwork != allow
            allowLocalNetwork = allow
            if persistsDefaults {
                userDefaults.set(allow, forKey: LocalAPIServerDefaults.allowLocalNetworkKey)
            }
            if allow {
                // Enabling LAN access automatically turns on Bearer auth and
                // generates a random key if none exists yet.
                if !requireAccessKey {
                    requireAccessKey = true
                    if persistsDefaults {
                        userDefaults.set(true, forKey: LocalAPIServerDefaults.requireAccessKeyKey)
                    }
                }
                ensureAccessKeyExists()
            }
            if changed, isEnabled, !isReviewMode {
                scheduleLifecycleTransition(shouldRun: true)
            }
        }

        func setRequireAccessKey(_ require: Bool) {
            let changed = requireAccessKey != require
            requireAccessKey = require
            if persistsDefaults {
                userDefaults.set(require, forKey: LocalAPIServerDefaults.requireAccessKeyKey)
            }
            if require {
                ensureAccessKeyExists()
            }
            if changed, isEnabled, !isReviewMode {
                scheduleLifecycleTransition(shouldRun: true)
            }
        }

        func setAccessKey(_ rawKey: String) {
            let trimmed = rawKey.trimmingCharacters(in: .whitespacesAndNewlines)
            guard accessKey != trimmed else { return }
            accessKey = trimmed
            if !isReviewMode {
                if trimmed.isEmpty {
                    try? keyStore.deleteKey()
                } else {
                    try? keyStore.saveKey(trimmed)
                }
            }
            if isEnabled, requireAccessKey, !isReviewMode {
                scheduleLifecycleTransition(shouldRun: true)
            }
        }

        @discardableResult
        func regenerateAccessKey() -> String {
            let generated = LocalAPIServerKeyGenerator.generate()
            accessKey = generated
            if !isReviewMode {
                try? keyStore.saveKey(generated)
            }
            if isEnabled, requireAccessKey, !isReviewMode {
                scheduleLifecycleTransition(shouldRun: true)
            }
            return generated
        }

        func cancelActiveRequest() {
            arbiter.cancelActiveAPIRun()
        }

        /// Synchronize the verified model registry exposed on `/v1/models`.
        /// Resolves security-scoped grants only while the server is active.
        func syncModels() {
            guard isRunning, !isReviewMode else { return }
            guard let models = modelProvider?() else { return }
            coordinator?.updateModels(models)
            registeredModelIDs = models.map(\.id)
        }

        // MARK: Direct async lifecycle (also used by unit tests)

        @discardableResult
        func start() async -> UInt16? {
            lifecycleTask?.cancel()
            lifecycleTask = nil
            lifecycleGeneration &+= 1
            let generation = lifecycleGeneration
            return await performStart(generation: generation)
        }

        func stop() async {
            lifecycleTask?.cancel()
            lifecycleTask = nil
            lifecycleGeneration &+= 1
            let generation = lifecycleGeneration
            await performStop(generation: generation)
        }

        private func performStart(generation: UInt64) async -> UInt16? {
            guard generation == lifecycleGeneration else { return nil }
            guard !isReviewMode else {
                state = .stopped
                return nil
            }
            pendingHeldModelReleaseAfterStop = false

            await stopCurrentServerInternal(clearHeldModels: false, generation: generation)
            guard generation == lifecycleGeneration else { return nil }

            if requireAccessKey {
                ensureAccessKeyExists()
            }

            state = .starting
            onLifecycleChanged?()
            syncModels()

            let effectiveToken: String? =
                requireAccessKey && !accessKey.isEmpty ? accessKey : nil
            let configuration = LocalAPIServerConfiguration(
                host: bindHost,
                port: port,
                bearerToken: effectiveToken)
            let created = LocalAPIServer(
                configuration: configuration,
                backend: backend,
                externalArbiter: arbiter)
            server = created

            do {
                let bound = try await created.start()
                guard generation == lifecycleGeneration else {
                    await created.stop()
                    return nil
                }
                state = .running(port: bound)
                syncModels()
                onLifecycleChanged?()
                return bound
            } catch {
                guard generation == lifecycleGeneration else {
                    await created.stop()
                    return nil
                }
                if server === created {
                    server = nil
                }
                coordinator?.updateModels([])
                registeredModelIDs = []
                state = Self.classifyStartFailure(error, requestedPort: port)
                onLifecycleChanged?()
                return nil
            }
        }

        private func performStop(generation: UInt64) async {
            guard generation == lifecycleGeneration else { return }
            await stopCurrentServerInternal(clearHeldModels: true, generation: generation)
            guard generation == lifecycleGeneration else { return }
            state = .stopped
            onLifecycleChanged?()
        }

        /// Best-effort teardown on `NSApplication.willTerminateNotification`.
        func stopForTermination() {
            lifecycleTask?.cancel()
            lifecycleTask = nil
            lifecycleGeneration &+= 1
            arbiter.cancelActiveAPIRun()
            let active = server
            server = nil
            coordinator?.updateModels([])
            registeredModelIDs = []
            state = .stopped
            onLifecycleChanged?()
            if let active {
                Task.detached {
                    await active.stop()
                    ActiveHeldModelStore.releaseAll()
                }
            } else {
                ActiveHeldModelStore.releaseAll()
            }
        }

        // MARK: Helpers

        private func ensureAccessKeyExists() {
            guard accessKey.isEmpty else { return }
            if !isReviewMode, let stored = keyStore.loadKey(), !stored.isEmpty {
                accessKey = stored
                return
            }
            let generated = LocalAPIServerKeyGenerator.generate()
            accessKey = generated
            if !isReviewMode {
                try? keyStore.saveKey(generated)
            }
        }

        private func scheduleLifecycleTransition(shouldRun: Bool) {
            lifecycleTask?.cancel()
            lifecycleGeneration &+= 1
            let generation = lifecycleGeneration
            lifecycleTask = Task { @MainActor [weak self] in
                guard let self, !Task.isCancelled, generation == self.lifecycleGeneration else {
                    return
                }
                if shouldRun {
                    _ = await self.performStart(generation: generation)
                } else {
                    await self.performStop(generation: generation)
                }
            }
        }

        private func stopCurrentServerInternal(
            clearHeldModels: Bool, generation: UInt64
        ) async {
            let active = server
            server = nil
            await active?.stop()
            guard generation == lifecycleGeneration else { return }
            coordinator?.updateModels([])
            registeredModelIDs = []
            if clearHeldModels {
                if !arbiter.isAppActive, !arbiter.isAPIActive {
                    pendingHeldModelReleaseAfterStop = false
                    releaseHeldModels()
                } else if arbiter.isAPIActive {
                    pendingHeldModelReleaseAfterStop = true
                }
            }
        }

        private static func classifyStartFailure(_ error: Error, requestedPort: UInt16) -> State {
            let diagnostic = String(describing: error)
            let lowered = diagnostic.lowercased()
            if lowered.contains("address already in use")
                || lowered.contains("eaddrinuse")
                || lowered.contains("rawvalue: 48")
            {
                return .portInUse(port: requestedPort)
            }
            return .unavailable(diagnostic: diagnostic)
        }
    }

    // MARK: - Interface copy (DESIGN.md §2)

    enum LocalServerCopy {
        static let sectionTitle = "Local Server"
        static let runToggle = "Run local server"
        static let status = "Status"
        static let running = "Running"
        static let starting = "Starting…"
        static let stopped = "Stopped"
        static let portInUse = "Port in use"
        static let unavailable = "Unavailable"
        static let port = "Port"
        static let address = "Address"
        static let copy = "Copy"
        static let copyDetails = "Copy Details"
        static let serverOptions = "Server Options"
        static let allowLocalNetwork = "Allow local network"
        static let requireAccessKey = "Require access key"
        static let accessKey = "Access key"
        static let generate = "Generate"
    }
#endif
