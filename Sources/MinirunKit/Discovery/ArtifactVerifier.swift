import Darwin
import Foundation

/// How much of an artifact to digest, and what the operator asked for.
public enum ArtifactVerificationRequest: Sendable, Equatable {
    /// Digest a bounded sample. Payloads are considered largest-first, but an
    /// oversized entry is skipped so the sum never exceeds the byte budget.
    /// Catches the failure that actually happens — a truncated or
    /// half-written tile — for the price of a few gigabytes of reading rather
    /// than the price of the whole artifact.
    case spotCheck(maximumBytes: UInt64 = 2 << 30)
    /// Digest every published file, including manifests and root metadata. On
    /// K3 this reads about 1.56 TB. Never started
    /// except by an explicit act.
    case full

    var resultingState: ArtifactVerification {
        switch self {
        case .spotCheck: return .spotChecked
        case .full: return .fullyVerified
        }
    }

    /// Which checkpoint slot this request's progress belongs to.
    public var kind: ArtifactVerificationRequestKind {
        switch self {
        case .spotCheck: return .spotCheck
        case .full: return .full
        }
    }
}

/// Whether a pass may spend the progress an interrupted pass recorded.
///
/// The default resumes, because the reason a checkpoint exists is that a
/// 1.56 TB pass is half an hour of reading and a phone will suspend the app
/// long before it ends. `fromScratch` is the operator saying "read it all
/// again", and it discards the checkpoint before the first descriptor opens.
public enum ArtifactVerificationResumption: Sendable, Equatable {
    case resumeIfPossible
    case fromScratch
}

/// Progress of a verification pass, so a 1.5 TB check is not a spinner.
public struct ArtifactVerificationProgress: Sendable, Equatable {
    public let filesChecked: Int
    public let filesToCheck: Int
    public let bytesChecked: UInt64
    public let bytesToCheck: UInt64
    public let currentPath: String

    public init(
        filesChecked: Int, filesToCheck: Int, bytesChecked: UInt64, bytesToCheck: UInt64,
        currentPath: String
    ) {
        self.filesChecked = filesChecked
        self.filesToCheck = filesToCheck
        self.bytesChecked = bytesChecked
        self.bytesToCheck = bytesToCheck
        self.currentPath = currentPath
    }

    public var fraction: Double {
        bytesToCheck == 0 ? 1 : min(1, Double(bytesChecked) / Double(bytesToCheck))
    }
}

public enum ArtifactVerificationError: Error, Equatable, CustomStringConvertible {
    /// The artifact's `index.json` named nothing this build recognises, so
    /// there is no repository to get a digest table from.
    case unidentifiedArtifact(rootPath: String)
    /// The model is built locally and has no published tree to check against.
    case noPublishedDigests(ModelID)
    /// Untrusted repository sizes could not be represented without wrapping.
    case arithmeticOverflow(context: String)
    /// The tree cannot be the complete tree promised by the descriptor.
    case publishedTreeMismatch(model: ModelID, reason: String)
    case emptyPublishedTree
    /// No positive-size payload fits within the requested hard ceiling.
    case budgetTooSmall(maximumBytes: UInt64)
    /// One verifier serialises passes so detached hashes never overlap.
    case verificationAlreadyInProgress
    /// Durable dev/inode evidence is unsafe on a volume without persistent IDs.
    case persistentFileIDsUnavailable(path: String)
    /// The object checked before hashing was not the object present afterwards.
    case filesystemChanged(path: String, reason: String)
    /// The verifier could not establish filesystem authority for the object.
    case filesystemUnavailable(path: String, reason: String)
    case cancelled

    public var description: String {
        switch self {
        case .unidentifiedArtifact(let path):
            return
                "'\(path)' does not name a model this build knows, so there is no digest table to check it against"
        case .noPublishedDigests(let model):
            return "\(model) is built locally; no published digests exist to check these bytes against"
        case .arithmeticOverflow(let context):
            return "verification refused because \(context) exceeds UInt64"
        case .publishedTreeMismatch(let model, let reason):
            return "verification refused because the published tree for \(model) is incomplete: \(reason)"
        case .emptyPublishedTree:
            return "verification refused because the published tree or its payload set is empty"
        case .budgetTooSmall(let maximumBytes):
            return "verification refused because no positive-size payload fits the \(maximumBytes)-byte budget"
        case .verificationAlreadyInProgress:
            return "verification refused because this verifier is already running a pass"
        case .persistentFileIDsUnavailable(let path):
            return "verification refused because the volume containing '\(path)' does not report persistent file identifiers"
        case .filesystemChanged(let path, let reason):
            return "verification refused because '\(path)' changed: \(reason)"
        case .filesystemUnavailable(let path, let reason):
            return "verification could not establish the identity of '\(path)': \(reason)"
        case .cancelled:
            return "cancelled"
        }
    }

    /// Whether this failure came from a removable drive disappearing or an
    /// underlying storage I/O disconnect (`ENXIO`, `EIO`, `ENODEV`, `ESTALE`)
    /// rather than damaged bytes or links inside the folder.
    public var isDriveDisconnect: Bool {
        guard case .filesystemUnavailable(_, let reason) = self else { return false }
        let disconnectStrings = [ENXIO, EIO, ENODEV, ESTALE].map {
            String(cString: strerror($0)).lowercased()
        }
        let lowered = reason.lowercased()
        return disconnectStrings.contains { !$0.isEmpty && lowered.contains($0) }
    }
}

/// A test seam at the same cancellation checkpoint the streaming digester
/// polls between chunks. It is internal, absent in production construction,
/// and exists so mutation/cancellation tests do not depend on scheduler luck.
struct ArtifactVerifierHooks: Sendable {
    var digestCheckpoint: @Sendable (String) -> Void
    var digestStarted: @Sendable (String) -> Void
    var digestFinished: @Sendable (String) -> Void
    var digestOverride: (@Sendable (Int32, RepoFile) throws -> FileDigest)?
    var volumeSupportsPersistentIDs: @Sendable (URL) throws -> Bool?
    var descriptorSupportsPersistentIDs: @Sendable (Int32, String) throws -> Bool?
    var descriptorPersistentVolumeIdentity:
        @Sendable (Int32, String) throws -> ArtifactPersistentVolumeIdentity?

    init(
        digestCheckpoint: @escaping @Sendable (String) -> Void = { _ in },
        digestStarted: @escaping @Sendable (String) -> Void = { _ in },
        digestFinished: @escaping @Sendable (String) -> Void = { _ in },
        digestOverride: (@Sendable (Int32, RepoFile) throws -> FileDigest)? = nil,
        volumeSupportsPersistentIDs: @escaping @Sendable (URL) throws -> Bool? = {
            try ArtifactFilesystemEvidence.persistentIDCapability(at: $0)
        },
        descriptorSupportsPersistentIDs:
            @escaping @Sendable (Int32, String) throws -> Bool? = {
                try ArtifactFilesystemEvidence.persistentIDCapability(of: $0, path: $1)
            },
        descriptorPersistentVolumeIdentity:
            @escaping @Sendable (Int32, String) throws
                -> ArtifactPersistentVolumeIdentity? = {
                    try ArtifactFilesystemEvidence.persistentVolumeIdentity(
                        of: $0, path: $1)
        }
    ) {
        self.digestCheckpoint = digestCheckpoint
        self.digestStarted = digestStarted
        self.digestFinished = digestFinished
        self.digestOverride = digestOverride
        self.volumeSupportsPersistentIDs = volumeSupportsPersistentIDs
        self.descriptorSupportsPersistentIDs = descriptorSupportsPersistentIDs
        self.descriptorPersistentVolumeIdentity = descriptorPersistentVolumeIdentity
    }

    static let none = ArtifactVerifierHooks()
}

struct ArtifactPublishedTreeTotals: Sendable, Equatable {
    let fileCount: Int
    let payloadFileCount: Int
    let metadataFileCount: Int
    let bytes: UInt64
    let payloadBytes: UInt64
    let metadataBytes: UInt64
}

private actor ArtifactVerificationPassCoordinator {
    static let shared = ArtifactVerificationPassCoordinator()

    private var rootsInProgress = Set<String>()

    func claim(_ root: String) -> Bool {
        rootsInProgress.insert(root).inserted
    }

    func release(_ root: String) {
        rootsInProgress.remove(root)
    }
}

/// Digests an artifact on disk against the digests its repository publishes.
///
/// The digest table is the repository tree and not the artifact's own
/// `index.json`, for the reason `HuggingFaceTreeClient` already states: no
/// published `index.json` carries a complete per-file digest table, and the
/// tree is the only thing that does. That makes a verification a networked act
/// — which is fine, because it is an act somebody asked for, unlike a scan.
///
/// Nothing here is ever called by ``ArtifactLocator``. That separation is the
/// whole point: a screen appearing must not start a terabyte of hashing.
public actor ArtifactVerifier {
    private let tree: HuggingFaceTreeClient
    private let catalog: ModelCatalogSnapshot
    private let ledger: any ArtifactVerificationLedger
    private let checkpoints: (any ArtifactVerificationCheckpointStore)?
    private let hooks: ArtifactVerifierHooks
    private var verificationInProgress = false

    public init(
        tree: HuggingFaceTreeClient, catalog: ModelCatalogSnapshot,
        ledger: any ArtifactVerificationLedger,
        checkpoints: (any ArtifactVerificationCheckpointStore)? = nil
    ) {
        self.tree = tree
        self.catalog = catalog
        self.ledger = ledger
        self.checkpoints = checkpoints
        self.hooks = .none
    }

    init(
        tree: HuggingFaceTreeClient, catalog: ModelCatalogSnapshot,
        ledger: any ArtifactVerificationLedger,
        checkpoints: (any ArtifactVerificationCheckpointStore)? = nil,
        hooks: ArtifactVerifierHooks
    ) {
        self.tree = tree
        self.catalog = catalog
        self.ledger = ledger
        self.checkpoints = checkpoints
        self.hooks = hooks
    }

    /// Check an artifact and record the result.
    ///
    /// The report's `job` is a fresh id that names *this check*. It is not a
    /// download job: these bytes may never have been fetched by this app at
    /// all, which is exactly the case discovery exists to handle.
    @discardableResult
    public func verify(
        _ artifact: DiscoveredArtifact,
        _ request: ArtifactVerificationRequest,
        resumption: ArtifactVerificationResumption = .resumeIfPossible,
        onProgress: (@Sendable (ArtifactVerificationProgress) -> Void)? = nil
    ) async throws -> VerificationReport {
        try await verify(
            artifact, request, rootedAt: nil, resumption: resumption,
            onProgress: onProgress)
    }

    /// Check an artifact using an already-open root capability.
    ///
    /// This is the path for a scan result beneath a security-scoped storage
    /// location. Every payload is opened relative to the capability's final
    /// artifact fd; the URL is retained only for display and ledger identity.
    @discardableResult
    public func verify(
        _ artifact: DiscoveredArtifact,
        _ request: ArtifactVerificationRequest,
        rootedAt authority: ArtifactVerificationRoot,
        resumption: ArtifactVerificationResumption = .resumeIfPossible,
        onProgress: (@Sendable (ArtifactVerificationProgress) -> Void)? = nil
    ) async throws -> VerificationReport {
        try await verify(
            artifact, request, rootedAt: Optional(authority), resumption: resumption,
            onProgress: onProgress)
    }

    private func verify(
        _ artifact: DiscoveredArtifact,
        _ request: ArtifactVerificationRequest,
        rootedAt authority: ArtifactVerificationRoot?,
        resumption: ArtifactVerificationResumption,
        onProgress: (@Sendable (ArtifactVerificationProgress) -> Void)?
    ) async throws -> VerificationReport {
        guard !verificationInProgress else {
            throw ArtifactVerificationError.verificationAlreadyInProgress
        }
        verificationInProgress = true
        defer { verificationInProgress = false }
        let coordinationRoot = authority?.rootURL.path
            ?? artifact.url.standardizedFileURL.path
        guard await ArtifactVerificationPassCoordinator.shared.claim(coordinationRoot) else {
            throw ArtifactVerificationError.verificationAlreadyInProgress
        }
        do {
            let report = try await verifyPass(
                artifact, request, rootedAt: authority, resumption: resumption,
                onProgress: onProgress)
            await ArtifactVerificationPassCoordinator.shared.release(coordinationRoot)
            return report
        } catch is CancellationError {
            await ArtifactVerificationPassCoordinator.shared.release(coordinationRoot)
            throw ArtifactVerificationError.cancelled
        } catch {
            await ArtifactVerificationPassCoordinator.shared.release(coordinationRoot)
            throw error
        }
    }

    private func verifyPass(
        _ artifact: DiscoveredArtifact,
        _ request: ArtifactVerificationRequest,
        rootedAt authority: ArtifactVerificationRoot?,
        resumption: ArtifactVerificationResumption,
        onProgress: (@Sendable (ArtifactVerificationProgress) -> Void)?
    ) async throws -> VerificationReport {
        guard let model = artifact.model else {
            throw ArtifactVerificationError.unidentifiedArtifact(rootPath: artifact.rootPath)
        }
        // The publication this container answers to: the listed one, or a
        // retained one whose release the container's own index states (a
        // 1017 copy of V4.1 after the listing moved to 1214), at the commit
        // the root's stored record names.
        guard
            let answering = catalog.publication(
                for: model, index: artifact.index, ledger: ledger, rootPath: artifact.rootPath),
            let repo = answering.source.repo
        else {
            throw ArtifactVerificationError.noPublishedDigests(model)
        }

        let completeTree = try await tree.completeTree(in: repo)
        let published = completeTree.files
        // A retained publication at a commit after its pin (a card-only commit)
        // publishes a card of another size, so its counts come from that
        // commit's own tree, and only when its payload is the retained
        // release's, file for file and byte for byte in total.
        let descriptor: ModelDescriptor
        if let retained = catalog.retainedPublication(for: model, index: artifact.index),
            repo.revision != retained.pinnedRevision
        {
            guard let derived = retained.descriptor(from: published, at: repo) else {
                throw ArtifactVerificationError.publishedTreeMismatch(
                    model: model,
                    reason:
                        "\(repo.repoID) at \(repo.revision) does not publish the payload of "
                        + retained.descriptor.compactName)
            }
            descriptor = derived
        } else {
            descriptor = answering
        }
        // `completeTree` has already reconciled the paginated digest table
        // against the pinned repository-info sibling set. Descriptor totals
        // are a second consistency check, never the tree's completeness
        // authority: a live/open descriptor may have been derived from this
        // same tree response.
        let treeTotals = try Self.reconcile(
            published, with: descriptor, model: model)
        let treeIdentity = ArtifactDigestPlanIdentity.compute(published)
        // A pinned commit is immutable. If an explicit tree fetch nevertheless
        // returns different metadata, an earlier positive record is no longer
        // attributable to the plan this verifier is about to use — and this
        // call is what deletes it, before anything below could carry it.
        let applicableRecord = ledger.record(
            matching: ArtifactVerificationLookup(
                rootPath: artifact.rootPath, model: model, repository: repo,
                index: artifact.index, currentTreeIdentity: treeIdentity))
        // A record that already answers this lookup is not carried: the row is
        // showing verified, so an operator pressing Verify is asking for the
        // bytes to be read again, and they are. Everything else — a record
        // about an earlier revision, or one withheld for any other reason — is
        // a candidate, and is also the record a failed pass must not destroy.
        let withheldRecord = applicableRecord == nil
            ? ledger.carryForwardCandidate(rootPath: artifact.rootPath) : nil

        let selected = try Self.select(published, for: request)
        let selectedPlanIdentity = ArtifactDigestPlanIdentity.compute(selected)
        let checkpointKey = ArtifactVerificationCheckpointKey(
            rootPath: artifact.rootPath, model: model, repository: repo,
            treeIdentity: treeIdentity, selectedPlanIdentity: selectedPlanIdentity,
            requestKind: request.kind)
        if resumption == .fromScratch {
            checkpoints?.discard(rootPath: artifact.rootPath, kind: request.kind)
        }
        let root = artifact.url
        let totalBytes = try Self.checkedByteTotal(
            selected, context: "the selected verification byte total")
        let rootDescriptor: Int32
        let rootIdentity: ArtifactFilesystemIdentity
        do {
            if let authority {
                guard authority.rootURL.standardizedFileURL.path
                    == root.standardizedFileURL.path
                else {
                    throw ArtifactFilesystemEvidenceError.changed(path: root.path)
                }
                try authority.validateCurrentBinding()
                let descriptor = try authority.duplicateArtifactDescriptor()
                do {
                    let identity = try ArtifactFilesystemEvidence.identity(
                        of: descriptor, path: root.path, expectedDirectory: true)
                    guard ArtifactFilesystemObjectKey(identity)
                        == ArtifactFilesystemObjectKey(authority.artifactIdentity)
                    else {
                        throw ArtifactFilesystemEvidenceError.changed(path: root.path)
                    }
                    rootDescriptor = descriptor
                    rootIdentity = identity
                } catch {
                    _ = close(descriptor)
                    throw error
                }
            } else {
                let opened = try ArtifactFilesystemEvidence.openRootAndIdentity(at: root)
                rootDescriptor = opened.descriptor
                rootIdentity = opened.identity
            }
        } catch {
            throw Self.filesystemError(error, fallbackPath: root.path, changed: false)
        }
        defer { _ = close(rootDescriptor) }
        let persistentVolume: ArtifactPersistentVolumeIdentity
        do {
            let supportsPersistentIDs: Bool?
            if let authority {
                supportsPersistentIDs = try authority.persistentIDCapability(
                    using: hooks.descriptorSupportsPersistentIDs)
            } else {
                supportsPersistentIDs = try hooks.volumeSupportsPersistentIDs(root)
            }
            guard supportsPersistentIDs == true else {
                throw ArtifactVerificationError.persistentFileIDsUnavailable(path: root.path)
            }
            guard let identity = try hooks.descriptorPersistentVolumeIdentity(
                rootDescriptor, root.path)
            else {
                throw ArtifactVerificationError.persistentFileIDsUnavailable(path: root.path)
            }
            persistentVolume = identity
        } catch let error as ArtifactVerificationError {
            throw error
        } catch {
            throw ArtifactVerificationError.filesystemUnavailable(
                path: root.path, reason: String(describing: error))
        }

        // Progress an earlier interrupted pass recorded, offered per file and
        // spent only where the object opened below still carries the identity
        // whose bytes were digested. A checkpoint from another volume, or from
        // a different artifact directory object, is not offered at all.
        var resumable: [String: ArtifactVerifiedFile] = [:]
        if resumption == .resumeIfPossible,
            let saved = checkpoints?.checkpoint(matching: checkpointKey),
            saved.persistentVolume == persistentVolume,
            saved.root.inode == rootIdentity.inode
        {
            resumable = Dictionary(
                saved.files.map { ($0.path, $0) }, uniquingKeysWith: { first, _ in first })
        }
        // Evidence an earlier published revision of this repository already
        // established, per file (ADR 0014). A model card rewritten upstream
        // moves the pinned commit and therefore the whole plan identity, but it
        // does not move one payload byte; without this, one edited README costs
        // a K3 owner 1.56 TB of reading. `fromScratch` is the operator saying
        // read it all again, and it is honoured here as well as for progress.
        var carryForward: ArtifactCarryForwardPlan?
        if resumption != .fromScratch, let withheldRecord {
            carryForward = ArtifactCarryForwardPlan.make(
                source: withheldRecord, model: model, repository: repo,
                published: published, selected: selected,
                persistentVolume: persistentVolume, rootIdentity: rootIdentity)
        }

        var carriedForwardCount = 0
        var digestedCount = 0
        // Preserve every unvisited file from the prior checkpoint so
        // re-hashing an early metadata file never wipes out hundreds of
        // gigabytes of already-verified later files.
        var checkpointFiles: [String: ArtifactVerifiedFile] = resumable

        var ok: [String] = []
        var missing: [String] = []
        var wrongSize: [SizeMismatch] = []
        var wrongDigest: [DigestMismatch] = []
        var unreadable: [String: String] = [:]
        var documentIDNotes: [String: String] = [:]
        var bytesChecked: UInt64 = 0
        var verifiedFiles: [ArtifactVerifiedFile] = []
        var seenObjects: [ArtifactFilesystemObjectKey: String] = [:]

        func persistCheckpoint() {
            guard !checkpointFiles.isEmpty else {
                checkpoints?.discard(rootPath: artifact.rootPath, kind: request.kind)
                return
            }
            checkpoints?.record(
                ArtifactVerificationCheckpoint(
                    rootPath: artifact.rootPath, model: model, repository: repo,
                    treeIdentity: treeIdentity,
                    selectedPlanIdentity: selectedPlanIdentity,
                    requestKind: request.kind,
                    persistentVolume: persistentVolume, root: rootIdentity,
                    updatedAt: Date(),
                    files: checkpointFiles.values.sorted { $0.path < $1.path }))
        }

        for (offset, file) in selected.enumerated() {
            try Task.checkCancellation()
            onProgress?(
                ArtifactVerificationProgress(
                    filesChecked: offset, filesToCheck: selected.count,
                    bytesChecked: bytesChecked, bytesToCheck: totalBytes,
                    currentPath: file.path))

            let descriptor: Int32
            do {
                descriptor = try ArtifactFilesystemEvidence.openPayload(
                    file.path, beneath: rootDescriptor)
            } catch let error as ArtifactFilesystemEvidenceError where error.isMissing {
                missing.append(file.path)
                if checkpointFiles.removeValue(forKey: file.path) != nil {
                    persistCheckpoint()
                }
                continue
            } catch {
                if let reason = Self.driveDisconnectReason(
                    for: error, rootDescriptor: rootDescriptor)
                {
                    throw ArtifactVerificationError.filesystemUnavailable(
                        path: file.path, reason: reason)
                }
                unreadable[file.path] = String(describing: error)
                if checkpointFiles.removeValue(forKey: file.path) != nil {
                    persistCheckpoint()
                }
                continue
            }
            defer { _ = close(descriptor) }

            var before: ArtifactFilesystemIdentity
            do {
                before = try ArtifactFilesystemEvidence.identity(
                    of: descriptor, path: file.path, expectedDirectory: false)
            } catch {
                if let reason = Self.driveDisconnectReason(
                    for: error, rootDescriptor: rootDescriptor)
                {
                    throw ArtifactVerificationError.filesystemUnavailable(
                        path: file.path, reason: reason)
                }
                unreadable[file.path] = String(describing: error)
                if checkpointFiles.removeValue(forKey: file.path) != nil {
                    persistCheckpoint()
                }
                continue
            }
            guard before.sizeBytes == file.sizeBytes else {
                wrongSize.append(
                    SizeMismatch(
                        path: file.path, expected: file.sizeBytes,
                        found: before.sizeBytes))
                if checkpointFiles.removeValue(forKey: file.path) != nil {
                    persistCheckpoint()
                }
                bytesChecked = try Self.checkedAdding(
                    bytesChecked, before.sizeBytes,
                    context: "bytes checked after '\(file.path)'")
                continue
            }
            guard before.device == rootIdentity.device else {
                ledger.forget(rootPath: artifact.rootPath)
                checkpoints?.discard(rootPath: artifact.rootPath, kind: nil)
                throw ArtifactVerificationError.filesystemChanged(
                    path: file.path,
                    reason: "the file is mounted from a different volume than the artifact root")
            }
            let objectKey = ArtifactFilesystemObjectKey(before)
            if let firstPath = seenObjects.updateValue(file.path, forKey: objectKey) {
                ledger.forget(rootPath: artifact.rootPath)
                checkpoints?.discard(rootPath: artifact.rootPath, kind: nil)
                throw ArtifactVerificationError.filesystemUnavailable(
                    path: file.path,
                    reason: ArtifactFilesystemEvidenceError.aliased(
                        path: file.path, firstPath: firstPath).description)
            }
            // The whole of resumption, and of carry-forward. The digest is
            // skipped only because it was already computed against an object
            // whose durable identity — inode, size, and both nanosecond
            // timestamps, on a volume whose UUID still matches — is the
            // identity this descriptor reports now, *and* the published entry
            // it was computed against is byte-for-byte the entry this plan
            // names. Any rewrite, replacement or truncation moves one of those
            // fields, and the file is hashed again.
            //
            // Interrupted progress is offered before an earlier revision's
            // record only because it is the more recent observation of the same
            // object; the two carry identical proof and either may be spent.
            let offers: [(evidence: ArtifactVerifiedFile, isCarriedForward: Bool)] =
                [resumable[file.path].map { ($0, false) },
                 carryForward?.offered[file.path].map { ($0, true) }]
                .compactMap { $0 }
            if let accepted = offers.first(where: { offer in
                offer.evidence.expectedSizeBytes == file.sizeBytes
                    && offer.evidence.digest == file.digest
                    && offer.evidence.isPayload == file.isPayload
                    && ArtifactFilesystemEvidence.durableIdentityMatches(
                        current: before, stored: offer.evidence.filesystem,
                        persistentVolume: persistentVolume)
            }) {
                let carried = ArtifactVerifiedFile(
                    path: file.path, expectedSizeBytes: file.sizeBytes,
                    digest: file.digest, isPayload: file.isPayload,
                    filesystem: before)
                ok.append(file.path)
                verifiedFiles.append(carried)
                checkpointFiles[file.path] = carried
                if accepted.isCarriedForward { carriedForwardCount += 1 }
                bytesChecked = try Self.checkedAdding(
                    bytesChecked, file.sizeBytes,
                    context: "bytes checked after '\(file.path)'")
                continue
            }

            // This file is about to be read and recorded from what is found.
            // Its document ID is asked for first, so the identity recorded is
            // the one the file keeps (``ArtifactDocumentIDs``). Not before the
            // offers above: those compare against identities earlier records
            // hold, and asking first would move what they compare.
            do {
                before = try ArtifactFilesystemEvidence.identityForRecord(
                    of: descriptor, path: file.path, documentIDNotes: &documentIDNotes)
            } catch {
                if let reason = Self.driveDisconnectReason(
                    for: error, rootDescriptor: rootDescriptor)
                {
                    throw ArtifactVerificationError.filesystemUnavailable(
                        path: file.path, reason: reason)
                }
                unreadable[file.path] = String(describing: error)
                if checkpointFiles.removeValue(forKey: file.path) != nil {
                    persistCheckpoint()
                }
                continue
            }

            do {
                digestedCount += 1
                let digest: FileDigest
                digest = try await digestOffActor(descriptor: descriptor, file: file)
                let after = try ArtifactFilesystemEvidence.identity(
                    of: descriptor, path: file.path, expectedDirectory: false)
                guard after == before else {
                    ledger.forget(rootPath: artifact.rootPath)
                    checkpoints?.discard(rootPath: artifact.rootPath, kind: nil)
                    throw ArtifactVerificationError.filesystemChanged(
                        path: file.path,
                        reason: "device, inode, size, modification time or status-change time moved during hashing")
                }
                let checked = ArtifactVerifiedFile(
                    path: file.path, expectedSizeBytes: file.sizeBytes,
                    digest: file.digest, isPayload: file.isPayload,
                    filesystem: after)
                if digest == file.digest {
                    ok.append(file.path)
                    checkpointFiles[file.path] = checked
                    // Per file, and not per batch. One K3 payload is minutes of
                    // reading over USB and the record is a few hundred bytes
                    // per entry, so the write is free next to the work it
                    // protects — and a pass killed mid-file loses only that
                    // file rather than a window of them.
                    persistCheckpoint()
                } else {
                    wrongDigest.append(
                        DigestMismatch(
                            path: file.path, algorithm: file.digest.algorithm,
                            expected: file.digest.hex, found: digest.hex))
                    if checkpointFiles.removeValue(forKey: file.path) != nil {
                        persistCheckpoint()
                    }
                }
                verifiedFiles.append(checked)
            } catch is CancellationError {
                throw CancellationError()
            } catch let error as ArtifactVerificationError {
                throw error
            } catch {
                if let reason = Self.driveDisconnectReason(
                    for: error, rootDescriptor: rootDescriptor)
                {
                    throw ArtifactVerificationError.filesystemUnavailable(
                        path: file.path, reason: reason)
                }
                unreadable[file.path] = String(describing: error)
                if checkpointFiles.removeValue(forKey: file.path) != nil {
                    persistCheckpoint()
                }
            }
            bytesChecked = try Self.checkedAdding(
                bytesChecked, file.sizeBytes,
                context: "bytes checked after '\(file.path)'")
        }

        try Task.checkCancellation()

        let report = VerificationReport(
            job: DownloadJobID(), model: model,
            depth: request == .full ? .digestEverything : .digestPayload,
            checkedAt: Date(),
            ok: ok, missing: missing, wrongSize: wrongSize, wrongDigest: wrongDigest,
            unreadable: unreadable, extraneous: [],
            bytesToRefetch: try Self.bytesToRefetch(
                published,
                paths: missing + wrongSize.map(\.path) + wrongDigest.map(\.path)
                    + Array(unreadable.keys)),
            carryForward: carryForward?.summary(
                carriedForward: carriedForwardCount, reread: digestedCount),
            documentIDNotes: documentIDNotes)

        // A failed check does not become a verified state, and it does not
        // silently leave the old one standing either: whatever was believed
        // about these bytes before is now known to be wrong.
        let state: ArtifactVerification = report.isComplete ? request.resultingState : .unverified
        let evidence: ArtifactVerificationEvidence?
        if report.isComplete {
            let rootAfter = try ArtifactFilesystemEvidence.identity(
                of: rootDescriptor, path: root.path, expectedDirectory: true)
            guard ArtifactFilesystemObjectKey(rootAfter) == ArtifactFilesystemObjectKey(rootIdentity)
            else {
                ledger.forget(rootPath: artifact.rootPath)
                checkpoints?.discard(rootPath: artifact.rootPath, kind: nil)
                throw ArtifactVerificationError.filesystemChanged(
                    path: root.path,
                    reason: "the artifact directory metadata moved during verification")
            }
            let built = ArtifactVerificationEvidence(
                model: model, repository: repo,
                treeIdentity: treeIdentity,
                completenessAuthorityIdentity: completeTree.completenessAuthorityIdentity,
                selectedPlanIdentity: selectedPlanIdentity,
                treeFileCount: treeTotals.fileCount,
                treePayloadFileCount: treeTotals.payloadFileCount,
                treeMetadataFileCount: treeTotals.metadataFileCount,
                treeBytes: treeTotals.bytes, treePayloadBytes: treeTotals.payloadBytes,
                treeMetadataBytes: treeTotals.metadataBytes,
                selectedBytes: totalBytes, index: artifact.index,
                persistentVolume: persistentVolume,
                root: rootIdentity,
                files: verifiedFiles.sorted { $0.path < $1.path })
            do {
                if let authority {
                    try ArtifactFilesystemEvidence.validate(
                        evidence: built, rootDescriptor: rootDescriptor,
                        rootPath: root.path)
                    try authority.validateCurrentBinding()
                } else {
                    try ArtifactFilesystemEvidence.validate(evidence: built, at: root)
                }
            } catch {
                ledger.forget(rootPath: artifact.rootPath)
                checkpoints?.discard(rootPath: artifact.rootPath, kind: nil)
                throw Self.filesystemError(error, fallbackPath: root.path, changed: true)
            }
            evidence = built
        } else {
            evidence = nil
        }
        try Task.checkCancellation()
        if let authority {
            do {
                // Keep this as the last filesystem act before the synchronous
                // ledger write. A path replacement during the digest can make
                // the pass fail, but cannot redirect any payload read or earn
                // positive evidence for its replacement.
                try authority.validateCurrentBinding()
            } catch {
                ledger.forget(rootPath: artifact.rootPath)
                checkpoints?.discard(rootPath: artifact.rootPath, kind: nil)
                throw Self.filesystemError(error, fallbackPath: root.path, changed: true)
            }
        }
        // A failed pass replaces what was believed about these bytes — but only
        // when what was believed was an answer to *this* question. A record
        // about another published revision is not evidence about this one, and
        // overwriting it here would mean an operator whose local model card is
        // stale loses a terabyte of evidence to a 4 KB file, then has nothing
        // to carry when they repair it. That record stays where the ledger put
        // it: kept and withheld, so the row still reads unverified.
        if report.isComplete || withheldRecord == nil {
            ledger.record(
                ArtifactVerificationRecord(
                    rootPath: artifact.rootPath, state: state, checkedAt: report.checkedAt,
                    detail: Self.sentence(report, request: request, selected: selected.count),
                    evidence: evidence))
        }
        if report.isComplete {
            // The durable record now covers every file the checkpoint held.
            // A pass that ended with faults keeps its progress instead: the
            // files that matched still matched, and the operator's next act is
            // usually to repair one file rather than to re-read a terabyte.
            checkpoints?.discard(rootPath: artifact.rootPath, kind: request.kind)
        }
        return report
    }

    // MARK: - Evidence handed over by a finished transfer

    /// File a finished transfer's own verification in the ledger as artifact
    /// verification evidence, without reading one file body.
    ///
    /// The record this writes is byte-for-byte the record ``verify(_:_:)`` would
    /// write for a `.full` pass over the same tree, and it is built by the same
    /// code path: the same complete-tree fetch, the same descriptor reconcile,
    /// the same per-file open/`fstat` beneath one held root capability, and the
    /// same ``ArtifactFilesystemEvidence/validate(evidence:rootDescriptor:rootPath:hooks:)``
    /// before the ledger write. The single difference is where the digests came
    /// from: the transfer read them, file by file, against the same published
    /// table. See ADR 0019.
    ///
    /// Everything that could make that claim untrue is a refusal, not a weaker
    /// record: a plan that is not the complete tree, a file the transfer never
    /// digested, a volume that will not report persistent identifiers, an object
    /// that has moved since the closing pass, or a hard-linked leaf whose
    /// identity is not exclusively its own.
    @discardableResult
    public func recordEvidence(
        fromDownload proof: DownloadVerificationProof,
        index: ArtifactIndexIdentity,
        rootedAt authority: ArtifactVerificationRoot? = nil
    ) async throws -> ArtifactVerificationRecord {
        guard !verificationInProgress else {
            throw ArtifactVerificationError.verificationAlreadyInProgress
        }
        verificationInProgress = true
        defer { verificationInProgress = false }
        let root = URL(fileURLWithPath: proof.rootPath, isDirectory: true)
        let coordinationRoot = authority?.rootURL.path ?? root.standardizedFileURL.path
        guard await ArtifactVerificationPassCoordinator.shared.claim(coordinationRoot) else {
            throw ArtifactVerificationError.verificationAlreadyInProgress
        }
        defer {
            let released = coordinationRoot
            Task { await ArtifactVerificationPassCoordinator.shared.release(released) }
        }
        return try await recordEvidencePass(
            proof, index: index, root: root, rootedAt: authority)
    }

    private func recordEvidencePass(
        _ proof: DownloadVerificationProof,
        index: ArtifactIndexIdentity,
        root: URL,
        rootedAt authority: ArtifactVerificationRoot?
    ) async throws -> ArtifactVerificationRecord {
        // The pinned publication the container's release answers to. A
        // transfer is planned from the listing, so a retained release only
        // arrives here from a transfer started before the listing moved. Its
        // proof is kept when it was planned at the retained pin, as a 1017
        // transfer was; the repository guard below sends any other commit to
        // an explicit pass.
        guard let descriptor = catalog.publication(for: proof.model, index: index),
            let repo = descriptor.source.repo
        else {
            throw ArtifactDownloadEvidenceError.noPublishedDigests(proof.model)
        }
        // A record is filed against the revision whose digests were actually
        // matched. If the catalog has moved on since the transfer started, the
        // bytes on disk are evidence about the old revision and this hand-off is
        // not the place to reinterpret them — an explicit pass, with its
        // carry-forward, is.
        guard repo == proof.repository else {
            throw ArtifactDownloadEvidenceError.repositoryMoved(
                planned: "\(proof.repository.repoID)@\(proof.repository.revision)",
                cataloged: "\(repo.repoID)@\(repo.revision)")
        }

        let completeTree = try await tree.completeTree(in: repo)
        let published = completeTree.files
        let treeTotals = try Self.reconcile(published, with: descriptor, model: proof.model)
        let treeIdentity = ArtifactDigestPlanIdentity.compute(published)
        // The whole tree, or nothing. `fullyVerified` is a claim about every
        // published file, and a transfer whose plan omitted one — or added one
        // the repository does not publish — cannot make it.
        let provenIdentity = ArtifactDigestPlanIdentity.compute(proof.files.map(\.repoFile))
        guard provenIdentity == treeIdentity else {
            let publishedPaths = Set(published.map(\.path))
            let provenPaths = Set(proof.files.map(\.path))
            let missing = publishedPaths.subtracting(provenPaths).sorted()
            let extra = provenPaths.subtracting(publishedPaths).sorted()
            var faults: [String] = []
            if !missing.isEmpty {
                faults.append(
                    "\(missing.count) published file(s) were not fetched, the first being '\(missing[0])'")
            }
            if !extra.isEmpty {
                faults.append(
                    "\(extra.count) fetched file(s) are not published, the first being '\(extra[0])'")
            }
            if faults.isEmpty {
                faults.append(
                    "the fetched sizes or digests are not the ones the published tree carries")
            }
            throw ArtifactDownloadEvidenceError.planIsNotTheCompleteTree(
                reason: faults.joined(separator: "; "))
        }
        let selectedBytes = try Self.checkedByteTotal(
            proof.files.map(\.repoFile), context: "the transferred byte total")

        let rootDescriptor: Int32
        let rootIdentity: ArtifactFilesystemIdentity
        do {
            if let authority {
                guard authority.rootURL.standardizedFileURL.path
                    == root.standardizedFileURL.path
                else {
                    throw ArtifactFilesystemEvidenceError.changed(path: root.path)
                }
                try authority.validateCurrentBinding()
                let duplicate = try authority.duplicateArtifactDescriptor()
                do {
                    let identity = try ArtifactFilesystemEvidence.identity(
                        of: duplicate, path: root.path, expectedDirectory: true)
                    guard ArtifactFilesystemObjectKey(identity)
                        == ArtifactFilesystemObjectKey(authority.artifactIdentity)
                    else {
                        throw ArtifactFilesystemEvidenceError.changed(path: root.path)
                    }
                    rootDescriptor = duplicate
                    rootIdentity = identity
                } catch {
                    _ = close(duplicate)
                    throw error
                }
            } else {
                let opened = try ArtifactFilesystemEvidence.openRootAndIdentity(at: root)
                rootDescriptor = opened.descriptor
                rootIdentity = opened.identity
            }
        } catch {
            throw Self.filesystemError(error, fallbackPath: root.path, changed: false)
        }
        defer { _ = close(rootDescriptor) }

        let persistentVolume: ArtifactPersistentVolumeIdentity
        do {
            let supportsPersistentIDs: Bool?
            if let authority {
                supportsPersistentIDs = try authority.persistentIDCapability(
                    using: hooks.descriptorSupportsPersistentIDs)
            } else {
                supportsPersistentIDs = try hooks.volumeSupportsPersistentIDs(root)
            }
            guard supportsPersistentIDs == true else {
                throw ArtifactVerificationError.persistentFileIDsUnavailable(path: root.path)
            }
            guard let identity = try hooks.descriptorPersistentVolumeIdentity(
                rootDescriptor, root.path)
            else {
                throw ArtifactVerificationError.persistentFileIDsUnavailable(path: root.path)
            }
            persistentVolume = identity
        } catch let error as ArtifactVerificationError {
            throw error
        } catch {
            throw ArtifactVerificationError.filesystemUnavailable(
                path: root.path, reason: String(describing: error))
        }

        // The identities the record will carry, taken now, from objects opened
        // beneath the held root with `O_NOFOLLOW`. No file body is read. Each
        // one has to be the same durable object the closing pass checked, or
        // the digest the transfer matched is not a fact about what is here now.
        var files: [ArtifactVerifiedFile] = []
        var seenObjects: [ArtifactFilesystemObjectKey: String] = [:]
        for proven in proof.files {
            try Task.checkCancellation()
            let current: ArtifactFilesystemIdentity
            do {
                let descriptor = try ArtifactFilesystemEvidence.openPayload(
                    proven.path, beneath: rootDescriptor)
                defer { _ = close(descriptor) }
                current = try ArtifactFilesystemEvidence.identity(
                    of: descriptor, path: proven.path, expectedDirectory: false)
            } catch {
                throw Self.filesystemError(error, fallbackPath: proven.path, changed: false)
            }
            guard current.device == rootIdentity.device else {
                throw ArtifactVerificationError.filesystemChanged(
                    path: proven.path,
                    reason: "the file is mounted from a different volume than the artifact root")
            }
            guard current.sizeBytes == proven.expectedSizeBytes,
                ArtifactFilesystemEvidence.durableIdentityMatches(
                    current: current, stored: proven.filesystem,
                    persistentVolume: persistentVolume)
            else {
                throw ArtifactDownloadEvidenceError.identityMoved(path: proven.path)
            }
            let key = ArtifactFilesystemObjectKey(current)
            if let firstPath = seenObjects.updateValue(proven.path, forKey: key) {
                throw ArtifactVerificationError.filesystemUnavailable(
                    path: proven.path,
                    reason: ArtifactFilesystemEvidenceError.aliased(
                        path: proven.path, firstPath: firstPath).description)
            }
            files.append(
                ArtifactVerifiedFile(
                    path: proven.path, expectedSizeBytes: proven.expectedSizeBytes,
                    digest: proven.digest, isPayload: proven.isPayload,
                    filesystem: current))
        }

        try Task.checkCancellation()
        let rootAfter = try ArtifactFilesystemEvidence.identity(
            of: rootDescriptor, path: root.path, expectedDirectory: true)
        guard ArtifactFilesystemObjectKey(rootAfter) == ArtifactFilesystemObjectKey(rootIdentity)
        else {
            throw ArtifactVerificationError.filesystemChanged(
                path: root.path,
                reason: "the artifact directory metadata moved while its evidence was recorded")
        }

        let built = ArtifactVerificationEvidence(
            model: proof.model, repository: repo,
            treeIdentity: treeIdentity,
            completenessAuthorityIdentity: completeTree.completenessAuthorityIdentity,
            selectedPlanIdentity: treeIdentity,
            treeFileCount: treeTotals.fileCount,
            treePayloadFileCount: treeTotals.payloadFileCount,
            treeMetadataFileCount: treeTotals.metadataFileCount,
            treeBytes: treeTotals.bytes, treePayloadBytes: treeTotals.payloadBytes,
            treeMetadataBytes: treeTotals.metadataBytes,
            selectedBytes: selectedBytes, index: index,
            persistentVolume: persistentVolume,
            root: rootIdentity,
            files: files.sorted { $0.path < $1.path })
        // The same self-consistency gate the ledger applies on the way out. A
        // record this hand-off could not read back is a record it must not
        // write.
        guard built.isStructurallyValid(for: .fullyVerified) else {
            throw ArtifactDownloadEvidenceError.planIsNotTheCompleteTree(
                reason: "the recorded file set does not account for the published tree exactly")
        }
        do {
            try ArtifactFilesystemEvidence.validate(
                evidence: built, rootDescriptor: rootDescriptor, rootPath: root.path)
            try authority?.validateCurrentBinding()
        } catch {
            throw Self.filesystemError(error, fallbackPath: root.path, changed: true)
        }

        let record = ArtifactVerificationRecord(
            rootPath: proof.rootPath, state: .fullyVerified, checkedAt: proof.checkedAt,
            detail: proof.ledgerSentence, evidence: built)
        ledger.record(record)
        // A pass that was interrupted before the transfer finished describes an
        // older state of the same tree, and the durable record now covers every
        // file it held.
        checkpoints?.discard(rootPath: proof.rootPath, kind: nil)
        return record
    }

    /// Run the synchronous streaming hash on a detached utility task. The
    /// descriptor remains owned by the actor frame until this await returns;
    /// parent cancellation is forwarded to the detached task, whose closure is
    /// polled once per bounded digest chunk.
    private func digestOffActor(descriptor: Int32, file: RepoFile) async throws -> FileDigest {
        let checkpoint = hooks.digestCheckpoint
        let started = hooks.digestStarted
        let finished = hooks.digestFinished
        let digestOverride = hooks.digestOverride
        let hashing = Task.detached(priority: .utility) {
            started(file.path)
            defer { finished(file.path) }
            if let digestOverride {
                return try digestOverride(descriptor, file)
            }
            return try FileDigestComputer.digest(
                ofOpenFileDescriptor: descriptor, algorithm: file.digest.algorithm,
                cancellationRequested: {
                    checkpoint(file.path)
                    return Task.isCancelled
                })
        }
        return try await withTaskCancellationHandler {
            try await hashing.value
        } onCancel: {
            hashing.cancel()
        }
    }

    /// Which files a request digests.
    ///
    /// Full verification covers the complete published tree. Spot checking is
    /// payload-only and considers the largest files first, skipping an entry
    /// that cannot fit the remaining hard budget instead of exceeding it.
    static func select(
        _ files: [RepoFile], for request: ArtifactVerificationRequest
    ) throws -> [RepoFile] {
        let payload = files.filter(\.isPayload)
        switch request {
        case .full:
            guard !files.isEmpty, !payload.isEmpty else {
                throw ArtifactVerificationError.emptyPublishedTree
            }
            let selected = files.sorted { $0.path < $1.path }
            _ = try checkedByteTotal(selected, context: "the full published-file selection")
            return selected
        case .spotCheck(let budget):
            guard budget > 0 else {
                throw ArtifactVerificationError.budgetTooSmall(maximumBytes: budget)
            }
            var spent: UInt64 = 0
            var chosen: [RepoFile] = []
            for file in payload.filter({ $0.sizeBytes > 0 }).sorted(by: {
                $0.sizeBytes == $1.sizeBytes ? $0.path < $1.path : $0.sizeBytes > $1.sizeBytes
            }) {
                guard file.sizeBytes <= budget - spent else { continue }
                spent = try checkedAdding(
                    spent, file.sizeBytes, context: "the spot-check payload selection")
                chosen.append(file)
                if spent == budget { break }
            }
            guard !chosen.isEmpty else {
                throw ArtifactVerificationError.budgetTooSmall(maximumBytes: budget)
            }
            return chosen.sorted { $0.path < $1.path }
        }
    }

    static func reconcile(
        _ files: [RepoFile], with descriptor: ModelDescriptor, model: ModelID
    ) throws -> ArtifactPublishedTreeTotals {
        guard !files.isEmpty else {
            throw ArtifactVerificationError.publishedTreeMismatch(
                model: model, reason: "zero files were returned")
        }
        let payload = files.filter(\.isPayload)
        guard !payload.isEmpty else {
            throw ArtifactVerificationError.publishedTreeMismatch(
                model: model, reason: "zero payload files were returned")
        }
        let metadata = files.filter { !$0.isPayload }
        let payloadBytes = try checkedByteTotal(
            payload, context: "the published payload byte total")
        let metadataBytes = try checkedByteTotal(
            metadata, context: "the published metadata byte total")
        let bytes = try checkedAdding(
            payloadBytes, metadataBytes, context: "the complete published tree byte total")
        let expectedBytes = try checkedAdding(
            descriptor.payloadBytes, descriptor.metadataBytes,
            context: "the descriptor's complete byte total")
        let fileCount = try checkedCountAdding(
            payload.count, metadata.count, context: "the complete published tree file count")
        let expectedFileCount = try checkedCountAdding(
            descriptor.payloadFileCount, descriptor.metadataFileCount,
            context: "the descriptor's complete file count")
        let totals = ArtifactPublishedTreeTotals(
            fileCount: fileCount, payloadFileCount: payload.count,
            metadataFileCount: metadata.count, bytes: bytes,
            payloadBytes: payloadBytes, metadataBytes: metadataBytes)
        guard payload.count == descriptor.payloadFileCount,
            metadata.count == descriptor.metadataFileCount,
            fileCount == expectedFileCount,
            payloadBytes == descriptor.payloadBytes,
            metadataBytes == descriptor.metadataBytes,
            bytes == expectedBytes
        else {
            throw ArtifactVerificationError.publishedTreeMismatch(
                model: model,
                reason:
                    "expected \(descriptor.payloadFileCount) payload/\(descriptor.metadataFileCount) metadata files and \(descriptor.payloadBytes)/\(descriptor.metadataBytes) bytes, got \(payload.count)/\(metadata.count) files and \(payloadBytes)/\(metadataBytes) bytes")
        }
        return totals
    }

    static func bytesToRefetch<S: Sequence>(
        _ files: [RepoFile], paths: S
    ) throws -> UInt64 where S.Element == String {
        let wanted = Set(paths)
        return try checkedByteTotal(
            files.filter { wanted.contains($0.path) },
            context: "the repair byte total")
    }

    static func checkedByteTotal(
        _ files: [RepoFile], context: String
    ) throws -> UInt64 {
        var total: UInt64 = 0
        for file in files {
            total = try checkedAdding(total, file.sizeBytes, context: context)
        }
        return total
    }

    private static func checkedAdding(
        _ lhs: UInt64, _ rhs: UInt64, context: String
    ) throws -> UInt64 {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        guard !overflow else {
            throw ArtifactVerificationError.arithmeticOverflow(context: context)
        }
        return sum
    }

    private static func checkedCountAdding(
        _ lhs: Int, _ rhs: Int, context: String
    ) throws -> Int {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        guard !overflow else {
            throw ArtifactVerificationError.arithmeticOverflow(context: context)
        }
        return sum
    }

    private static func disconnectErrno(of error: Error) -> Int32? {
        let disconnectCodes: Set<Int32> = [ENXIO, EIO, ENODEV, ESTALE]
        if case ArtifactFilesystemEvidenceError.cannotOpen(_, let code) = error,
            disconnectCodes.contains(code)
        {
            return code
        }
        if case ArtifactFilesystemEvidenceError.cannotStat(_, let code) = error,
            disconnectCodes.contains(code)
        {
            return code
        }
        if let posix = error as? POSIXError, disconnectCodes.contains(posix.code.rawValue) {
            return posix.code.rawValue
        }
        let ns = error as NSError
        if ns.domain == NSPOSIXErrorDomain, disconnectCodes.contains(Int32(ns.code)) {
            return Int32(ns.code)
        }
        return nil
    }

    private static func driveDisconnectReason(
        for error: Error, rootDescriptor: Int32
    ) -> String? {
        if let code = disconnectErrno(of: error) {
            return String(cString: strerror(code))
        }
        var status = stat()
        if fstat(rootDescriptor, &status) != 0 {
            let code = errno
            if code == ENXIO || code == EIO || code == ENODEV || code == ESTALE {
                return String(cString: strerror(code))
            }
        }
        return nil
    }

    private static func filesystemError(
        _ error: Error, fallbackPath: String, changed: Bool
    ) -> ArtifactVerificationError {
        let path: String
        if case ArtifactFilesystemEvidenceError.changed(let changedPath) = error {
            path = changedPath
        } else if case ArtifactFilesystemEvidenceError.cannotOpen(let failedPath, _) = error {
            path = failedPath
        } else if case ArtifactFilesystemEvidenceError.cannotStat(let failedPath, _) = error {
            path = failedPath
        } else if case ArtifactFilesystemEvidenceError.wrongKind(let failedPath, _) = error {
            path = failedPath
        } else if case ArtifactFilesystemEvidenceError.negativeSize(let failedPath) = error {
            path = failedPath
        } else if case ArtifactFilesystemEvidenceError.multipleLinks(let failedPath, _) = error {
            path = failedPath
        } else if case ArtifactFilesystemEvidenceError.aliased(let failedPath, _) = error {
            path = failedPath
        } else if case ArtifactFilesystemEvidenceError.persistentIDsUnavailable(let failedPath) = error {
            path = failedPath
        } else if case ArtifactFilesystemEvidenceError.invalidPath(let failedPath) = error {
            path = failedPath
        } else {
            path = fallbackPath
        }
        if changed {
            return .filesystemChanged(path: path, reason: String(describing: error))
        }
        return .filesystemUnavailable(path: path, reason: String(describing: error))
    }

    /// The operator-facing sentence for a report. Public because the same
    /// sentence is filed in the ledger and shown on screen, and two spellings of
    /// one result is one spelling too many.
    public static func sentence(
        _ report: VerificationReport, request: ArtifactVerificationRequest, selected: Int
    ) -> String {
        let scope: String
        switch request {
        case .full: scope = "every published file"
        case .spotCheck: scope = "\(selected) of the largest payload files"
        }
        // One clause, appended to whichever sentence this is. A pass that read
        // three files and stood on evidence for six hundred should say so in
        // both directions: it is the answer to "why was that so fast", and to
        // "what did you actually check just now".
        let carried =
            (report.carryForward?.sentence.map { " " + $0 } ?? "")
            + (report.documentIDSentence.map { " " + $0 } ?? "")
        if report.isComplete {
            return "\(scope) matched the digests \(report.model) publishes." + carried
        }
        var faults: [String] = []
        if !report.missing.isEmpty { faults.append("\(report.missing.count) missing") }
        if !report.wrongSize.isEmpty { faults.append("\(report.wrongSize.count) the wrong size") }
        if !report.wrongDigest.isEmpty {
            faults.append("\(report.wrongDigest.count) with a wrong digest")
        }
        if !report.unreadable.isEmpty { faults.append("\(report.unreadable.count) unreadable") }
        return "Checked \(scope): " + faults.joined(separator: ", ") + "." + carried
    }
}
