import Foundation

@testable import MinirunRunners

/// The recorded answer to the standing prompt, one per weights release.
///
/// ADR 0021: the gate is the generated ids, exactly, and the first accepted
/// answer at a revision is the cluster reference's. ADR 0024 decision 7: each
/// release has its own answer, so a 1017 run is held to 1017's reference and
/// never to the original's, even where the two happen to agree.
///
/// Both answers are at inference revision `314113f8`
/// (``DeepSeekV41UpstreamInference/revision``) in chat mode, 40 new tokens
/// asked for. A reference digest is the publisher's inference code's; it is the
/// instrument beside the ids and is not what the Mac's arithmetic produces. A
/// Minirun digest is the Mac's own accepted recording, where there is one.
///
/// These stay in the test target, for the reason ``DeepSeekV41ProductGateTests``
/// gives: an observation from one release does not belong in the App.
struct DeepSeekV41StandingReference: Equatable {
    static let prompt = "what is the capital of austria"

    let release: DeepSeekV41Release
    let tokenIDs: [Int]
    let referenceLogitsSHA256: String
    let minirunLogitsSHA256: String?

    /// Reference job 3458691 at `314113f8`
    /// (`docs/experiments/data/2026-11-10-v41-mac-vs-reference-divergence/reference-3458691/generated.json`),
    /// and the Mac's recording of the same ids (`DeepSeekV41AppChatGateTests`).
    static let original = DeepSeekV41StandingReference(
        release: .original,
        tokenIDs: [
            671, 6102, 294, 33395, 344, 2619, 56, 35393, 666, 343, 43886, 28, 982, 57, 1594, 12,
            797, 1,
        ],
        referenceLogitsSHA256:
            "e56773aa84fe6db370d99be92a51fb550d77b1a5c59d03e65fa58761c4d2e53c",
        minirunLogitsSHA256:
            "c28a895301d9df31faf844229c3e572f3f52f2052a83dde71de856ec51f9f11e")

    /// Reference job 4210780 over the 1017 container (steps note, step 5). The
    /// same eighteen ids as the original's.
    ///
    /// The Minirun digest rests on **two Mac floor runs**: the unpublished
    /// floor arm of 2026-12-04 (3.4 GB, product scale, `main` at `cbe416d`;
    /// `docs/experiments/2026-12-04-v41-1017-mac-floor.md`) and the published
    /// floor gate arm of 2026-12-04 (3.4 GB, product scale, `CATALOG=bundled`
    /// at `f05a3185ea1372c37328a61c060a486f942677b9`, `main` at `bf1774e`;
    /// `docs/experiments/2026-12-04-v41-1017-mac-published-gate.md`), both
    /// producing the 18 reference ids and identical float32 logits. No arm
    /// above the floor (15 GB / Balanced pinning) has run yet; the original's
    /// floor and 15 GB arms gave one digest between them, which is why one is
    /// stated here at all.
    static let release1017 = DeepSeekV41StandingReference(
        release: .release1017,
        tokenIDs: [
            671, 6102, 294, 33395, 344, 2619, 56, 35393, 666, 343, 43886, 28, 982, 57, 1594, 12,
            797, 1,
        ],
        referenceLogitsSHA256:
            "5e237746f50d7f317f8d15efa07886384c8cda81682308002eb878ab9651059c",
        minirunLogitsSHA256:
            "1bf4aee47b8dbfe169389c4a439e090f51e117e1e42b17115c6642efa6c476b4")

    static let all = [original, release1017]

    /// The reference of the release the shipped catalogue lists: 1017's, since
    /// it replaced the original (steps note). The original's answer stays in
    /// ``original`` for containers of the original release, which a holder
    /// keeps running (`RetainedPublications`).
    static var shipped: DeepSeekV41StandingReference { release1017 }

    static func of(_ release: DeepSeekV41Release) -> DeepSeekV41StandingReference? {
        all.first { $0.release == release }
    }
}
