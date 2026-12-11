import Foundation
import MinirunKit
import MinirunRunners
import ModelAdapters
import SwiftUI
import XCTest

@testable import MinirunApp

/// The composer's thinking control, below the view: which chats show it, what
/// it changes, and what a chat and a new chat start at.
@MainActor
final class ThinkingLevelTests: XCTestCase {

    // MARK: Which models show it

    /// The levels come from the model's runtime, not from its name: Qwen4's
    /// runner declares its encoder's four, and a runner that declares none
    /// leaves its chats without a control.
    func testTheLevelsAreWhatTheRuntimeDeclares() throws {
        XCTAssertEqual(
            Qwen4DecodeRunner().capabilities.thinkingLevels, ["off", "low", "high", "xhigh"])
        let model = Self.model()
        XCTAssertEqual(
            model.thinkingLevels(for: .qwen4_35BA3B).map(\.rawValue),
            try XCTUnwrap(model.capabilities(for: .qwen4_35BA3B)).thinkingLevels)
        XCTAssertEqual(model.thinkingLevels(for: .qwen4_35BA3B).map(\.thinks), [false, true, true, true])
        XCTAssertEqual(
            model.thinkingLevels(for: .qwen4_35BA3B).map(\.title),
            ["Off", "Low", "High", "Extra High"])

        XCTAssertEqual(try XCTUnwrap(model.capabilities(for: .deepseekV41Flash)).thinkingLevels, [])
        let other = try XCTUnwrap(model.newConversation(modelID: .deepseekV41Flash))
        XCTAssertNil(model.thinkingLevel(in: try XCTUnwrap(model.conversation(other))))
        // Asked to, the model refuses a level the chat's runtime does not offer.
        let high = try XCTUnwrap(model.thinkingLevels(for: .qwen4_35BA3B).last)
        XCTAssertFalse(model.setThinkingLevel(high, in: other))
        XCTAssertNil(model.conversation(other)?.settings.reasoningEffort)
    }

    /// The view asks the model for the levels and shows the control only
    /// when there are some: no model's name stands in the composer.
    func testTheComposerNamesNoModel() throws {
        let source = try String(
            contentsOf: URL(fileURLWithPath: #filePath).deletingLastPathComponent()
                .deletingLastPathComponent().appendingPathComponent(
                    "Sources/Screens/ConversationView.swift"),
            encoding: .utf8)
        let start = try XCTUnwrap(source.range(of: "private func composerThinking("))
        let end = try XCTUnwrap(source.range(of: "private func composerArea(", range: start.upperBound..<source.endIndex))
        let function = source[start.lowerBound..<end.lowerBound]
        XCTAssertTrue(function.contains("model.thinkingLevel(in: conversation)"))
        XCTAssertFalse(function.contains("qwen4"))
        XCTAssertTrue(source.contains("if let thinking {\n                    ComposerThinkingControl(thinking: thinking)"))
    }

    // MARK: From the control to the encoder

    /// The level the control chooses is the one the next reply's prompt is
    /// encoded with: the tokenizer's `reasoningEffort` and the runner's chat
    /// context both read it from the chat's settings, and the rendered prompt
    /// carries it.
    func testTheLevelChosenIsTheOneTheNextReplyIsEncodedWith() throws {
        let model = Self.model()
        let id = try XCTUnwrap(model.newConversation(modelID: .qwen4_35BA3B))
        for level in model.thinkingLevels(for: .qwen4_35BA3B) {
            let control = ComposerThinking(
                levels: model.thinkingLevels(for: .qwen4_35BA3B),
                current: try XCTUnwrap(model.thinkingLevel(in: try XCTUnwrap(model.conversation(id)))),
                isEnabled: true,
                choose: { model.setThinkingLevel($0, in: id) })
            control.choose(level)

            var conversation = try XCTUnwrap(model.conversation(id))
            XCTAssertEqual(model.thinkingLevel(in: conversation), level)
            let effort = try XCTUnwrap(Qwen4ReasoningEffort(rawValue: level.rawValue))
            // What `makeConversationTokenizer` hands the tokenizer.
            XCTAssertEqual(conversation.settings.qwen4ReasoningEffort, effort)
            conversation.append(Message(role: .user, text: "Hello"))
            let context = try XCTUnwrap(
                Qwen4ProductRuntimeProvider.chatContext(
                    for: conversation, tokenizer: PreviewTokenizer()))
            XCTAssertEqual(context.reasoningEffort, effort)
            let rendered = Qwen4ChatEncoding(
                messages: [.user("Hello")],
                reasoningEffort: conversation.settings.qwen4ReasoningEffort
            ).rendered
            XCTAssertTrue(rendered.contains("Reasoning effort is set to \(level.rawValue)."), rendered)
            XCTAssertEqual(rendered.hasSuffix("<think></think>"), !level.thinks, rendered)
        }
    }

    /// While a reply is written the level stays: the model refuses the
    /// change, and the view disables the control.
    func testTheLevelCannotChangeWhileAReplyIsWritten() throws {
        // The review fixture's Qwen4 chat, held while its reply is written.
        let model = AppModel.reviewFixture(
            .chatWriting, arguments: [],
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!)
        let id = try XCTUnwrap(model.conversations.first?.id)
        XCTAssertTrue(model.isRunning(id))
        let high = try XCTUnwrap(model.thinkingLevels(for: .qwen4_35BA3B).first { $0.rawValue == "high" })
        XCTAssertFalse(model.setThinkingLevel(high, in: id))
        XCTAssertNil(model.conversation(id)?.settings.reasoningEffort)
        model.stopTurn()
    }

    // MARK: Across a relaunch, and chats the released App stored

    /// A chosen level is stored with the chat and read back after a relaunch.
    func testTheLevelStaysWithTheChatAcrossARelaunch() throws {
        let defaults = UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!
        let store = ConversationStore(directory: Self.temporaryDirectory())
        let first = Self.model(defaults: defaults, store: store)
        let id = try XCTUnwrap(first.newConversation(modelID: .qwen4_35BA3B))
        let low = try XCTUnwrap(first.thinkingLevels(for: .qwen4_35BA3B).first { $0.rawValue == "low" })
        XCTAssertTrue(first.setThinkingLevel(low, in: id))

        let relaunched = Self.model(defaults: defaults, store: store)
        let conversation = try XCTUnwrap(relaunched.conversation(id))
        XCTAssertEqual(relaunched.thinkingLevel(in: conversation), low)
    }

    /// A chat stored by the released App has no level (it never thought) or
    /// the old switch's value, "high"; each opens with the level it had.
    func testAChatTheReleasedAppStoredOpensWithTheLevelItHad() throws {
        let store = ConversationStore(directory: Self.temporaryDirectory())
        var plain = Conversation(
            settings: ConversationSettings(model: .qwen4_35BA3B, memoryBudgetBytes: 4_000_000_000))
        plain.append(Message(role: .user, text: "Hi"))
        var switched = Conversation(
            settings: ConversationSettings(model: .qwen4_35BA3B, memoryBudgetBytes: 4_000_000_000))
        switched.settings.reasoningEffort = "high"
        switched.append(Message(role: .user, text: "Hi"))
        // As the released App wrote them: no key at all when it was never set.
        for conversation in [plain, switched] { try store.save(conversation) }
        let stored = try Data(
            contentsOf: try XCTUnwrap(
                FileManager.default.contentsOfDirectory(
                    at: store.directory, includingPropertiesForKeys: nil
                ).first { $0.lastPathComponent.contains(plain.id.uuidString) }))
        XCTAssertFalse(String(decoding: stored, as: UTF8.self).contains("reasoningEffort"))

        let model = Self.model(store: store)
        let levels = model.thinkingLevels(for: .qwen4_35BA3B)
        XCTAssertEqual(
            model.thinkingLevel(in: try XCTUnwrap(model.conversation(plain.id)))?.rawValue, "off")
        XCTAssertEqual(
            model.thinkingLevel(in: try XCTUnwrap(model.conversation(switched.id))),
            levels.first { $0.rawValue == "high" })
        // And each encodes as it did under the switch.
        XCTAssertEqual(model.conversation(plain.id)?.settings.qwen4ReasoningEffort, .off)
        XCTAssertEqual(model.conversation(switched.id)?.settings.qwen4ReasoningEffort, .high)
    }

    // MARK: A new chat

    /// A new chat starts at the level last chosen for its model; before any
    /// choice, off. The choice outlives a relaunch, and stays per model.
    func testANewChatStartsAtTheLevelLastChosenForItsModel() throws {
        let defaults = UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!
        let model = Self.model(defaults: defaults)
        let first = try XCTUnwrap(model.newConversation(modelID: .qwen4_35BA3B))
        XCTAssertEqual(model.thinkingLevel(in: try XCTUnwrap(model.conversation(first)))?.rawValue, "off")
        XCTAssertNil(model.defaults.thinkingLevels)

        let xhigh = try XCTUnwrap(model.thinkingLevels(for: .qwen4_35BA3B).last)
        XCTAssertTrue(model.setThinkingLevel(xhigh, in: first))
        model.update(first) {
            $0.append(Message(role: .user, text: "Hello"))
            $0.append(Message(role: .assistant, text: "Hi."))
        }

        let other = try XCTUnwrap(model.newConversation(modelID: .deepseekV41Flash))
        XCTAssertNil(model.conversation(other)?.settings.reasoningEffort)

        let relaunched = Self.model(defaults: defaults)
        let second = try XCTUnwrap(relaunched.newConversation(modelID: .qwen4_35BA3B))
        XCTAssertNotEqual(second, first)
        XCTAssertEqual(relaunched.thinkingLevel(in: try XCTUnwrap(relaunched.conversation(second))), xhigh)
    }

    // MARK: The control on the Mac's chat page

    #if os(macOS)
        /// The Mac has no UI test runner here (Automation Mode needs the
        /// owner's authentication), so the chat page is hosted in a window and
        /// read as pixels: a Qwen4 chat at a thinking level shows the accent
        /// colour in the composer's leading half, where the level is; a
        /// DeepSeek V4.1 chat shows none, and nor did any chat before the
        /// control.
        func testTheChatPageShowsTheLevelInTheComposerOnTheMac() throws {
            let model = Self.model()
            let thinking = try XCTUnwrap(model.newConversation(modelID: .qwen4_35BA3B))
            // A new chat lands in the newest empty one, so the first has a
            // turn of its own before the second is made.
            model.update(thinking) {
                $0.settings.reasoningEffort = "high"
                $0.append(Message(role: .user, text: "Hello"))
                $0.append(Message(role: .assistant, text: "Hi."))
            }
            let plain = try XCTUnwrap(model.newConversation(modelID: .deepseekV41Flash))
            XCTAssertNotEqual(thinking, plain)

            func tintedPixels(_ id: UUID) throws -> Int {
                let size = NSSize(width: 760, height: 560)
                let host = NSHostingView(
                    rootView: ConversationView(conversationID: id)
                        .environment(model)
                        .frame(width: size.width, height: size.height))
                host.frame = NSRect(origin: .zero, size: size)
                let window = NSWindow(
                    contentRect: host.frame, styleMask: [.borderless], backing: .buffered,
                    defer: false)
                window.appearance = NSAppearance(named: .aqua)
                window.contentView = host
                window.orderFrontRegardless()
                defer { window.orderOut(nil) }
                RunLoop.main.run(until: Date().addingTimeInterval(1.0))
                host.layoutSubtreeIfNeeded()
                let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
                host.cacheDisplay(in: host.bounds, to: bitmap)
                // The composer's leading half: the bottom 110 points, left of
                // the middle (Send is at the right end).
                var count = 0
                let scale = CGFloat(bitmap.pixelsWide) / size.width
                let rows = Int(110 * scale)
                for y in (bitmap.pixelsHigh - rows)..<bitmap.pixelsHigh {
                    for x in 0..<(bitmap.pixelsWide / 2) {
                        guard let color = bitmap.colorAt(x: x, y: y)?.usingColorSpace(.deviceRGB)
                        else { continue }
                        if color.saturationComponent > 0.35, color.brightnessComponent > 0.3 {
                            count += 1
                        }
                    }
                }
                return count
            }
            XCTAssertGreaterThan(try tintedPixels(thinking), 40)
            XCTAssertEqual(try tintedPixels(plain), 0)
        }
    #endif

    /// The product catalogue's preview runtimes, which carry Qwen4's real
    /// capabilities, with Qwen4 and DeepSeek V4.1 Flash on the device, and the
    /// chats and defaults kept where a relaunch reads them.
    private static func model(
        defaults: UserDefaults? = nil, store: ConversationStore? = nil
    ) -> AppModel {
        let storage = StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
        let entries = CatalogFixtures.productPreview
        let snapshot = CatalogFixtures.productPreviewSnapshot
        return AppModel(
            entries: entries,
            catalogSnapshot: snapshot,
            runtimes: .preview(entries: entries),
            store: store ?? ConversationStore(directory: temporaryDirectory()),
            userDefaults: defaults
                ?? UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: storage,
            downloadServices: .preview(entries: entries),
            installed: AppModel.previewInstalledModels(
                models: [.qwen4_35BA3B, .deepseekV41Flash], snapshot: snapshot,
                verification: .fullyVerified, storage: storage),
            seedRecordedRuns: false,
            startDiscovery: false)
    }

    private static func temporaryDirectory() -> URL {
        URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("ThinkingLevelTests-\(UUID().uuidString)", isDirectory: true)
    }
}
