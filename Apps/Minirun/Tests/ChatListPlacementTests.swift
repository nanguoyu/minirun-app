import XCTest

@testable import MinirunApp

/// Where the iPad's chat list goes, how it slides, and when a drag on the
/// chat is its swipe.
final class ChatListPlacementTests: XCTestCase {

    // MARK: Room

    func testTheIPadMiniUprightHasNoRoomAndOnItsSideHas() {
        XCTAssertEqual(ChatListPlacement.resolve(windowWidth: 744), .overChat)
        XCTAssertEqual(ChatListPlacement.resolve(windowWidth: 756), .overChat)
        XCTAssertEqual(ChatListPlacement.resolve(windowWidth: 1_133), .besideChat)
        XCTAssertEqual(ChatListPlacement.resolve(windowWidth: 1_158), .besideChat)
    }

    func testTheLineIsTheChatsMinimumBesideTheList() {
        let line = IPadWorkspaceLayout.sidebarIdealWidth
            + IPadWorkspaceLayout.chatMinimumWidthBesideList
        // The chat's readable column: 720 points of text and 20 either side.
        XCTAssertEqual(IPadWorkspaceLayout.chatMinimumWidthBesideList, 760)
        XCTAssertEqual(line, 1_080)
        XCTAssertEqual(ChatListPlacement.resolve(windowWidth: line), .besideChat)
        XCTAssertEqual(ChatListPlacement.resolve(windowWidth: line - 1), .overChat)
        // Upright, every iPad slides; on its side, every iPad has room.
        XCTAssertEqual(ChatListPlacement.resolve(windowWidth: 834), .overChat)
        XCTAssertEqual(ChatListPlacement.resolve(windowWidth: 1_032), .overChat)
        XCTAssertEqual(ChatListPlacement.resolve(windowWidth: 1_180), .besideChat)
    }

    /// The inspector beside the chat takes its width from the chat's room:
    /// on the iPad mini on its side the list then slides.
    func testTheInspectorBesideTheChatCountsAgainstItsRoom() {
        let inspector = IPadWorkspaceLayout.inspectorIdealWidth
        XCTAssertEqual(ChatListPlacement.resolve(windowWidth: 1_133), .besideChat)
        XCTAssertEqual(
            ChatListPlacement.resolve(windowWidth: 1_133, inspectorWidth: inspector), .overChat)
        XCTAssertEqual(
            ChatListPlacement.resolve(windowWidth: 1_080 + inspector, inspectorWidth: inspector),
            .besideChat)
    }

    func testChoosingAChatTakesTheListAwayOnlyWithoutRoom() {
        XCTAssertFalse(ChatListPlacement.overChat.listShownAfterChoosingChat(wasShown: true))
        XCTAssertTrue(ChatListPlacement.besideChat.listShownAfterChoosingChat(wasShown: true))
        XCTAssertFalse(ChatListPlacement.besideChat.listShownAfterChoosingChat(wasShown: false))
    }

    // MARK: Slide

    func testOverTheChatTheChatKeepsTheWindowsWidthAndMovesAside() {
        for progress in [0, 0.25, 1] as [CGFloat] {
            let slide = ChatListSlide(
                windowWidth: 756, listWidth: 320, placement: .overChat, progress: progress)
            XCTAssertEqual(slide.splitWidth - slide.listWidth, 756, "the chat changed width")
            XCTAssertEqual(slide.offset, -320 * (1 - progress))
        }
    }

    func testBesideTheChatTheChatNarrowsAsTheListComesIn() {
        let hidden = ChatListSlide(
            windowWidth: 1_158, listWidth: 320, placement: .besideChat, progress: 0)
        XCTAssertEqual(hidden.splitWidth - hidden.listWidth, 1_158)
        XCTAssertEqual(hidden.offset, -320)
        let shown = ChatListSlide(
            windowWidth: 1_158, listWidth: 320, placement: .besideChat, progress: 1)
        XCTAssertEqual(shown.splitWidth, 1_158)
        XCTAssertEqual(shown.offset, 0)
        let half = ChatListSlide(
            windowWidth: 1_158, listWidth: 320, placement: .besideChat, progress: 0.5)
        XCTAssertEqual(half.splitWidth + half.offset, 1_158, "the split does not end at the window's edge")
    }

    func testADragFollowsTheFingerAndStopsAtEitherEnd() {
        XCTAssertEqual(ChatListSlide.progress(from: 0, translation: 160, listWidth: 320), 0.5)
        XCTAssertEqual(ChatListSlide.progress(from: 1, translation: -80, listWidth: 320), 0.75)
        XCTAssertEqual(ChatListSlide.progress(from: 0, translation: 900, listWidth: 320), 1)
        XCTAssertEqual(ChatListSlide.progress(from: 1, translation: -900, listWidth: 320), 0)
    }

    func testAReleaseSettlesTheFlicksWayOrTheNearerEnd() {
        XCTAssertTrue(ChatListSlide.settlesShown(progress: 0.2, velocity: 800))
        XCTAssertFalse(ChatListSlide.settlesShown(progress: 0.8, velocity: -800))
        XCTAssertTrue(ChatListSlide.settlesShown(progress: 0.6, velocity: 50))
        XCTAssertFalse(ChatListSlide.settlesShown(progress: 0.4, velocity: -50))
    }

    // MARK: Swipe

    func testASidewaysSwipeGoesTheWayTheListCanMove() {
        let right = CGVector(dx: 600, dy: 40)
        let left = CGVector(dx: -600, dy: 40)
        XCTAssertTrue(ChatListSwipe.begins(velocity: right, isListShown: false, heldFor: 0.05))
        XCTAssertFalse(ChatListSwipe.begins(velocity: left, isListShown: false, heldFor: 0.05))
        XCTAssertTrue(ChatListSwipe.begins(velocity: left, isListShown: true, heldFor: 0.05))
        XCTAssertFalse(ChatListSwipe.begins(velocity: right, isListShown: true, heldFor: 0.05))
    }

    // MARK: What counts as choosing a chat

    /// Opening a chat, the open one included, and starting one bring a chat
    /// to the front; the chat that takes a deleted one's place does not, so
    /// the list stays where the person is deleting.
    @MainActor
    func testAChosenOrNewChatComesToTheFrontAndADeletionsReplacementDoesNot() {
        let model = AppModel.freshForTests()
        let first = model.newConversation()!
        model.rename(first, to: "First")
        let second = model.newConversation()!
        XCTAssertNotEqual(first, second)
        model.rename(second, to: "Second")

        var front = model.chatBroughtToFrontID
        model.openConversation(first)
        XCTAssertNotEqual(model.chatBroughtToFrontID, front, "opening a chat")
        front = model.chatBroughtToFrontID
        model.openConversation(first)
        XCTAssertNotEqual(model.chatBroughtToFrontID, front, "choosing the open chat again")
        front = model.chatBroughtToFrontID
        _ = model.newConversation()
        XCTAssertNotEqual(model.chatBroughtToFrontID, front, "starting a chat")

        model.openConversation(first)
        front = model.chatBroughtToFrontID
        model.delete(first)
        XCTAssertEqual(model.destination, .conversation(model.conversations.first!.id))
        XCTAssertEqual(model.chatBroughtToFrontID, front, "a deletion's replacement")
    }

    func testAScrollOrAHeldFingerIsNotTheSwipe() {
        XCTAssertFalse(
            ChatListSwipe.begins(
                velocity: CGVector(dx: 300, dy: 500), isListShown: false, heldFor: 0.05),
            "a mostly vertical drag is the transcript's scroll")
        XCTAssertFalse(
            ChatListSwipe.begins(
                velocity: CGVector(dx: 600, dy: 0), isListShown: false, heldFor: 0.6),
            "a drag after a hold is a text selection")
    }
}
