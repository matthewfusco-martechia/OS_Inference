import XCTest

@testable import OscillaRuntime

/// T-0014: the effective build trace decides "same sequence of forward calls" (ADR 0004 amendment 1).
/// Scenarios mirror the session's call pattern: prefill chunks (balanced 512 upstream), the last
/// prompt token(s) fed by the iterator's first step, then one call per decoded token.
final class BuildTraceTests: XCTestCase {
    /// Records a turn the way the session does: chunks, then the iterator's first step, then decode.
    private func turn(
        _ t: inout BuildTrace, from start: Int, chunks: [Int], firstStep: Int, decoded: Int
    ) {
        var o = start
        for c in chunks {
            t.forward(offsetBefore: o, tokensFed: c)
            o += c
        }
        t.forward(offsetBefore: o, tokensFed: firstStep)
        o += firstStep
        for _ in 0 ..< decoded {
            t.forward(offsetBefore: o, tokensFed: 1)
            o += 1
        }
    }

    func testPlainReplay_identicalCallSequencesGiveEqualTraces() {
        var a = BuildTrace(), b = BuildTrace()
        turn(&a, from: 0, chunks: [480, 480], firstStep: 1, decoded: 3)
        turn(&b, from: 0, chunks: [480, 480], firstStep: 1, decoded: 3)
        // next turn: trim back to the divergence (the template re-render), then extend
        a.trim(to: 961)
        b.trim(to: 961)
        turn(&a, from: 961, chunks: [], firstStep: 40, decoded: 2)
        turn(&b, from: 961, chunks: [], firstStep: 40, decoded: 2)
        XCTAssertEqual(a.effective, b.effective)
        XCTAssertEqual(a.length, 1003)
        XCTAssertEqual(a.effectiveJSON.first, [0, 480])
    }

    func testTrim_dropsLaterCallsAndMarksStraddlingCallTruncated() {
        var t = BuildTrace()
        turn(&t, from: 0, chunks: [512], firstStep: 100, decoded: 2)  // calls: [0,512] [512,100] [612,1] [613,1]
        t.trim(to: 600)
        XCTAssertEqual(t.effectiveJSON, [[0, 512], [512, 100, 88]])
        XCTAssertEqual(t.length, 600)
        XCTAssertEqual(t.logJSON.last?.first as? String, "trim")
        // a truncated call is not the same as an untruncated call of the kept length
        var u = BuildTrace()
        u.forward(offsetBefore: 0, tokensFed: 512)
        u.forward(offsetBefore: 512, tokensFed: 88)
        XCTAssertNotEqual(t.effective, u.effective)
    }

    /// Mid-prefill cancel and retry: the cancelled attempt keeps whole chunks; the retry prefills the
    /// remainder with different boundaries, so the trace differs from the no-event run.
    func testMidPrefillCancelAndRetry_differsFromNoEvent() {
        var noEvent = BuildTrace()
        turn(&noEvent, from: 0, chunks: [440, 440, 440], firstStep: 1, decoded: 0)  // 1,321-token prompt

        var event = BuildTrace()
        event.forward(offsetBefore: 0, tokensFed: 440)  // cancelled after the first chunk
        // retry: the ledger is the 440-token prefix; the remainder is chunked afresh
        turn(&event, from: 440, chunks: [440, 440], firstStep: 1, decoded: 0)
        XCTAssertEqual(event.length, noEvent.length)
        XCTAssertEqual(event.effective, noEvent.effective)  // same boundaries here by construction

        var event2 = BuildTrace()
        event2.forward(offsetBefore: 0, tokensFed: 440)
        turn(&event2, from: 440, chunks: [], firstStep: 881, decoded: 0)  // remainder in one call
        XCTAssertNotEqual(event2.effective, noEvent.effective)
    }

    /// Cancel mid-stream then retry with the same prompt: the retry trims to prompt - 1 and re-feeds the
    /// last prompt token alone, so the trace differs from the no-event run (which fed it in a chunk).
    func testMidStreamCancelRetry_lastPromptTokenAlone() {
        var noEvent = BuildTrace()
        turn(&noEvent, from: 0, chunks: [], firstStep: 300, decoded: 5)
        noEvent.trim(to: 300)

        var event = BuildTrace()
        turn(&event, from: 0, chunks: [], firstStep: 300, decoded: 8)  // cancelled attempt
        event.trim(to: 299)  // retry keeps prompt - 1
        turn(&event, from: 299, chunks: [], firstStep: 1, decoded: 5)
        event.trim(to: 300)
        XCTAssertEqual(event.effectiveJSON, [[0, 300, 299], [299, 1]])
        XCTAssertNotEqual(event.effective, noEvent.effective)
        XCTAssertEqual(event.length, noEvent.length)
    }

    /// Rejected tool call: the reply is kept as plain text, so the next turn trims to the divergence and
    /// extends; no reset.
    func testRejectedToolCall_trimThenExtend_noReset() {
        var t = BuildTrace()
        turn(&t, from: 0, chunks: [], firstStep: 200, decoded: 30)
        t.trim(to: 205)
        turn(&t, from: 205, chunks: [], firstStep: 43, decoded: 4)
        XCTAssertFalse(t.log.contains(.reset))
        XCTAssertEqual(t.effectiveJSON.prefix(6).map { $0 }, [[0, 200], [200, 1], [201, 1], [202, 1], [203, 1], [204, 1]])
        XCTAssertEqual(t.length, 205 + 43 + 4)
    }

    func testReset_emptiesEffectiveKeepsLog() {
        var t = BuildTrace()
        t.forward(offsetBefore: 0, tokensFed: 10)
        t.reset()
        t.forward(offsetBefore: 0, tokensFed: 4)
        XCTAssertEqual(t.effectiveJSON, [[0, 4]])
        XCTAssertEqual(t.log.count, 3)
    }

    func testZeroTokenForward_isIgnored() {
        var t = BuildTrace()
        t.forward(offsetBefore: 0, tokensFed: 0)
        XCTAssertTrue(t.log.isEmpty)
    }
}
