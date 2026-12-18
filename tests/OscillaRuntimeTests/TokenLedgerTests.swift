import XCTest

@testable import OscillaRuntime

final class TokenLedgerTests: XCTestCase {
    func testLCP_cases() {
        XCTAssertEqual(longestCommonPrefix([], []), 0)
        XCTAssertEqual(longestCommonPrefix([1, 2, 3], [1, 2, 3]), 3)
        XCTAssertEqual(longestCommonPrefix([1, 2, 3], [1, 2]), 2)
        XCTAssertEqual(longestCommonPrefix([1, 2], [1, 2, 3]), 2)
        XCTAssertEqual(longestCommonPrefix([1, 9, 3], [1, 2, 3]), 1)
        XCTAssertEqual(longestCommonPrefix([9], [1]), 0)
    }

    func testPlan_emptyCache_prefillsAll() {
        let p = TokenLedger().plan(prompt: [1, 2, 3], cacheOffset: 0, maxTrimCount: 0)
        XCTAssertEqual(p, TurnPlan(reusedTokens: 0, trimCount: 0, rebuild: false, rebuildReason: nil))
        XCTAssertEqual(p.prefillCount(promptCount: 3), 3)
    }

    func testPlan_extension_appendsSuffixOnly() {
        let l = TokenLedger(tokens: [1, 2, 3])
        let p = l.plan(prompt: [1, 2, 3, 4, 5], cacheOffset: 3, maxTrimCount: 3)
        XCTAssertEqual(p.reusedTokens, 3)
        XCTAssertEqual(p.trimCount, 0)
        XCTAssertFalse(p.rebuild)
        XCTAssertEqual(p.prefillCount(promptCount: 5), 2)
    }

    func testPlan_divergence_trimsToLCP() {
        // cache: prompt + reply with a think stub; re-render dropped the stub at position 3
        let l = TokenLedger(tokens: [1, 2, 3, 7, 7, 4, 5])
        let p = l.plan(prompt: [1, 2, 3, 4, 5, 6], cacheOffset: 7, maxTrimCount: 7)
        XCTAssertEqual(p.reusedTokens, 3)
        XCTAssertEqual(p.trimCount, 4)
        XCTAssertFalse(p.rebuild)
    }

    func testPlan_identicalPrompt_keepsOneTokenToPrefill() {
        let l = TokenLedger(tokens: [1, 2, 3])
        let p = l.plan(prompt: [1, 2, 3], cacheOffset: 3, maxTrimCount: 3)
        XCTAssertEqual(p.reusedTokens, 2)
        XCTAssertEqual(p.trimCount, 1)
        XCTAssertEqual(p.prefillCount(promptCount: 3), 1)
    }

    func testPlan_promptShorterThanLedgerPrefix() {
        let l = TokenLedger(tokens: [1, 2, 3, 4, 5])
        let p = l.plan(prompt: [1, 2, 3], cacheOffset: 5, maxTrimCount: 5)
        XCTAssertEqual(p.reusedTokens, 2)
        XCTAssertEqual(p.trimCount, 3)
    }

    func testPlan_offsetMismatch_rebuilds() {
        let l = TokenLedger(tokens: [1, 2, 3])
        let p = l.plan(prompt: [1, 2, 3, 4], cacheOffset: 4, maxTrimCount: 4)
        XCTAssertTrue(p.rebuild)
        XCTAssertEqual(p.reusedTokens, 0)
    }

    func testPlan_trimBeyondLimit_rebuilds() {
        let l = TokenLedger(tokens: [1, 2, 3, 4])
        let p = l.plan(prompt: [1, 9], cacheOffset: 4, maxTrimCount: 2)
        XCTAssertTrue(p.rebuild)
    }

    func testPlan_noCommonPrefix_rebuilds() {
        let l = TokenLedger(tokens: [1, 2])
        let p = l.plan(prompt: [5, 6], cacheOffset: 2, maxTrimCount: 2)
        XCTAssertTrue(p.rebuild)
    }

    func testApplied_setsLedgerToReusedPrefix() {
        var l = TokenLedger(tokens: [1, 2, 3, 7, 7])
        let prompt = [1, 2, 3, 4]
        let p = l.plan(prompt: prompt, cacheOffset: 5, maxTrimCount: 5)
        l.applied(p, prompt: prompt)
        XCTAssertEqual(l.tokens, [1, 2, 3])
    }

    func testReconcile_normal_includesFedStopToken() {
        var l = TokenLedger()
        let r = l.reconcile(prompt: [1, 2], recorded: [10, 11, 99], cacheOffset: 5)
        XCTAssertEqual(r, .aligned(committed: 3, excess: 0))
        XCTAssertEqual(l.tokens, [1, 2, 10, 11, 99])
    }

    func testReconcile_cancel_inFlightTokenIsExcess() {
        // cancel: one more step was fed than the loop reported
        var l = TokenLedger()
        let r = l.reconcile(prompt: [1, 2], recorded: [10, 11], cacheOffset: 5)
        XCTAssertEqual(r, .aligned(committed: 2, excess: 1))
        XCTAssertEqual(l.tokens, [1, 2, 10, 11])
    }

    func testReconcile_cacheShorterThanRecorded_commitsWhatCacheHolds() {
        var l = TokenLedger()
        let r = l.reconcile(prompt: [1, 2], recorded: [10, 11, 12], cacheOffset: 3)
        XCTAssertEqual(r, .aligned(committed: 1, excess: 0))
        XCTAssertEqual(l.tokens, [1, 2, 10])
    }

    func testReconcile_cancelBeforeAnyToken() {
        var l = TokenLedger()
        let r = l.reconcile(prompt: [1, 2, 3], recorded: [], cacheOffset: 3)
        XCTAssertEqual(r, .aligned(committed: 0, excess: 0))
        XCTAssertEqual(l.tokens, [1, 2, 3])
    }

    func testReconcile_cacheShorterThanPrompt_invalid() {
        var l = TokenLedger(tokens: [1])
        let r = l.reconcile(prompt: [1, 2, 3], recorded: [], cacheOffset: 2)
        guard case .invalid = r else { return XCTFail("expected invalid") }
        XCTAssertEqual(l.tokens, [])
    }

    /// After a cancel the next turn must reuse everything up to the divergence, not rebuild.
    func testCancelThenNextTurn_reusesPrefix() {
        var l = TokenLedger()
        let p1 = [1, 2, 3, 4]
        l.applied(l.plan(prompt: p1, cacheOffset: 0, maxTrimCount: 0), prompt: p1)
        _ = l.reconcile(prompt: p1, recorded: [20, 21], cacheOffset: 7)  // 1 in flight
        let p2 = [1, 2, 3, 4, 5, 6]  // retry renders the user turn again with a new message
        let plan = l.plan(prompt: p2, cacheOffset: 6, maxTrimCount: 6)
        XCTAssertFalse(plan.rebuild)
        XCTAssertEqual(plan.reusedTokens, 4)
        XCTAssertEqual(plan.trimCount, 2)
    }
}
