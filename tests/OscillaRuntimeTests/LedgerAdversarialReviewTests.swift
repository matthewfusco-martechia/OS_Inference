// EXP-0017 review (correctness-qa): adversarial tests of the pure ledger/planner logic.
// The GPU path is exercised by experiments/EXP-0017/review/run_review.sh; these cover the cases the
// runner cannot express. A fake cache holds the actual token IDs, so "ledger == cache contents" is
// checked exactly, not just "ledger.count == offset".
import XCTest

@testable import OscillaRuntime

/// Mirrors OscillaSession.turn's protocol (plan -> trim/rebuild -> applied -> prefill -> generate ->
/// reconcile -> trim excess) on a cache whose contents are known.
private struct FakeSession {
    var cache: [Int] = []
    var ledger = TokenLedger()
    var maxTrimOverride: Int? = nil  // e.g. a rotating cache that cannot rewind

    struct Result { var plan: TurnPlan; var prefilled: Int; var committed: Int }

    /// `generate`: tokens the generator returns; `fedBeforeStop`: how many of them were fed to the
    /// cache before the loop stopped (normally == returned count); `inFlight`: extra positions fed but
    /// never returned (the pipelined step after cancel).
    mutating func turn(prompt: [Int], returned: [Int], inFlight: [Int] = []) -> Result {
        var plan = ledger.plan(
            prompt: prompt, cacheOffset: cache.count, maxTrimCount: maxTrimOverride ?? cache.count)
        if !plan.rebuild && plan.trimCount > 0 {
            cache.removeLast(plan.trimCount)
            if cache.count != plan.reusedTokens {
                plan = TurnPlan(reusedTokens: 0, trimCount: 0, rebuild: true)
            }
        }
        if plan.rebuild { cache = []; ledger.clear() }
        ledger.applied(plan, prompt: prompt)
        cache += prompt[plan.reusedTokens...]
        cache += returned + inFlight
        var committed = 0
        switch ledger.reconcile(prompt: prompt, recorded: returned, cacheOffset: cache.count) {
        case .aligned(let c, let excess):
            committed = c
            cache.removeLast(excess)
        case .invalid:
            cache = []
        }
        return Result(plan: plan, prefilled: prompt.count - plan.reusedTokens, committed: committed)
    }
}

final class LedgerAdversarialReviewTests: XCTestCase {
    // Chat-shaped token streams: S system, U user, A assistant header, E im_end.
    let S = [100, 1, 2, 3], A = [101, 7], E = 102

    func testCancelBeforeFirstToken_retryPrefillsOneToken() {
        var s = FakeSession()
        let p = S + [101, 50, 51, E] + A
        _ = s.turn(prompt: p, returned: [])  // cancelled during prefill: nothing returned
        XCTAssertEqual(s.cache, s.ledger.tokens)
        XCTAssertEqual(s.ledger.tokens, p)
        let r = s.turn(prompt: p, returned: [9, 9, E])  // retry of the same prompt
        XCTAssertEqual(r.prefilled, 1)
        XCTAssertEqual(r.plan.trimCount, 1)
        XCTAssertEqual(s.cache, s.ledger.tokens)
    }

    func testCancelAtFirstToken_withInFlightStep_isTrimmed() {
        var s = FakeSession()
        let p = S + [101, 50, E] + A
        _ = s.turn(prompt: p, returned: [9], inFlight: [8])
        XCTAssertEqual(s.ledger.tokens, p + [9])
        XCTAssertEqual(s.cache, s.ledger.tokens)
    }

    func testCancelAfterStopToken_keepsStop() {
        var s = FakeSession()
        let p = S + [101, 50, E] + A
        _ = s.turn(prompt: p, returned: [9, 10, E])
        XCTAssertEqual(s.ledger.tokens.last, E)
        XCTAssertEqual(s.cache, s.ledger.tokens)
    }

    func testTwoCancelsInARow_thenRetry() {
        var s = FakeSession()
        let p = S + [101, 50, E] + A
        _ = s.turn(prompt: p, returned: [9, 9], inFlight: [9])
        _ = s.turn(prompt: p, returned: [9, 9, 9, 9])
        let r = s.turn(prompt: p, returned: [9, E])
        XCTAssertEqual(r.prefilled, 1)
        XCTAssertFalse(r.plan.rebuild)
        XCTAssertEqual(s.cache, s.ledger.tokens)
    }

    func testCancelThenDifferentUserMessage_trimsGenerationPromptAndPartialReply() {
        var s = FakeSession()
        let p1 = S + [101, 50, E] + A
        _ = s.turn(prompt: p1, returned: [9, 9, 9])
        // Transcript unchanged by the cancel; the new message replaces the old pending one.
        let p2 = S + [101, 60, 61, E] + A
        let r = s.turn(prompt: p2, returned: [5, E])
        XCTAssertEqual(r.plan.reusedTokens, S.count + 1)
        XCTAssertEqual(r.plan.trimCount, p1.count + 3 - (S.count + 1))
        XCTAssertEqual(s.cache, s.ledger.tokens)
    }

    func testDivergenceAtTokenZero_rebuilds() {
        var s = FakeSession()
        _ = s.turn(prompt: S + A, returned: [9, E])
        let r = s.turn(prompt: [200] + S.dropFirst() + A, returned: [E])
        XCTAssertTrue(r.plan.rebuild)  // "no common prefix": correct, equivalent to trim-to-0
        XCTAssertEqual(r.prefilled, S.count + A.count)
        XCTAssertEqual(s.cache, s.ledger.tokens)
    }

    func testDivergenceAtLastToken_trimsOne() {
        var s = FakeSession()
        let p = S + [101, 50, E] + A
        _ = s.turn(prompt: p, returned: [])
        var p2 = p
        p2[p2.count - 1] = 999
        let r = s.turn(prompt: p2, returned: [E])
        XCTAssertEqual(r.plan.reusedTokens, p.count - 1)
        XCTAssertEqual(r.prefilled, 1)
        XCTAssertEqual(s.cache, s.ledger.tokens)
    }

    func testEmptyPrompt_rebuildsInsteadOfTrapping() {
        let l = TokenLedger(tokens: [1, 2])
        let p = l.plan(prompt: [], cacheOffset: 2, maxTrimCount: 2)
        XCTAssertTrue(p.rebuild)
    }

    func testPromptIsStrictPrefixOfLedger_keepsLastPromptTokenToPrefill() {
        var s = FakeSession()
        _ = s.turn(prompt: [1, 2, 3, 4, 5], returned: [6, 7])
        let r = s.turn(prompt: [1, 2, 3], returned: [8])
        XCTAssertEqual(r.plan.reusedTokens, 2)
        XCTAssertEqual(r.plan.trimCount, 5)
        XCTAssertEqual(s.cache, s.ledger.tokens)
    }

    func testUntrimmableCache_fallsBackToRebuild() {
        var s = FakeSession()
        _ = s.turn(prompt: [1, 2, 3, 4], returned: [5, 6])
        s.maxTrimOverride = 0
        let r = s.turn(prompt: [1, 2, 3, 9], returned: [7])
        XCTAssertTrue(r.plan.rebuild)
        XCTAssertEqual(s.cache, s.ledger.tokens)
        // Pure extension needs no trim and is still reused.
        let r2 = s.turn(prompt: s.ledger.tokens + [10], returned: [11])
        XCTAssertFalse(r2.plan.rebuild)
    }

    func testReconcile_cacheShorterThanPrompt_isInvalidAndClears() {
        var l = TokenLedger(tokens: [1, 2, 3])
        XCTAssertEqual(
            l.reconcile(prompt: [1, 2, 3, 4], recorded: [], cacheOffset: 3),
            .invalid(reason: "cache offset 3 < prompt 4"))
        XCTAssertEqual(l.count, 0)
    }

    /// Review note (documents current behaviour): with cacheOffset == 0 the planner returns "reuse 0,
    /// no rebuild" even if the ledger is non-empty, and the session keeps the existing cache object.
    /// Safe only if offset 0 means "empty". For upstream MambaCache (offset never advances) the
    /// session is saved by reconcile(): cacheOffset 0 < prompt -> .invalid -> cache dropped after
    /// every turn, i.e. a silent full rebuild per turn rather than corruption.
    func testHazard_zeroOffsetWithNonEmptyLedger_isNotARebuild() {
        let l = TokenLedger(tokens: [1, 2, 3])
        let p = l.plan(prompt: [1, 2, 3, 4], cacheOffset: 0, maxTrimCount: 0)
        XCTAssertFalse(p.rebuild)
        XCTAssertEqual(p.reusedTokens, 0)
    }

    /// Property test: random sequences of turns with random cancels, in-flight steps, rewrites
    /// (divergence at random positions) and identical retries. The ledger must equal the cache
    /// contents after every turn, never reuse a token it does not hold, and never prefill more than
    /// the minimum (prompt - min(LCP, prompt-1)) unless it rebuilt for a reason the oracle sees too.
    func testProperty_ledgerEqualsCacheContents_andPrefillIsMinimal() {
        var rng = SystemRandomNumberGenerator()
        for _ in 0 ..< 2000 {
            var s = FakeSession()
            var transcript = S
            for _ in 0 ..< 12 {
                var prompt = transcript + [101, Int.random(in: 20 ..< 30, using: &rng), E] + A
                if Int.random(in: 0 ..< 5, using: &rng) == 0, prompt.count > 1 {
                    let i = Int.random(in: 0 ..< prompt.count, using: &rng)
                    prompt[i] = 500 + i  // a re-render that differs at position i
                }
                let n = Int.random(in: 0 ..< 6, using: &rng)
                let cancel = Bool.random(using: &rng)
                let returned = (0 ..< n).map { _ in Int.random(in: 30 ..< 40, using: &rng) }
                    + (cancel ? [] : [E])
                let inFlight = cancel && n > 0 && Bool.random(using: &rng) ? [41] : []
                let before = s.ledger.tokens
                let r = s.turn(prompt: prompt, returned: returned, inFlight: inFlight)
                XCTAssertEqual(s.cache, s.ledger.tokens)
                XCTAssertEqual(s.ledger.tokens, prompt + returned)
                let oracle = before.isEmpty ? prompt.count
                    : prompt.count - Swift.min(longestCommonPrefix(prompt, before), prompt.count - 1)
                XCTAssertEqual(r.prefilled, oracle)
                if !cancel { transcript = prompt + returned }
            }
        }
    }
}
