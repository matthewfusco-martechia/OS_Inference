// EXP-0017 re-review (correctness-qa): adversarial tests for TurnGate and for the mid-prefill-cancel
// ledger rule of 6de1d43 (ledger := prompt[..<offset] after a cancelled prefill). Pure Swift.
import XCTest

@testable import OscillaRuntime

private actor Trace {
    var ran: [Int] = []
    var active = 0
    var maxActive = 0
    func enter(_ t: Int) { ran.append(t); active += 1; maxActive = max(maxActive, active) }
    func leave() { active -= 1 }
}

final class TurnGateReviewTests: XCTestCase {
    /// 300 tickets, Tasks started in shuffled order, a random third cancelled at random times (queued,
    /// or while running). Every Task finishes (no deadlock), uncancelled turns run in ticket order, and
    /// never two at once.
    func testStress_shuffledStarts_randomCancels_FIFO_mutualExclusion() async {
        for _ in 0 ..< 20 {
            let tickets = TicketDispenser()
            let gate = TurnGate()
            let trace = Trace()
            let ids = (0 ..< 300).map { _ in tickets.take() }
            var tasks: [Int: Task<Void, Never>] = [:]
            for t in ids.shuffled() {
                tasks[t] = Task {
                    await gate.wait(for: t)
                    if !Task.isCancelled {
                        await trace.enter(t)
                        await Task.yield()
                        await trace.leave()
                    }
                    await gate.finish(t)
                }
            }
            for t in ids where Int.random(in: 0 ..< 3) == 0 { tasks[t]?.cancel() }
            for t in ids { await tasks[t]!.value }
            let ran = await trace.ran
            XCTAssertEqual(ran, ran.sorted())
            let maxActive = await trace.maxActive
            XCTAssertLessThanOrEqual(maxActive, 1)
            let served = await gate.served
            XCTAssertEqual(served, 300)
        }
    }

    /// synchronize() semantics: waitUntilServed(upTo: issued) returns only after every earlier ticket,
    /// including ones whose Tasks have not started yet.
    func testWaitUntilServed_waitsForUnstartedEarlierTickets() async {
        let tickets = TicketDispenser()
        let gate = TurnGate()
        let a = tickets.take(), b = tickets.take()
        let upTo = tickets.issued
        let waiter = Task { await gate.waitUntilServed(upTo: upTo); return await gate.served }
        try? await Task.sleep(nanoseconds: 2_000_000)
        Task { await gate.wait(for: b); await gate.finish(b) }
        Task { await gate.wait(for: a); await gate.finish(a) }
        let served = await waiter.value
        XCTAssertEqual(served, 2)
    }

    // MARK: - mid-prefill cancel rule (6de1d43), on a fake cache with known contents

    /// Cancel lands after k whole chunks of the suffix: cache = prompt[..<reused + k*chunk]. The ledger
    /// rule must equal the cache contents, and the next turn - a retry, a different message, a prompt
    /// sharing only part of the kept prefix, or one diverging inside the reused part - must plan
    /// a prefill of exactly prompt2 - min(LCP, prompt2-1) with a cache that still matches the ledger.
    func testMidPrefillCancel_thenRetryOrDifferentPrompt_ledgerMatchesCache() {
        for _ in 0 ..< 3000 {
            let base = (0 ..< Int.random(in: 1 ..< 40)).map { _ in Int.random(in: 0 ..< 5) }
            var ledger = TokenLedger(tokens: base + [90, 91])
            var cache = ledger.tokens
            let prompt1 = base + (0 ..< Int.random(in: 1 ..< 60)).map { _ in Int.random(in: 0 ..< 5) }
            let p = ledger.plan(prompt: prompt1, cacheOffset: cache.count, maxTrimCount: cache.count)
            if p.rebuild { cache = []; ledger.clear() } else { cache.removeLast(p.trimCount) }
            ledger.applied(p, prompt: prompt1)
            // prefill some whole chunks, then the cancel throws
            let chunk = Int.random(in: 1 ..< 8)
            let suffix = prompt1.count - p.reusedTokens
            let done = Swift.min(suffix, chunk * Int.random(in: 0 ... (suffix / chunk + 1)))
            cache += prompt1[p.reusedTokens ..< p.reusedTokens + done]
            // the session's catch block
            let after = cache.count
            XCTAssertTrue(after >= p.reusedTokens && after <= prompt1.count)
            ledger = TokenLedger(tokens: Array(prompt1[..<after]))
            XCTAssertEqual(ledger.tokens, cache)
            // next turn
            var prompt2: [Int]
            switch Int.random(in: 0 ..< 4) {
            case 0: prompt2 = prompt1  // retry
            case 1: prompt2 = Array(prompt1.prefix(Int.random(in: 0 ... prompt1.count))) + [7, 7, 7]  // partial prefix
            case 2: prompt2 = base + [8, 8]  // different message
            default:
                prompt2 = prompt1
                prompt2[Int.random(in: 0 ..< prompt2.count)] = 99  // diverges anywhere, incl. token 0
            }
            let q = ledger.plan(prompt: prompt2, cacheOffset: cache.count, maxTrimCount: cache.count)
            let lcp = longestCommonPrefix(prompt2, ledger.tokens)
            if q.rebuild { cache = [] } else { cache.removeLast(q.trimCount) }
            ledger.applied(q, prompt: prompt2)
            XCTAssertEqual(ledger.tokens, cache)
            XCTAssertEqual(Array(prompt2.prefix(cache.count)), cache)
            let expected = cache.isEmpty && after == 0 ? prompt2.count
                : prompt2.count - Swift.min(lcp, prompt2.count - 1)
            XCTAssertEqual(q.prefillCount(promptCount: prompt2.count), expected)
        }
    }
}
