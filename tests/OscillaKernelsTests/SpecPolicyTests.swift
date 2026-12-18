// EXP-0045: adaptive2 width policy (Sources/OscillaCore/plan/SpecPolicy.swift).
// Model-free state-machine tests (no GPU, no model):
//   (a) the guard: with drafts that are always wrong (the prior says they are good), the modelled loss of verify passes
//       never exceeds 2 % of the emitted tokens plus one pass; also with a regime that flips every 30 tokens;
//   (b) recovery: one miss inside a long copy run does not shut speculation off; the width is back to 8 and 16 soon;
//   (c) hysteresis: a first lucky hit does not open width 8 or 16;
//   (d) determinism: identical traces give identical decisions and identical state;
//   (e) the cost tables reproduce the EXP-0045 fit (sim/fit_params.json) and the EXP-0034 Stage D phone ms per M rows.
// Model test (skips without the model): (f) speculation with adaptive2 == plain greedy, token for token, and leaves
// the same cache length.
import Foundation
import XCTest

@testable import OscillaCore

final class SpecPolicyTests: XCTestCase {
    /// Drives the policy like SpecDecoder without a model: at emitted index i the draft is draftAt(i) (with its match
    /// length); a verify pass accepts the longest prefix equal to truth; plain decoding emits truth[i]. Plain tokens
    /// are emitted one at a time with the stretch-internal choose (inStretch true) after each, like SpecDecoder's
    /// onResult; a stop takes effect one token later (K = 2 in flight). Returns the decision log (d per choose call).
    @discardableResult
    func drive(
        _ p: inout Adaptive2Policy, truth: [UInt32], promptCount: Int = 600,
        draftAt: (Int) -> (draft: [UInt32], matchLength: Int), onPass: ((Int, Int, Int) -> Void)? = nil
    ) -> [Int] {
        var log: [Int] = []
        var i = 0
        let n = truth.count
        while i < n {
            let cap = min(p.maxWidth - 1, n - i - 1)
            var pr = draftAt(i)
            if pr.draft.count > cap { pr.draft = Array(pr.draft.prefix(max(cap, 0))) }
            var d = 0
            if !pr.draft.isEmpty {
                d = p.choose(draft: pr.draft, matchLength: pr.matchLength, context: promptCount + 1 + i, inStretch: false)
                log.append(d)
            }
            if d > 0 {
                var a = 0
                while a < d && i + a < n && pr.draft[a] == truth[i + a] { a += 1 }
                let out = Array(truth[i ..< min(n, i + a + 1)])
                p.observeVerify(
                    matchLength: pr.matchLength, drafted: d, accepted: a, context: promptCount + 1 + i, emitted: out)
                onPass?(i, d, a)
                i += out.count
                continue
            }
            // plain stretch: at least two tokens (the stop takes effect one token later)
            var stopped = false
            while i < n {
                p.observePlainToken(truth[i])
                i += 1
                if stopped || i >= n { break }
                let k = min(p.maxWidth - 1, n - i - 1)
                if k <= 0 { continue }
                var q = draftAt(i)
                if q.draft.count > k { q.draft = Array(q.draft.prefix(k)) }
                if q.draft.isEmpty { continue }
                let ds = p.choose(draft: q.draft, matchLength: q.matchLength, context: promptCount + 1 + i, inStretch: true)
                log.append(ds)
                if ds > 0 { stopped = true }
            }
        }
        return log
    }

    func pseudoRandomTokens(_ n: Int, seed: UInt64) -> [UInt32] {
        var r = seed
        return (0 ..< n).map { _ in
            r = r &* 6364136223846793005 &+ 1442695040888963407
            return UInt32(1000 + (r >> 33) % 30000)
        }
    }

    /// Modelled loss bound of the guard: eps * emitted plus the worst single pass (16 rows, all rejected).
    func onePassLoss(_ p: Adaptive2Policy, context: Int) -> Double {
        p.cost.costUnits(rows: p.maxWidth, context: context) - 1
    }

    // (a)
    func testGuardBoundsLossWhenDraftsAreAlwaysWrong() {
        for cost in [SpecCostModel.m4, SpecCostModel.iPhone] {
            for m in [2, 3, 5, 8, 12, 20] {
                let truth = pseudoRandomTokens(2000, seed: UInt64(m))
                var p = Adaptive2Policy(maxWidth: 16, cost: cost)
                // the draft never predicts the next token (first token wrong, the rest arbitrary)
                drive(&p, truth: truth) { i in
                    ((0 ..< 15).map { truth[i] &+ 1 &+ UInt32($0) }, m)
                }
                let bound = p.eps * Double(p.emitted) + onePassLoss(p, context: 2600)
                print("[EXP-0045 guard] wrong drafts m \(m) cost t0 \(cost.t0): passes \(p.passes), ledger "
                      + "\(String(format: "%.2f", p.ledger)), worst slack \(String(format: "%.2f", p.worstSlack)), "
                      + "bound \(String(format: "%.2f", bound))")
                XCTAssertEqual(p.emitted, truth.count)
                XCTAssertGreaterThanOrEqual(p.ledger, -bound, "m \(m)")
                XCTAssertGreaterThanOrEqual(p.worstSlack, -onePassLoss(p, context: 2600), "m \(m)")
                XCTAssertLessThan(Double(p.passes), 0.05 * Double(truth.count), "m \(m): wrong drafts keep being verified")
            }
        }
    }

    func testGuardBoundsLossWhenRegimeFlips() {
        let truth = pseudoRandomTokens(3000, seed: 77)
        var p = Adaptive2Policy(maxWidth: 16, cost: .m4)
        // 30 tokens of perfect drafts, 30 tokens of wrong drafts, alternating
        drive(&p, truth: truth) { i in
            let good = (i / 30) % 2 == 0
            let d = (0 ..< 15).map { j in i + j < truth.count ? truth[i + j] : 7 }
            return good ? (d, 16) : (d.map { $0 &+ 3 }, 16)
        }
        XCTAssertGreaterThanOrEqual(p.worstSlack, -onePassLoss(p, context: 3600))
        XCTAssertGreaterThan(p.ledger, 0, "copy half should pay for itself")
    }

    // (b)
    func testRecoversAfterOneMiss() {
        let truth = pseudoRandomTokens(600, seed: 5)
        let missAt = 300
        var p = Adaptive2Policy(maxWidth: 16, cost: .iPhone)
        var passesAfterMiss: [(at: Int, d: Int, a: Int)] = []
        drive(&p, truth: truth, draftAt: { i in
            var d = (0 ..< 15).map { j in i + j < truth.count ? truth[i + j] : 7 }
            if i <= missAt && missAt < i + 15 { d[missAt - i] = d[missAt - i] &+ 1 }  // one wrong token at missAt
            return (d, 16)
        }, onPass: { i, d, a in if i > missAt { passesAfterMiss.append((at: i, d: d, a: a)) } })
        XCTAssertFalse(passesAfterMiss.isEmpty)
        // speculation resumes immediately after the miss and reaches width 8, then 16, within a few passes
        XCTAssertLessThanOrEqual(passesAfterMiss[0].at, missAt + 3, "first pass after the miss at \(passesAfterMiss[0].at)")
        let w8 = passesAfterMiss.first { $0.d >= 7 }
        let w16 = passesAfterMiss.first { $0.d >= 15 }
        print("[EXP-0045 recovery] first pass after miss at \(passesAfterMiss[0].at) d \(passesAfterMiss[0].d); "
              + "width 8 at \(w8?.at ?? -1), width 16 at \(w16?.at ?? -1)")
        XCTAssertNotNil(w8)
        XCTAssertNotNil(w16)
        XCTAssertLessThanOrEqual(w8?.at ?? .max, missAt + 20)
        XCTAssertLessThanOrEqual(w16?.at ?? .max, missAt + 60)
    }

    // (c)
    func testLuckyHitDoesNotOpenWideWidths() {
        var p = Adaptive2Policy(maxWidth: 16, cost: .iPhone)
        let draft = (0 ..< 15).map { UInt32(5000 + $0) }
        let d1 = p.choose(draft: draft, matchLength: 20, context: 600, inStretch: false)
        XCTAssertGreaterThan(d1, 0, "a long match is worth a narrow pass")
        XCTAssertLessThanOrEqual(d1, 3, "width 8 needs a confirmed run")
        p.observeVerify(matchLength: 20, drafted: d1, accepted: d1, context: 600, emitted: Array(draft.prefix(d1)) + [1])
        XCTAssertEqual(p.runLength, d1)
        let d2 = p.choose(draft: draft, matchLength: 20, context: 600 + d1 + 1, inStretch: false)
        if p.runLength < p.r8 { XCTAssertLessThanOrEqual(d2, 3) }
        XCTAssertLessThanOrEqual(d2, 7, "width 16 needs a run of \(p.r16)")
        // a miss resets the run
        p.observeVerify(matchLength: 20, drafted: d2, accepted: 0, context: 610, emitted: [2])
        XCTAssertEqual(p.runLength, 0)
    }

    // (d)
    func testIdenticalDecisionsForIdenticalTraces() {
        let truth = pseudoRandomTokens(1500, seed: 11)
        let draftAt: (Int) -> (draft: [UInt32], matchLength: Int) = { i in
            // mixed regime: good drafts in some windows, partially wrong elsewhere, match length varies
            let good = (i / 47) % 3 != 1
            var d = (0 ..< 15).map { j in i + j < truth.count ? truth[i + j] : 7 }
            if !good { d[(i * 7) % 15] = d[(i * 7) % 15] &+ 1 }
            if (i / 13) % 5 == 4 { return ([], 0) }
            return (d, 2 + (i * 31) % 20)
        }
        var p1 = Adaptive2Policy(maxWidth: 16, cost: .m4)
        var p2 = Adaptive2Policy(maxWidth: 16, cost: .m4)
        let l1 = drive(&p1, truth: truth, draftAt: draftAt)
        let l2 = drive(&p2, truth: truth, draftAt: draftAt)
        XCTAssertEqual(l1, l2)
        XCTAssertEqual(p1.decisions, p2.decisions)
        XCTAssertEqual(p1.ledger, p2.ledger)
        XCTAssertEqual(p1.s, p2.s)
        XCTAssertEqual(p1.n, p2.n)
        XCTAssertGreaterThan(p1.passes, 0)
        XCTAssertGreaterThan(p1.shadowObservations, 0)
    }

    // (e)
    func testCostTablesReproduceTheFit() {
        // M4 c(M) at C = 200 (sim): M2 1.31, M4 1.92, M8 3.14, M16 5.58
        let m4 = SpecCostModel.m4
        for (M, c) in [(2, 1.31), (4, 1.92), (8, 3.14), (16, 5.58)] {
            XCTAssertEqual(m4.costUnits(rows: M, context: 200), c, accuracy: 0.01, "M4 M \(M)")
        }
        // iPhone ms per M-row verify at C = 512 (sim; EXP-0034 Stage D measured 6.1, 9.0, 15.8, 30.0)
        let ph = SpecCostModel.iPhone
        for (M, ms) in [(2, 6.16), (4, 9.41), (8, 15.9), (16, 28.9)] {
            XCTAssertEqual(ph.verifyMs(rows: M, context: 512), ms, accuracy: 0.06, "iPhone M \(M)")
        }
        XCTAssertEqual(SpecCostModel.forGPUClass("p"), ph)
        XCTAssertEqual(SpecCostModel.forGPUClass("g"), m4)
        XCTAssertEqual(SpecCostModel.forGPUClass("s").twoPassKeys, 1024)
    }

    // (f)
    nonisolated(unsafe) static var shared: NativeQwen3?
    func model() throws -> NativeQwen3 {
        if let m = Self.shared { return m }
        guard let dir = NativeQwen3.defaultModelDirectory() else { throw XCTSkip("model not in HF cache") }
        let m = try NativeQwen3(modelDirectory: dir, maxContext: 1280)
        Self.shared = m
        return m
    }

    func prefill(_ r: PlanRunner, _ prompt: [UInt32]) throws -> UInt32 {
        r.model.reset()
        var first: UInt32 = 0
        let n = prompt.count
        try r.run(
            first: prompt[0], steps: n, forced: { i in i < n - 1 ? Int(prompt[i + 1]) : nil },
            onResult: { _, tok, _ in
                first = tok
                return true
            })
        return first
    }

    func testSpecIdenticalWithAdaptive2() throws {
        let m = try model()
        let r = try PlanRunner(model: m, inflight: 2)
        var rnd: UInt64 = 0x9E3779B97F4A7C15
        var small: [UInt32] = []
        for _ in 0 ..< 300 {
            rnd = rnd &* 6364136223846793005 &+ 1442695040888963407
            small.append(UInt32(1000 + (rnd >> 33) % 12))
        }
        let prompts: [(String, [UInt32], Int)] = [
            ("repetitive", (0 ..< 120).map { UInt32(($0 * 7919 + 13) % 20000 + 1000) }, 200),
            ("small-alphabet", small, 160),
        ]
        let v = try VerifyRunner(model: m, maxM: 16)
        for (label, prompt, gen) in prompts {
            let first = try prefill(r, prompt)
            var plain: [UInt32] = []
            try r.run(
                first: first, steps: gen, forced: { _ in nil },
                onResult: { _, tok, _ in
                    plain.append(tok)
                    return true
                })
            for w in [4, 8, 16] {
                for gpuClass: Character in ["g", "p"] {
                    let f2 = try prefill(r, prompt)
                    XCTAssertEqual(f2, first)
                    let spec = try SpecDecoder(
                        model: m, width: w, ngramMax: 3, ngramMin: 2, verifier: v, plainInflight: 2, adaptive2: true,
                        costModel: .forGPUClass(gpuClass))
                    spec.recordTrace = true
                    var out: [UInt32] = []
                    let st = try spec.generate(
                        prompt: prompt, first: first, count: gen,
                        onEmit: { toks in
                            out.append(contentsOf: toks)
                            return true
                        })
                    let p2 = try XCTUnwrap(spec.lastPolicy2)
                    print("[EXP-0045 identity] \(label) width \(w) cost \(gpuClass): identical \(out == plain), passes "
                          + "\(st.passes), accepted \(st.accepted), plain \(st.plainTokens) in \(st.plainStretches) "
                          + "stretches, decisions \(p2.decisions), ledger \(String(format: "%.2f", p2.ledger))")
                    XCTAssertEqual(out, plain, "\(label) width \(w) cost \(gpuClass)")
                    XCTAssertEqual(st.emitted, gen)
                    XCTAssertEqual(m.position, prompt.count + gen)
                    XCTAssertEqual(spec.lastTrace.filter { $0.kind == "v" }.count, st.passes)
                    XCTAssertEqual(spec.lastTrace.filter { $0.kind == "s" }.reduce(0) { $0 + $1.plainTokens }, st.plainTokens)
                }
            }
        }
    }

    // EXP-0049: adaptive2 state persists across the segments of one generation.
    func testContinuationPredicate() {
        let h: [UInt32] = [5, 6, 7, 8]
        XCTAssertTrue(SpecDecoder.continues(h, prompt: [5, 6, 7], first: 8))
        XCTAssertFalse(SpecDecoder.continues(h, prompt: [5, 6, 7], first: 9), "other next token")
        XCTAssertFalse(SpecDecoder.continues(h, prompt: [5, 6, 9], first: 8), "other history")
        XCTAssertFalse(SpecDecoder.continues(h, prompt: [5, 6], first: 7), "shorter than the stream")
        XCTAssertFalse(SpecDecoder.continues(h, prompt: [5, 6, 7, 8], first: 1), "tokens the decoder never produced")
        XCTAssertFalse(SpecDecoder.continues([], prompt: [], first: 5), "no previous call")
    }

    /// Segments in the call shape of EXP-0042's in-place growth loop (nativeGenerateInPlaceAware): prompt +
    /// emitted.dropLast(), first = emitted.last, where emitted starts with the first token. The output must equal plain
    /// greedy, the policy's counters must span every segment (a restart would leave only the last segment's), the trace
    /// must be one continuous record of the whole generation, and a call that does not continue the stream must start
    /// from the prior again.
    func testAdaptive2StateCarriesAcrossSegments() throws {
        let m = try model()
        let r = try PlanRunner(model: m, inflight: 2)
        let v = try VerifyRunner(model: m, maxM: 16)
        let prompt = (0 ..< 120).map { UInt32(($0 * 7919 + 13) % 20000 + 1000) }
        let gen = 200
        let first = try prefill(r, prompt)
        var plain: [UInt32] = []
        try r.run(
            first: first, steps: gen, forced: { _ in nil },
            onResult: { _, tok, _ in
                plain.append(tok)
                return true
            })
        for (w, segs) in [(16, [70, 1, 129]), (8, [37, 163])] {
            XCTAssertEqual(segs.reduce(0, +), gen)
            XCTAssertEqual(try prefill(r, prompt), first)
            let spec = try SpecDecoder(
                model: m, width: w, ngramMax: 3, ngramMin: 2, verifier: v, plainInflight: 2, adaptive2: true,
                costModel: .m4)
            spec.recordTrace = true
            var emitted: [UInt32] = [first]
            var passes = 0, draftPasses = 0, plainTokens = 0
            for (i, n) in segs.enumerated() {
                let st = try spec.generate(
                    prompt: emitted.count == 1 ? prompt : prompt + emitted.dropLast(), first: emitted.last!, count: n,
                    onEmit: { toks in
                        emitted.append(contentsOf: toks)
                        return true
                    })
                XCTAssertEqual(st.emitted, n)
                passes += st.passes
                draftPasses += st.draftPasses
                plainTokens += st.plainTokens
                XCTAssertEqual(spec.lastPolicy2Segments, i + 1, "width \(w) segment \(i)")
                XCTAssertEqual(spec.lastPolicy2?.emitted, emitted.count - 1, "width \(w) segment \(i)")
            }
            let p2 = try XCTUnwrap(spec.lastPolicy2)
            print("[EXP-0049 segments] width \(w) segments \(segs): identical \(Array(emitted.dropFirst()) == plain), "
                  + "policy passes \(p2.passes) (draft passes \(draftPasses)), emitted \(p2.emitted), decisions "
                  + "\(p2.decisions), trace events \(spec.lastTrace.count)")
            XCTAssertEqual(Array(emitted.dropFirst()), plain, "width \(w)")
            XCTAssertEqual(m.position, prompt.count + gen)
            XCTAssertEqual(p2.passes, draftPasses)
            XCTAssertEqual(p2.emitted, gen)
            // One continuous trace: every event starts where the previous one ended, over all segments.
            var pos = 0
            for e in spec.lastTrace {
                XCTAssertEqual(e.at, pos, "width \(w) trace event \(e)")
                pos += e.kind == "v" ? e.accepted + 1 : e.plainTokens
            }
            XCTAssertEqual(pos, gen)
            XCTAssertEqual(spec.lastTrace.filter { $0.kind == "v" }.count, passes)
            XCTAssertEqual(spec.lastTrace.filter { $0.kind == "s" }.reduce(0) { $0 + $1.plainTokens }, plainTokens)
            // Not a continuation (a new generation from the prompt): fresh state and trace.
            XCTAssertEqual(try prefill(r, prompt), first)
            var again: [UInt32] = []
            try spec.generate(
                prompt: prompt, first: first, count: 40,
                onEmit: { toks in
                    again.append(contentsOf: toks)
                    return true
                })
            XCTAssertEqual(again, Array(plain.prefix(40)))
            XCTAssertEqual(spec.lastPolicy2Segments, 1)
            XCTAssertEqual(spec.lastPolicy2?.emitted, 40)
            XCTAssertEqual(spec.lastTrace.first?.at, 0)
        }
    }
}
