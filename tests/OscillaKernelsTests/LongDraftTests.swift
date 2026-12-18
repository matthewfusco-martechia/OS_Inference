// EXP-0051: long drafts (verify width up to 64) and the lookup-long / map drafters.
// Model-free:
//   (a) overlap copy, lookup-long and map anchors on hand-built histories; lookup kind == PromptLookupDrafter.
//   (b) every drafter: propose(k) is the k-prefix of propose(64) with the same match length (the decoder caps drafts
//       by slicing, the simulator by prefix).
//   (c) drafter fingerprints equal the offline model's (experiments/EXP-0051/sim/drafter_fixtures.py).
//   (d) Adaptive2Policy: widths and decisions layout unchanged at maxWidth <= 16; wide widths and run-length gates.
// Model (skipped without the model in the HF cache):
//   (e) WideVerifyRunner: every row of an M-row forward (M 17 ... 64) bit-identical to the one-row path; the 16-row
//       logits ring gives the same argmaxes and last-chunk logits; GPU accept at wide widths; trim exact.
//   (f) SpecDecoder at widths 16 ... 64 with each drafter, fixed and adaptive2, natural and forced rollback: output ==
//       plain greedy, K/V rows [0, length) byte-equal to plain greedy, rows above the length poisoned after every pass.
import Foundation
import Metal
import XCTest

@testable import OscillaCore
@testable import OscillaKernels

final class LongDraftTests: XCTestCase {
    // MARK: model-free

    func testOverlapCopy() {
        // last = 4, e = 1, period 3: 3 1 2 | 3 1 2 3
        XCTAssertEqual(NgramDrafter.overlapCopy([1, 2, 3, 1, 2], end: 1, k: 7), [3, 1, 2, 3, 1, 2, 3])
        XCTAssertEqual(NgramDrafter.overlapCopy([1, 2, 3, 1, 2], end: 1, k: 2), [3, 1])
        // period 1: the last token repeated
        XCTAssertEqual(NgramDrafter.overlapCopy([4, 9, 9], end: 1, k: 4), [9, 9, 9, 9])
    }

    func testLookupLongExtendsPastHistoryEnd() {
        let t: [UInt32] = [5, 6, 7, 5, 6, 7, 5, 6]
        var a = PromptLookupDrafter(nMax: 3, nMin: 2)
        a.append(contentsOf: t)
        var b = NgramDrafter(kind: .lookupLong)
        b.append(contentsOf: t)
        // suffix (7, 5, 6) most recently ended at index 4; match length counted back to the start: 5
        XCTAssertEqual(a.propose(k: 8).draft, [7, 5, 6])
        XCTAssertEqual(a.propose(k: 8).matchLength, 5)
        XCTAssertEqual(b.propose(k: 8).draft, [7, 5, 6, 7, 5, 6, 7, 5])
        XCTAssertEqual(b.propose(k: 8).matchLength, 5)
        XCTAssertEqual(b.propose(k: 2).draft, [7, 5])
        var c = NgramDrafter(kind: .lookupLong)
        c.append(contentsOf: [1, 2, 3] as [UInt32])
        XCTAssertEqual(c.propose(k: 4).draft, [])
        XCTAssertEqual(c.propose(k: 4).matchLength, 0)
    }

    func testMapAnchorsOnTwelveTokenKey() {
        let A = (100 ... 111).map { UInt32($0) }
        // A, 500 501 502, 109 110 111, 600 601, A: the 3-gram (109 110 111) last ended at index 17 (follower 600),
        // the 12-token key A at index 11 (follower 500)
        let t: [UInt32] = A + [500, 501, 502, 109, 110, 111, 600, 601] + A
        var look = NgramDrafter(kind: .lookup)
        look.append(contentsOf: t)
        var long = NgramDrafter(kind: .lookupLong)
        long.append(contentsOf: t)
        var map = NgramDrafter(kind: .map)
        map.append(contentsOf: t)
        XCTAssertEqual(look.propose(k: 4).draft, [600, 601, 100, 101])
        XCTAssertEqual(look.propose(k: 4).matchLength, 3)
        XCTAssertEqual(long.propose(k: 4).draft, [600, 601, 100, 101])
        let p = map.propose(k: 10)
        XCTAssertEqual(p.draft, [500, 501, 502, 109, 110, 111, 600, 601, 100, 101])
        XCTAssertEqual(p.matchLength, 12)
        // no 12-token key match: the map drafter falls back to lookup-long
        var m2 = NgramDrafter(kind: .map)
        var l2 = NgramDrafter(kind: .lookupLong)
        let u: [UInt32] = [1, 2, 3, 9, 1, 2]
        m2.append(contentsOf: u)
        l2.append(contentsOf: u)
        XCTAssertEqual(m2.propose(k: 6).draft, l2.propose(k: 6).draft)
        XCTAssertEqual(m2.propose(k: 6).draft, [3, 9, 1, 2, 3, 9])
        XCTAssertEqual(m2.propose(k: 6).matchLength, l2.propose(k: 6).matchLength)
    }

    static func lcgStream(seed: UInt64, n: Int, alphabet: UInt64) -> [UInt32] {
        var s = seed
        return (0 ..< n).map { _ in
            s = s &* 6364136223846793005 &+ 1442695040888963407
            return UInt32(1000 + (s >> 33) % alphabet)
        }
    }

    /// As drafter_fixtures.py copy_stream: random tokens mixed with overlapping copies of earlier tokens.
    static func copyStream(seed: UInt64, n: Int) -> [UInt32] {
        var s = seed
        func nxt() -> UInt64 {
            s = s &* 6364136223846793005 &+ 1442695040888963407
            return s >> 33
        }
        var out: [UInt32] = []
        while out.count < n {
            let r = nxt()
            if r % 3 == 0 && out.count >= 32 {
                let start = Int(nxt() % UInt64(out.count - 1))
                let ln = 8 + Int(nxt() % 40)
                for i in 0 ..< ln { out.append(out[start + i]) }
            } else {
                out.append(UInt32(1000 + nxt() % 50))
            }
        }
        return Array(out.prefix(n))
    }

    static func fingerprint(_ kind: SpecDrafterKind, _ toks: [UInt32], k: Int = 64, minMatch: Int = 0) -> UInt64 {
        var d = NgramDrafter(kind: kind, minMatch: minMatch)
        var h: UInt64 = 0xCBF29CE484222325
        func fold(_ v: Int) {
            let u = UInt32(truncatingIfNeeded: v)
            for i in 0 ..< 4 {
                h ^= UInt64((u >> (8 * UInt32(i))) & 0xFF)
                h = h &* 0x100000001B3
            }
        }
        for t in toks {
            d.append(t)
            let p = d.propose(k: k)
            fold(p.draft.count)
            for x in p.draft { fold(Int(x)) }
            fold(p.matchLength)
        }
        return h
    }

    func testDrafterFingerprintsMatchOfflineModel() {
        let r6 = Self.lcgStream(seed: 12345, n: 600, alphabet: 6)
        let r40 = Self.lcgStream(seed: 0x9E3779B97F4A7C15, n: 600, alphabet: 40)
        let cp = Self.copyStream(seed: 777, n: 1500)
        let expect: [(String, [UInt32], SpecDrafterKind, UInt64)] = [
            ("rand6", r6, .lookup, 0x4E55C16E069B5646), ("rand6", r6, .lookupLong, 0x2F579E1F9B0AB05D),
            ("rand6", r6, .map, 0x2F579E1F9B0AB05D),
            ("rand40", r40, .lookup, 0x8EE260F37DA9069A), ("rand40", r40, .lookupLong, 0x540D92337399EA2C),
            ("rand40", r40, .map, 0x540D92337399EA2C),
            ("copy", cp, .lookup, 0x7D39E75A236A04BE), ("copy", cp, .lookupLong, 0x8D0EFC1D1B1DC283),
            ("copy", cp, .map, 0xE2580F191A7D6262),
        ]
        for (name, toks, kind, want) in expect {
            let got = Self.fingerprint(kind, toks)
            print("[EXP-0051 drafter] \(name) \(kind.rawValue): fingerprint \(String(got, radix: 16)) (model \(String(want, radix: 16)))")
            XCTAssertEqual(got, want, "\(name) \(kind.rawValue)")
        }
        // revision 2: draft only on a long match (drafter_fixtures.py kinds map12@min12, lookup-long@min8)
        for (kind, lmin, want) in [(SpecDrafterKind.map, 12, UInt64(0x8F888DA1183DE990)),
                                   (.lookupLong, 8, UInt64(0x9E915FD5F5D8B438))] {
            let got = Self.fingerprint(kind, cp, minMatch: lmin)
            print("[EXP-0051 drafter] copy \(kind.rawValue) minMatch \(lmin): fingerprint \(String(got, radix: 16))")
            XCTAssertEqual(got, want, "copy \(kind.rawValue) minMatch \(lmin)")
        }
    }

    func testMinMatchGatesDraftsAndChunkCost() {
        let cp = Self.copyStream(seed: 99, n: 700)
        var free = NgramDrafter(kind: .map)
        var gated = NgramDrafter(kind: .map, minMatch: 12)
        var drafted = 0, dropped = 0
        for t in cp {
            free.append(t)
            gated.append(t)
            let f = free.propose(k: 31), g = gated.propose(k: 31)
            if f.matchLength >= 12 {
                XCTAssertEqual(g.draft, f.draft)
                XCTAssertEqual(g.matchLength, f.matchLength)
                drafted += 1
            } else {
                XCTAssertEqual(g.draft, [])
                XCTAssertEqual(g.matchLength, 0)
                if !f.draft.isEmpty { dropped += 1 }
            }
        }
        XCTAssertGreaterThan(drafted, 0)
        XCTAssertGreaterThan(dropped, 0)
        // chunk cost: none at <= 16 rows, one chunk per 16 rows past the first
        var c = SpecCostModel.m4
        c.chunkMs = 0.7
        XCTAssertEqual(c.verifyMs(rows: 16, context: 500), SpecCostModel.m4.verifyMs(rows: 16, context: 500))
        XCTAssertEqual(c.verifyMs(rows: 17, context: 500), SpecCostModel.m4.verifyMs(rows: 17, context: 500) + 0.7,
                       accuracy: 1e-9)
        XCTAssertEqual(c.verifyMs(rows: 32, context: 500), SpecCostModel.m4.verifyMs(rows: 32, context: 500) + 0.7,
                       accuracy: 1e-9)
        XCTAssertEqual(c.verifyMs(rows: 64, context: 500), SpecCostModel.m4.verifyMs(rows: 64, context: 500) + 2.1,
                       accuracy: 1e-9)
    }

    func testLookupKindEqualsPromptLookupAndPrefixProperty() {
        let cp = Self.copyStream(seed: 4242, n: 900)
        var ref = PromptLookupDrafter(nMax: 3, nMin: 2)
        var ds = SpecDrafterKind.allCases.map { NgramDrafter(kind: $0) }
        for (i, t) in cp.enumerated() {
            ref.append(t)
            for j in ds.indices { ds[j].append(t) }
            guard i % 3 == 0 else { continue }
            for k in [1, 2, 7, 15, 16, 31, 63] {
                let r = ref.propose(k: k), l = ds[0].propose(k: k)
                XCTAssertEqual(r.draft, l.draft)
                XCTAssertEqual(r.matchLength, l.matchLength)
            }
            for d in ds {
                let full = d.propose(k: 64)
                for k in [1, 5, 16, 33, 63] {
                    let p = d.propose(k: k)
                    XCTAssertEqual(p.draft, Array(full.draft.prefix(k)), "\(d.kind) k \(k) at \(i)")
                    XCTAssertEqual(p.matchLength, full.matchLength)
                }
                if d.kind != .lookup && !full.draft.isEmpty { XCTAssertEqual(full.draft.count, 64) }
            }
        }
    }

    func testPolicyWidthsAndGates() {
        let c = SpecCostModel.m4
        XCTAssertEqual(Adaptive2Policy(maxWidth: 16, cost: c).widths, [2, 4, 8, 16])
        XCTAssertEqual(Adaptive2Policy(maxWidth: 16, cost: c).decisions.count, 7)
        XCTAssertEqual(Adaptive2Policy(maxWidth: 8, cost: c).widths, [2, 4, 8])
        XCTAssertEqual(Adaptive2Policy(maxWidth: 8, cost: c).decisions.count, 7)
        XCTAssertEqual(Adaptive2Policy(maxWidth: 64, cost: c).widths, [2, 4, 8, 16, 32, 64])
        XCTAssertEqual(Adaptive2Policy(maxWidth: 64, cost: c).decisions.count, 9)
        XCTAssertEqual(Adaptive2Policy(maxWidth: 48, cost: c).widths, [2, 4, 8, 16, 32, 48])
        XCTAssertEqual(Adaptive2Policy(maxWidth: 32, cost: c).widths, [2, 4, 8, 16, 32])
        XCTAssertEqual(Adaptive2Policy(maxWidth: 24, cost: c).widths, [2, 4, 8, 16, 24])
        // Gates: a confident bucket (match length >= 16) and a long draft. The chosen width never exceeds the widest
        // width the run length allows.
        var p = Adaptive2Policy(maxWidth: 64, cost: c)
        p.r64 = 24
        let draft = (0 ..< 63).map { UInt32(5000 + $0) }
        var calls = 0
        func choose() -> Int {
            calls += 1
            return p.choose(draft: draft, matchLength: 40, context: 300, inStretch: false)
        }
        XCTAssertLessThanOrEqual(choose(), 3)  // R = 0: widths 2, 4
        p.observeVerify(matchLength: 40, drafted: 3, accepted: 3, context: 300, emitted: Array(draft.prefix(4)))
        XCTAssertLessThanOrEqual(choose(), 3)  // R = 3 < r8: widths 2, 4
        p.observeVerify(matchLength: 40, drafted: 3, accepted: 3, context: 300, emitted: Array(draft.prefix(4)))
        XCTAssertEqual(p.runLength, 6)
        XCTAssertLessThanOrEqual(choose(), 7)  // R = 6: up to width 8
        p.observeVerify(matchLength: 40, drafted: 7, accepted: 7, context: 300, emitted: Array(draft.prefix(8)))
        XCTAssertEqual(p.runLength, 13)
        XCTAssertLessThanOrEqual(choose(), 31)  // R = 13: up to width 32 (r32 = 12), not 64 (r64 = 24)
        p.observeVerify(matchLength: 40, drafted: 15, accepted: 15, context: 300, emitted: Array(draft.prefix(16)))
        XCTAssertEqual(p.runLength, 28)
        XCTAssertLessThanOrEqual(choose(), 63)
        XCTAssertEqual(p.decisions.reduce(0, +), calls)
        // a rejection resets the run length: back to widths 2, 4
        p.observeVerify(matchLength: 40, drafted: 15, accepted: 2, context: 300, emitted: Array(draft.prefix(3)))
        XCTAssertEqual(p.runLength, 0)
        XCTAssertLessThanOrEqual(choose(), 3)
        XCTAssertEqual(p.decisions.reduce(0, +), calls)
    }

    // MARK: model

    nonisolated(unsafe) static var shared: [Int: NativeQwen3] = [:]
    func model(maxContext: Int = 1280) throws -> NativeQwen3 {
        if let m = Self.shared[maxContext] { return m }
        guard let dir = NativeQwen3.defaultModelDirectory() else { throw XCTSkip("model not in HF cache") }
        let m = try NativeQwen3(modelDirectory: dir, maxContext: maxContext)
        Self.shared[maxContext] = m
        return m
    }
    /// Key count from which decode attention is two-pass on this GPU (AttentionPolicy: 1024 on s / d, else 4096).
    func twoPassKeys(_ m: NativeQwen3) -> Int {
        let c = m.config
        var n = 1
        while AttentionPolicy.choose(gpuClass: m.gpuClass, keys: n, qHeads: c.num_attention_heads,
            kvHeads: c.num_key_value_heads) == .onePass && n < 1 << 20 { n *= 2 }
        var lo = n / 2, hi = n
        while hi - lo > 1 {
            let mid = (lo + hi) / 2
            if AttentionPolicy.choose(gpuClass: m.gpuClass, keys: mid, qHeads: c.num_attention_heads,
                kvHeads: c.num_key_value_heads) == .onePass { lo = mid } else { hi = mid }
        }
        return hi
    }
    static func prompt(_ n: Int) -> [UInt32] { (0 ..< n).map { UInt32(($0 * 7919 + 13) % 20000 + 1000) } }

    func prefillSteps(_ m: NativeQwen3, _ p: [UInt32]) throws -> UInt32 {
        m.reset()
        var next: UInt32 = 0
        for t in p { next = try m.step(token: t) }
        return next
    }

    func argmaxLowest(_ b: [UInt16]) -> UInt32 {
        var bi = 0
        for i in 1 ..< b.count where bf16ToFloat(b[i]) > bf16ToFloat(b[bi]) { bi = i }
        return UInt32(bi)
    }

    /// (e) rows vs the one-row path, and the ring runner vs the all-logits runner.
    func testWideRowsBitIdenticalToOneRowPath() throws {
        let m = try model()
        let full = try WideVerifyRunner(model: m, maxM: 64, keepAllLogits: true)
        let ring = try WideVerifyRunner(model: m, maxM: 64)
        print("[EXP-0051 wide] scratch bytes: maxM 64 ring \(ring.scratchBytes), all-logits \(full.scratchBytes), "
            + "blocksPlanned \(ring.blocksPlanned)")
        for (plen, Ms) in [(40, [1, 2, 16, 17, 24, 32, 33, 48, 64]), (1000, [17, 40, 64])] {
            let p = Self.prompt(plen)
            let first = try prefillSteps(m, p)
            for M in Ms {
                m.setPosition(plen)
                var toks: [UInt32] = [first]
                var ref: [[UInt16]] = []
                for i in 0 ..< M {
                    let nx = try m.step(token: toks[i])
                    ref.append(m.readBF16Bits(m.arena.logits, count: m.config.vocab_size))
                    if i + 1 < M { toks.append(i < M / 2 ? nx : UInt32(1000 + 37 * i)) }
                }
                m.setPosition(plen)
                try full.forward(toks)
                let fullArg = full.argmaxRows(M)
                var exact = 0, top1Diff = 0
                for r in 0 ..< M {
                    let got = full.logitsRow(r)
                    if got == ref[r] { exact += 1 }
                    if fullArg[r] != argmaxLowest(ref[r]) { top1Diff += 1 }
                }
                m.setPosition(plen)
                try ring.forward(toks)
                let ringArg = ring.argmaxRows(M)
                var lastChunkSame = true
                for r in ring.lastChunkFirstRow ..< M where ring.logitsRow(r) != ref[r] { lastChunkSame = false }
                print("[EXP-0051 wide a] pos \(plen) M=\(M): \(exact)/\(M) rows bit-identical, top1 differs \(top1Diff), "
                    + "ring argmaxes equal \(ringArg == fullArg), ring last-chunk logits equal \(lastChunkSame), "
                    + "dispatches \(ring.lastDispatchCount)")
                XCTAssertEqual(exact, M, "pos \(plen) M=\(M)")
                XCTAssertEqual(top1Diff, 0)
                XCTAssertEqual(ringArg, fullArg)
                XCTAssertTrue(lastChunkSame)
            }
        }
    }

    /// (e) GPU accept and trim at wide widths.
    func testWideAcceptAndTrim() throws {
        let m = try model()
        let v = try WideVerifyRunner(model: m, maxM: 64)
        let p = Self.prompt(40)
        let first = try prefillSteps(m, p)
        var greedy: [UInt32] = [first]
        for _ in 0 ..< 64 { greedy.append(try m.step(token: greedy.last!)) }
        for (M, good) in [(64, 63), (64, 0), (64, 15), (64, 16), (64, 17), (64, 40), (33, 31), (17, 16), (48, 47)] {
            m.setPosition(40)
            var toks = Array(greedy[0 ..< M])
            if good < M - 1 { toks[good + 1] = toks[good + 1] &+ 1 }
            let (acc, next) = try v.verify(toks)
            print("[EXP-0051 wide d] M=\(M) correct drafts \(good): GPU accepted \(acc), next \(next) (expect \(good), "
                + "\(greedy[good + 1])); cache length \(m.position)")
            XCTAssertEqual(acc, good)
            XCTAssertEqual(next, greedy[good + 1])
            XCTAssertEqual(m.position, 40 + good + 1)
        }
        for (M, r) in [(64, 63), (64, 1), (40, 23), (17, 16)] {
            let f = try prefillSteps(m, p)
            let toks = [f] + (1 ..< M).map { UInt32(2000 + 11 * $0) }
            try v.forward(toks)
            v.trim(to: 40 + M - r)
            let probe: UInt32 = 4242
            _ = try m.step(token: probe)
            let a = m.readBF16Bits(m.arena.logits, count: m.config.vocab_size)
            _ = try prefillSteps(m, p)
            for t in toks[0 ..< (M - r)] { _ = try m.step(token: t) }
            _ = try m.step(token: probe)
            let b = m.readBF16Bits(m.arena.logits, count: m.config.vocab_size)
            print("[EXP-0051 wide c] M=\(M) trim r=\(r): next-step logits bit-identical: \(a == b)")
            XCTAssertEqual(a, b, "M=\(M) r=\(r)")
        }
    }

    // (f) SpecDecoder identity

    func prefillPlan(_ r: PlanRunner, _ prompt: [UInt32]) throws -> UInt32 {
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

    func poison(_ m: NativeQwen3, from: Int, to: Int) {
        let s = m.kv, nkv = m.config.num_key_value_heads, hd = m.config.head_dim
        let hi = min(to, s.capacity)
        guard from < hi else { return }
        for l in 0 ..< m.layers.count {
            for ref in [s.keys[l], s.values[l]] {
                let p = (ref.buffer.contents() + ref.offset).bindMemory(to: UInt16.self, capacity: 1)
                for pos in from ..< hi {
                    for h in 0 ..< nkv { for j in 0 ..< hd { p[h * s.headStride + pos * s.posStride + j] = 0x7FC1 } }
                }
            }
        }
    }

    func kvPrefix(_ m: NativeQwen3, _ n: Int) -> Data {
        let s = m.kv, nkv = m.config.num_key_value_heads, hd = m.config.head_dim
        var out = Data()
        for l in 0 ..< m.layers.count {
            for ref in [s.keys[l], s.values[l]] {
                let base = ref.buffer.contents() + ref.offset
                for pos in 0 ..< n {
                    for h in 0 ..< nkv { out.append(Data(bytes: base + (h * s.headStride + pos * s.posStride) * 2, count: hd * 2)) }
                }
            }
        }
        return out
    }

    func compare(
        prompt: [UInt32], gen: Int, arms: [(Int, SpecDrafterKind, Bool)], label: String,
        transform: ((inout [UInt32], Int) -> Void)? = nil, minRollbackFraction: Double = 0, engine: NativeQwen3? = nil,
        env: [String: String] = [:]
    ) throws {
        let m = try engine ?? model()
        let r = try PlanRunner(model: m, inflight: 2)
        let first = try prefillPlan(r, prompt)
        var plain: [UInt32] = []
        try r.run(
            first: first, steps: gen, forced: { _ in nil },
            onResult: { _, tok, _ in
                plain.append(tok)
                return true
            })
        let plainKV = kvPrefix(m, prompt.count + gen)
        for (w, kind, a2) in arms {
            let f2 = try prefillPlan(r, prompt)
            XCTAssertEqual(f2, first)
            let spec = try SpecDecoder(
                model: m, width: w, ngramMax: 3, ngramMin: 2, planRunner: r, adaptive2: a2, drafter: kind,
                environment: env)
            XCTAssertEqual(spec.width, w)
            XCTAssertEqual(spec.wideVerifier != nil, w > 16)
            spec.draftTransform = transform
            var out: [UInt32] = []
            spec.boundaryHook = { self.poison(m, from: m.position, to: m.position + 64) }
            let st = try spec.generate(
                prompt: prompt, first: first, count: gen,
                onEmit: { toks in
                    out.append(contentsOf: toks)
                    return true
                })
            let firstDiff = zip(out, plain).enumerated().first { $0.element.0 != $0.element.1 }?.offset ?? -1
            let kvSame = kvPrefix(m, prompt.count + gen) == plainKV
            let widest = st.widthHistogram.lastIndex { $0 > 0 } ?? 0
            print("[EXP-0051 spec] \(label) width \(w) \(kind.rawValue) \(a2 ? "adaptive2" : "fixed"): identical "
                + "\(out == plain) (first diff \(firstDiff)), passes \(st.passes), plain \(st.plainTokens) in "
                + "\(st.plainStretches) stretches, drafted \(st.drafted), accepted \(st.accepted), rollback passes "
                + "\(st.rollbackPasses), widest pass \(widest), tokens/forward "
                + "\(String(format: "%.3f", Double(st.emitted) / Double(max(1, st.passes + st.plainTokens)))), "
                + "K/V byte-equal \(kvSame)"
                + (a2 ? ", decisions \(spec.lastPolicy2!.decisions)" : ""))
            XCTAssertEqual(out, plain, "\(label) width \(w) \(kind.rawValue)")
            XCTAssertEqual(st.emitted, gen)
            XCTAssertEqual(m.position, prompt.count + gen)
            XCTAssertTrue(kvSame, "\(label) width \(w) \(kind.rawValue): K/V cache differs from plain greedy")
            XCTAssertGreaterThanOrEqual(Double(st.rollbackPasses), minRollbackFraction * Double(st.passes))
        }
    }

    /// Revision 2: draft only on a long match, and the chunk-aware adaptive2 cost (environment route, as the gates).
    func testWideSpecIdenticalWithMinMatchAndChunkCost() throws {
        try compare(prompt: Self.prompt(120), gen: 200,
                    arms: [(32, .map, false), (64, .map, false), (64, .map, true), (16, .lookupLong, false)],
                    label: "min-match-12", env: ["OSCILLA_SPEC_MIN_MATCH": "12", "OSCILLA_SPEC_CHUNK_MS": "0.7"])
    }

    func testWideSpecIdenticalToPlainGreedy() throws {
        let prompt = Self.prompt(120)
        var arms: [(Int, SpecDrafterKind, Bool)] = []
        for kind in SpecDrafterKind.allCases {
            for w in [16, 24, 32, 48, 64] { arms.append((w, kind, false)) }
            arms.append((64, kind, true))
        }
        try compare(prompt: prompt, gen: 200, arms: arms, label: "repetitive")
    }

    /// Forced rollback at wide widths: every pass verifies cap drafts with one token changed at a pseudo-random row.
    func testWideSpecIdenticalUnderForcedRollback() throws {
        var rnd: UInt64 = 12345
        let corrupt: (inout [UInt32], Int) -> Void = { d, cap in
            guard cap > 0 else { return }
            while d.count < cap { d.append(UInt32(1000 + 7 * d.count)) }
            rnd = rnd &* 6364136223846793005 &+ 1442695040888963407
            let j = Int((rnd >> 33) % UInt64(cap))
            d[j] = d[j] ^ 0x15
        }
        let prompt = Self.prompt(120)
        try compare(
            prompt: prompt, gen: 160, arms: [(32, .map, false), (64, .map, false), (64, .lookupLong, false), (17, .lookup, false)],
            label: "forced-rollback", transform: corrupt, minRollbackFraction: 0.9)
    }

    /// Wide passes straddle the two-pass attention threshold of this GPU (1024 keys on s / d, 4096 on g / p): rows of
    /// one pass run one-pass and two-pass attention. Rows vs the one-row path first, then speculation identity.
    func testWideAcrossTwoPassThreshold() throws {
        let probe = try model()
        let T = twoPassKeys(probe)
        let m = try model(maxContext: T + 256)
        let v = try WideVerifyRunner(model: m, maxM: 64, keepAllLogits: true)
        let plen = T - 30
        let p = Self.prompt(plen)
        let first = try prefillSteps(m, p)
        var toks: [UInt32] = [first]
        var ref: [[UInt16]] = []
        for i in 0 ..< 64 {
            let nx = try m.step(token: toks[i])
            ref.append(m.readBF16Bits(m.arena.logits, count: m.config.vocab_size))
            if i + 1 < 64 { toks.append(i < 32 ? nx : UInt32(1000 + 37 * i)) }
        }
        m.setPosition(plen)
        try v.forward(toks)
        let exact = (0 ..< 64).filter { v.logitsRow($0) == ref[$0] }.count
        print("[EXP-0051 wide a] two-pass threshold \(T), pos \(plen) M=64: \(exact)/64 rows bit-identical, "
            + "one-pass rows \(v.onePassRows(pos: plen, m: 64)), dispatches \(v.lastDispatchCount)")
        XCTAssertEqual(exact, 64)
        try compare(prompt: Array(Self.prompt(T - 100)), gen: 200,
                    arms: [(64, .map, false), (64, .map, true), (32, .lookupLong, false)], label: "two-pass-crossing",
                    engine: m)
    }

    /// MLX head-major storage attached in place (the gates' default KV mode): wide speculation equals plain greedy.
    func testWideSpecOnHeadMajorStorageInPlace() throws {
        guard let dir = NativeQwen3.defaultModelDirectory() else { throw XCTSkip("model not in HF cache") }
        let m = try NativeQwen3(modelDirectory: dir, maxContext: 1280, kvMode: .inPlace)
        let nkv = m.config.num_key_value_heads, hd = m.config.head_dim, L = m.layers.count, cap = 1344
        let bufs = (0 ..< 2 * L).map { _ in m.ctx.device.makeBuffer(length: nkv * cap * hd * 2, options: .storageModeShared)! }
        let s = NativeQwen3.KVStorage(
            keys: (0 ..< L).map { BufferRef(bufs[$0]) }, values: (0 ..< L).map { BufferRef(bufs[L + $0]) },
            headStride: cap * hd, posStride: hd, capacity: cap, label: "test-head-major")
        m.attachKV(s, position: 0, holder: bufs)
        try compare(prompt: Self.prompt(120), gen: 200,
                    arms: [(64, .map, false), (64, .lookupLong, true), (32, .map, true), (16, .map, false)],
                    label: "head-major-in-place", engine: m)
    }
}
