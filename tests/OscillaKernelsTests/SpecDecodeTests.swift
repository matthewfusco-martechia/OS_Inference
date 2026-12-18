// EXP-0035: lossless prompt-lookup speculation in the native engine (Sources/OscillaCore/plan/SpecDecoder.swift).
// (a) The drafter proposes what followed the most recent earlier occurrence of the longest suffix n-gram.
// (b) Speculative output == plain greedy output of the static plan, token for token, for widths 1 ... 16, on a prompt
//     whose output repeats (drafts mostly right) and on prompts built so that lookup drafts are mostly wrong (heavy
//     rollback), with the K/V rows above the cache length POISONED (bf16 NaN) after every pass: a rejected row that
//     were ever read before being overwritten would change the output.
// (c) The run crosses the two-pass attention threshold (1024 keys on this GPU class) inside verify passes.
// (d) EXP-0037: head-major storage (MLX cache in place) is accepted and speculation on it equals plain greedy.
// (e) EXP-0037: every speculation run leaves the K/V cache rows [0, length) byte-equal to those plain greedy leaves.
import Foundation
import Metal
import XCTest

@testable import OscillaCore
@testable import OscillaKernels

final class SpecDecodeTests: XCTestCase {
    nonisolated(unsafe) static var shared: NativeQwen3?
    func model() throws -> NativeQwen3 {
        if let m = Self.shared { return m }
        guard let dir = NativeQwen3.defaultModelDirectory() else { throw XCTSkip("model not in HF cache") }
        let m = try NativeQwen3(modelDirectory: dir, maxContext: 1280)
        Self.shared = m
        return m
    }

    func testDrafterProposesFollowersOfLongestMatch() {
        var d = PromptLookupDrafter(nMax: 3, nMin: 1)
        d.append(contentsOf: [1, 2, 3, 4, 9, 2, 3, 5, 1, 2, 3] as [UInt32])
        // suffix (1, 2, 3) last occurred ending at index 2: followers 4, 9, 2
        XCTAssertEqual(d.propose(k: 3).draft, [4, 9, 2])
        XCTAssertEqual(d.propose(k: 1).draft, [4])
        d.append(7)
        // suffix (3, 7) and (7) never occurred before
        XCTAssertEqual(d.propose(k: 3).draft, [])
        d.append(contentsOf: [2, 3] as [UInt32])
        // (7, 2, 3) no, (2, 3) most recent earlier end is index 10 (follower 7), before index 6 (follower 5)
        XCTAssertEqual(d.propose(k: 2).draft, [7, 2])
        var d2 = PromptLookupDrafter(nMax: 3, nMin: 2)
        d2.append(contentsOf: [5, 6, 8, 6] as [UInt32])
        // only a 1-gram (6) matches and nMin is 2
        XCTAssertEqual(d2.propose(k: 2).draft, [])
        XCTAssertEqual(d2.propose(k: 0).draft, [])
    }

    /// Prefill by forced static-plan steps (bit-identical to one-row decode, DecodePlanTests). Returns the greedy
    /// token after the prompt, with model.position == prompt.count.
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
        XCTAssertEqual(r.model.position, n)
        return first
    }

    /// Writes bf16 NaN (0x7FC1) into K and V of every layer for positions [from, to), through the storage strides.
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

    /// EXP-0037: the K and V rows [0, n) of every layer, read through the storage strides (one contiguous copy per layer
    /// for the position-major arena, one per head for head-major storage). NaN poisoning alone does not prove where K / V
    /// land (mixed math, 4088 keys: a misaddressed K row did not reach the logits), so speculation runs also compare the
    /// whole cache they leave against the cache plain greedy leaves, byte for byte.
    func kvPrefix(_ m: NativeQwen3, _ n: Int) -> Data {
        let s = m.kv, nkv = m.config.num_key_value_heads, hd = m.config.head_dim
        var out = Data()
        for l in 0 ..< m.layers.count {
            for ref in [s.keys[l], s.values[l]] {
                let base = ref.buffer.contents() + ref.offset
                if s.headStride == hd && s.posStride == nkv * hd {
                    out.append(Data(bytes: base, count: n * s.posStride * 2))
                } else if s.posStride == hd {
                    for h in 0 ..< nkv { out.append(Data(bytes: base + h * s.headStride * 2, count: n * hd * 2)) }
                } else {
                    for pos in 0 ..< n {
                        for h in 0 ..< nkv { out.append(Data(bytes: base + (h * s.headStride + pos * s.posStride) * 2, count: hd * 2)) }
                    }
                }
            }
        }
        return out
    }

    /// Plain greedy reference (static plan, GPU feed-back) and speculative runs at several widths, rows above the
    /// cache length poisoned after every pass. Returns (plain, spec by width, stats by width).
    func compare(
        prompt: [UInt32], gen: Int, widths: [Int], label: String,
        transform: ((inout [UInt32], Int) -> Void)? = nil, minRollbackFraction: Double = 0, plainInflight: Int = 2,
        adaptive: Bool = false
    ) throws {
        let m = try model()
        let r = try PlanRunner(model: m, inflight: 2)
        let first = try prefill(r, prompt)
        var plain: [UInt32] = []
        try r.run(
            first: first, steps: gen, forced: { _ in nil },
            onResult: { _, tok, _ in
                plain.append(tok)
                return true
            })
        let plainKV = kvPrefix(m, prompt.count + gen)
        let v = try VerifyRunner(model: m, maxM: 16)
        for w in widths {
            let f2 = try prefill(r, prompt)
            XCTAssertEqual(f2, first)
            let spec = try SpecDecoder(
                model: m, width: w, ngramMax: 3, ngramMin: 1, verifier: v, plainInflight: plainInflight,
                adaptive: adaptive)
            spec.draftTransform = transform
            var out: [UInt32] = []
            var poisoned = 0
            spec.boundaryHook = {
                self.poison(m, from: m.position, to: m.position + 16)
                poisoned += 1
            }
            let st = try spec.generate(
                prompt: prompt, first: first, count: gen,
                onEmit: { toks in
                    out.append(contentsOf: toks)
                    return true
                })
            let firstDiff = zip(out, plain).enumerated().first { $0.element.0 != $0.element.1 }?.offset ?? -1
            print(
                "[EXP-0035 spec] \(label) prompt \(prompt.count) gen \(gen) width \(w): identical \(out == plain) "
                    + "(first diff \(firstDiff)), passes \(st.passes), drafted \(st.drafted), accepted \(st.accepted), "
                    + "tokens/pass \(String(format: "%.2f", Double(st.emitted) / Double(st.passes))), "
                    + "rollback passes \(st.rollbackPasses), "
                    + "widths \(st.widthHistogram), plain stretches \(st.plainStretches) (\(st.plainTokens) tokens, "
                    + "K = \(plainInflight)), adaptive \(adaptive), poisoned at \(poisoned) boundaries")
            XCTAssertEqual(out.count, gen)
            XCTAssertEqual(out, plain, "\(label) width \(w)")
            XCTAssertEqual(st.emitted, gen)
            XCTAssertEqual(m.position, prompt.count + gen)
            XCTAssertGreaterThanOrEqual(Double(st.rollbackPasses), minRollbackFraction * Double(st.passes))
            let kvSame = kvPrefix(m, prompt.count + gen) == plainKV
            print("[EXP-0037 spec] \(label) width \(w): K/V cache rows [0, \(prompt.count + gen)) byte-equal to plain greedy \(kvSame)")
            XCTAssertTrue(kvSame, "\(label) width \(w): K/V cache differs from plain greedy")
        }
    }

    /// Forced heavy rollback: every pass verifies width - 1 drafts (lookup draft padded with arbitrary ids) with one
    /// token changed at a pseudo-random row, so nearly every pass rejects rows. Identity with poisoned rows asserted.
    func testSpecIdenticalUnderForcedRollback() throws {
        var rnd: UInt64 = 12345
        let corrupt: (inout [UInt32], Int) -> Void = { d, cap in
            guard cap > 0 else { return }
            while d.count < cap { d.append(UInt32(1000 + 7 * d.count)) }
            rnd = rnd &* 6364136223846793005 &+ 1442695040888963407
            let j = Int((rnd >> 33) % UInt64(cap))
            d[j] = d[j] ^ 0x15
        }
        let prompt = (0 ..< 120).map { UInt32(($0 * 7919 + 13) % 20000 + 1000) }
        try compare(
            prompt: prompt, gen: 96, widths: [2, 4, 8, 16], label: "forced-rollback", transform: corrupt,
            minRollbackFraction: 0.9)
    }

    /// Output that repeats: drafts mostly right; widths 1 ... 16.
    func testSpecIdenticalToPlainGreedyRepetitive() throws {
        let prompt = (0 ..< 120).map { UInt32(($0 * 7919 + 13) % 20000 + 1000) }
        try compare(prompt: prompt, gen: 160, widths: [1, 2, 3, 4, 8, 16], label: "repetitive")
        // every token through verify passes (M = 1 without a draft), and plain stretches with 3 steps in flight
        try compare(prompt: prompt, gen: 160, widths: [1, 4, 8], label: "repetitive-verify-only", plainInflight: 0)
        try compare(prompt: prompt, gen: 160, widths: [4], label: "repetitive-k3", plainInflight: 3)
        try compare(prompt: prompt, gen: 160, widths: [4, 8, 16], label: "repetitive-adaptive", adaptive: true)
    }

    /// Adaptive width on the rollback-prone prompts: identity whatever the policy chooses.
    func testSpecIdenticalAdaptiveOnRollbackPrompts() throws {
        var rnd: UInt64 = 0x9E3779B97F4A7C15
        var p2: [UInt32] = []
        for _ in 0 ..< 300 {
            rnd = rnd &* 6364136223846793005 &+ 1442695040888963407
            p2.append(UInt32(1000 + (rnd >> 33) % 12))
        }
        try compare(prompt: p2, gen: 128, widths: [8], label: "adaptive-small-alphabet", adaptive: true)
        let p3 = (0 ..< 100).map { UInt32(($0 * 7919 + 13) % 20000 + 1000) }
        try compare(prompt: p3, gen: 200, widths: [8], label: "adaptive-p100", adaptive: true)
    }

    func testWidthPolicyPrefersPlainWhenAcceptanceIsLow() {
        var p = WidthPolicy(maxWidth: 8)
        p.observePlain(tokens: 100, wall: 0.2)  // 2 ms per plain token
        for _ in 0 ..< 20 { p.observeVerify(matchLength: 3, drafted: 3, accepted: 0, wall: 0.0036) }
        XCTAssertEqual(p.choose(available: 7, matchLength: 3), 0)
        for _ in 0 ..< 20 { p.observeVerify(matchLength: 20, drafted: 7, accepted: 7, wall: 0.006) }
        XCTAssertEqual(p.choose(available: 7, matchLength: 20), 7)
        // a bucket left untried is probed once after probeEvery opportunities
        var probed = false
        for _ in 0 ..< p.probeEvery { if p.choose(available: 7, matchLength: 3) > 0 { probed = true } }
        XCTAssertTrue(probed)
    }

    /// Heavy rollback: the prompt repeats short n-grams with a different follower each time, so lookup keeps proposing
    /// followers the model does not choose. Acceptance is printed, identity asserted.
    func testSpecIdenticalToPlainGreedyHeavyRollback() throws {
        var prompt: [UInt32] = []
        for i in 0 ..< 60 {
            prompt += [1500, 2600, 3700, UInt32(4000 + (i * 37) % 900)]
        }
        try compare(prompt: prompt, gen: 128, widths: [2, 4, 8], label: "rollback-trigram")
        var rnd: UInt64 = 0x9E3779B97F4A7C15
        var p2: [UInt32] = []
        for _ in 0 ..< 300 {
            rnd = rnd &* 6364136223846793005 &+ 1442695040888963407
            p2.append(UInt32(1000 + (rnd >> 33) % 12))  // 12-token alphabet: many n-gram matches, random followers
        }
        try compare(prompt: p2, gen: 128, widths: [4, 8], label: "rollback-small-alphabet")
    }

    /// Verify passes straddle the two-pass attention threshold (1024 keys on GPU class s/d).
    func testSpecIdenticalAcrossTwoPassThreshold() throws {
        let prompt = (0 ..< 1000).map { UInt32(($0 * 7919 + 13) % 20000 + 1000) }
        try compare(prompt: prompt, gen: 64, widths: [4, 8], label: "two-pass-crossing")
    }

    /// EXP-0037: MLX head-major storage attached in place is accepted by the verify path, and speculation on it equals
    /// plain greedy of the static plan on the same storage (rows above the cache length poisoned after every pass),
    /// including verify passes across the two-pass switch.
    func testSpecIdenticalOnHeadMajorStorageInPlace() throws {
        guard let dir = NativeQwen3.defaultModelDirectory() else { throw XCTSkip("model not in HF cache") }
        let m = try NativeQwen3(modelDirectory: dir, maxContext: 1280, kvMode: .inPlace)
        let nkv = m.config.num_key_value_heads, hd = m.config.head_dim, L = m.layers.count, cap = 1344
        let bufs = (0 ..< 2 * L).map { _ in m.ctx.device.makeBuffer(length: nkv * cap * hd * 2, options: .storageModeShared)! }
        let s = NativeQwen3.KVStorage(
            keys: (0 ..< L).map { BufferRef(bufs[$0]) }, values: (0 ..< L).map { BufferRef(bufs[L + $0]) },
            headStride: cap * hd, posStride: hd, capacity: cap, label: "test-head-major")
        m.attachKV(s, position: 0, holder: bufs)
        let v = try VerifyRunner(model: m, maxM: 16)
        XCTAssertNoThrow(try v.checkStorage())
        let r = try PlanRunner(model: m, inflight: 2)
        let p120 = (0 ..< 120).map { UInt32(($0 * 7919 + 13) % 20000 + 1000) }
        let p1000 = (0 ..< 1000).map { UInt32(($0 * 7919 + 13) % 20000 + 1000) }
        for (prompt, gen, widths) in [(p120, 160, [2, 4, 8, 16]), (p1000, 64, [4, 8])] {
            let first = try prefill(r, prompt)
            var plain: [UInt32] = []
            try r.run(first: first, steps: gen, forced: { _ in nil }, onResult: { _, t, _ in plain.append(t); return true })
            let plainKV = kvPrefix(m, prompt.count + gen)
            for w in widths {
                XCTAssertEqual(try prefill(r, prompt), first)
                let spec = try SpecDecoder(model: m, width: w, ngramMax: 3, ngramMin: 1, verifier: v, planRunner: r)
                spec.boundaryHook = { self.poison(m, from: m.position, to: m.position + 16) }
                var out: [UInt32] = []
                let st = try spec.generate(
                    prompt: prompt, first: first, count: gen, onEmit: { out.append(contentsOf: $0); return true })
                print("[EXP-0037 spec] head-major in place prompt \(prompt.count) width \(w): identical \(out == plain), passes \(st.passes), accepted \(st.accepted)")
                XCTAssertEqual(out, plain, "head-major prompt \(prompt.count) width \(w)")
                XCTAssertEqual(m.position, prompt.count + gen)
                let kvSame = kvPrefix(m, prompt.count + gen) == plainKV
                print("[EXP-0037 spec] head-major prompt \(prompt.count) width \(w): K/V cache byte-equal to plain greedy \(kvSame)")
                XCTAssertTrue(kvSame, "head-major prompt \(prompt.count) width \(w): K/V cache differs from plain greedy")
            }
        }
    }
}
