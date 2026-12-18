// EXP-0058: the second integration (EXP-0051 long drafts + EXP-0041 weight tiles). What is new here is only the choice
// of runner for widths above 16 (SpecWideRunner: EXP-0051's WideVerifyRunner or EXP-0041's VerifyRunner, which has the
// weight tiles); the rows of each runner are tested by their own experiments (LongDraftTests, VerifyRowsGridTests,
// QMMRowsTests). This file checks:
//   (a) runner selection: defaults equal d3e64e04 / EXP-0051 (width <= 16: VerifyRunner(maxM: width); width > 16:
//       WideVerifyRunner), the argument and the environment route select VerifyRunner(maxM: width) above 16, and the
//       switch has no effect at width <= 16.
//   (b) VerifyRunner at M > 16 with weight tiles on: qmm_q4_rows is in the dispatch list (the switch takes effect) and
//       every row is bit-identical to the one-row path (M 17, 32, 33, 64) - tiles off and on.
//   (c) SpecDecoder through runner verify (tiles off and on): W32 map, W64 lookup-long, adaptive2 <= 64 map, min-match
//       12; natural and forced rollback; across the two-pass threshold; MLX head-major storage in place. Output ==
//       plain greedy, K/V rows [0, length) byte-equal to plain greedy, rows above the length poisoned after every pass.
// Model tests skip without the model in the HF cache. Weight tiles exist only in math modes safe / mixed
// (OSCILLA_METAL_MATH); tile arms skip otherwise.
import Foundation
import Metal
import XCTest

@testable import OscillaCore
@testable import OscillaKernels

final class Integration58Tests: XCTestCase {
    nonisolated(unsafe) static var shared: [Int: NativeQwen3] = [:]
    func model(maxContext: Int = 1280) throws -> NativeQwen3 {
        if let m = Self.shared[maxContext] { return m }
        guard let dir = NativeQwen3.defaultModelDirectory() else { throw XCTSkip("model not in HF cache") }
        let m = try NativeQwen3(modelDirectory: dir, maxContext: maxContext)
        Self.shared[maxContext] = m
        return m
    }
    static func prompt(_ n: Int) -> [UInt32] { (0 ..< n).map { UInt32(($0 * 7919 + 13) % 20000 + 1000) } }
    func tilesAvailable(_ m: NativeQwen3) -> Bool { m.ctx.mathMode == "safe" || m.ctx.mathMode == "mixed" }

    // MARK: (a) selection

    func testRunnerSelection() throws {
        let m = try model()
        // Defaults (no argument, empty environment): d3e64e04 at <= 16, EXP-0051 above.
        for w in [1, 4, 8, 16] {
            let s = try SpecDecoder(model: m, width: w, plainInflight: 0, environment: [:])
            XCTAssertEqual(s.wideRunner, .wide)
            XCTAssertNil(s.wideVerifier)
            XCTAssertEqual(s.verifier.maxM, w)
            XCTAssertEqual(s.verifyPath, "verify maxM \(w) tiles \(s.verifier.weightTiles ? "on" : "off")")
            // the runner switch changes nothing at width <= 16
            let v = try SpecDecoder(model: m, width: w, plainInflight: 0, wideRunner: .verify, environment: [:])
            XCTAssertNil(v.wideVerifier)
            XCTAssertEqual(v.verifier.maxM, w)
        }
        for w in [17, 32, 64] {
            let s = try SpecDecoder(model: m, width: w, plainInflight: 0, environment: [:])
            XCTAssertEqual(s.wideVerifier?.maxM, w)
            XCTAssertEqual(s.verifier.maxM, 1)
            XCTAssertEqual(s.verifyPath, "wide maxM \(w)")
            let v = try SpecDecoder(model: m, width: w, plainInflight: 0, wideRunner: .verify, environment: [:])
            XCTAssertEqual(v.wideRunner, .verify)
            XCTAssertNil(v.wideVerifier)
            XCTAssertEqual(v.verifier.maxM, w)
            let e = try SpecDecoder(model: m, width: 4, plainInflight: 0,
                environment: ["OSCILLA_SPEC_WIDE": "\(w)", "OSCILLA_SPEC_WIDE_RUNNER": "verify"])
            XCTAssertEqual(e.width, w)
            XCTAssertNil(e.wideVerifier)
            XCTAssertEqual(e.verifier.maxM, w)
            // the argument wins over the environment (as drafter / minMatch)
            let a = try SpecDecoder(model: m, width: w, plainInflight: 0, wideRunner: .wide,
                environment: ["OSCILLA_SPEC_WIDE_RUNNER": "verify"])
            XCTAssertEqual(a.wideVerifier?.maxM, w)
        }
        print("[EXP-0058 select] defaults: <= 16 VerifyRunner(maxM: width), > 16 WideVerifyRunner; .verify above 16: "
            + "VerifyRunner(maxM: width); math mode \(m.ctx.mathMode)")
    }

    // MARK: (b) VerifyRunner rows above 16 with tiles

    func argmaxLowest(_ b: [UInt16]) -> UInt32 {
        var bi = 0
        for i in 1 ..< b.count where bf16ToFloat(b[i]) > bf16ToFloat(b[bi]) { bi = i }
        return UInt32(bi)
    }

    func testVerifyRunnerWideRowsWithTiles() throws {
        let m = try model()
        let v = try VerifyRunner(model: m, maxM: 64)
        let tileNames = [2, 4, 8].map { "qmm_q4_rows_g64_sg2_r4_mt\($0)_bf16" }
        let tileIDs = Set(tileNames.map { ObjectIdentifier(m.ctx.pipeline($0)) })
        let plen = 40
        let p = Self.prompt(plen)
        for tiles in [false, true] {
            if tiles && !tilesAvailable(m) {
                print("[EXP-0058 rows] tiles arm skipped: math mode \(m.ctx.mathMode) (tiles exist in safe / mixed)")
                continue
            }
            v.weightTiles = tiles
            v.forcedWeightTile = nil
            for M in [17, 32, 33, 64] {
                m.reset()
                var first: UInt32 = 0
                for t in p { first = try m.step(token: t) }
                var toks: [UInt32] = [first]
                var ref: [[UInt16]] = []
                for i in 0 ..< M {
                    let nx = try m.step(token: toks[i])
                    ref.append(m.readBF16Bits(m.arena.logits, count: m.config.vocab_size))
                    if i + 1 < M { toks.append(i < M / 2 ? nx : UInt32(1000 + 37 * i)) }
                }
                m.setPosition(plen)
                try v.checkStorage()
                let list = v.prepare(m: M, pos: plen)
                let tileDispatches = list.filter { tileIDs.contains(ObjectIdentifier($0.pipeline)) }.count
                m.setPosition(plen)
                try v.forward(toks)
                let res = v.result.contents().bindMemory(to: UInt32.self, capacity: 2 + v.maxM)
                var exact = 0, top1Diff = 0
                for r in 0 ..< M {
                    let got = m.readBF16Bits(v.logits, offset: r * m.config.vocab_size * 2, count: m.config.vocab_size)
                    if got == ref[r] { exact += 1 }
                    if res[2 + r] != argmaxLowest(ref[r]) { top1Diff += 1 }
                }
                print("[EXP-0058 rows] tiles \(tiles ? "on" : "off") M=\(M): \(exact)/\(M) rows bit-identical, top1 differs "
                    + "\(top1Diff), weight-tile dispatches \(tileDispatches) of \(list.count)")
                XCTAssertEqual(exact, M, "tiles \(tiles) M=\(M)")
                XCTAssertEqual(top1Diff, 0)
                if tiles {
                    // q/k/v, o, gate/up, down per layer + the head
                    XCTAssertEqual(tileDispatches, 4 * m.layers.count + 1, "tiles on but qmm_q4_rows not in the list")
                } else {
                    XCTAssertEqual(tileDispatches, 0)
                }
            }
        }
        v.weightTiles = false
    }

    // MARK: (c) SpecDecoder through runner verify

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

    struct Arm {
        var width: Int
        var drafter: SpecDrafterKind
        var adaptive2 = false
        var minMatch = 0
    }

    /// Every arm through runner verify, once with tiles off and once on (when available), against plain greedy.
    func compare(
        prompt: [UInt32], gen: Int, arms: [Arm], label: String, transform: ((inout [UInt32], Int) -> Void)? = nil,
        minRollbackFraction: Double = 0, engine: NativeQwen3? = nil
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
        for tiles in [false, true] {
            if tiles && !tilesAvailable(m) {
                print("[EXP-0058 spec] \(label): tiles arms skipped (math mode \(m.ctx.mathMode))")
                continue
            }
            for arm in arms {
                let f2 = try prefillPlan(r, prompt)
                XCTAssertEqual(f2, first)
                let v = try VerifyRunner(model: m, maxM: arm.width)
                v.weightTiles = tiles
                v.forcedWeightTile = nil
                let spec = try SpecDecoder(
                    model: m, width: arm.width, verifier: v, planRunner: r, adaptive2: arm.adaptive2, drafter: arm.drafter,
                    minMatch: arm.minMatch, wideRunner: .verify, environment: [:])
                XCTAssertNil(spec.wideVerifier)
                XCTAssertTrue(spec.verifier === v)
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
                let name = "\(label) \(spec.verifyPath) width \(arm.width) \(arm.drafter.rawValue) "
                    + "\(arm.adaptive2 ? "adaptive2" : "fixed") min\(arm.minMatch)"
                print("[EXP-0058 spec] \(name): identical \(out == plain) (first diff \(firstDiff)), passes \(st.passes), "
                    + "plain \(st.plainTokens), drafted \(st.drafted), accepted \(st.accepted), rollback passes "
                    + "\(st.rollbackPasses), widest pass \(widest), K/V byte-equal \(kvSame)")
                XCTAssertEqual(out, plain, name)
                XCTAssertEqual(st.emitted, gen)
                XCTAssertEqual(m.position, prompt.count + gen)
                XCTAssertTrue(kvSame, "\(name): K/V cache differs from plain greedy")
                XCTAssertGreaterThanOrEqual(Double(st.rollbackPasses), minRollbackFraction * Double(st.passes))
            }
        }
    }

    static let wideArms = [
        Arm(width: 32, drafter: .map), Arm(width: 64, drafter: .lookupLong), Arm(width: 64, drafter: .map, adaptive2: true),
        Arm(width: 32, drafter: .map, minMatch: 12), Arm(width: 17, drafter: .lookup),
    ]

    func testVerifyRunnerSpecIdenticalToPlainGreedy() throws {
        try compare(prompt: Self.prompt(120), gen: 200, arms: Self.wideArms, label: "repetitive")
    }

    func testVerifyRunnerSpecIdenticalUnderForcedRollback() throws {
        var rnd: UInt64 = 12345
        let corrupt: (inout [UInt32], Int) -> Void = { d, cap in
            guard cap > 0 else { return }
            while d.count < cap { d.append(UInt32(1000 + 7 * d.count)) }
            rnd = rnd &* 6364136223846793005 &+ 1442695040888963407
            let j = Int((rnd >> 33) % UInt64(cap))
            d[j] = d[j] ^ 0x15
        }
        try compare(
            prompt: Self.prompt(120), gen: 160,
            arms: [Arm(width: 32, drafter: .map), Arm(width: 64, drafter: .lookupLong), Arm(width: 17, drafter: .lookup)],
            label: "forced-rollback", transform: corrupt, minRollbackFraction: 0.9)
    }

    /// Passes that straddle the two-pass attention threshold of this GPU (1024 keys on s / d, 4096 on g / p).
    func testVerifyRunnerSpecAcrossTwoPassThreshold() throws {
        let probe = try model()
        let c = probe.config
        var T = 1
        while AttentionPolicy.choose(gpuClass: probe.gpuClass, keys: T, qHeads: c.num_attention_heads,
            kvHeads: c.num_key_value_heads) == .onePass && T < 1 << 20 { T += 1 }
        let m = try model(maxContext: T + 256)
        try compare(prompt: Self.prompt(T - 100), gen: 200,
                    arms: [Arm(width: 64, drafter: .map), Arm(width: 64, drafter: .map, adaptive2: true)],
                    label: "two-pass-crossing (threshold \(T))", engine: m)
    }

    /// MLX head-major storage attached in place (the bench's default KV mode).
    func testVerifyRunnerSpecOnHeadMajorStorageInPlace() throws {
        guard let dir = NativeQwen3.defaultModelDirectory() else { throw XCTSkip("model not in HF cache") }
        let m = try NativeQwen3(modelDirectory: dir, maxContext: 1280, kvMode: .inPlace)
        let nkv = m.config.num_key_value_heads, hd = m.config.head_dim, L = m.layers.count, cap = 1344
        let bufs = (0 ..< 2 * L).map { _ in m.ctx.device.makeBuffer(length: nkv * cap * hd * 2, options: .storageModeShared)! }
        let s = NativeQwen3.KVStorage(
            keys: (0 ..< L).map { BufferRef(bufs[$0]) }, values: (0 ..< L).map { BufferRef(bufs[L + $0]) },
            headStride: cap * hd, posStride: hd, capacity: cap, label: "test-head-major")
        m.attachKV(s, position: 0, holder: bufs)
        try compare(prompt: Self.prompt(120), gen: 200,
                    arms: [Arm(width: 64, drafter: .map), Arm(width: 32, drafter: .map, adaptive2: true)],
                    label: "head-major-in-place", engine: m)
    }
}
