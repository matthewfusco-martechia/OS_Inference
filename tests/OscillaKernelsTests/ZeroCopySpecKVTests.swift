// EXP-0042: zero-copy KV for native speculation. Speculation (SpecDecoder: M-row verify passes with forced
// rejections, plain stretches on the static plan) decodes in an external HEAD-MAJOR storage (MLX's KVCacheSimple
// layout [kvHead][capacity][headDim] per layer, allocated here and filled with a sentinel) and is compared with plain
// greedy decode in the engine-owned POSITION-MAJOR arena:
// (a) tokens equal, and after every pass the K/V rows of the accepted positions are bit-identical to the position-major
//     rows of the same positions;
// (b) every row below the start of the pass is bit-unchanged (snapshot per pass). In head-major storage a store at
//     position >= capacity of head h would land in head h + 1's first rows, so (b) also catches capacity overruns;
// (c) no row at or above max(previous length + width, length) was ever written (still the sentinel), nor the guard
//     bytes after the last head;
// (d) growth: the storage is replaced through the engine's grow handler between two speculation segments, the first
//     segment ending 3 rows before the old capacity, so the next verify window straddles it; the released storage is
//     never written again; the same with plain decode only;
// (e) near the context limit: capacity = prompt + gen exactly (not a multiple of 256), widths shrink at the end, the
//     last row written is capacity - 1, and one more token throws contextFull (no grow handler).
// The speculation cases need the verify runner's head-stride support (EXP-0037 runner change, handed off: see
// experiments/EXP-0042); without it they skip with that reason. The plain-decode growth case runs either way.
import Foundation
import Metal
import XCTest

@testable import OscillaCore
@testable import OscillaKernels

final class ZeroCopySpecKVTests: XCTestCase {
    static let sentinel: UInt16 = 0x3F81
    static let guardBytes = 4096
    nonisolated(unsafe) static var sharedContext: MetalContext?
    nonisolated(unsafe) static var reference: (NativeQwen3, PlanRunner)?

    func context() throws -> MetalContext {
        if let c = Self.sharedContext { return c }
        let c = try MetalContext()
        Self.sharedContext = c
        return c
    }

    func modelDir() throws -> URL {
        guard let d = NativeQwen3.defaultModelDirectory() else { throw XCTSkip("model not in HF cache") }
        return d
    }

    /// Position-major engine-owned arena (the reference layout) and its static plan.
    func referenceEngine() throws -> (NativeQwen3, PlanRunner) {
        if let r = Self.reference { return r }
        let m = try NativeQwen3(modelDirectory: try modelDir(), maxContext: 1280, context: try context())
        let r = (m, try PlanRunner(model: m, inflight: 2))
        Self.reference = r
        return r
    }

    struct HeadMajor {
        let storage: NativeQwen3.KVStorage
        let buffers: [MTLBuffer]  // keys of layers 0 ..< L, then values
    }

    /// Head-major storage for every layer, `cap` positions, every byte (and a guard tail) set to the sentinel.
    func headMajor(_ m: NativeQwen3, cap: Int) -> HeadMajor {
        let nkv = m.config.num_key_value_heads, hd = m.config.head_dim, L = m.layers.count
        let bytes = nkv * cap * hd * 2 + Self.guardBytes
        let bufs = (0 ..< 2 * L).map { _ -> MTLBuffer in
            let b = m.ctx.device.makeBuffer(length: bytes, options: .storageModeShared)!
            let p = b.contents().bindMemory(to: UInt16.self, capacity: bytes / 2)
            for i in 0 ..< bytes / 2 { p[i] = Self.sentinel }
            return b
        }
        let s = NativeQwen3.KVStorage(
            keys: (0 ..< L).map { BufferRef(bufs[$0]) }, values: (0 ..< L).map { BufferRef(bufs[L + $0]) },
            headStride: cap * hd, posStride: hd, capacity: cap, label: "test-head-major")
        return HeadMajor(storage: s, buffers: bufs)
    }

    /// Address of row (position p, kv head h) of layer l's K or V, through the storage strides.
    func row(_ s: NativeQwen3.KVStorage, _ l: Int, _ v: Bool, _ p: Int, _ h: Int) -> UnsafeRawPointer {
        let ref = v ? s.values[l] : s.keys[l]
        return UnsafeRawPointer(ref.buffer.contents() + ref.offset + 2 * (h * s.headStride + p * s.posStride))
    }

    /// Positions [from, to) of storage a and b bit-identical (every layer, K and V, every head)? First mismatch or nil.
    func compareRows(_ a: NativeQwen3.KVStorage, _ b: NativeQwen3.KVStorage, from: Int, to: Int, nkv: Int, hd: Int)
        -> String?
    {
        for l in 0 ..< a.keys.count {
            for v in [false, true] {
                for p in from ..< to {
                    for h in 0 ..< nkv where memcmp(row(a, l, v, p, h), row(b, l, v, p, h), hd * 2) != 0 {
                        return "layer \(l) \(v ? "V" : "K") position \(p) head \(h)"
                    }
                }
            }
        }
        return nil
    }

    /// Copy of every buffer of a head-major storage.
    func snapshot(_ hm: HeadMajor) -> [Data] { hm.buffers.map { Data(bytes: $0.contents(), count: $0.length) } }

    /// Rows [0, n) of every head unchanged against the snapshot (contiguous per head in head-major storage)?
    func unchanged(_ hm: HeadMajor, _ snap: [Data], below n: Int, hd: Int, nkv: Int) -> String? {
        guard n > 0 else { return nil }
        let hs = hm.storage.headStride * 2
        for (i, b) in hm.buffers.enumerated() {
            let ok = snap[i].withUnsafeBytes { raw -> Bool in
                (0 ..< nkv).allSatisfy { h in memcmp(b.contents() + h * hs, raw.baseAddress! + h * hs, n * hd * 2) == 0 }
            }
            if !ok { return "buffer \(i): a row below \(n) changed" }
        }
        return nil
    }

    /// Rows [from, capacity) of every head and the guard tail still the sentinel?
    func untouched(_ hm: HeadMajor, from: Int, hd: Int, nkv: Int) -> String? {
        let cap = hm.storage.capacity, hs = hm.storage.headStride * 2
        let n = max(0, cap - from) * hd * 2
        let sent = [UInt16](repeating: Self.sentinel, count: max(n, Self.guardBytes) / 2)
        for (i, b) in hm.buffers.enumerated() {
            let ok = sent.withUnsafeBytes { s -> Bool in
                (0 ..< nkv).allSatisfy { h in n == 0 || memcmp(b.contents() + h * hs + from * hd * 2, s.baseAddress!, n) == 0 }
                    && memcmp(b.contents() + nkv * hs, s.baseAddress!, Self.guardBytes) == 0
            }
            if !ok { return "buffer \(i): a row at or above \(from) (or the guard tail) was written" }
        }
        return nil
    }

    /// Forced prefill through the static plan; returns the greedy token after the prompt (position = prompt.count).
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

    /// Plain greedy reference in the position-major arena: tokens after the prompt and the arena's storage (valid
    /// for positions < prompt.count + gen until the reference engine runs again).
    func plainReference(_ prompt: [UInt32], gen: Int) throws -> (first: UInt32, tokens: [UInt32], kv: NativeQwen3.KVStorage) {
        let (m, r) = try referenceEngine()
        let first = try prefill(r, prompt)
        var toks: [UInt32] = []
        try r.run(first: first, steps: gen, forced: { _ in nil }, onResult: { _, t, _ in toks.append(t); return true })
        XCTAssertEqual(m.position, prompt.count + gen)
        return (first, toks, m.kv)
    }

    /// Lookup drafts padded to the cap with one token corrupted per pass (nearly every pass rejects rows).
    func forcedRollback(seed: UInt64) -> (inout [UInt32], Int) -> Void {
        var rnd = seed
        return { d, cap in
            guard cap > 0 else { return }
            while d.count < cap { d.append(UInt32(1000 + 7 * d.count)) }
            rnd = rnd &* 6364136223846793005 &+ 1442695040888963407
            let j = Int((rnd >> 33) % UInt64(cap))
            d[j] = d[j] ^ 0x15
        }
    }

    /// In-place engine with head-major storage of capacity cap attached at position 0, its plan and verifier; throws
    /// XCTSkip if the verify runner refuses head-major storage.
    func inPlaceEngine(cap: Int, needVerify: Bool) throws -> (NativeQwen3, PlanRunner, VerifyRunner?, HeadMajor) {
        let m = try NativeQwen3(modelDirectory: try modelDir(), maxContext: cap, context: try context(), kvMode: .inPlace)
        let hm = headMajor(m, cap: cap)
        m.attachKV(hm.storage, position: 0, holder: hm.buffers)
        let r = try PlanRunner(model: m, inflight: 2)
        guard needVerify else { return (m, r, nil, hm) }
        let v = try VerifyRunner(model: m, maxM: 16)
        do { try v.checkStorage() } catch NativeError.unsupported(let why) {
            throw XCTSkip("verify runner refuses head-major storage at this commit (needs the EXP-0037 runner change "
                + "handed off in experiments/EXP-0042): \(why)")
        }
        return (m, r, v, hm)
    }

    /// One speculation segment on the in-place engine with per-pass checks (a), (b), (c). Returns the emitted tokens.
    func specSegment(
        _ m: NativeQwen3, _ hm: HeadMajor, spec: SpecDecoder, prompt: [UInt32], first: UInt32, count: Int,
        ref: NativeQwen3.KVStorage, label: String, highWater: inout Int
    ) throws -> [UInt32] {
        let nkv = m.config.num_key_value_heads, hd = m.config.head_dim
        var snap = snapshot(hm)
        var prev = m.position
        var hw = highWater
        var failures: [String] = []
        var passes = 0
        spec.boundaryHook = {
            passes += 1
            let cur = m.position
            if let f = self.unchanged(hm, snap, below: prev, hd: hd, nkv: nkv) { failures.append("pass \(passes): \(f)") }
            if let f = self.compareRows(hm.storage, ref, from: prev, to: cur, nkv: nkv, hd: hd) {
                failures.append("pass \(passes): accepted row differs from position-major: \(f)")
            }
            hw = max(hw, prev + spec.width, cur)
            if let f = self.untouched(hm, from: min(hw, hm.storage.capacity), hd: hd, nkv: nkv) {
                failures.append("pass \(passes): \(f)")
            }
            snap = self.snapshot(hm)
            prev = cur
        }
        var out: [UInt32] = []
        let st = try spec.generate(prompt: prompt, first: first, count: count, onEmit: { out.append(contentsOf: $0); return true })
        spec.boundaryHook = nil
        highWater = hw
        print(
            "[EXP-0042] \(label): width \(spec.width), \(count) tokens, passes \(st.passes), rollback passes "
                + "\(st.rollbackPasses), accepted \(st.accepted)/\(st.drafted), plain tokens \(st.plainTokens), "
                + "widths \(st.widthHistogram), boundaries checked \(passes), failures \(failures.count)")
        for f in failures.prefix(5) { XCTFail("\(label): \(f)") }
        XCTAssertGreaterThan(st.rollbackPasses, 0, "\(label): the run must roll rows back")
        return out
    }

    /// (a)-(c): verify + rollback in head-major storage at widths 2, 8, 16, forced rejections, a prompt whose run
    /// crosses the two-pass attention switch (1024 keys) inside verify passes as well.
    func testSpecRollbackHeadMajorEqualsPositionMajor() throws {
        for (promptLen, gen, widths) in [(120, 96, [2, 8, 16]), (1000, 48, [8])] {
            let prompt = (0 ..< promptLen).map { UInt32(($0 * 7919 + 13) % 20000 + 1000) }
            let ref = try plainReference(prompt, gen: gen)
            for w in widths {
                let cap = ((promptLen + gen + 16 + 255) / 256) * 256
                let (m, r, v, hm) = try inPlaceEngine(cap: cap, needVerify: true)
                let first = try prefill(r, prompt)
                XCTAssertEqual(first, ref.first)
                XCTAssertNil(compareRows(hm.storage, ref.kv, from: 0, to: promptLen, nkv: 8, hd: 128), "prefill rows")
                let spec = try SpecDecoder(model: m, width: w, ngramMax: 3, ngramMin: 1, verifier: v!, planRunner: r)
                spec.draftTransform = forcedRollback(seed: 12345)
                var hw = m.position
                let out = try specSegment(
                    m, hm, spec: spec, prompt: prompt, first: first, count: gen, ref: ref.kv,
                    label: "rollback p\(promptLen) w\(w)", highWater: &hw)
                XCTAssertEqual(out, ref.tokens, "tokens, prompt \(promptLen) width \(w)")
                XCTAssertEqual(m.position, promptLen + gen)
                XCTAssertNil(compareRows(hm.storage, ref.kv, from: 0, to: promptLen + gen, nkv: 8, hd: 128), "all rows")
            }
        }
    }

    /// Test grow handler: a new head-major storage of roundup(n, 256) positions (MLX's step), rows below the length
    /// copied per head (what mlxGrowInPlaceKV does with MLX arrays), the rest sentinel. Records the storages.
    final class Grower: @unchecked Sendable {
        var made: [ZeroCopySpecKVTests.HeadMajor] = []
        var calls: [(need: Int, position: Int)] = []
    }

    func growHandler(_ t: ZeroCopySpecKVTests, _ m: NativeQwen3, _ g: Grower, old: HeadMajor) -> NativeQwen3.KVGrowHandler {
        return { [unowned m] need, pos in
            g.calls.append((need, pos))
            let cap = ((need + 255) / 256) * 256
            let nhm = t.headMajor(m, cap: cap)
            let src = g.made.last ?? old
            let nkv = m.config.num_key_value_heads, hd = m.config.head_dim
            for (i, b) in nhm.buffers.enumerated() {
                for h in 0 ..< nkv {
                    memcpy(b.contents() + h * nhm.storage.headStride * 2,
                        src.buffers[i].contents() + h * src.storage.headStride * 2, pos * hd * 2)
                }
            }
            g.made.append(nhm)
            return (nhm.storage, nhm.buffers)
        }
    }

    /// (d) with speculation: segment 1 ends 3 rows before the old capacity (widths shrink there), the storage grows,
    /// segment 2's first verify window straddles the old capacity; forced rejections in both segments.
    func testSpecAcrossStorageGrowth() throws {
        let promptLen = 120, gen = 100, cap1 = 160
        let prompt = (0 ..< promptLen).map { UInt32(($0 * 7919 + 13) % 20000 + 1000) }
        let ref = try plainReference(prompt, gen: gen)
        let (m, r, v, hm) = try inPlaceEngine(cap: cap1, needVerify: true)
        let g = Grower()
        m.setKVGrowHandler(growHandler(self, m, g, old: hm))
        let first = try prefill(r, prompt)
        let spec = try SpecDecoder(model: m, width: 8, ngramMax: 3, ngramMin: 1, verifier: v!, planRunner: r)
        spec.draftTransform = forcedRollback(seed: 777)
        let n1 = cap1 - 3 - promptLen
        var hw = m.position
        let out1 = try specSegment(
            m, hm, spec: spec, prompt: prompt, first: first, count: n1, ref: ref.kv, label: "growth seg1", highWater: &hw)
        XCTAssertEqual(m.position, cap1 - 3)
        XCTAssertEqual(out1, Array(ref.tokens[0 ..< n1]))
        let gen0 = m.kvGeneration
        XCTAssertNoThrow(try m.ensureKVCapacity(cap1 - 1), "within capacity: no growth")
        XCTAssertEqual(m.kvGeneration, gen0)
        try m.ensureKVCapacity(promptLen + gen)
        XCTAssertEqual(g.calls.count, 1)
        XCTAssertEqual(g.calls.first?.position, cap1 - 3)
        XCTAssertEqual(m.kvCapacity, 256)
        XCTAssertEqual(m.position, cap1 - 3, "growth keeps the length")
        XCTAssertGreaterThan(m.kvGeneration, gen0, "plans and verifier must re-bind")
        let nhm = g.made[0]
        XCTAssertNil(compareRows(nhm.storage, ref.kv, from: 0, to: cap1 - 3, nkv: 8, hd: 128), "copied rows")
        let oldSnap = snapshot(hm)
        let prompt2 = prompt + [first] + out1.dropLast()
        hw = m.position
        let out2 = try specSegment(
            m, nhm, spec: spec, prompt: prompt2, first: out1.last!, count: gen - n1, ref: ref.kv, label: "growth seg2",
            highWater: &hw)
        XCTAssertEqual(out1 + out2, ref.tokens)
        XCTAssertEqual(m.position, promptLen + gen)
        XCTAssertNil(compareRows(nhm.storage, ref.kv, from: 0, to: promptLen + gen, nkv: 8, hd: 128), "all rows")
        XCTAssertNil(unchanged(hm, oldSnap, below: cap1, hd: 128, nkv: 8), "released storage written after growth")
    }

    /// (d) with plain decode only (static plan, K = 2 in flight): grows at the capacity, tokens and rows equal.
    func testPlainDecodeAcrossStorageGrowth() throws {
        let promptLen = 120, gen = 100, cap1 = 160
        let prompt = (0 ..< promptLen).map { UInt32(($0 * 7919 + 13) % 20000 + 1000) }
        let ref = try plainReference(prompt, gen: gen)
        let (m, r, _, hm) = try inPlaceEngine(cap: cap1, needVerify: false)
        let first = try prefill(r, prompt)
        XCTAssertThrowsError(try m.ensureKVCapacity(cap1 + 1), "no grow handler: contextFull")
        let g = Grower()
        m.setKVGrowHandler(growHandler(self, m, g, old: hm))
        var toks: [UInt32] = []
        let n1 = cap1 - promptLen
        try r.run(first: first, steps: n1, forced: { _ in nil }, onResult: { _, t, _ in toks.append(t); return true })
        XCTAssertThrowsError(
            try r.run(first: toks.last!, steps: 1, forced: { _ in nil }, onResult: { _, _, _ in true }), "full")
        try m.ensureKVCapacity(promptLen + gen)
        try r.run(first: toks.last!, steps: gen - n1, forced: { _ in nil }, onResult: { _, t, _ in toks.append(t); return true })
        XCTAssertEqual(toks, ref.tokens)
        XCTAssertNil(compareRows(g.made[0].storage, ref.kv, from: 0, to: promptLen + gen, nkv: 8, hd: 128), "rows")
        XCTAssertNil(untouched(g.made[0], from: promptLen + gen, hd: 128, nkv: 8))
        m.detachKV()
        XCTAssertThrowsError(try m.ensureKVCapacity(1), "detach drops the grow handler")
    }

    /// (e) capacity = prompt + gen exactly (197, not a multiple of 256 or of 8 positions): verify widths shrink at the
    /// end, nothing is written at or past the capacity (head h + 1's first rows and the guard tail unchanged), and the
    /// next token throws contextFull.
    func testSpecNearContextLimit() throws {
        let promptLen = 120, gen = 77, cap = promptLen + gen
        let prompt = (0 ..< promptLen).map { UInt32(($0 * 7919 + 13) % 20000 + 1000) }
        let ref = try plainReference(prompt, gen: gen)
        for w in [8, 16] {
            let (m, r, v, hm) = try inPlaceEngine(cap: cap, needVerify: true)
            let first = try prefill(r, prompt)
            let spec = try SpecDecoder(model: m, width: w, ngramMax: 3, ngramMin: 1, verifier: v!, planRunner: r)
            spec.draftTransform = forcedRollback(seed: 4242)
            var hw = m.position
            let out = try specSegment(
                m, hm, spec: spec, prompt: prompt, first: first, count: gen, ref: ref.kv, label: "limit w\(w)",
                highWater: &hw)
            XCTAssertEqual(out, ref.tokens)
            XCTAssertEqual(m.position, cap)
            XCTAssertNil(untouched(hm, from: cap, hd: 128, nkv: 8), "guard tail")
            XCTAssertNil(compareRows(hm.storage, ref.kv, from: 0, to: cap, nkv: 8, hd: 128), "all rows")
            let snap = snapshot(hm)
            spec.draftTransform = nil
            XCTAssertThrowsError(
                try spec.generate(prompt: prompt + [first] + out.dropLast(), first: out.last!, count: 1, onEmit: { _ in true }))
            XCTAssertThrowsError(try v!.forward([1]), "verify past the capacity")
            XCTAssertThrowsError(try m.ensureKVCapacity(cap + 1), "no grow handler: contextFull")
            XCTAssertEqual(m.position, cap)
            XCTAssertNil(unchanged(hm, snap, below: cap, hd: 128, nkv: 8), "failed calls wrote nothing")
            XCTAssertNil(untouched(hm, from: cap, hd: 128, nkv: 8), "guard tail after failed calls")
        }
    }
}
