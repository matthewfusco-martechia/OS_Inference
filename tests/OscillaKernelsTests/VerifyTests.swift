// EXP-0031 S5 tests: the multi-row verify forward against the native one-row path (a), trim (c), GPU accept (d).
import Foundation
import XCTest

@testable import OscillaCore
@testable import OscillaKernels

final class VerifyTests: XCTestCase {
    nonisolated(unsafe) static var shared: NativeQwen3?
    func model() throws -> NativeQwen3 {
        if let m = Self.shared { return m }
        guard let dir = NativeQwen3.defaultModelDirectory() else { throw XCTSkip("model not in HF cache") }
        let m = try NativeQwen3(modelDirectory: dir, maxContext: 1100)
        Self.shared = m
        return m
    }
    static func prompt(_ n: Int) -> [UInt32] { (0 ..< n).map { UInt32(($0 * 7919 + 13) % 20000 + 1000) } }

    /// Feeds the prompt one row at a time; returns the greedy next token.
    func prefill(_ m: NativeQwen3, _ p: [UInt32]) throws -> UInt32 {
        m.reset()
        var next: UInt32 = 0
        for t in p { next = try m.step(token: t) }
        return next
    }

    /// (a) Every row of the M-row forward vs the one-row path fed the same tokens (bitwise; else max-abs / top-1).
    func testRowsBitIdenticalToOneRowPath() throws {
        let m = try model()
        let v = try VerifyRunner(model: m)
        for (plen, Ms) in [(40, Array(2 ... 16)), (1018, [8, 12, 16])] {
            let p = Self.prompt(plen)
            let first = try prefill(m, p)
            // tokens: greedy continuation for half the rows, then arbitrary ids (a verify sees wrong drafts too)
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
                try v.forward(toks)
                var exact = 0, top1Diff = 0
                var maxAbs: Float = 0
                for r in 0 ..< M {
                    let got = v.logitsRow(r)
                    if got == ref[r] { exact += 1; continue }
                    var gm: Float = 0
                    for j in 0 ..< got.count { gm = max(gm, abs(bf16ToFloat(got[j]) - bf16ToFloat(ref[r][j]))) }
                    maxAbs = max(maxAbs, gm)
                    if v.argmaxRows(M)[r] != argmaxLowest(ref[r]) { top1Diff += 1 }
                }
                print("[EXP-0031 S5 a] pos \(plen) M=\(M): \(exact)/\(M) rows bit-identical, max_abs \(maxAbs), top1 differs \(top1Diff), dispatches \(v.lastDispatchCount)")
                XCTAssertEqual(exact, M, "pos \(plen) M=\(M)")
            }
        }
    }

    func argmaxLowest(_ b: [UInt16]) -> UInt32 {
        var bi = 0
        for i in 1 ..< b.count where bf16ToFloat(b[i]) > bf16ToFloat(b[bi]) { bi = i }
        return UInt32(bi)
    }

    /// (c) Forward M, trim back by r: the next step equals a cache that never saw the trimmed tokens (bitwise).
    func testTrimIsExactAndCopyFree() throws {
        let m = try model()
        let v = try VerifyRunner(model: m)
        let p = Self.prompt(40)
        for (M, r) in [(8, 5), (16, 15), (4, 1), (2, 2)] {
            let first = try prefill(m, p)
            let toks = [first] + (1 ..< M).map { UInt32(2000 + 11 * $0) }
            try v.forward(toks)
            v.trim(to: 40 + M - r)
            let probe: UInt32 = 4242
            _ = try m.step(token: probe)
            let a = m.readBF16Bits(m.arena.logits, count: m.config.vocab_size)
            // never saw them: prompt + the kept tokens fed one at a time, then the probe
            _ = try prefill(m, p)
            for t in toks[0 ..< (M - r)] { _ = try m.step(token: t) }
            _ = try m.step(token: probe)
            let b = m.readBF16Bits(m.arena.logits, count: m.config.vocab_size)
            print("[EXP-0031 S5 c] M=\(M) trim r=\(r): next-step logits bit-identical: \(a == b)")
            XCTAssertEqual(a, b, "M=\(M) r=\(r)")
        }
    }

    /// (d) Accept computed on the GPU equals the host's rule; only {accepted, next} is read back.
    func testAcceptOnGPU() throws {
        let m = try model()
        let v = try VerifyRunner(model: m)
        let p = Self.prompt(40)
        let first = try prefill(m, p)
        var greedy: [UInt32] = [first]
        for _ in 0 ..< 16 { greedy.append(try m.step(token: greedy.last!)) }
        for (M, good) in [(8, 8), (8, 3), (8, 0), (16, 11), (2, 1), (5, 5)] {
            m.setPosition(40)
            var toks = Array(greedy[0 ..< M])
            if good < M - 1 { toks[good + 1] = toks[good + 1] &+ 1 }  // first wrong draft at row good + 1
            let (acc, next) = try v.verify(toks)
            let expectAcc = min(good, M - 1)
            let expectNext = greedy[expectAcc + 1]
            print("[EXP-0031 S5 d] M=\(M) correct drafts \(min(good, M - 1)): GPU accepted \(acc), next \(next) (host rule: \(expectAcc), \(expectNext)); cache length \(m.position)")
            XCTAssertEqual(acc, expectAcc)
            XCTAssertEqual(next, expectNext)
            XCTAssertEqual(m.position, 40 + acc + 1)
        }
    }
}
