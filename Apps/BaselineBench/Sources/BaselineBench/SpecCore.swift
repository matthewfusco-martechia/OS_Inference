// EXP-0029: narrow-width speculative decoding arms, shared by the Mac runner (BaselineBench --api spec, or
// --api probe with a {"type": "spec"} trial) and the iPhone app (gen_project.py compiles this same file).
// Definitions and commands: experiments/EXP-0029/HARNESS_NOTES.md. Keep the two in sync.
//
// Arms ("arm" field of a spec trial; greedy only):
//   P               plain greedy in our loop: one-row forwards, next forward issued with the GPU token before the
//                   previous token is read back (the same pipelining as upstream TokenIterator). Drafter off.
//   P-stock         upstream TokenIterator (reference for the P loop; not part of the plan's arms).
//   L-up            prompt lookup, verified by one (k+1)-row forward, round structured like upstream
//                   SpeculativeTokenIterator (Evaluate.swift:1771-1880 @0e4e170): sample all rows, blocking
//                   readback of every target token, compare on the CPU, trim.
//   L-our           same drafter; acceptance computed on the GPU (argmax of all rows, comparison with the draft,
//                   accepted length and next token as one int32[2] array); one small readback per round;
//                   "pipeline": "optimistic" (default) issues round r+1 before r is read back, assuming r accepts
//                   everything (discarded and trimmed if not); "off" = no overlap.
//   L-our-adaptive  L-our with k chosen per round from the match length and a cost table c(M), drafting switched
//                   off after "miss_run" rounds with nothing accepted, resumed when a match of "resume_match_len"
//                   appears.
//   L-native        (EXP-0031) prompt lookup verified by the native Metal engine (M-row forward, accept on the GPU,
//                   copy-free trim); host-provided through specNativeGenerate.
//   S-up            upstream SpeculativeTokenIterator, draft model from "draft_model" (a path; on the iPhone a
//                   name under Documents/models resolved by the host).
//   Any L-our arm with "guard": true re-checks, with a one-row forward, the first emitted row whose top-2 logit gap
//   is below "guard_gap" (default 0.125); extra forwards counted in guard_forwards.
//
// Prompt-lookup drafter: written for this harness. Ideas credited: llama.cpp common/speculative.cpp and
// ngram/prompt-lookup decoding (longest n-gram first, propose the tokens that followed), mlx-dspark lookup.py
// (incremental n-gram -> last position index so drafting cost per token is O(n)). No code copied.
import CryptoKit
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

let specCoreVersion = "speccore/1"
let specArms: Set<String> = ["P", "P-stock", "L-up", "L-our", "L-our-adaptive", "S-up", "L-native"]

/// EXP-0031: arm "L-native" (prompt lookup verified by the native Metal engine's M-row forward, accept on the GPU).
/// Provided by hosts that link the native engine (iOS app: NativeSpec.swift; Apps/NativeParityMac); nil elsewhere,
/// where the arm reports an error. Arguments: probe params, model, prompt, max_new, stops, prefill step, cfg, stats.
nonisolated(unsafe) var specNativeGenerate: (
    ([String: Any], ModelContext, [Int32], Int, Set<Int32>, Int, SpecCfg, inout SpecStats) throws
        -> (out: [Int32], ttftNs: UInt64, stop: String, byWidth: [Int: Int])
)? = nil

/// Resolves job paths (prompt_file, draft_model). The iPhone app maps relative names into Documents.
nonisolated(unsafe) var specPathResolver: (String) -> String = { NSString(string: $0).expandingTildeInPath }
/// Loads a model directory (S-up draft). Set by the host (Mac runner / iPhone app).
nonisolated(unsafe) var specModelLoader: ((String) throws -> ModelContext)? = nil

/// Default phone cost table (EXP-0022 device result, Qwen3-0.6B): c(M) = time(M-row forward) / time(1-row).
let specDefaultCostTable: [Int: Double] = [1: 1.0, 2: 1.05, 3: 1.10, 4: 1.28, 5: 1.41, 6: 1.75, 8: 2.08]

// MARK: - drafter

struct NGramKey: Hashable {
    var a: Int32 = -1, b: Int32 = -1, c: Int32 = -1, d: Int32 = -1
}

struct LookupProposal {
    var cont: [Int32] = []
    var matchLen = 0
    var n = 0
}

/// Incremental prompt-lookup index over prompt + output. For every n in nMin...nMax it maps an n-gram to the
/// most recent end position e that has a follower (e < count-1). append is O(nMax), propose is O(nMax + k + 32).
struct LookupDrafter {
    private(set) var toks: [Int32] = []
    let nMax: Int
    let nMin: Int
    private var maps: [[NGramKey: Int]]

    init(nMax: Int, nMin: Int) {
        self.nMax = max(1, min(4, nMax))
        self.nMin = max(1, min(self.nMax, nMin))
        maps = Array(repeating: [:], count: self.nMax - self.nMin + 1)
    }

    @inline(__always) private func v(_ i: Int, _ extra: [Int32]) -> Int32 {
        i < toks.count ? toks[i] : extra[i - toks.count]
    }

    private func key(end: Int, n: Int, _ extra: [Int32]) -> NGramKey {
        var k = NGramKey()
        k.a = v(end, extra)
        if n > 1 { k.b = v(end - 1, extra) }
        if n > 2 { k.c = v(end - 2, extra) }
        if n > 3 { k.d = v(end - 3, extra) }
        return k
    }

    mutating func append(_ t: Int32) {
        toks.append(t)
        let e = toks.count - 2
        guard e >= 0 else { return }
        for n in nMin ... nMax where e - n + 1 >= 0 {
            maps[n - nMin][key(end: e, n: n, [])] = e
        }
    }

    mutating func append<S: Sequence>(contentsOf s: S) where S.Element == Int32 { for t in s { append(t) } }

    /// Lookup on the virtual sequence toks + extra (extra = tokens assumed but not committed; their n-grams are not
    /// indexed). Longest n first. Continuation: up to k tokens after the match, read from the virtual sequence.
    func propose(extra: [Int32] = [], k: Int) -> LookupProposal {
        let total = toks.count + extra.count
        let last = total - 1
        guard k > 0, last >= 0 else { return LookupProposal() }
        for n in stride(from: nMax, through: nMin, by: -1) where last - n + 1 >= 0 {
            guard let e = maps[n - nMin][key(end: last, n: n, extra)], e != last else { continue }
            let cont = (e + 1 ..< min(total, e + 1 + k)).map { v($0, extra) }
            var m = n
            while m < 32 && e - m >= 0 && v(e - m, extra) == v(last - m, extra) { m += 1 }
            return LookupProposal(cont: cont, matchLen: m, n: n)
        }
        return LookupProposal()
    }
}

// MARK: - adaptive policy

struct AdaptivePolicy {
    let costs: [Int: Double]
    let maxK: Int
    let missRun: Int
    let resumeLen: Int
    let decay: Double
    let priorA: Double
    let priorM: Double
    var accW = 0.0
    var missW = 0.0
    var misses = 0
    var off = false
    var offRounds = 0
    var switchesOff = 0
    var resumes = 0

    init(_ p: [String: Any]) {
        var c = specDefaultCostTable
        if let t = p["cost_table"] as? [String: Any] {
            c = [:]
            for (k, v) in t { if let m = Int(k), let d = (v as? NSNumber)?.doubleValue { c[m] = d } }
            c[1] = c[1] ?? 1.0
        }
        costs = c
        maxK = min(pInt(p, "max_k", (c.keys.max() ?? 1) - 1), (c.keys.max() ?? 1) - 1)
        missRun = pInt(p, "miss_run", 4)
        resumeLen = pInt(p, "resume_match_len", 6)
        decay = pDouble(p, "alpha_decay", 0.9)
        priorA = pDouble(p, "alpha_prior_accept", 1.5)
        priorM = pDouble(p, "alpha_prior_miss", 1.0)
    }

    /// c(M), linear interpolation between table entries.
    func cost(_ m: Int) -> Double {
        if let c = costs[m] { return c }
        let ks = costs.keys.sorted()
        guard let hi = ks.first(where: { $0 > m }), let lo = ks.last(where: { $0 < m }) else { return .infinity }
        let f = Double(m - lo) / Double(hi - lo)
        return costs[lo]! + f * (costs[hi]! - costs[lo]!)
    }

    var alpha: Double { (accW + priorA) / (accW + missW + priorA + priorM) }

    /// k in 0...avail maximising E[emitted](k) / c(k+1), E = sum_{i=0..k} alpha^i.
    mutating func choose(avail: Int, matchLen: Int) -> Int {
        if off {
            if avail > 0 && matchLen >= resumeLen {
                off = false
                misses = 0
                resumes += 1
            } else {
                offRounds += 1
                return 0
            }
        }
        let a = alpha
        var best = 0
        var bestScore = 1.0 / cost(1)
        var e = 1.0
        var p = 1.0
        for k in stride(from: 1, through: min(avail, maxK), by: 1) {
            p *= a
            e += p
            let s = e / cost(k + 1)
            if s > bestScore { bestScore = s; best = k }
        }
        return best
    }

    mutating func update(drafted: Int, accepted: Int) {
        guard drafted > 0 else { return }
        accW = decay * accW + Double(accepted)
        missW = decay * missW + (accepted < drafted ? 1 : 0)
        if accepted == 0 {
            misses += 1
            if misses >= missRun && !off { off = true; switchesOff += 1 }
        } else {
            misses = 0
        }
    }
}

// MARK: - operation log

/// One target forward. ids: the M input tokens (S-up: rejected drafts unknown, written as -1 and replayed as 0).
/// Emitted tokens of this forward = argmax rows emitFrom ..< kept. discarded: trimmed in full, emits nothing.
final class SpecFwd {
    var ids: [Int32]
    var call: String  // "next" = model.nextTokenLogits (prefill remainder), "full" = callAsFunction
    var emitFrom: Int
    var kept: Int
    var discarded = false
    var guardCheck = false
    var role = "round"  // "remainder" (prefill remainder, emits its last row), "round", "guard"
    var logitsSHA: String? = nil
    var tgt: [Int32]? = nil
    init(ids: [Int32], call: String, emitFrom: Int) {
        self.ids = ids
        self.call = call
        self.emitFrom = emitFrom
        kept = ids.count
    }
}

enum SpecOp {
    case prefill(Int)
    case fwd(SpecFwd)
    case trim(Int)

    var json: Any {
        switch self {
        case .prefill(let n): return ["op": "prefill", "n": n]
        case .trim(let n): return ["op": "trim", "n": n]
        case .fwd(let f):
            var d: [String: Any] = [
                "op": "fwd", "ids": f.ids.map(Int.init), "call": f.call, "emit_from": f.emitFrom, "kept": f.kept,
            ]
            if f.discarded { d["discarded"] = true }
            if f.guardCheck { d["guard"] = true }
            d["role"] = f.role
            if let h = f.logitsSHA { d["logits_sha256"] = h }
            if let t = f.tgt { d["tgt"] = t.map(Int.init) }
            return d
        }
    }

    static func parse(_ a: Any) throws -> SpecOp {
        guard let d = a as? [String: Any], let op = d["op"] as? String else { throw ProbeError.bad("bad op") }
        switch op {
        case "prefill": return .prefill(pInt(d, "n", 0))
        case "trim": return .trim(pInt(d, "n", 0))
        case "fwd":
            let f = SpecFwd(ids: pInts(d, "ids", []).map(Int32.init), call: pString(d, "call", "full"),
                            emitFrom: pInt(d, "emit_from", 0))
            f.kept = pInt(d, "kept", f.ids.count)
            f.discarded = pBool(d, "discarded", false)
            f.guardCheck = pBool(d, "guard", false)
            f.role = pString(d, "role", "round")
            f.logitsSHA = d["logits_sha256"] as? String
            f.tgt = (d["tgt"] as? [Any])?.compactMap { ($0 as? NSNumber)?.int32Value }
            return .fwd(f)
        default: throw ProbeError.bad("bad op \(op)")
        }
    }
}

// MARK: - target wrapper

final class SpecTarget {
    let model: any LanguageModel
    var cache: [KVCache]
    let check: Bool
    var ops: [SpecOp] = []
    var fwdByWidth: [Int: Int] = [:]
    var discardedByWidth: [Int: Int] = [:]
    var trims = 0

    init(model: any LanguageModel, check: Bool) throws {
        self.model = model
        self.cache = try model.newCache(parameters: nil)
        self.check = check
    }

    var offset: Int { cache.first?.offset ?? 0 }

    /// Same as TokenIterator.prepare at 0e4e170: model.prepare with PrefillParameters(stepSize, .balanced);
    /// returns the remainder TokenIterator.step forwards.
    func prefill(_ prompt: [Int32], step: Int) throws -> [Int32] {
        switch try model.prepare(
            LMInput(tokens: MLXArray(prompt)), cache: cache, state: nil,
            prefill: PrefillParameters(stepSize: step, chunking: .balanced))
        {
        case .tokens(let t):
            let rem = t.tokens.reshaped(-1).asArray(Int32.self)
            ops.append(.prefill(prompt.count - rem.count))
            return rem
        case .logits:
            throw ProbeError.bad("spec: model.prepare returned logits (unsupported model)")
        }
    }

    /// Builds (does not evaluate) a forward of `input` ([M] int32). Returns logits [M, V].
    func forward(_ input: MLXArray, rec: SpecFwd) -> MLXArray {
        let m = rec.ids.count
        fwdByWidth[m, default: 0] += 1
        ops.append(.fwd(rec))
        let text = LMInput.Text(tokens: input.reshaped(1, -1))
        let out: MLXArray
        if rec.call == "next" {
            out = model.nextTokenLogits(text, cache: cache, state: nil).logits
        } else {
            out = model(text, cache: cache, state: nil).logits
        }
        return out[0]
    }

    func checkRecord(_ logits: MLXArray, _ rec: SpecFwd) {
        guard check else { return }
        eval(logits)
        rec.logitsSHA = probeSHA256(logits)
        rec.tgt = argMax(logits, axis: -1).asType(.int32).asArray(Int32.self)
    }

    func trim(_ n: Int) throws {
        guard n > 0 else { return }
        try probeTrim(cache, n)
        ops.append(.trim(n))
        trims += 1
    }

    func discard(_ rec: SpecFwd) {
        rec.discarded = true
        rec.kept = 0
        let m = rec.ids.count
        discardedByWidth[m, default: 0] += 1
    }
}

// MARK: - per-generation stats

struct SpecStats {
    var rounds = 0  // target forwards after the prefill remainder (incl. discarded and guard)
    var drafted = 0
    var accepted = 0
    var draftRounds = 0
    var guardForwards = 0
    var guardTriggers = 0
    var readbacks = 0
    var drafterNs: UInt64 = 0
    var verifyNs: UInt64 = 0
    var readbackWaitNs: UInt64 = 0
    var optimisticIssued = 0
    var optimisticDiscarded = 0
    var optimisticPredictionHits = 0
    var optimisticWaits = 0
}

struct SpecCfg {
    var arm: String
    var k: Int
    var pipeline: String
    var guardOn: Bool
    var guardGap: Float
    var dumpGaps: Bool
    var nMax: Int
    var nMin: Int
    var adaptive: [String: Any]
}

// MARK: - lookup / plain loops

/// Pending GPU round of our loop.
struct SpecPending {
    var rec: SpecFwd
    var draft: [Int32]
    var res: MLXArray  // int32 [acc, next, guardRow]
    var gap: MLXArray?  // float32 top-2 gap of the emitted row (dump_gaps)
    var assumedPrediction: Int32?  // optimistic: predicted first token (the bonus of the previous round)
}

/// top-2 gap per row, float32 [M].
func specTop2Gap(_ logits: MLXArray, tgt: MLXArray) -> MLXArray {
    let f = logits.asType(.float32)
    let m1 = f.max(axis: -1)
    let v = f.dim(-1)
    let iota = MLXArray(Int32(0) ..< Int32(v)).reshaped(1, -1)
    let masked = MLX.where(iota .== tgt.reshaped(-1, 1), MLXArray(-Float.infinity), f)
    return m1 - masked.max(axis: -1)
}

func specOurIssue(
    _ t: SpecTarget, input: MLXArray, ids: [Int32], draft: [Int32], emitFrom: Int, cfg: SpecCfg,
    stats: inout SpecStats, role: String = "round"
) -> SpecPending {
    let t0 = probeNow()
    let rec = SpecFwd(ids: ids, call: ids.count > 1 && emitFrom > 0 ? "next" : "full", emitFrom: emitFrom)
    rec.role = role
    let logits = t.forward(input, rec: rec)
    let tgt = argMax(logits, axis: -1).asType(.int32)
    let k = draft.count
    let acc: MLXArray
    if k > 0 {
        let eq = (tgt[0 ..< k] .== MLXArray(draft)).asType(.int32)
        acc = cumprod(eq, axis: 0).sum().asType(.int32)
    } else {
        acc = MLXArray(Int32(0))
    }
    // nextTokenLogits may project only the last row (quantizedVocabularyProjectionInput, >= 97 rows).
    let rowOffset = ids.count - logits.dim(0)
    let idx = (acc + Int32(emitFrom - rowOffset)).reshaped(1)
    let next = take(tgt, idx, axis: 0)
    var guardRow = MLXArray([Int32(-1)])
    var gapOut: MLXArray? = nil
    if (cfg.guardOn && k > 0 && role == "round") || cfg.dumpGaps {
        let gap = specTop2Gap(logits, tgt: tgt)
        if cfg.dumpGaps { gapOut = take(gap, idx, axis: 0) }
        if cfg.guardOn && k > 0 && role == "round" {
            let rows = MLXArray(Int32(0) ..< Int32(ids.count))
            let low = (gap .< MLXArray(cfg.guardGap)) .&& (rows .<= acc)
            let first = argMax(low.asType(.int32), axis: 0).asType(.int32)
            guardRow = MLX.where(low.any(), first, MLXArray(Int32(-1))).reshaped(1)
        }
    }
    let res = concatenated([acc.reshaped(1), next, guardRow])
    t.checkRecord(logits, rec)
    if let g = gapOut { asyncEval(res, g) } else { asyncEval(res) }
    stats.verifyNs += probeNow() - t0
    return SpecPending(rec: rec, draft: draft, res: res, gap: gapOut, assumedPrediction: nil)
}

/// Generation for P, L-up, L-our, L-our-adaptive. Returns (emitted ids, gaps for P, stats, ttft ns).
func specGenerateLoop(
    _ t: SpecTarget, prompt: [Int32], maxNew: Int, stops: Set<Int32>, step: Int, cfg: SpecCfg,
    stats: inout SpecStats, policy: inout AdaptivePolicy?, gaps: inout [Double], adaptiveKs: inout [Int: Int]
) throws -> (out: [Int32], ttftNs: UInt64, stop: String) {
    let tStart = probeNow()
    var ttft: UInt64 = 0
    var drafter = LookupDrafter(nMax: cfg.nMax, nMin: cfg.nMin)
    let useDrafter = cfg.arm != "P"
    if useDrafter {
        let td = probeNow()
        drafter.append(contentsOf: prompt)
        stats.drafterNs += probeNow() - td
    }
    let rem = try t.prefill(prompt, step: step)
    var out: [Int32] = []
    var stopReason = "max_new"

    // k for a round: fixed k or adaptive, capped by tokens left.
    func chooseDraft(_ p: LookupProposal, cap: Int) -> [Int32] {
        guard cap > 0, !p.cont.isEmpty else {
            if policy != nil { _ = policy!.choose(avail: 0, matchLen: 0) }
            return []
        }
        var k = min(p.cont.count, cap)
        if policy != nil { k = policy!.choose(avail: k, matchLen: p.matchLen) }
        return Array(p.cont.prefix(k))
    }
    func kCap() -> Int { cfg.arm == "L-our-adaptive" ? (policy?.maxK ?? 7) : cfg.k }

    /// Emits; returns true when finished.
    func emit(_ toks: [Int32]) -> Bool {
        for x in toks {
            out.append(x)
            if ttft == 0 { ttft = probeNow() - tStart }
            if useDrafter {
                let td = probeNow()
                drafter.append(x)
                stats.drafterNs += probeNow() - td
            }
            if stops.contains(x) { stopReason = "stop_id"; return true }
            if out.count >= maxNew { return true }
        }
        return false
    }

    if cfg.arm == "L-up" {
        // Upstream SpeculativeTokenIterator structure: build, sample all rows, eval + blocking readback, compare on CPU.
        let rec0 = SpecFwd(ids: rem, call: "next", emitFrom: rem.count - 1)
        rec0.role = "remainder"
        let l0 = t.forward(MLXArray(rem), rec: rec0)
        t.checkRecord(l0, rec0)
        let tok0 = argMax(l0[l0.dim(0) - 1], axis: -1)
        eval(tok0)
        stats.readbacks += 1
        if emit([tok0.item(Int32.self)]) { return (out, ttft, stopReason) }
        while true {
            let td = probeNow()
            let p = useDrafter ? drafter.propose(k: cfg.k) : LookupProposal()
            stats.drafterNs += probeNow() - td
            let draft = chooseDraft(p, cap: min(cfg.k, maxNew - out.count - 1))
            let ids = [out.last!] + draft
            let tv = probeNow()
            let rec = SpecFwd(ids: ids, call: "full", emitFrom: 0)
            let logits = t.forward(MLXArray(ids), rec: rec)
            let mainTokens = argMax(logits, axis: -1)
            t.checkRecord(logits, rec)
            eval(mainTokens)
            let list = mainTokens.asArray(Int32.self)
            stats.readbacks += 1
            var acc = 0
            while acc < draft.count && list[acc] == draft[acc] { acc += 1 }
            stats.verifyNs += probeNow() - tv
            stats.rounds += 1
            if !draft.isEmpty { stats.draftRounds += 1 }
            stats.drafted += draft.count
            stats.accepted += acc
            rec.kept = acc + 1
            try t.trim(draft.count - acc)
            if emit(Array(draft.prefix(acc)) + [list[acc]]) { break }
        }
        return (out, ttft, stopReason)
    }

    // Our loop (P, L-our, L-our-adaptive).
    let optimistic = cfg.pipeline == "optimistic"
    var pending = specOurIssue(
        t, input: MLXArray(rem), ids: rem, draft: [], emitFrom: rem.count - 1, cfg: cfg, stats: &stats,
        role: "remainder")
    var finished = false
    while !finished {
        // Issue the next round before reading this one back, assuming this one accepts every draft.
        var next: SpecPending? = nil
        let assumedLeft = maxNew - out.count - (pending.draft.count + 1)
        if optimistic && assumedLeft > 0 {
            let td = probeNow()
            var draft: [Int32] = []
            var predicted: Int32? = nil
            var issueNext = true
            if useDrafter {
                // cont[0] = the predicted bonus token (unknown yet), cont[1...] = the drafts that would follow it.
                let p = drafter.propose(extra: pending.draft, k: kCap() + 1)
                if p.cont.count >= 2 {
                    var q = p
                    q.cont = Array(p.cont.dropFirst())
                    let d = chooseDraft(q, cap: min(kCap(), assumedLeft - 1))
                    if !d.isEmpty && pending.draft.isEmpty {
                        // Match onset after a plain step: the drafts would rest on a guessed token. Wait for the
                        // real token instead (one synchronisation), then draft from it.
                        issueNext = false
                        stats.optimisticWaits += 1
                    } else {
                        draft = d
                        predicted = d.isEmpty ? nil : p.cont[0]
                    }
                } else {
                    _ = chooseDraft(LookupProposal(), cap: 0)
                }
            }
            stats.drafterNs += probeNow() - td
            if issueNext {
                let first = pending.res[1 ..< 2]
                let input = draft.isEmpty ? first : concatenated([first, MLXArray(draft)])
                next = specOurIssue(
                    t, input: input, ids: [-1] + draft, draft: draft, emitFrom: 0, cfg: cfg, stats: &stats)
                next!.assumedPrediction = predicted
                stats.optimisticIssued += 1
            }
        }
        // Read this round back: one int32[3].
        let tr = probeNow()
        let v = pending.res.asArray(Int32.self)
        stats.readbackWaitNs += probeNow() - tr
        stats.readbacks += 1
        if let g = pending.gap { gaps.append(Double(g.asArray(Float.self)[0])) }
        let acc = Int(v[0])
        let tok = v[1]
        let guardRow = Int(v[2])
        let rec = pending.rec
        let m = rec.ids.count
        let isRound = rec.role == "round"
        if isRound {
            stats.rounds += 1
            if !pending.draft.isEmpty { stats.draftRounds += 1 }
            stats.drafted += pending.draft.count
            stats.accepted += acc
            policy?.update(drafted: pending.draft.count, accepted: acc)
            if cfg.arm == "L-our-adaptive" { adaptiveKs[pending.draft.count, default: 0] += 1 }
        }
        if let n = next { n.rec.ids[0] = tok }  // the GPU-fed first token, known now

        if cfg.guardOn && isRound && m > 1 && guardRow >= 0 {
            // Near tie among the emitted rows: keep rows < guardRow, redo row guardRow as a one-row forward.
            stats.guardTriggers += 1
            if let n = next { eval(n.res); t.discard(n.rec); try t.trim(n.rec.ids.count); stats.optimisticDiscarded += 1 }
            next = nil
            rec.kept = guardRow
            try t.trim(m - guardRow)
            if emit(Array(pending.draft.prefix(guardRow))) { finished = true; break }
            let x = guardRow == 0 ? rec.ids[0] : pending.draft[guardRow - 1]
            let tv = probeNow()
            let grec = SpecFwd(ids: [x], call: "full", emitFrom: 0)
            grec.guardCheck = true
            grec.role = "guard"
            let gl = t.forward(MLXArray([x]), rec: grec)
            let gt = argMax(gl, axis: -1).asType(.int32)
            t.checkRecord(gl, grec)
            let gtok = gt.asArray(Int32.self)[0]
            stats.verifyNs += probeNow() - tv
            stats.readbacks += 1
            stats.guardForwards += 1
            stats.rounds += 1
            if emit([gtok]) { finished = true; break }
            let td = probeNow()
            let p = useDrafter ? drafter.propose(k: kCap()) : LookupProposal()
            let draft = chooseDraft(p, cap: min(kCap(), maxNew - out.count - 1))
            stats.drafterNs += probeNow() - td
            pending = specOurIssue(
                t, input: MLXArray([gtok] + draft), ids: [gtok] + draft, draft: draft, emitFrom: 0, cfg: cfg,
                stats: &stats)
            continue
        }

        let kept = rec.emitFrom + acc + 1
        rec.kept = kept
        let emitted = Array(pending.draft.prefix(acc)) + [tok]
        finished = emit(emitted)
        let fullAccept = acc == pending.draft.count
        if let n = next, !fullAccept || finished {
            eval(n.res)  // wait for the speculative round, then drop it
            t.discard(n.rec)
            try t.trim(n.rec.ids.count)
            stats.optimisticDiscarded += 1
            next = nil
        }
        try t.trim(m - kept)
        if finished { break }
        if let n = next {
            if let pr = n.assumedPrediction, pr == tok { stats.optimisticPredictionHits += 1 }
            pending = n
        } else {
            let td = probeNow()
            let p = useDrafter ? drafter.propose(k: kCap()) : LookupProposal()
            let draft = useDrafter ? chooseDraft(p, cap: min(kCap(), maxNew - out.count - 1)) : []
            stats.drafterNs += probeNow() - td
            let ids = [tok] + draft
            pending = specOurIssue(
                t, input: MLXArray(ids), ids: ids, draft: draft, emitFrom: 0, cfg: cfg, stats: &stats)
        }
    }
    return (out, ttft, stopReason)
}

// MARK: - upstream arms

func specGenerateStock(
    _ model: any LanguageModel, prompt: [Int32], maxNew: Int, stops: Set<Int32>, step: Int
) throws -> (out: [Int32], ttftNs: UInt64, stop: String, ops: [SpecOp], byWidth: [Int: Int]) {
    let t0 = probeNow()
    var it = try TokenIterator(
        input: LMInput(tokens: MLXArray(prompt)), model: model, cache: nil, processor: nil,
        sampler: ArgMaxSampler(), prefill: PrefillParameters(stepSize: step, chunking: .balanced),
        maxTokens: maxNew)
    var out: [Int32] = []
    var ttft: UInt64 = 0
    var stop = "max_new"
    while let tok = it.next() {
        if ttft == 0 { ttft = probeNow() - t0 }
        out.append(Int32(tok))
        if stops.contains(Int32(tok)) { stop = "stop_id"; break }
    }
    // Reconstructed op log (same rule as upstream prepare: remainder = whole prompt when it fits one step).
    let rem = try specPrefillRemainder(prompt.count, step: step)
    var ops: [SpecOp] = [.prefill(prompt.count - rem)]
    let r0 = SpecFwd(ids: Array(prompt.suffix(rem)), call: "next", emitFrom: rem - 1)
    r0.role = "remainder"
    ops.append(.fwd(r0))
    var byWidth: [Int: Int] = [rem: 1]
    for i in 0 ..< max(0, out.count - 1) {
        ops.append(.fwd(SpecFwd(ids: [out[i]], call: "full", emitFrom: 0)))
        byWidth[1, default: 0] += 1
    }
    return (out, ttft, stop, ops, byWidth)
}

/// Remainder length upstream's default LLM prepare leaves for the first step (.balanced, reserving 1).
func specPrefillRemainder(_ total: Int, step: Int) throws -> Int {
    guard total > step else { return total }
    let p = PrefillParameters(stepSize: step, chunking: .balanced)
    let processed = try p.forEachChunk(total: total, reserving: 1) { _ in }
    return total - processed
}

func specGenerateSUp(
    main: any LanguageModel, draft: any LanguageModel, prompt: [Int32], maxNew: Int, stops: Set<Int32>,
    step: Int, k: Int, stats: inout SpecStats
) throws -> (out: [Int32], ttftNs: UInt64, stop: String, ops: [SpecOp], byWidth: [Int: Int], tel: [String: Any]) {
    let t0 = probeNow()
    var params = GenerateParameters()
    params.maxTokens = maxNew
    params.temperature = 0
    params.prefill = PrefillParameters(stepSize: step, chunking: .balanced)
    var it = try SpeculativeTokenIterator(
        input: LMInput(tokens: MLXArray(prompt)), mainModel: main, draftModel: draft, parameters: params,
        numDraftTokens: k)
    var out: [Int32] = []
    var roundOf: [Int] = []
    var ttft: UInt64 = 0
    var stop = "max_new"
    while let tok = it.next() {
        if ttft == 0 { ttft = probeNow() - t0 }
        out.append(Int32(tok))
        roundOf.append(it.speculativeDecodingTelemetry?.roundCount ?? 0)
        if stops.contains(Int32(tok)) { stop = "stop_id"; break }
    }
    let tel = it.speculativeDecodingTelemetry
    // Reconstruct the target's forwards from round boundaries: round r emitted (accepted_r + 1) tokens.
    let rem = try specPrefillRemainder(prompt.count, step: step)
    var ops: [SpecOp] = [.prefill(prompt.count - rem)]
    var byWidth: [Int: Int] = [:]
    var groups: [[Int32]] = []
    for (i, r) in roundOf.enumerated() {
        if r == 0 { groups.append([out[i]]); continue }  // a prefill-sampled token (not for .tokens prepare)
        while groups.count < r { groups.append([]) }
        groups[r - 1].append(out[i])
    }
    let rounds = tel?.roundCount ?? 0
    let totalAcc = tel?.acceptedDraftTokenCount ?? 0
    var accSum = 0
    var y: [Int32] = Array(prompt.suffix(rem))
    var emittedBefore = 0
    for r in 0 ..< rounds {
        let g = r < groups.count ? groups[r] : []
        let numDraft = min(k, maxNew - emittedBefore)
        let acc = r == rounds - 1 ? totalAcc - accSum : max(0, g.count - 1)
        accSum += acc
        // Inputs: y, the accepted drafts that were emitted, then unknown ids (rejected drafts, or accepted drafts
        // past a stop id that ended the generation) as -1. Kept rows emit exactly this round's emitted tokens.
        var ids = y + Array(g.prefix(min(acc, max(0, g.count - 1))))
        ids += Array(repeating: Int32(-1), count: max(0, y.count + numDraft - ids.count))
        let f = SpecFwd(ids: ids, call: "full", emitFrom: y.count - 1)
        f.kept = y.count - 1 + g.count
        if r == 0 && y.count > 1 { f.role = "remainder+round" }
        ops.append(.fwd(f))
        byWidth[ids.count, default: 0] += 1
        if numDraft - acc > 0 { ops.append(.trim(numDraft - acc)) }
        stats.rounds += 1
        stats.drafted += numDraft
        stats.accepted += acc
        if numDraft > 0 { stats.draftRounds += 1 }
        stats.readbacks += 1
        emittedBefore += acc + 1
        y = g.count > acc ? [g[acc]] : []
    }
    var telD: [String: Any] = [:]
    if let tel {
        telD = [
            "round_count": tel.roundCount, "draft_token_count": tel.draftTokenCount,
            "accepted_draft_token_count": tel.acceptedDraftTokenCount,
            "target_model_call_count": tel.targetModelCallCount, "draft_model_call_count": tel.draftModelCallCount,
            "target_verified_token_count": tel.targetVerifiedTokenCount, "emitted_token_count": tel.emittedTokenCount,
        ]
    }
    return (out, ttft, stop, ops, byWidth, telD)
}

// MARK: - replay

/// Re-executes an operation log on a fresh cache. Compares logits hashes (when recorded) and the emitted ids.
func specReplay(
    _ model: any LanguageModel, prompt: [Int32], step: Int, ops: [SpecOp], recorded: [Int32], hashRows: Bool
) throws -> [String: Any] {
    let t = try SpecTarget(model: model, check: false)
    var emitted: [Int32] = []
    var hashCompared = 0
    var hashMismatch = 0
    var tgtMismatch = 0
    var consistency = 0
    var forwards = 0
    var prefillMismatch = false
    for op in ops {
        switch op {
        case .prefill(let n):
            let rem = try t.prefill(prompt, step: step)
            if prompt.count - rem.count != n { prefillMismatch = true }
        case .trim(let n):
            try t.trim(n)
        case .fwd(let f):
            forwards += 1
            let ids = f.ids.map { $0 < 0 ? Int32(0) : $0 }
            let rec = SpecFwd(ids: ids, call: f.call, emitFrom: f.emitFrom)
            let logits = t.forward(MLXArray(ids), rec: rec)
            eval(logits)
            let tgt = argMax(logits, axis: -1).asType(.int32).asArray(Int32.self)
            if let h = f.logitsSHA {
                hashCompared += 1
                if probeSHA256(logits) != h { hashMismatch += 1 }
            }
            if let rt = f.tgt, rt != tgt { tgtMismatch += 1 }
            let off = ids.count - tgt.count  // rows nextTokenLogits did not project
            if !f.discarded && f.kept > f.emitFrom {
                emitted += tgt[(f.emitFrom - off) ..< (f.kept - off)]
                // accepted drafts must equal the target's argmax; the first rejected draft must differ
                for i in f.emitFrom ..< (f.kept - 1) where tgt[i - off] != f.ids[i + 1] { consistency += 1 }
                if f.kept < f.ids.count, f.ids[f.kept] >= 0, !f.guardCheck,
                    tgt[f.kept - 1 - off] == f.ids[f.kept]
                {
                    consistency += 1
                }
            }
        }
    }
    let cut = Array(emitted.prefix(recorded.count))
    _ = hashRows
    return [
        "forwards": forwards, "emitted_equal": cut == recorded && emitted.count >= recorded.count,
        "replayed_emitted": emitted.count, "logits_hash_compared": hashCompared, "logits_hash_mismatch": hashMismatch,
        "tgt_rows_mismatch": tgtMismatch, "consistency_violations": consistency, "prefill_mismatch": prefillMismatch,
        "bit_exact": cut == recorded && hashMismatch == 0 && tgtMismatch == 0 && !prefillMismatch,
    ]
}

// MARK: - prompts

struct SpecPrompt {
    var id: String
    var cls: String
    var ids: [Int32]
    var maxNew: Int
    var stops: [Int32]
}

func specLoadPrompts(_ p: [String: Any]) throws -> [SpecPrompt] {
    let maxNewOverride = p["max_new"] as? NSNumber
    let useStops = pBool(p, "use_stop", true)
    if let n = p["default_prompt_len"] as? NSNumber {
        return [SpecPrompt(
            id: "default-\(n.intValue)", cls: "default", ids: probeDefaultIds(n.intValue),
            maxNew: maxNewOverride?.intValue ?? 512, stops: [])]
    }
    guard let file = p["prompt_file"] as? String else { throw ProbeError.bad("spec: prompt_file or default_prompt_len") }
    let path = specPathResolver(file)
    guard let obj = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) as? [String: Any],
        let list = obj["prompts"] as? [[String: Any]]
    else { throw ProbeError.bad("spec: bad prompt file \(path)") }
    let want = (p["prompt_ids"] as? [Any])?.compactMap { $0 as? String }
    let limit = pInt(p, "limit", Int.max)
    var out: [SpecPrompt] = []
    for d in list {
        let id = d["id"] as? String ?? "?"
        if let want, !want.contains(id) { continue }
        out.append(SpecPrompt(
            id: id, cls: d["class"] as? String ?? (obj["class"] as? String ?? "?"),
            ids: pInts(d, "ids", []).map(Int32.init),
            maxNew: maxNewOverride?.intValue ?? pInt(d, "max_new", 512),
            stops: useStops ? pInts(d, "stop_ids", pInts(obj, "stop_ids", [])).map(Int32.init) : []))
        if out.count >= limit { break }
    }
    return out
}

func specWeightsBytes(_ model: any LanguageModel) -> Int {
    model.parameters().flattened().reduce(0) { $0 + $1.1.nbytes }
}

func specWidthDict(_ d: [Int: Int]) -> [String: Int] {
    Dictionary(uniqueKeysWithValues: d.map { (String($0.key), $0.value) })
}

// MARK: - entry

func probeSpec(_ p: [String: Any], context: ModelContext, host: ProbeHost) throws -> [String: Any] {
    var r = probeHeader("spec", p, host)
    r["spec_core"] = specCoreVersion
    let arm = pString(p, "arm", "P")
    guard specArms.contains(arm) else { throw ProbeError.bad("spec: unknown arm '\(arm)'") }
    let model = context.model
    let step = pInt(p, "prefill_step", 512)
    let check = pBool(p, "check", false)
    let doReplay = pBool(p, "replay", false)
    let duration = pDouble(p, "duration_s", 0)  // > 0: sustained (EXP-0027 protocol), prompts cycled
    let interval = pDouble(p, "interval_s", 10)
    let keepOps = pBool(p, "op_log", duration <= 0)
    let cfg = SpecCfg(
        arm: arm, k: pInt(p, "k", arm == "P" ? 0 : 3),
        pipeline: pString(p, "pipeline", arm == "L-up" ? "off" : "optimistic"),
        guardOn: pBool(p, "guard", false) && (arm == "L-our" || arm == "L-our-adaptive"),
        guardGap: Float(pDouble(p, "guard_gap", 0.125)),
        dumpGaps: pBool(p, "dump_gaps", false) && arm == "P",
        nMax: pInt(p, "n", 3), nMin: pInt(p, "n_min", 2),
        adaptive: p["adaptive"] as? [String: Any] ?? [:])
    if arm == "L-up" && cfg.pipeline != "off" { throw ProbeError.bad("spec: L-up has no pipeline option") }
    var draftCtx: ModelContext? = nil
    if arm == "S-up" {
        guard let dm = p["draft_model"] as? String, let loader = specModelLoader else {
            throw ProbeError.bad("spec: S-up needs draft_model and a host model loader")
        }
        let t0 = probeNow()
        draftCtx = try loader(specPathResolver(dm))
        eval(draftCtx!.model)
        r["draft_load_s"] = probeSecs(t0, probeNow())
        r["draft_weights_bytes"] = specWeightsBytes(draftCtx!.model)
    }
    let prompts = try specLoadPrompts(p)
    let weightsBytes = specWeightsBytes(model)
    r["weights_bytes"] = weightsBytes
    let warmup = pInt(p, "warmup_generations", 0)
    var gens: [[String: Any]] = []
    var totEmit = 0, totFwd = 0, totDrafted = 0, totAcc = 0
    let tRun0 = probeNow()
    var tInt0 = tRun0
    var intTokens = 0
    var intGens = 0
    var intervals: [[String: Any]] = []
    func flush(_ tEnd: UInt64) {
        let dt = probeSecs(tInt0, tEnd)
        var rec: [String: Any] = [
            "probe": "spec", "arm": arm, "interval_index": intervals.count, "t_start_s": probeSecs(tRun0, tInt0),
            "t_end_s": probeSecs(tRun0, tEnd), "interval_s": dt, "tokens": intTokens,
            "tok_per_s": Double(intTokens) / dt, "generations_ended": intGens,
        ]
        for (k, v) in host.state() { rec[k] = v }
        intervals.append(rec)
        host.emit(rec)
        tInt0 = tEnd
        intTokens = 0
        intGens = 0
    }
    var gi = -1
    while true {
        gi += 1
        if duration > 0 {
            if gi >= warmup && probeSecs(tRun0, probeNow()) >= duration { break }
        } else if gi >= warmup + prompts.count {
            break
        }
        let isWarm = gi < warmup
        let pr = prompts[isWarm ? gi % prompts.count : (gi - warmup) % prompts.count]
        Memory.clearCache()
        Memory.peakMemory = 0
        let stateStart = host.state()
        var stats = SpecStats()
        var gaps: [Double] = []
        var adaptiveKs: [Int: Int] = [:]
        var policy: AdaptivePolicy? = arm == "L-our-adaptive" ? AdaptivePolicy(cfg.adaptive) : nil
        let stops = Set(pr.stops)
        let t0 = probeNow()
        var out: [Int32] = []
        var ttft: UInt64 = 0
        var stop = ""
        var ops: [SpecOp] = []
        var byWidth: [Int: Int] = [:]
        var discarded: [Int: Int] = [:]
        var extra: [String: Any] = [:]
        switch arm {
        case "P-stock":
            let g = try specGenerateStock(model, prompt: pr.ids, maxNew: pr.maxNew, stops: stops, step: step)
            (out, ttft, stop, ops, byWidth) = (g.out, g.ttftNs, g.stop, g.ops, g.byWidth)
            stats.rounds = max(0, out.count - 1)
            stats.readbacks = out.count
        case "L-native":
            guard let f = specNativeGenerate else { throw ProbeError.bad("spec: L-native needs the native engine") }
            let g = try f(p, context, pr.ids, pr.maxNew, stops, step, cfg, &stats)
            (out, ttft, stop, byWidth) = (g.out, g.ttftNs, g.stop, g.byWidth)
            extra["native"] = "EXP-0031 VerifyRunner; op log not recorded for this arm"
        case "S-up":
            let g = try specGenerateSUp(
                main: model, draft: draftCtx!.model, prompt: pr.ids, maxNew: pr.maxNew, stops: stops, step: step,
                k: cfg.k, stats: &stats)
            (out, ttft, stop, ops, byWidth) = (g.out, g.ttftNs, g.stop, g.ops, g.byWidth)
            extra["upstream_telemetry"] = g.tel
            extra["op_log_reconstructed"] = "from round boundaries; rejected draft ids unknown (-1, replayed as 0)"
        default:
            let t = try SpecTarget(model: model, check: check)
            let g = try specGenerateLoop(
                t, prompt: pr.ids, maxNew: pr.maxNew, stops: stops, step: step, cfg: cfg, stats: &stats,
                policy: &policy, gaps: &gaps, adaptiveKs: &adaptiveKs)
            (out, ttft, stop) = (g.out, g.ttftNs, g.stop)
            ops = t.ops
            byWidth = t.fwdByWidth
            discarded = t.discardedByWidth
        }
        let e2e = probeNow() - t0
        let peak = Memory.peakMemory
        let stateEnd = host.state()
        if isWarm {
            if duration > 0 && gi == warmup - 1 { tInt0 = probeNow() }
            continue
        }
        if duration > 0 {
            // Interval records close at generation ends (granularity = one generation).
            intTokens += out.count
            intGens += 1
            let tn = probeNow()
            if probeSecs(tInt0, tn) >= interval { flush(tn) }
        }
        let forwards = byWidth.values.reduce(0, +)
        let outInts = out.map(Int.init)
        var g: [String: Any] = [
            "prompt_id": pr.id, "class": pr.cls, "prompt_len": pr.ids.count, "max_new": pr.maxNew,
            "emitted": out.count, "stop_reason": stop, "output_ids": outInts,
            "output_tokens_sha256": probeSHA256Ints(outInts), "prompt_ids_sha256": probeSHA256Ints(pr.ids.map(Int.init)),
            "target_forwards": forwards, "target_forwards_by_width": specWidthDict(byWidth),
            "discarded_forwards_by_width": specWidthDict(discarded),
            "rounds": stats.rounds, "draft_rounds": stats.draftRounds, "drafted": stats.drafted,
            "accepted": stats.accepted, "guard_forwards": stats.guardForwards, "guard_triggers": stats.guardTriggers,
            "emitted_per_target_forward": forwards > 0 ? Double(out.count) / Double(forwards) : 0,
            "readbacks": stats.readbacks, "drafter_s": Double(stats.drafterNs) / 1e9,
            "verify_build_s": Double(stats.verifyNs) / 1e9, "readback_wait_s": Double(stats.readbackWaitNs) / 1e9,
            "ttft_s": Double(ttft) / 1e9, "end_to_end_s": Double(e2e) / 1e9,
            "peak_mlx_memory": peak, "state_start": stateStart, "state_end": stateEnd,
            "derived_bytes_per_emitted_token": out.isEmpty
                ? 0 : Double(weightsBytes) * Double(forwards) / Double(out.count),
            "derived_bytes_model": "DERIVED: weights_bytes x target forwards (any width) / emitted; ignores KV and width",
            "optimistic_issued": stats.optimisticIssued, "optimistic_discarded": stats.optimisticDiscarded,
            "optimistic_prediction_hits": stats.optimisticPredictionHits, "optimistic_waits": stats.optimisticWaits,
        ]
        for (k, v) in extra { g[k] = v }
        if let policy {
            g["adaptive"] = [
                "k_histogram": specWidthDict(adaptiveKs), "switches_off": policy.switchesOff, "resumes": policy.resumes,
                "off_rounds": policy.offRounds, "alpha_end": policy.alpha,
            ]
        }
        if cfg.dumpGaps { g["top2_gap_per_position"] = gaps }
        if keepOps { g["op_log"] = ops.map { $0.json } }
        if doReplay {
            let tr = probeNow()
            Memory.clearCache()
            var rp = try specReplay(model, prompt: pr.ids, step: step, ops: ops, recorded: out, hashRows: arm != "S-up")
            rp["replay_s"] = probeSecs(tr, probeNow())
            g["replay"] = rp
        }
        totEmit += out.count
        totFwd += forwards
        totDrafted += stats.drafted
        totAcc += stats.accepted
        gens.append(g)
        host.log("spec \(arm) \(pr.id): emitted \(out.count) forwards \(forwards) acc \(stats.accepted)/\(stats.drafted)")
    }
    r["arm"] = arm
    r["k"] = cfg.k
    r["pipeline"] = cfg.pipeline
    r["guard"] = cfg.guardOn
    r["generations"] = gens
    if duration > 0 {
        if intTokens > 0 { flush(probeNow()) }
        r["intervals"] = intervals
        r["distinct_output_hashes_per_prompt"] = Dictionary(grouping: gens, by: { $0["prompt_id"] as! String })
            .mapValues { Set($0.map { $0["output_tokens_sha256"] as! String }).count }
    }
    r["summary"] = [
        "generations": gens.count, "emitted": totEmit, "target_forwards": totFwd, "drafted": totDrafted,
        "accepted": totAcc, "emitted_per_target_forward": totFwd > 0 ? Double(totEmit) / Double(totFwd) : 0,
    ]
    probeFinish(&r, host)
    return r
}
