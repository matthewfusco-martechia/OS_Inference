// EXP-0045: adaptive2, the per-pass width policy for lossless prompt-lookup speculation (SpecDecoder).
//
// The policy only chooses how many drafted tokens a pass verifies (0 = decode plainly on the static plan). Every
// emitted token is still the argmax of a row fed the greedy history, so the output equals plain greedy decode for any
// sequence of choices (SpecDecoder header). Deterministic: no clocks, no randomness; decisions are a pure function of
// the drafts, the emitted tokens and the context length, so identical traces give identical decisions on any device
// of the same GPU class.
//
// Design and tuning: experiments/EXP-0045/PLAN.md, NOTES.md and sim/ (offline simulator; its numbers are HYPOTHESIS).
import Foundation

/// Modelled cost of plain steps and verify passes (milliseconds), fitted in EXP-0045 to the measured fixed-width
/// speculation ratios (sim/fit_costs.py, fit_params.json). Only ratios matter to the policy.
///   plain step: tau(C) = t0 + t1 C
///   verify pass of M rows: tau(C) + h + rowScale * sum over the M - 1 extra rows of
///                          (r0 + r1 C / 1000) below twoPassKeys keys (one-pass attention), (r0 + r2) from there on
///   each plain stretch (static plan restart): sigma
public struct SpecCostModel: Sendable, Equatable {
    public var t0: Double
    public var t1: Double
    public var h: Double
    public var r0: Double
    public var r1: Double
    public var r2: Double
    public var sigma: Double
    public var twoPassKeys: Int
    public var rowScale = 1.0
    /// EXP-0051 revision 2: milliseconds per 16-row output-head chunk past the first (WideVerifyRunner dispatches the
    /// head per 16 rows, so rows 17, 33, 49 each start a chunk that re-reads the head). 0 = not modelled (default;
    /// every width <= 16 is unaffected either way). Not measured: a sensitivity knob (OSCILLA_SPEC_CHUNK_MS).
    public var chunkMs = 0.0

    public init(t0: Double, t1: Double, h: Double, r0: Double, r1: Double, r2: Double, sigma: Double,
                twoPassKeys: Int = 4096, rowScale: Double = 1.0) {
        self.t0 = t0
        self.t1 = t1
        self.h = h
        self.r0 = r0
        self.r1 = r1
        self.r2 = r2
        self.sigma = sigma
        self.twoPassKeys = twoPassKeys
        self.rowScale = rowScale
    }

    /// M4 (applegpu_g16g), EXP-0035 RUNS_M4 ratios; fit rms 1.66 %, worst 2.93 %.
    public static let m4 = SpecCostModel(t0: 4.132501, t1: 0.001148, h: 0, r0: 1.274260, r1: 0.293965, r2: 0.058764,
                                         sigma: 0.396171)
    /// iPhone (applegpu_g19p), EXP-0044 Stage 2 ratios; fit rms 1.40 %, worst 2.68 %.
    public static let iPhone = SpecCostModel(t0: 4.016517, t1: 0.001005, h: 0, r0: 1.437743, r1: 0.369057, r2: 0.386430,
                                             sigma: 0)

    /// Table for a GPU class (last character of MTLDevice.architecture.name). Only 'g' and 'p' were fitted; other
    /// classes use the M4 table (its stretch-restart cost makes it the more conservative one), with the two-pass
    /// threshold of AttentionPolicy for that class.
    public static func forGPUClass(_ c: Character) -> SpecCostModel {
        var m = c == "p" ? iPhone : m4
        if c == "d" || c == "s" { m.twoPassKeys = 1024 }
        return m
    }

    public func tau(_ C: Int) -> Double { t0 + t1 * Double(C) }

    public func verifyMs(rows M: Int, context C: Int) -> Double {
        var t = tau(C) + h
        if M > 1 {
            for i in 1 ..< M {
                t += rowScale * (r0 + (C + i < twoPassKeys ? r1 * Double(C) / 1000 : r2))
            }
        }
        if chunkMs != 0 && M > 16 { t += chunkMs * Double((M + 15) / 16 - 1) }
        return t
    }

    /// A verify pass of M rows in plain-step units.
    public func costUnits(rows M: Int, context C: Int) -> Double { verifyMs(rows: M, context: C) / tau(C) }

    /// One plain-stretch restart in plain-step units.
    public func switchUnits(context C: Int) -> Double { sigma / tau(C) }
}

/// adaptive2 (EXP-0045). Chooses the drafted tokens to verify, d, from the widths {2, 4, 8, 16} (d = W - 1, capped at
/// the draft) or 0 (plain), maximising the expected net gain in plain-step units:
///   at the top of the loop:      G(d) = S(1) + ... + S(d) + 1 - c(d + 1)
///   inside a plain stretch:      G(d) = S(2) + ... + S(d + 1) + S(1) (1 - c(d + 1)) - sigma / tau
///     (stopping takes effect one token later, K = 2 in flight, so the pass only pays if the draft's first token is
///     right; stopping also costs one more stretch restart)
///   plain: G = margin (0 plus the guard below).
/// S(k) = P(at least k drafted tokens accepted), from per-depth hazards per bucket,
///   q_b(k) = (w0 prior_b(k) + s_b(k)) / (w0 + n_b(k)), counts decayed by lambda per observation.
/// Buckets: the lookup match length (< 3, 3, 4-5, 6-9, 10-15, >= 16) x (R >= 1), where R is the confirmed run length:
///   tokens of the current copy run already emitted and predicted by the draft (verified, or matched by the draft of
///   the previous plain step); reset by a rejected draft token or a plain token the draft did not predict.
/// Hysteresis: width 8 needs R >= r8 (4) and width 16 needs R >= r16 (12): one lucky hit does not open the width.
///   A miss resets R and moves one bucket estimate by one observation, so speculation is not shut off for long.
/// Free observations (no exploration passes): when the policy decodes plainly with a draft available, that draft is
///   kept as a shadow and compared with the tokens emitted next; the result updates its bucket like a verify pass.
/// Guard: ledger = sum over verify passes of (tokens emitted - modelled cost). When ledger < -eps * emitted, the margin
///   rises by the deficit, so the modelled loss of verify passes stays below eps (2 %) of the emitted tokens plus one
///   pass.
/// The prior is pessimistic: per cell, the lowest hazard among the eight EXP-0044 real prompts (sim/swift_prior.py).
public struct Adaptive2Policy: Sendable {
    public static let matchEdges = [3, 4, 6, 10, 16]
    public static let maxDepth = 15
    public static let bucketsPerLevel = matchEdges.count + 1

    public let maxWidth: Int
    public let cost: SpecCostModel
    public let widths: [Int]
    public var w0 = 4.0
    public var lambda = 0.97
    public var r8 = 4
    public var r16 = 12
    /// EXP-0051 (widths above 16 only): run length needed for widths >= 32 and >= 64 (default 12, r16 default).
    public var r32 = 12
    public var r64 = 12
    public var eps = 0.02
    public var margin0 = 0.0

    var s: [[Double]]
    var n: [[Double]]
    /// Confirmed run length.
    public private(set) var runLength = 0
    /// First token of the draft seen at the current state (nil: no draft): did the draft predict the next token?
    var stateDraftFirst: UInt32? = nil
    struct Shadow: Sendable {
        var bucket: Int
        var draft: [UInt32]
        var matched = 0
        var done = false
    }
    var shadow: Shadow? = nil

    public private(set) var ledger = 0.0
    public private(set) var emitted = 0
    public private(set) var passes = 0
    /// Minimum over verify passes of ledger + eps * emitted (>= -one pass when the guard holds).
    public private(set) var worstSlack = 0.0
    public private(set) var shadowObservations = 0
    /// Decisions: index 0 plain at the top of the loop, 1 ... 4 widths 2, 4, 8, 16 (any width when capped by the
    /// draft counts as the smallest listed width that covers it), 5 stop a stretch, 6 continue a stretch.
    /// EXP-0051, maxWidth > 16: 1 ... widths.count the widths, then stop, continue (e.g. 9 entries at maxWidth 64).
    public private(set) var decisions: [Int]

    /// EXP-0051: maxWidth up to 64. Widths: {2, 4, 8, 16} up to maxWidth (unchanged); above 16: {2, 4, 8, 16, 32, 64}
    /// up to maxWidth, plus maxWidth itself when not listed. Width W >= 32 also needs R >= r32, W >= 64 R >= r64.
    public init(maxWidth: Int, cost: SpecCostModel) {
        self.maxWidth = maxWidth
        self.cost = cost
        if maxWidth <= 16 {
            widths = [2, 4, 8, 16].filter { $0 <= maxWidth }
        } else {
            var w = [2, 4, 8, 16, 32, 64].filter { $0 <= maxWidth }
            if w.last != maxWidth { w.append(maxWidth) }
            widths = w
        }
        decisions = [Int](repeating: 0, count: max(7, widths.count + 3))
        let nb = 2 * Self.bucketsPerLevel
        s = Array(repeating: Array(repeating: 0.0, count: Self.maxDepth + 1), count: nb)
        n = s
        precondition(Self.priorHazard.count == nb && Self.priorHazard.allSatisfy { $0.count == Self.maxDepth + 1 })
    }

    public static func matchBucket(_ m: Int) -> Int {
        var b = 0
        while b < matchEdges.count && m >= matchEdges[b] { b += 1 }
        return b
    }

    public func bucket(matchLength m: Int) -> Int {
        Self.matchBucket(m) + (runLength >= 1 ? Self.bucketsPerLevel : 0)
    }

    /// survival[k] = P(A >= k), k = 0 ... upto (depths past maxDepth reuse the last hazard).
    func survival(_ b: Int, upto: Int) -> [Double] {
        var out = [1.0]
        out.reserveCapacity(upto + 1)
        var S = 1.0
        if upto >= 1 {
            for k in 1 ... upto {
                let kk = min(k, Self.maxDepth)
                S *= (w0 * Self.priorHazard[b][kk] + s[b][kk]) / (w0 + n[b][kk])
                out.append(S)
            }
        }
        return out
    }

    /// d draft positions compared, a of them matched.
    mutating func observe(bucket b: Int, compared d: Int, accepted a: Int) {
        let d = min(d, Self.maxDepth)
        guard d >= 1 else { return }
        for k in 1 ... d {
            s[b][k] *= lambda
            n[b][k] *= lambda
        }
        for k in 1 ... d {
            n[b][k] += 1
            if a >= k { s[b][k] += 1 }
        }
    }

    mutating func resolveShadow() {
        guard let sh = shadow, sh.done else { return }
        observe(bucket: sh.bucket, compared: min(sh.matched + 1, sh.draft.count), accepted: sh.matched)
        shadowObservations += 1
        shadow = nil
    }

    mutating func feedShadow(_ tok: UInt32) {
        guard var sh = shadow, !sh.done else { return }
        if sh.draft[sh.matched] == tok {
            sh.matched += 1
            if sh.matched == sh.draft.count { sh.done = true }
        } else {
            sh.done = true
        }
        shadow = sh
    }

    public func margin() -> Double {
        let deficit = -ledger - eps * Double(emitted)
        return margin0 + max(0, deficit)
    }

    /// Number of drafted tokens to verify (0 ... draft.count). `context`: tokens in the cache (prompt + emitted).
    /// inStretch: called inside a plain stretch (a positive answer stops the stretch; the pass starts one token later).
    public mutating func choose(draft: [UInt32], matchLength m: Int, context C: Int, inStretch: Bool) -> Int {
        resolveShadow()
        let available = draft.count
        guard available > 0 else { return 0 }
        stateDraftFirst = draft[0]
        let b = bucket(matchLength: m)
        let allowed = widths.filter {
            ($0 < 8 || runLength >= r8) && ($0 < 16 || runLength >= r16) && ($0 < 32 || runLength >= r32)
                && ($0 < 64 || runLength >= r64)
        }
        guard let widest = allowed.last else { return 0 }
        let lag = inStretch ? 1 : 0
        let S = survival(b, upto: min(available, widest - 1) + lag)
        let sw = inStretch ? cost.switchUnits(context: C) : 0
        var bestD = 0
        var bestG = margin()
        for W in allowed {
            let d = min(W - 1, available)
            let c = cost.costUnits(rows: d + 1, context: C)
            var g: Double
            if lag == 1 {
                g = S[1] * (1 - c) - sw
                for k in 2 ... (d + 1) { g += S[k] }
            } else {
                g = 1 - c
                for k in 1 ... d { g += S[k] }
            }
            if g > bestG + 1e-12 {
                bestG = g
                bestD = d
            }
            if d == available { break }
        }
        if bestD == 0 && shadow == nil {
            shadow = Shadow(bucket: b, draft: Array(draft.prefix(Self.maxDepth)))
        }
        if inStretch {
            decisions[decisions.count - (bestD > 0 ? 2 : 1)] += 1
        } else if bestD == 0 {
            decisions[0] += 1
        } else {
            decisions[1 + (widths.firstIndex(where: { $0 - 1 >= bestD }) ?? (widths.count - 1))] += 1
        }
        return bestD
    }

    /// A verify pass at context C verified d drafts (match length m) and accepted a; it emitted `out` (a + 1 tokens).
    public mutating func observeVerify(matchLength m: Int, drafted d: Int, accepted a: Int, context C: Int,
                                       emitted out: [UInt32]) {
        let b = bucket(matchLength: m)
        observe(bucket: b, compared: min(a + 1, d), accepted: a)
        ledger += Double(a + 1) - cost.costUnits(rows: d + 1, context: C)
        emitted += a + 1
        passes += 1
        worstSlack = min(worstSlack, ledger + eps * Double(emitted))
        runLength = a == d ? runLength + a : 0
        stateDraftFirst = nil
        for t in out { feedShadow(t) }
    }

    /// One token emitted by a plain step.
    public mutating func observePlainToken(_ tok: UInt32) {
        runLength = stateDraftFirst == tok ? runLength + 1 : 0
        stateDraftFirst = nil
        emitted += 1
        feedShadow(tok)
    }

    // Generated by experiments/EXP-0045/sim/swift_prior.py (pessimistic prior, depth 0 unused).
    // rows: bucket = matchBucket + 6 * (R >= 1 ? 1 : 0); columns: depth 0 ... 15
    static let priorHazard: [[Double]] = [
        [0.0000, 0.3448, 0.2308, 0.2667, 0.2500, 0.3333, 0.5000, 0.8333, 0.8000, 0.7500, 1.0000, 1.0000, 0.6667, 0.6206, 0.9806, 0.9806],
        [0.0000, 0.5000, 0.1818, 1.0000, 0.5000, 0.6000, 0.3333, 0.3483, 0.8740, 0.8740, 0.8740, 0.8740, 0.8740, 0.8740, 0.8740, 0.8740],
        [0.0000, 0.6667, 0.5714, 1.0000, 0.3333, 1.0000, 0.2500, 0.5439, 0.6455, 0.9003, 0.9003, 0.9003, 0.9003, 0.5000, 0.8338, 0.8338],
        [0.0000, 0.3333, 0.8000, 0.7500, 1.0000, 1.0000, 0.6667, 0.8412, 0.1295, 0.9003, 0.9003, 0.5000, 0.8338, 0.8338, 0.8338, 0.8338],
        [0.0000, 0.6667, 0.3735, 0.9747, 0.8246, 0.9702, 0.9702, 0.9702, 0.9702, 0.7937, 0.9639, 0.9639, 0.9639, 0.9639, 0.9639, 0.9639],
        [0.0000, 0.5000, 1.0000, 1.0000, 0.9778, 0.8750, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 0.9773, 1.0000],
        [0.0000, 0.5000, 0.5000, 0.5000, 0.5000, 0.5000, 0.5000, 0.5000, 0.5000, 0.5000, 0.5000, 0.5000, 0.5000, 0.5000, 0.5000, 0.5000],
        [0.0000, 0.1765, 0.3125, 0.4000, 0.6667, 0.5000, 0.6000, 0.6667, 0.7143, 1.0000, 0.5000, 0.8000, 1.0000, 1.0000, 1.0000, 0.3333],
        [0.0000, 0.4737, 0.5000, 0.5217, 0.5000, 0.3333, 0.7273, 0.6667, 0.5000, 0.6667, 0.3333, 1.0000, 1.0000, 0.6667, 0.5000, 1.0000],
        [0.0000, 0.5000, 0.5000, 0.3333, 0.6667, 0.7368, 0.5000, 0.7273, 1.0000, 0.8333, 0.8000, 0.7500, 0.6667, 0.8750, 0.8571, 0.8333],
        [0.0000, 0.6000, 0.8571, 0.8333, 0.3333, 0.8400, 0.8095, 0.7647, 0.6923, 0.8571, 0.8333, 0.8000, 0.7500, 1.0000, 1.0000, 0.8889],
        [0.0000, 0.8077, 0.7619, 0.8571, 0.8333, 0.8000, 0.9231, 0.9167, 0.9091, 0.9000, 0.8889, 0.8750, 0.7500, 0.6667, 0.8000, 0.9737],
    ]
}

/// One event of a SpecDecoder run, recorded when SpecDecoder.recordTrace is set (EXP-0045: lets the offline simulator
/// be checked against real runs). kind "v": a verify pass; "s": a plain stretch.
public struct SpecTraceEvent: Sendable, Codable, Equatable {
    public var kind: String
    /// Tokens emitted before the event.
    public var at: Int
    /// Verify: rows M, drafted d (after the policy), accepted a, draft tokens the lookup offered, match length.
    public var rows = 0
    public var drafted = 0
    public var accepted = 0
    public var offered = 0
    public var matchLength = 0
    /// Plain stretch: tokens emitted.
    public var plainTokens = 0
}
