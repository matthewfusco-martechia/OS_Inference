// EXP-0035: lossless speculative decoding inside the native engine, drafts from prompt lookup (no second model).
//
// One pass: the host drafts up to W - 1 tokens by prompt lookup over prompt + output, the engine runs ONE M-row
// forward (VerifyRunner, M = 1 + drafts, weights read once) over [last emitted token] + draft, the GPU computes the
// argmax of every row and the accepted length a (longest prefix of the draft equal to the argmaxes) and the next
// token, the host reads those 8 bytes, the cache length is set to keep the a + 1 fed tokens that were accepted
// (rollback of rejected rows = cache length only, no copies: attention reads positions below the length, and the
// next forward overwrites the rows above it), and a + 1 tokens are emitted (a drafts + the next token).
//
// Lossless: every emitted token is the argmax of a row whose inputs are exactly the greedy history (row i sees the
// fed tokens 0 ..< i, all accepted), and every verify row is bit-identical to the one-row decode path fed the same
// tokens (EXP-0031 S5 width checks; tested again here). So the emitted sequence equals plain greedy decode, whatever
// the drafts are; the width and the drafts change only how many tokens a pass emits.
//
// The drafter follows the EXP-0029 harness LookupDrafter (Apps/BaselineBench/Sources/BaselineBench/SpecCore.swift):
// longest n-gram first (n = nMax ... nMin), the most recent earlier occurrence of the last n tokens, propose the
// tokens that followed it. Ideas credited there (llama.cpp prompt lookup / ngram speculation, mlx-dspark lookup.py).
//
// EXP-0051 (default off): widths 17 ... 64 through WideVerifyRunner, and the lookup-long / map drafters
// (NgramDrafter.swift); the lookup drafter and every width <= 16 run exactly as before.
//
// EXP-0058 (default off): widths 17 ... 64 can also run through EXP-0041's VerifyRunner (maxM up to 64, weight tiles
// available) instead of WideVerifyRunner: SpecWideRunner, OSCILLA_SPEC_WIDE_RUNNER=wide|verify (default wide). Both
// runners stay because folding WideVerifyRunner into VerifyRunner needs VerifyPlan.swift (claimed for EXP-0056) and an
// arena-sizing change there (VerifyRunner sizes attention partials for 1024 blocks: about 256 MiB at 64 rows, against
// 16.1 MiB for WideVerifyRunner); experiments/EXP-0058/PLAN.md section 2.
import Foundation
import Metal
#if !OSCILLA_APP_SINGLE_MODULE  // the iOS bench app compiles these sources into one module
import OscillaKernels
#endif

/// Incremental prompt-lookup index over prompt + output. For every n in nMin ... nMax it maps an n-gram to the most
/// recent end position e that has a follower (e < count - 1). append is O(nMax), propose is O(nMax + k + 32).
public struct PromptLookupDrafter: Sendable {
    struct Key: Hashable {
        var a: UInt32 = .max, b: UInt32 = .max, c: UInt32 = .max, d: UInt32 = .max
    }
    public private(set) var tokens: [UInt32] = []
    public let nMax: Int
    public let nMin: Int
    private var maps: [[Key: Int]]

    public init(nMax: Int = 3, nMin: Int = 2) {
        self.nMax = max(1, min(4, nMax))
        self.nMin = max(1, min(self.nMax, nMin))
        maps = Array(repeating: [:], count: self.nMax - self.nMin + 1)
    }

    private func key(end: Int, n: Int) -> Key {
        var k = Key()
        k.a = tokens[end]
        if n > 1 { k.b = tokens[end - 1] }
        if n > 2 { k.c = tokens[end - 2] }
        if n > 3 { k.d = tokens[end - 3] }
        return k
    }

    public mutating func append(_ t: UInt32) {
        tokens.append(t)
        let e = tokens.count - 2
        guard e >= 0 else { return }
        for n in nMin ... nMax where e - n + 1 >= 0 {
            maps[n - nMin][key(end: e, n: n)] = e
        }
    }

    public mutating func append<S: Sequence>(contentsOf s: S) where S.Element == UInt32 { for t in s { append(t) } }

    /// Up to k tokens that followed the most recent earlier occurrence of the longest matching suffix n-gram, and the
    /// length of that match (counted up to 32).
    public func propose(k: Int) -> (draft: [UInt32], matchLength: Int) {
        guard k > 0, let a = anchor() else { return ([], 0) }
        return (Array(tokens[(a.end + 1) ..< min(tokens.count, a.end + 1 + k)]), a.matchLength)
    }

    /// EXP-0051: the end position e (< last) of the most recent earlier occurrence of the longest matching suffix
    /// n-gram and the match length (counted up to 32); nil without one. propose(k:) drafts the tokens after e.
    public func anchor() -> (end: Int, matchLength: Int)? {
        let last = tokens.count - 1
        guard last >= 0 else { return nil }
        for n in stride(from: nMax, through: nMin, by: -1) where last - n + 1 >= 0 {
            guard let e = maps[n - nMin][key(end: last, n: n)], e != last else { continue }
            var m = n
            while m < 32 && e - m >= 0 && tokens[e - m] == tokens[last - m] { m += 1 }
            return (e, m)
        }
        return nil
    }
}

/// EXP-0058: the runner of verify passes wider than 16 rows. Both are bit-identical to one-row decode per row (tested:
/// LongDraftTests, VerifyRowsGridTests / QMMRowsTests, Integration58Tests).
public enum SpecWideRunner: String, Sendable, CaseIterable {
    /// EXP-0051 WideVerifyRunner: output head per 16-row chunk, 16-row logits ring, attention partials sized by the
    /// planned block count (about 16.1 MiB of scratch at 64 rows, class g/p). No weight tiles.
    case wide
    /// EXP-0041 VerifyRunner(maxM: width): head by grid-x qmv above 16 rows, weight tiles when on; logits for every row and
    /// attention partials for 1024 blocks (about 256 MiB of partials at 64 rows).
    case verify
}

/// Lossless prompt-lookup speculation over the native engine (see the file header).
///
/// EXP-0035 part 5a: where the lookup has no draft, tokens come from the static decode plan with K steps in flight
/// (PlanRunner, GPU token feed-back, no host round trip per token) instead of one-row verify passes; after every plain
/// token the drafter is asked again, and the plain stretch stops as soon as a draft exists (the steps already in flight
/// still emit their tokens: they are greedy tokens like any other). Lossless as before: plain steps are the one-row
/// path itself.
public final class SpecDecoder: @unchecked Sendable {
    public struct Stats: Sendable {
        /// Verify passes (one M-row forward each, M = 1 when no draft exists and plain stretches are off).
        public var passes = 0
        /// Passes that verified at least one drafted token.
        public var draftPasses = 0
        public var drafted = 0
        public var accepted = 0
        /// Passes that rejected at least one drafted token (rows rolled back).
        public var rollbackPasses = 0
        /// Tokens emitted (accepted drafts + one next token per pass + plain steps).
        public var emitted = 0
        /// Plain stretches (static plan, K in flight) and the tokens they emitted.
        public var plainStretches = 0
        public var plainTokens = 0
        /// widthHistogram[M] = verify passes of width M (index 0 unused).
        public var widthHistogram: [Int]
        /// acceptHistogram[a] = verify passes that accepted a drafted tokens.
        public var acceptHistogram: [Int]
        /// Sum of command-buffer GPU time (gpuEndTime - gpuStartTime) of verify passes and of plain steps.
        public var gpuSeconds = 0.0
        public var plainGPUSeconds = 0.0
        /// Host time spent drafting (lookup index updates and proposals).
        public var draftSeconds = 0.0
        init(width: Int) {
            widthHistogram = Array(repeating: 0, count: width + 1)
            acceptHistogram = Array(repeating: 0, count: width)
        }
    }

    public let model: NativeQwen3
    /// The M <= 16 verify runner. EXP-0051: with width > 16 and wideRunner .wide every pass goes through `wideVerifier`
    /// instead and this is a one-row runner kept for callers that use it directly (checkStorage, the --spec-cost
    /// diagnostic). EXP-0058: with width > 16 and wideRunner .verify this is VerifyRunner(maxM: width) and runs every pass.
    public let verifier: VerifyRunner
    /// EXP-0051: verify runner for widths 17 ... 64 (nil at width <= 16: today's path, unchanged; nil with .verify).
    public let wideVerifier: WideVerifyRunner?
    /// EXP-0058: which runner verifies widths above 16 (no effect at width <= 16).
    public let wideRunner: SpecWideRunner
    /// Static plan for plain stretches (nil: every token goes through verify passes, M = 1 without a draft).
    public let planRunner: PlanRunner?
    /// Largest verify width M (1 + drafted tokens per pass).
    public let width: Int
    public let ngramMax: Int
    public let ngramMin: Int
    /// EXP-0051: the drafter (default lookup = EXP-0035's PromptLookupDrafter, unchanged).
    public let drafterKind: SpecDrafterKind
    /// EXP-0051 revision 2: no draft below this anchor match length (NgramDrafter.minMatch; 0 = off).
    public let minMatch: Int
    /// Part 5b: choose per pass how many drafts to verify (WidthPolicy); false: verify every draft (up to width - 1).
    public let adaptive: Bool
    /// The policy state after the last generate (diagnostics).
    public private(set) var lastPolicy: WidthPolicy? = nil
    /// EXP-0045: adaptive2 width policy (Adaptive2Policy, SpecPolicy.swift); exclusive with `adaptive`.
    public let adaptive2: Bool
    /// Cost table adaptive2 uses (default: by the model's GPU class).
    public let costModel: SpecCostModel
    public private(set) var lastPolicy2: Adaptive2Policy? = nil
    /// EXP-0051: adaptive2 run-length gates for widths >= 32 and >= 64 (nil: the policy default, r16).
    public let r32Override: Int?
    public let r64Override: Int?
    /// EXP-0045: record one SpecTraceEvent per verify pass and plain stretch into lastTrace.
    public var recordTrace = false
    public private(set) var lastTrace: [SpecTraceEvent] = []
    /// EXP-0049: generate calls the current adaptive2 state spans (1 = fresh; > 1 = carried across continuing calls).
    public private(set) var lastPolicy2Segments = 0
    /// EXP-0049 (adaptive2 only): prompt + first + every token the last generate call produced (its drafter's tokens),
    /// and the prompt length of the first call of the current chain (trace positions count from there).
    private var lastHistory: [UInt32] = []
    private var chainPromptCount = 0
    /// Tests only: rewrites each draft (at most `cap` tokens) before it is verified, to force rejections.
    var draftTransform: ((inout [UInt32], _ cap: Int) -> Void)? = nil
    /// Tests only: called after every verify pass and every plain stretch, when no command buffer is in flight and
    /// model.position is the cache length (onEmit is also called inside plain stretches, with steps in flight).
    var boundaryHook: (() -> Void)? = nil

    /// planRunner: the static plan used for stretches without a draft; pass nil and plainInflight 0 to verify every
    /// token (part 2 behaviour), or nil and plainInflight K to create one with K steps in flight.
    ///
    /// EXP-0051 switches (default off; `environment` is read only here, tests pass [:]):
    ///   OSCILLA_SPEC_WIDE=N (17 ... 64): verify width N instead of `width` (wide runner; the CLI caps --spec-width at 16)
    ///   OSCILLA_SPEC_DRAFTER=lookup|lookup-long|map: the drafter when `drafter` is nil (default lookup)
    ///   OSCILLA_SPEC_R32=n, OSCILLA_SPEC_R64=n: adaptive2 run-length gates of widths >= 32 / >= 64 (default r16 = 12)
    ///   OSCILLA_SPEC_MIN_MATCH=n: no draft below anchor match length n when `minMatch` is nil (default 0 = off)
    ///   OSCILLA_SPEC_CHUNK_MS=x: SpecCostModel.chunkMs of the adaptive2 cost table (default 0)
    /// EXP-0058 switch (default off):
    ///   OSCILLA_SPEC_WIDE_RUNNER=wide|verify: the runner of widths > 16 when `wideRunner` is nil (default wide). Weight
    ///   tiles (OSCILLA_VERIFY_WEIGHT_TILES on in `environment`, or a passed verifier with weightTiles) together with
    ///   width > 16 and runner wide stop the process: WideVerifyRunner has no weight tiles.
    /// Malformed values stop the process: a run must not silently measure another arm.
    public init(
        model: NativeQwen3, width: Int, ngramMax: Int = 3, ngramMin: Int = 2, verifier: VerifyRunner? = nil,
        planRunner: PlanRunner? = nil, plainInflight: Int = 2, adaptive: Bool = false, adaptive2: Bool = false,
        costModel: SpecCostModel? = nil, drafter: SpecDrafterKind? = nil, minMatch: Int? = nil,
        wideRunner: SpecWideRunner? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws {
        var width = width
        if let w = environment["OSCILLA_SPEC_WIDE"], !w.isEmpty {
            guard let n = Int(w), n >= 17, n <= WideVerifyRunner.maxRows else {
                preconditionFailure("OSCILLA_SPEC_WIDE must be 17 ... \(WideVerifyRunner.maxRows), got '\(w)'")
            }
            width = n
        }
        var kind = drafter ?? .lookup
        if drafter == nil, let d = environment["OSCILLA_SPEC_DRAFTER"], !d.isEmpty {
            guard let k = SpecDrafterKind(rawValue: d) else {
                preconditionFailure("OSCILLA_SPEC_DRAFTER must be lookup, lookup-long or map, got '\(d)'")
            }
            kind = k
        }
        func gate(_ name: String) -> Int? {
            guard let v = environment[name], !v.isEmpty else { return nil }
            guard let n = Int(v), n >= 0 else { preconditionFailure("\(name) must be an integer >= 0, got '\(v)'") }
            return n
        }
        r32Override = gate("OSCILLA_SPEC_R32")
        r64Override = gate("OSCILLA_SPEC_R64")
        self.minMatch = minMatch ?? gate("OSCILLA_SPEC_MIN_MATCH") ?? 0
        var cm = costModel ?? SpecCostModel.forGPUClass(model.gpuClass)
        if let v = environment["OSCILLA_SPEC_CHUNK_MS"], !v.isEmpty {
            guard let x = Double(v), x >= 0 else {
                preconditionFailure("OSCILLA_SPEC_CHUNK_MS must be a number >= 0, got '\(v)'")
            }
            cm.chunkMs = x
        }
        precondition(width >= 1 && width <= WideVerifyRunner.maxRows, "verify width 1 ... \(WideVerifyRunner.maxRows)")
        precondition(!(adaptive && adaptive2), "one width policy")
        self.model = model
        self.adaptive = adaptive
        self.adaptive2 = adaptive2
        self.costModel = cm
        self.width = width
        self.ngramMax = ngramMax
        self.ngramMin = ngramMin
        self.drafterKind = kind
        var runner = wideRunner ?? .wide
        if wideRunner == nil, let r = environment["OSCILLA_SPEC_WIDE_RUNNER"], !r.isEmpty {
            guard let k = SpecWideRunner(rawValue: r) else {
                preconditionFailure("OSCILLA_SPEC_WIDE_RUNNER must be wide or verify, got '\(r)'")
            }
            runner = k
        }
        self.wideRunner = runner
        if width > 16 && runner == .wide {
            // EXP-0058: the same parse as VerifyRunner.weightTiles ("1" policy, "2" / "4" / "8" forced).
            let tilesRequested = ["1", "2", "4", "8"].contains(environment["OSCILLA_VERIFY_WEIGHT_TILES"] ?? "0")
                || (verifier?.weightTiles ?? false)
            precondition(
                !tilesRequested,
                "weight tiles (OSCILLA_VERIFY_WEIGHT_TILES) do not exist in WideVerifyRunner: at width \(width) use "
                    + "OSCILLA_SPEC_WIDE_RUNNER=verify (--spec-wide-runner verify) or turn the tiles off")
            wideVerifier = try WideVerifyRunner(model: model, maxM: width)
            if let v = verifier {
                precondition(v.model === model)
                self.verifier = v
            } else {
                self.verifier = try VerifyRunner(model: model, maxM: 1)
            }
        } else if let v = verifier {
            precondition(v.model === model && v.maxM >= width)
            self.verifier = v
            wideVerifier = nil
        } else {
            self.verifier = try VerifyRunner(model: model, maxM: width)
            wideVerifier = nil
        }
        if let r = planRunner {
            precondition(r.model === model)
            self.planRunner = r
        } else if plainInflight > 0 {
            self.planRunner = try PlanRunner(model: model, inflight: plainInflight)
        } else {
            self.planRunner = nil
        }
    }

    /// Generates `count` tokens after `first`. The engine cache holds the prompt (model.position == prompt.count) and
    /// `first` is the greedy token after it (not yet in the cache). onEmit receives the tokens in order, in groups
    /// (a verify pass: 1 ... width tokens, a plain step: 1 token), and returns false to stop (a stop token: the tokens
    /// after it in that group are still in the argument, the caller truncates). Exactly `count` tokens are emitted
    /// unless onEmit stops earlier.
    ///
    /// EXP-0049, adaptive2 only: a call that continues the previous call's token stream exactly (prompt + [first] ==
    /// the previous prompt + [first] + every token it produced; e.g. the segments of EXP-0042's in-place growth loop,
    /// which pass prompt + emitted.dropLast() and emitted.last) keeps the previous call's Adaptive2Policy state and
    /// appends to its trace (positions counted from the chain's first call) instead of restarting from the prior. Any
    /// other call starts fresh; after a stop by onEmit that is the usual case, since tokens produced after the stop
    /// (rest of the group, plain steps in flight) are in this history but normally not in the caller's stream. fixed
    /// and adaptive (WidthPolicy) are unchanged: their state restarts with every call.
    @discardableResult
    public func generate(prompt: [UInt32], first: UInt32, count: Int, onEmit: ([UInt32]) -> Bool) throws -> Stats {
        precondition(model.position == prompt.count, "engine cache must hold exactly the prompt")
        func since(_ t: UInt64) -> Double { Double(DispatchTime.now().uptimeNanoseconds &- t) / 1e9 }
        var st = Stats(width: width)
        var t = DispatchTime.now().uptimeNanoseconds
        var drafter = NgramDrafter(kind: drafterKind, ngramMax: ngramMax, ngramMin: ngramMin, minMatch: minMatch)
        drafter.append(contentsOf: prompt)
        drafter.append(first)
        st.draftSeconds += since(t)
        var last = first
        var remaining = count
        var stop = false
        var toks: [UInt32] = []
        toks.reserveCapacity(width)
        var policy: WidthPolicy? = adaptive ? WidthPolicy(maxWidth: width) : nil
        defer { lastPolicy = policy }
        // EXP-0049: carry adaptive2 state (and trace) over a continuing call; otherwise start from the prior.
        let carry = adaptive2 && lastPolicy2 != nil && Self.continues(lastHistory, prompt: prompt, first: first)
        var policy2: Adaptive2Policy? = adaptive2
            ? (carry ? lastPolicy2! : newPolicy2()) : nil
        if adaptive2 {
            lastPolicy2Segments = carry ? lastPolicy2Segments + 1 : 1
            if !carry { chainPromptCount = prompt.count }
        }
        defer {
            lastPolicy2 = policy2
            if adaptive2 { lastHistory = drafter.tokens }
        }
        var trace: [SpecTraceEvent] = carry ? lastTrace : []
        defer { lastTrace = trace }
        let atBase = carry ? prompt.count - chainPromptCount : 0  // tokens the chain emitted before this call
        // Context length the next fed token will see (prompt + first + tokens emitted so far); adaptive2 cost input.
        func context() -> Int { prompt.count + 1 + (count - remaining) }
        while remaining > 0 && !stop {
            t = DispatchTime.now().uptimeNanoseconds
            // Drafts: at most width - 1, never past the requested count (a pass emits accepted + 1) or the capacity.
            let cap = min(width - 1, remaining - 1, model.kvCapacity - model.position - 1)
            let proposal = cap > 0 ? drafter.propose(k: cap) : (draft: [UInt32](), matchLength: 0)
            var draft = proposal.draft
            let ctx = context()
            if policy != nil && !draft.isEmpty {
                let d = policy!.choose(available: draft.count, matchLength: proposal.matchLength)
                if d < draft.count { draft.removeLast(draft.count - d) }
            }
            if policy2 != nil && !draft.isEmpty {
                let d = policy2!.choose(draft: draft, matchLength: proposal.matchLength, context: ctx, inStretch: false)
                if d < draft.count { draft.removeLast(draft.count - d) }
            }
            if let f = draftTransform {
                f(&draft, cap)
                precondition(draft.count <= max(cap, 0))
            }
            st.draftSeconds += since(t)
            if draft.isEmpty, let r = planRunner {
                // Plain stretch: static plan, K steps in flight, until a draft exists or the count is reached.
                let steps = min(remaining, model.kvCapacity - model.position)
                if steps <= 0 { throw NativeError.contextFull(model.kvCapacity) }
                var n = 0
                let at = atBase + count - remaining
                let tStretch = DispatchTime.now().uptimeNanoseconds
                try r.run(
                    first: last, steps: steps, forced: { _ in nil }, reportAfterStop: true,
                    onResult: { _, tok, _ in
                        n += 1
                        remaining -= 1
                        last = tok
                        let ta = DispatchTime.now().uptimeNanoseconds
                        drafter.append(tok)
                        policy2?.observePlainToken(tok)
                        // Continue while there is nothing worth verifying (no draft, or the policy says plain).
                        let k = min(width - 1, remaining - 1)
                        var more = remaining > 0
                        if more && k > 0 {
                            let pr = drafter.propose(k: k)
                            if !pr.draft.isEmpty {
                                let d: Int
                                if policy2 != nil {
                                    d = policy2!.choose(
                                        draft: pr.draft, matchLength: pr.matchLength, context: context(), inStretch: true)
                                } else if policy != nil {
                                    d = policy!.choose(available: pr.draft.count, matchLength: pr.matchLength)
                                } else {
                                    d = pr.draft.count
                                }
                                if d > 0 { more = false }
                            }
                        }
                        st.draftSeconds += since(ta)
                        if !stop && !onEmit([tok]) { stop = true }
                        return more && !stop
                    })
                st.plainStretches += 1
                st.plainTokens += n
                st.emitted += n
                st.plainGPUSeconds += r.gpuSeconds
                policy?.observePlain(tokens: n, wall: since(tStretch))
                if recordTrace { trace.append(SpecTraceEvent(kind: "s", at: at, plainTokens: n)) }
                boundaryHook?()
                continue
            }
            toks.removeAll(keepingCapacity: true)
            toks.append(last)
            toks.append(contentsOf: draft)
            let tVerify = DispatchTime.now().uptimeNanoseconds
            let vr: (accepted: Int, next: UInt32)
            if let w = wideVerifier {
                vr = try w.verify(toks)
                st.gpuSeconds += w.lastGPUSeconds
            } else {
                vr = try verifier.verify(toks)
                st.gpuSeconds += verifier.lastGPUSeconds
            }
            let a = vr.accepted, next = vr.next
            policy?.observeVerify(matchLength: proposal.matchLength, drafted: draft.count, accepted: a, wall: since(tVerify))
            st.passes += 1
            st.widthHistogram[toks.count] += 1
            st.acceptHistogram[a] += 1
            if !draft.isEmpty { st.draftPasses += 1 }
            st.drafted += draft.count
            st.accepted += a
            if a < draft.count { st.rollbackPasses += 1 }
            var out = Array(draft[0 ..< a])
            out.append(next)
            if policy2 != nil {
                if draft.isEmpty {
                    policy2!.observePlainToken(next)  // M = 1 pass (no plan runner): a plain step
                } else {
                    policy2!.observeVerify(
                        matchLength: proposal.matchLength, drafted: draft.count, accepted: a, context: ctx, emitted: out)
                }
            }
            if recordTrace {
                trace.append(SpecTraceEvent(
                    kind: "v", at: atBase + count - remaining, rows: toks.count, drafted: draft.count, accepted: a,
                    offered: proposal.draft.count, matchLength: proposal.matchLength))
            }
            st.emitted += out.count
            remaining -= out.count
            t = DispatchTime.now().uptimeNanoseconds
            drafter.append(contentsOf: out)
            st.draftSeconds += since(t)
            last = next
            boundaryHook?()
            if !onEmit(out) { stop = true }
        }
        return st
    }

    /// EXP-0058 diagnostics: the runner that verifies this decoder's passes, its row capacity and weight tiles, e.g.
    /// "verify maxM 16 tiles off", "wide maxM 64", "verify maxM 32 tiles on".
    public var verifyPath: String {
        if let w = wideVerifier { return "wide maxM \(w.maxM)" }
        return "verify maxM \(verifier.maxM) tiles \(verifier.weightTiles ? "on" : "off")"
    }

    /// A fresh adaptive2 state for this decoder's width, cost table and gate overrides.
    func newPolicy2() -> Adaptive2Policy {
        var p = Adaptive2Policy(maxWidth: width, cost: costModel)
        if let r = r32Override { p.r32 = r }
        if let r = r64Override { p.r64 = r }
        return p
    }

    /// EXP-0049: true when a call with `prompt` and `first` continues the token stream `history` (the previous call's
    /// prompt + first + every token it produced) exactly: prompt + [first] == history.
    static func continues(_ history: [UInt32], prompt: [UInt32], first: UInt32) -> Bool {
        guard !history.isEmpty, history.count == prompt.count + 1, history[prompt.count] == first else { return false }
        return history[..<prompt.count].elementsEqual(prompt)
    }
}

/// EXP-0035 part 5b: chooses how many of the drafted tokens a pass verifies (0 = no verify pass: plain step on the
/// static plan). Lossless by construction: it only changes how much is verified, never what is emitted.
///
/// Expected tokens of a pass verifying d drafts, with per-token acceptance p: E(d) = 1 + p + ... + p^d. Cost: the wall
/// time of a (d + 1)-row verify pass in units of the wall time per plain step (K in flight). The policy verifies the d
/// that maximises E(d) / cost(d + 1) when that ratio is above 1 + margin, else it decodes plainly. p is estimated per
/// match-length bucket (counts with decay, so recent text dominates); costs are measured online per width (wall time
/// around the verify pass; plain stretches as wall per token), starting from a prior that is replaced as soon as that
/// width or the plain path has been timed. A bucket that the policy has not tried for `probeEvery` opportunities is
/// tried once with one draft, so an estimate that was low cannot stay stuck.
public struct WidthPolicy: Sendable {
    public let maxWidth: Int
    public var margin = 0.05
    public var decay = 0.9
    public var probeEvery = 64
    /// Prior cost of a width-M pass in plain steps: priorBase + priorSlope * (M - 1).
    public var priorBase = 1.3
    public var priorSlope = 0.3
    static let bucketEdges = [3, 4, 6, 10, 16]  // match lengths: < 3, 3, 4-5, 6-9, 10-15, >= 16
    public private(set) var succ: [Double]
    public private(set) var fail: [Double]
    var sinceTried: [Int]
    var verifyWall: [Double]  // EMA seconds per pass, index M (0 = unknown)
    var plainWall = 0.0  // decayed sums: seconds and tokens of plain stretches
    var plainTokens = 0.0
    public private(set) var probes = 0

    public init(maxWidth: Int) {
        self.maxWidth = maxWidth
        let nb = Self.bucketEdges.count + 1
        succ = Array(repeating: 1, count: nb)  // prior p = 0.5 with weight 2
        fail = Array(repeating: 1, count: nb)
        sinceTried = Array(repeating: 0, count: nb)
        verifyWall = Array(repeating: 0, count: maxWidth + 1)
    }

    static func bucket(_ matchLength: Int) -> Int {
        var b = 0
        while b < bucketEdges.count && matchLength >= bucketEdges[b] { b += 1 }
        return b
    }

    /// Cost of a width-M verify pass in plain-step units.
    public func cost(_ M: Int) -> Double {
        let prior = priorBase + priorSlope * Double(M - 1)
        guard plainTokens > 0 else { return prior }
        let perPlain = plainWall / plainTokens
        if verifyWall[M] > 0 { return verifyWall[M] / perPlain }
        // Not timed at this width: scale the prior by the measured / prior ratio of the nearest timed width.
        var best = -1
        for w in 1 ... maxWidth where verifyWall[w] > 0 && (best < 0 || abs(w - M) < abs(best - M)) { best = w }
        if best < 0 { return prior }
        let pb = priorBase + priorSlope * Double(best - 1)
        return prior * (verifyWall[best] / perPlain) / pb
    }

    /// Number of drafts (0 ... available) to verify for a draft of `available` tokens whose match length is given.
    public mutating func choose(available: Int, matchLength: Int) -> Int {
        guard available > 0 else { return 0 }
        let b = Self.bucket(matchLength)
        let p = succ[b] / (succ[b] + fail[b])
        var bestD = 0
        var bestRatio = 1.0 + margin
        var e = 1.0, pk = 1.0
        for d in 1 ... min(available, maxWidth - 1) {
            pk *= p
            e += pk
            let r = e / cost(d + 1)
            if r > bestRatio {
                bestRatio = r
                bestD = d
            }
        }
        if bestD == 0 {
            sinceTried[b] += 1
            if sinceTried[b] >= probeEvery {
                probes += 1
                return 1
            }
        }
        return bestD
    }

    /// A verify pass of d drafts in bucket b accepted a of them and took `wall` seconds.
    public mutating func observeVerify(matchLength: Int, drafted d: Int, accepted a: Int, wall: Double) {
        let b = Self.bucket(matchLength)
        sinceTried[b] = 0
        if d > 0 {
            succ[b] = succ[b] * decay + Double(a)
            fail[b] = fail[b] * decay + (a < d ? 1 : 0)
        }
        let M = d + 1
        verifyWall[M] = verifyWall[M] > 0 ? 0.8 * verifyWall[M] + 0.2 * wall : wall
    }

    /// A plain stretch emitted n tokens in `wall` seconds.
    public mutating func observePlain(tokens n: Int, wall: Double) {
        plainWall = plainWall * 0.95 + wall
        plainTokens = plainTokens * 0.95 + Double(n)
    }
}
