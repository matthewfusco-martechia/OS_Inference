// BaselineBench — one trial of the pinned mlx-swift-lm baseline, one JSON line on stdout.
// See docs/models/swift-baseline.md for the exact generate path and its deviations from
// the public generate()/ChatSession API.
import BenchmarkHelpers
import CryptoKit
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXHuggingFace  // #huggingFaceTokenizerLoader (generate mode only)
import MLXNN
@_spi(OscillaBench) import OscillaSDK
import Tokenizers  // swift-transformers; required by the macro expansion

// Pins recorded in every JSON line (keep in sync with Package.resolved / third_party/PINS.md).
// OSCILLA_LM_<sha7> is set by scripts/build_swift_patched.sh from the source tree's HEAD (EXP-0019);
// scripts/build_swift_baseline.sh passes the same define for third_party/mlx-swift-lm via OTHER_SWIFT_FLAGS.
#if OSCILLA_LM_0E4E170
    let mlxSwiftLMCommit = "0e4e170e19a6ee8f316f3f1aadbebe6f04119422"
#elseif OSCILLA_LM_D5D4B3F
    let mlxSwiftLMCommit = "d5d4b3f568bd42930986d0a7ae71dc534ebf7894"
#elseif OSCILLA_LM_11169ED
    let mlxSwiftLMCommit = "11169edf12060ebc9566102546bbe4e4740b5031"
#elseif OSCILLA_LM_F6B6BFE
    let mlxSwiftLMCommit = "f6b6bfe3fd80fc6703054ced0b5ed90381d4413d"
#elseif OSCILLA_LM_D8B2841
    let mlxSwiftLMCommit = "d8b28418efbfe1614fe3b55407235d0a55f0908b"
#elseif OSCILLA_LM_F38D0D6
    let mlxSwiftLMCommit = "f38d0d68a611501638c9a60b9303452c0ede6191"
#elseif OSCILLA_LM_F718469
    let mlxSwiftLMCommit = "f7184693987515412daf57f0fc2f4e2066a57524"
#elseif OSCILLA_LM_1CA761B
    let mlxSwiftLMCommit = "1ca761b7f051e048e3200162c4989dbefaa120d0"
#else
    let mlxSwiftLMCommit = "unknown"  // build without an OSCILLA_LM_* define: commit not recorded
#endif
let mlxSwiftVersion = "0.33.0"
let mlxSwiftRevision = "7ede4fd6d05f63305c1c0ebf4f8c1909a637c574"
// Set by scripts/build_swift_patched.sh (one swiftSettings define per applied patch); baseline
// builds define none. Several patches join with "+", e.g. "patched:0001-...+0002-...".
let variant: String = {
    var applied: [String] = []
    #if OSCILLA_PATCH_0001_QWEN3_FUSED_SWIGLU
        applied.append("0001-qwen3-fused-swiglu")
    #endif
    #if OSCILLA_PATCH_0002_TOKEN_ITERATOR_SKIP_CACHE_STATE_EVAL
        applied.append("0002-token-iterator-skip-cache-state-eval")
    #endif
    #if OSCILLA_PATCH_0003_QWEN3_MLP_UNCOMPILED_SWIGLU
        applied.append("0003-qwen3-mlp-uncompiled-swiglu")
    #endif
    #if OSCILLA_PATCH_0004_KVCACHESIMPLE_NEVER_SETTLE
        applied.append("0004-kvcachesimple-never-settle")
    #endif
    return applied.isEmpty ? "baseline" : "patched:" + applied.joined(separator: "+")
}()

struct Options {
    var inflight = 2  // EXP-0031 --api native
    var nativeMath = "relaxed"  // EXP-0031: mlx-swift's attention build rounds as a relaxed build (ROUND3_NOTES)
    var modelDir = NSString(
        string:
            "~/.cache/huggingface/hub/models--mlx-community--Qwen3-0.6B-4bit/snapshots/73e3e38d981303bc594367cd910ea6eb48349da8"
    ).expandingTildeInPath
    var promptLen = 512
    var promptIdsFile: String? = nil
    var genLen = 128
    var prefillStep = 512  // upstream PrefillParameters.defaultStepSize
    var chunking = "balanced"  // upstream default
    var wired = "none"  // none | recommended | <bytes>
    // Diagnostics for docs/research/mlx/swift-decode-gap.md (all opt-in; defaults = upstream path).
    var loop = "upstream"  // upstream (TokenIterator) | custom (runner copy of TokenIterator.next)
    var cacheEval = "on"  // custom loop only: on = upstream root set, off = token only (Python's)
    var stream = "default"  // default | dedicated (Stream.withNewDefaultStream)
    var dumpGraph: String? = nil  // write one-decode-step graph census JSON to this path
    // T-0008: iterator = runner drives TokenIterator (default, unchanged); generate = public
    // AsyncStream<Generation> generate(input:cache:parameters:context:) (Evaluate.swift:2428).
    var api = "iterator"
    var eos = "off"  // generate only: off = clear every stop-token source; on = upstream stops
    // EXP-0017 chat-replay (see ChatReplay section below).
    var transcript: String? = nil
    var transcript2: String? = nil
    var interleave = "separate"  // separate | fork
    var events: [String] = []  // cancel@K | relaunch@K | snapshot@K (repeatable)
    var cancelAfter = 8  // tokens consumed before a cancel@K attempt is abandoned
    var cancelDelayMs: Int? = nil  // if set, cancel@K fires after this many ms instead (lands in prefill)
    var freeRunAt: Int? = nil  // replay steps < K forced, then step K free-running greedy, then stop
    var freeRunTokens = 128
    var logitCheckAt: Int? = nil  // oscilla-replay: teacher-forced logits vs from-scratch rebuilds before step K
    var logitCheckTokens = 128
    var thresholdsFile: String? = nil  // required with --logit-check-at: tie_eps is read from it
    // T-0014 kv_reuse raw data (schema kv_reuse_check/1); no verdicts are computed here.
    var kvCheckSteps: [Int]? = nil  // steps K: data taken before step K (cache after step K-1)
    var kvCheckOut: String? = nil
    var kvArm = "control"  // candidate | control
    var kvYardstick = false  // also emit the yardstick arm (fixed_2048 vs fixed_512) at each step
    var kvWorkload = "W?"
    var kvEventKind = "none"
    var kvEventAt: Int? = nil
    var kvEventAfter: Int? = nil
    var kvEventDelayMs: Int? = nil
    var kvControlDir: String? = nil  // candidate: where the control files with noevent traces are
    var kvPositions = 128  // teacher-forced continuation tokens per check (limited by what exists)
    var kvFreeRun = 0  // greedy tokens after the continuation, per side; 0 = free_run null
    var kvDumpLogitsAt: Int? = nil  // write a/b float32 logits for this step's check
    // EXP-0016 --api prefill (PrefillMode.swift parses these).
    var prefillOpts: [String: String] = [:]
    // EXP-0022/0025 --api probe (ProbeCore.swift, ProbeMac.swift): a trial object or a device job file.
    var probeTrial: String? = nil
    var probeIndex = 0
    var warmRequests = 0  // EXP-0033: untimed identical requests before the timed one (iterator / native)
    // EXP-0035 --api native speculation: "off" (plain static-plan decode) | "lookup" (prompt lookup, lossless).
    var spec = "off"
    var specWidth = 4  // verify width M = 1 + drafted tokens per pass (1 ... 16; EXP-0058: up to 64)
    // EXP-0058: explicit flags for EXP-0051's SpecDecoder switches (nil = flag not given; the switch then keeps its
    // environment value, or its default). Mapped onto the environment variables by applySpecSwitchFlags().
    var specDrafter: String? = nil  // --spec-drafter lookup|lookup-long|map  -> OSCILLA_SPEC_DRAFTER
    var specMinMatch: Int? = nil  // --spec-min-match N                       -> OSCILLA_SPEC_MIN_MATCH
    var specWideRunner: String? = nil  // --spec-wide-runner wide|verify      -> OSCILLA_SPEC_WIDE_RUNNER
    var specR32: Int? = nil  // --spec-r32 N                                  -> OSCILLA_SPEC_R32
    var specR64: Int? = nil  // --spec-r64 N                                  -> OSCILLA_SPEC_R64
    var specChunkMs: Double? = nil  // --spec-chunk-ms X                      -> OSCILLA_SPEC_CHUNK_MS
    var specNgram = 3  // longest n-gram the lookup matches (1 ... 4)
    var specNgramMin = 2  // shortest n-gram the lookup matches
    var specCost: [Int]? = nil  // diagnostic: verify widths whose GPU cost c_n(M) is measured after the request
    var specCostReps = 20
    var specOpRounds = 0  // EXP-0035 revision 1 diagnostic: per-op GPU profile rounds of the --spec-cost widths (0 = off)
    var specPlain = "plan"  // EXP-0035 part 5a: draft-free stretches on the static plan (plan) or verify passes (verify)
    var specPolicy = "fixed"  // EXP-0035 part 5b: fixed (verify every draft) | adaptive (WidthPolicy) | adaptive2 (EXP-0045)
    var specTrace = "off"  // EXP-0045: on = per-pass / per-stretch trace in the record (field spec_trace)
    // EXP-0026: KV cache scheme for --api iterator/generate ("stock" or an upstream kvScheme name), and
    // --api kvdump (KVDumpMode.swift). nil = the old code path, output unchanged.
    var kvScheme: String? = nil
    var kvDumpOpts: [String: String] = [:]
}

func usage() -> Never {
    FileHandle.standardError.write(
        Data(
            """
            usage: BaselineBench [--model-dir DIR] [--prompt-len N] [--prompt-ids-file FILE]
                                 [--gen-len N] [--prefill-step N]
                                 [--chunking balanced|remainder|unchunked] [--wired none|recommended|BYTES]
                                 [--loop upstream|custom] [--cache-eval on|off]
                                 [--stream default|dedicated] [--dump-graph FILE.json]
                                 [--api iterator|generate|chat-replay|oscilla-replay] [--eos off|on]
                                 [--transcript W.json [--transcript2 W.json --interleave separate|fork]
                                  [--event cancel@K|relaunch@K|restore@K|snapshot@K ...] [--cancel-after N]]
            --api chat-replay: replays a bench/agent_workloads fixture through ChatSession with forced
              assistant turns (EXP-0017); prompt-len/prompt-ids-file/gen-len/eos are ignored.
            --api oscilla-replay: the same through OscillaSession (EXP-0017 B1). Extra options for both:
              [--free-run-at K [--free-run-tokens N]];
              oscilla only: [--logit-check-at K --thresholds tests/correctness/thresholds.yaml [--logit-check-tokens N]]
              (the near-tie bound is tie_eps from that file).
            kv_reuse raw data (oscilla only, T-0014): --kv-check-steps K1,K2,.. --kv-check-out DIR
              [--kv-arm candidate|control] [--kv-yardstick on] [--kv-workload NAME] [--kv-event-kind KIND
              --kv-event-at K [--kv-event-after N] [--kv-event-delay-ms MS]] [--kv-control-dir DIR]
              [--kv-positions N] [--kv-free-run N] [--kv-dump-logits-at K]
            --api prefill (EXP-0016): [--reps N] [--warmup-reps N] [--suffix-len N [--suffix-base N]] [--kv-step N]
              [--iterator-ttft on|off]; see PrefillMode.swift and experiments/EXP-0016/HARNESS_NOTES.md.
            --api probe (EXP-0022/0025): --probe-trial FILE.json [--probe-index N]; FILE is one trial object
              ({"type": "width"|"head"|"stream"|"qmv"|"chain"|"sustained", ...}) or a device job file whose
              trials[N] is one; see ProbeCore.swift and experiments/EXP-0022/HARNESS_NOTES.md.
            --api spec (EXP-0029): --probe-trial FILE.json [--probe-index N] with a {"type": "spec", "arm": ...}
              trial; see SpecCore.swift and experiments/EXP-0029/HARNESS_NOTES.md.
            --kv-scheme stock|turbo0v4|turbo0v3|turbo8v3|... (EXP-0026; iterator and generate): upstream's
              GenerateParameters.kvScheme through TokenIterator(parameters:); records the cache in effect.
            --api kvdump --kv-scheme S --dump-out PREFIX (EXP-0026 teacher-forced logits, KVDumpMode.swift):
              context mode: --prompt-ids-file F --context-len N --dump-last K [--kv-trim-check N]
              chat mode:    --kv-chat FIXTURE.json [--dump-per-turn K]   (ChatSession with forced replies)
            --api native (EXP-0031): iterator flags + [--inflight K (2)] [--native-math relaxed|safe|mixed]: MLX prefill +
              native Metal static-plan decode, same JSON fields as --api iterator plus native_* fields.
              EXP-0035: [--spec off|lookup] [--spec-width M (4)] [--spec-ngram N (3)] [--spec-ngram-min N (2)]:
              lossless prompt-lookup speculation (drafts verified by one M-row native forward, output identical to
              plain greedy); KV mode from OSCILLA_KV as plain decode (EXP-0037). [--spec-plain plan|verify (plan)]:
              where lookup has no draft, decode on the static plan with --inflight steps in flight, or one-row
              verify passes. [--spec-policy fixed|adaptive|adaptive2 (fixed)]: verify every draft, or choose per pass how
              many drafts to verify from online acceptance and cost estimates (adaptive: EXP-0035 5b; adaptive2:
              EXP-0045, widths 2/4/8/16 by expected gain on a fitted cost table; lossless either way).
              [--spec-trace on|off (off)]: EXP-0045, one record entry per verify pass / plain stretch. [--spec-cost 1,2,4,6,8
              [--spec-cost-reps R (20)] [--spec-op-rounds N (0)]]: development diagnostic, GPU time of M-row verify
              forwards vs one plan step at the prompt length, measured after the timed request (fields spec_cost_*);
              with N > 0 also N rounds of per-op-class GPU time of each verify width (fields spec_op_*).
              EXP-0058 (all default off; record field spec_switches): --spec-width and --spec-cost widths up to 64;
              [--spec-drafter lookup|lookup-long|map] [--spec-min-match N] [--spec-wide-runner wide|verify]
              [--spec-r32 N] [--spec-r64 N] [--spec-chunk-ms X]: EXP-0051's OSCILLA_SPEC_DRAFTER / _MIN_MATCH /
              _R32 / _R64 / _CHUNK_MS and EXP-0058's OSCILLA_SPEC_WIDE_RUNNER (runner of widths > 16: wide =
              WideVerifyRunner, verify = VerifyRunner, which has the weight tiles). A flag that contradicts the same
              variable already set in the environment is a usage error.
            --warm-requests N (EXP-0033; iterator with loop upstream, and native): N untimed identical requests in the
              same process before the timed one (warm-process TTFT). Both arms also report ttft_cold_s: end of model
              load to the first token of the process's FIRST request (native: includes engine creation).
            --api generate: public streaming generate(); loop/cache-eval/stream/dump-graph must stay default.
            Default prompt: token i = (i*7919+13) % 20000 + 1000.  FILE: JSON array or whitespace-separated ints.

            """.utf8))
    exit(2)
}

func parse() -> Options {
    var o = Options()
    var it = CommandLine.arguments.dropFirst().makeIterator()
    while let a = it.next() {
        guard a.hasPrefix("--") else { usage() }
        if a == "--help" { usage() }
        guard let v = it.next() else { usage() }
        switch a {
        case "--model-dir": o.modelDir = NSString(string: v).expandingTildeInPath
        case "--prompt-len": o.promptLen = Int(v) ?? { usage() }()
        case "--prompt-ids-file": o.promptIdsFile = v
        case "--gen-len": o.genLen = Int(v) ?? { usage() }()
        case "--prefill-step": o.prefillStep = Int(v) ?? { usage() }()
        case "--chunking": o.chunking = v
        case "--wired": o.wired = v
        case "--loop": o.loop = v
        case "--cache-eval": o.cacheEval = v
        case "--stream": o.stream = v
        case "--dump-graph": o.dumpGraph = NSString(string: v).expandingTildeInPath
        case "--api": o.api = v
        case "--inflight": o.inflight = Int(v) ?? { usage() }()  // EXP-0031 --api native
        case "--native-math": o.nativeMath = v  // EXP-0031: safe (pip mlx parity) | relaxed | mixed (mlx-swift parity, round 4)
        case "--eos": o.eos = v
        case "--transcript": o.transcript = NSString(string: v).expandingTildeInPath
        case "--transcript2": o.transcript2 = NSString(string: v).expandingTildeInPath
        case "--interleave": o.interleave = v
        case "--event": o.events.append(v)
        case "--cancel-after": o.cancelAfter = Int(v) ?? { usage() }()
        case "--cancel-delay-ms": o.cancelDelayMs = Int(v) ?? { usage() }()
        case "--free-run-at": o.freeRunAt = Int(v) ?? { usage() }()
        case "--free-run-tokens": o.freeRunTokens = Int(v) ?? { usage() }()
        case "--logit-check-at": o.logitCheckAt = Int(v) ?? { usage() }()
        case "--logit-check-tokens": o.logitCheckTokens = Int(v) ?? { usage() }()
        case "--thresholds": o.thresholdsFile = NSString(string: v).expandingTildeInPath
        case "--kv-check-steps": o.kvCheckSteps = v.split(separator: ",").map { Int($0) ?? { usage() }() }
        case "--kv-check-out": o.kvCheckOut = NSString(string: v).expandingTildeInPath
        case "--kv-arm": o.kvArm = v
        case "--kv-yardstick": o.kvYardstick = v == "on"
        case "--kv-workload": o.kvWorkload = v
        case "--kv-event-kind": o.kvEventKind = v
        case "--kv-event-at": o.kvEventAt = Int(v) ?? { usage() }()
        case "--kv-event-after": o.kvEventAfter = Int(v) ?? { usage() }()
        case "--kv-event-delay-ms": o.kvEventDelayMs = Int(v) ?? { usage() }()
        case "--kv-control-dir": o.kvControlDir = NSString(string: v).expandingTildeInPath
        case "--kv-positions": o.kvPositions = Int(v) ?? { usage() }()
        case "--kv-free-run": o.kvFreeRun = Int(v) ?? { usage() }()
        case "--kv-dump-logits-at": o.kvDumpLogitsAt = Int(v) ?? { usage() }()
        case "--reps", "--warmup-reps", "--suffix-len", "--suffix-base", "--kv-step", "--iterator-ttft":
            o.prefillOpts[a] = v  // EXP-0016 --api prefill
        case "--probe-trial": o.probeTrial = NSString(string: v).expandingTildeInPath
        case "--probe-index": o.probeIndex = Int(v) ?? { usage() }()
        case "--warm-requests": o.warmRequests = Int(v) ?? { usage() }()  // EXP-0033
        case "--spec": o.spec = v  // EXP-0035
        case "--spec-width": o.specWidth = Int(v) ?? { usage() }()
        case "--spec-drafter": o.specDrafter = v  // EXP-0058
        case "--spec-min-match": o.specMinMatch = Int(v) ?? { usage() }()
        case "--spec-wide-runner": o.specWideRunner = v
        case "--spec-r32": o.specR32 = Int(v) ?? { usage() }()
        case "--spec-r64": o.specR64 = Int(v) ?? { usage() }()
        case "--spec-chunk-ms": o.specChunkMs = Double(v) ?? { usage() }()
        case "--spec-ngram": o.specNgram = Int(v) ?? { usage() }()
        case "--spec-ngram-min": o.specNgramMin = Int(v) ?? { usage() }()
        case "--spec-cost": o.specCost = v.split(separator: ",").map { Int($0) ?? { usage() }() }
        case "--spec-cost-reps": o.specCostReps = Int(v) ?? { usage() }()
        case "--spec-op-rounds": o.specOpRounds = Int(v) ?? { usage() }()
        case "--spec-plain": o.specPlain = v
        case "--spec-policy": o.specPolicy = v
        case "--spec-trace": o.specTrace = v
        case "--kv-scheme": o.kvScheme = v
        case "--context-len", "--dump-last", "--dump-out", "--kv-chat", "--dump-per-turn", "--kv-trim-check":
            o.kvDumpOpts[a] = v  // EXP-0026 --api kvdump
        default: usage()
        }
    }
    guard ["upstream", "custom"].contains(o.loop), ["on", "off"].contains(o.cacheEval),
        ["default", "dedicated"].contains(o.stream)
    else { usage() }
    if o.cacheEval == "off" && o.loop != "custom" { usage() }  // upstream loop cannot change roots
    guard ["iterator", "generate", "chat-replay", "oscilla-replay", "prefill", "probe", "kvdump", "spec", "native"]
        .contains(o.api),
        ["off", "on"].contains(o.eos)
    else { usage() }
    let replay = o.api == "chat-replay" || o.api == "oscilla-replay"
    if o.logitCheckAt != nil && (o.api != "oscilla-replay" || o.thresholdsFile == nil) { usage() }
    if o.kvCheckSteps != nil
        && (o.api != "oscilla-replay" || o.kvCheckOut == nil || !["candidate", "control"].contains(o.kvArm)
            || !["none", "cancel_midstream", "cancel_prefill", "cancel_before_start", "stream_dropped",
                "rejected_tool_call"].contains(o.kvEventKind) || o.kvPositions < 1)
    {
        usage()
    }
    if replay
        && (o.transcript == nil || o.loop != "upstream" || o.cacheEval != "on"
            || o.stream != "default" || o.dumpGraph != nil
            || !["separate", "fork"].contains(o.interleave) || o.cancelAfter < 0)
    {
        usage()
    }
    if !replay && (o.transcript != nil || o.transcript2 != nil || !o.events.isEmpty) {
        usage()
    }
    if o.api == "generate"
        && (o.loop != "upstream" || o.cacheEval != "on" || o.stream != "default" || o.dumpGraph != nil)
    {
        usage()  // the public API owns its loop, eval roots and stream
    }
    if o.api == "iterator" && o.eos != "off" { usage() }  // the iterator never checks EOS
    if o.genLen < 1 || o.promptLen < 1 || o.prefillStep < 1 { usage() }
    if o.api == "native" && (o.inflight < 1 || !["safe", "relaxed", "fast", "mixed"].contains(o.nativeMath)
        || o.loop != "upstream" || o.stream != "default" || o.kvScheme != nil || o.dumpGraph != nil) { usage() }
    if (o.api == "probe" || o.api == "spec") != (o.probeTrial != nil) { usage() }
    // EXP-0033: warm requests only on the plain upstream iterator path and the native path.
    if o.warmRequests < 0 || (o.warmRequests > 0 && !((o.api == "iterator" && o.kvScheme == nil && o.loop == "upstream"
        && o.stream == "default" && o.dumpGraph == nil) || o.api == "native")) { usage() }
    if o.kvScheme != nil && !["iterator", "generate", "kvdump"].contains(o.api) { usage() }
    // EXP-0035: speculation flags only with --api native.
    if !["off", "lookup"].contains(o.spec) || (o.spec != "off" && o.api != "native") { usage() }
    if !["plan", "verify"].contains(o.specPlain) || !["fixed", "adaptive", "adaptive2"].contains(o.specPolicy)
        || !["on", "off"].contains(o.specTrace) { usage() }
    // EXP-0058: widths up to 64 (VerifyRunner.widestM == WideVerifyRunner.maxRows; OscillaCore is not imported here).
    let widest = 64
    if o.specWidth < 1 || o.specWidth > widest || o.specNgram < 1 || o.specNgram > 4 || o.specNgramMin < 1
        || o.specNgramMin > o.specNgram || o.specCostReps < 1 || o.specOpRounds < 0
        || (o.specOpRounds > 0 && o.specCost == nil) { usage() }
    if let c = o.specCost, o.api != "native" || c.isEmpty || c.contains(where: { $0 < 1 || $0 > widest }) { usage() }
    // EXP-0058: the SpecDecoder switch flags need speculation on, and values the switches accept.
    let switchFlagGiven = o.specDrafter != nil || o.specMinMatch != nil || o.specWideRunner != nil || o.specR32 != nil
        || o.specR64 != nil || o.specChunkMs != nil
    if switchFlagGiven && (o.api != "native" || o.spec == "off") { usage() }
    if let d = o.specDrafter, !["lookup", "lookup-long", "map"].contains(d) { usage() }
    if let r = o.specWideRunner, !["wide", "verify"].contains(r) { usage() }
    if [o.specMinMatch, o.specR32, o.specR64].contains(where: { ($0 ?? 0) < 0 }) || (o.specChunkMs ?? 0) < 0 { usage() }
    if o.kvScheme != nil && o.api == "iterator" && (o.loop != "upstream" || o.stream != "default") { usage() }
    if o.api == "kvdump" && (o.kvScheme == nil || o.kvDumpOpts["--dump-out"] == nil) { usage() }
    return o
}

func promptTokens(_ o: Options) throws -> [Int32] {
    if let f = o.promptIdsFile {
        let text = try String(contentsOfFile: f, encoding: .utf8)
        let ids = text.split(whereSeparator: { !"-0123456789".contains($0) }).compactMap {
            Int32($0)
        }
        guard !ids.isEmpty else { usage() }
        return ids
    }
    return (0 ..< o.promptLen).map { Int32(($0 * 7919 + 13) % 20000 + 1000) }
}

@inline(__always) func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }  // monotonic
func secs(_ a: UInt64, _ b: UInt64) -> Double { Double(b &- a) / 1e9 }

let opts = parse()

/// EXP-0058: environment switches of the native speculation and verify paths (SpecDecoder.init, VerifyRunner,
/// NativeQwen3.KVMode); recorded with every --api native result as spec_switches (only the ones set).
let specSwitchNames = [
    "OSCILLA_SPEC_WIDE", "OSCILLA_SPEC_DRAFTER", "OSCILLA_SPEC_MIN_MATCH", "OSCILLA_SPEC_WIDE_RUNNER", "OSCILLA_SPEC_R32",
    "OSCILLA_SPEC_R64", "OSCILLA_SPEC_CHUNK_MS", "OSCILLA_VERIFY_WEIGHT_TILES", "OSCILLA_VERIFY_ROWS_GRID",
    "OSCILLA_VERIFY_ROW_TILES", "OSCILLA_KV",
]

/// EXP-0058: maps the SpecDecoder switch flags onto the environment variables SpecDecoder.init reads (NativeMode.swift
/// builds the decoder with the process environment; it is claimed by another experiment, so the flags go this way).
/// Runs before any engine exists. A flag that contradicts the same variable already set is a usage error.
func applySpecSwitchFlags(_ o: Options) {
    let env = ProcessInfo.processInfo.environment
    func put(_ name: String, _ value: String?, same: (String, String) -> Bool = { $0 == $1 }) {
        guard let value else { return }
        if let cur = env[name], !cur.isEmpty, !same(cur, value) {
            FileHandle.standardError.write(Data("BaselineBench: \(name)=\(cur) contradicts the flag value \(value)\n".utf8))
            usage()
        }
        setenv(name, value, 1)
    }
    put("OSCILLA_SPEC_DRAFTER", o.specDrafter)
    put("OSCILLA_SPEC_MIN_MATCH", o.specMinMatch.map { String($0) }, same: { Int($0) == Int($1) })
    put("OSCILLA_SPEC_WIDE_RUNNER", o.specWideRunner)
    put("OSCILLA_SPEC_R32", o.specR32.map { String($0) }, same: { Int($0) == Int($1) })
    put("OSCILLA_SPEC_R64", o.specR64.map { String($0) }, same: { Int($0) == Int($1) })
    put("OSCILLA_SPEC_CHUNK_MS", o.specChunkMs.map { String($0) }, same: { Double($0) == Double($1) })
    // OSCILLA_SPEC_WIDE (EXP-0051) overrides --spec-width inside SpecDecoder; an explicit width > 16 must agree with it.
    if o.specWidth > 16, let w = env["OSCILLA_SPEC_WIDE"], !w.isEmpty, Int(w) != o.specWidth {
        FileHandle.standardError.write(Data("BaselineBench: OSCILLA_SPEC_WIDE=\(w) contradicts --spec-width \(o.specWidth)\n".utf8))
        usage()
    }
}
applySpecSwitchFlags(opts)

let chunking: PrefillParameters.Chunking
switch opts.chunking {
case "balanced": chunking = .balanced
case "remainder": chunking = .remainder
case "unchunked": chunking = .unchunked
default: usage()
}
let wiredLimit: Int?
switch opts.wired {
case "none": wiredLimit = nil
case "recommended": wiredLimit = Int(GPU.deviceInfo().maxRecommendedWorkingSetSize)
default: wiredLimit = Int(opts.wired) ?? { usage() }()
}

let prompt = try promptTokens(opts)


/// Runner-owned copy of the upstream decode loop, so one thing can be changed at a time.
/// Mirrors third_party/mlx-swift-lm @ 1ca761b, Libraries/MLXLMCommon/Evaluate.swift:
///   init/prepare  :1237-1256 (sampler/processor/prefill) and :1280-1323 (`prepare`)
///   convertToToken:1360-1385 (processor nil, no log-probabilities -> `sampler.sample`)
///   step          :1397-1410 (`withPreparedCache` + `nextTokenLogits`; plan is .disabled so
///                            commitProcessedTokens / kvCachePlan.apply are no-ops and omitted)
///   next          :1412-1448 (autoreleasepool, asyncEval roots, clearCache % 256, `.item`)
/// The only intended deviation is `cacheEval == false`, which evaluates the token alone
/// (Python mlx-lm 0.32.2 generate.py:472 roots) instead of token + every cache state array.
struct CustomTokenLoop {
    let model: any LanguageModel
    let cache: [KVCache]
    let sampler: LogitSampler
    let cacheEval: Bool
    let maxTokens: Int
    var state: LMOutput.State? = nil
    var y: LMInput.Text
    var tokenCount = 0

    init(
        input: LMInput, model: any LanguageModel, cache: [KVCache], sampler: LogitSampler,
        prefill: PrefillParameters, maxTokens: Int, cacheEval: Bool
    ) throws {
        self.model = model
        self.cache = cache
        self.sampler = sampler
        self.cacheEval = cacheEval
        self.maxTokens = maxTokens
        self.y = input.text
        switch try model.prepare(input, cache: cache, state: nil, prefill: prefill) {
        case .tokens(let tokens):
            y = tokens
            let token = step(previous: y)
            y = .init(tokens: token)
            asyncEval(token)
        case .logits(let result):
            state = result.state
            y = .init(tokens: convertToToken(logits: result.logits))
            asyncEval(y.tokens)
        }
    }

    func convertToToken(logits: MLXArray) -> MLXArray {
        sampler.sample(logits: logits[0..., -1, 0...])
    }

    /// Builds (does not evaluate) the next token; mutates the caches lazily.
    mutating func step(previous: LMInput.Text) -> MLXArray {
        let result = withPreparedCache(cache, lengths: previous.sequenceLengths) {
            model.nextTokenLogits(
                previous[text: .newAxis], cache: cache.isEmpty ? nil : cache, state: state)
        }
        self.state = result.state
        return convertToToken(logits: result.logits)
    }

    mutating func next() -> Int? {
        if tokenCount >= maxTokens { return nil }
        return autoreleasepool {
            let previousY = y
            let token = step(previous: previousY)
            y = .init(tokens: token)
            if cacheEval {
                asyncEval([token] + cache.flatMap { $0.state })
            } else {
                asyncEval(token)
            }
            if tokenCount % 256 == 0 {
                MLX.Memory.clearCache()
            }
            tokenCount += 1
            return previousY.tokens.item(Int.self)
        }
    }
}

/// Primitive census of a DOT graph from `exportToDot`: one count per primitive node line.
/// export_to_dot emits one line per array that has a primitive (DFS visits each array once).
/// Node ids are NOT unique: every call of a compiled function shares one primitive object, so
/// all 28 compiled-silu nodes print the same id. Counting lines, not ids, avoids undercounting.
func primitiveCounts(dot: String) -> [String: Int] {
    var counts: [String: Int] = [:]
    for line in dot.split(separator: "\n") where line.contains("shape=rectangle") {
        guard let a = line.range(of: "label =\""),
            let b = line[a.upperBound...].firstIndex(of: "\"")
        else { continue }
        counts[String(line[a.upperBound ..< b]), default: 0] += 1
    }
    return counts
}

/// Address of the first byte of an evaluated, contiguous array's buffer (forces evaluation).
func bufferAddress(_ a: MLXArray) -> UInt {
    let d = a.asData(access: .noCopyIfContiguous).data
    return d.withUnsafeBytes { UInt(bitPattern: $0.baseAddress) }
}

/// --dump-graph: prefill, decode 4 tokens, export the graph of the next decode step
/// (unevaluated), then decode 8 more pipelined tokens recording the layer-0 K/V buffer
/// addresses after each `.item` (reading the address forces the in-flight step to finish).
func dumpGraph(path: String, context: ModelContext, input: LMInput, cacheEval: Bool) throws {
    let cache = try context.model.newCache(parameters: nil)
    var loop = try CustomTokenLoop(
        input: input, model: context.model, cache: cache, sampler: ArgMaxSampler(),
        prefill: PrefillParameters(stepSize: opts.prefillStep, chunking: chunking),
        maxTokens: 1 << 30, cacheEval: cacheEval)
    var ids: [Int] = []
    for _ in 0 ..< 4 { ids.append(loop.next()!) }
    eval(loop.y.tokens)
    eval(cache.flatMap { $0.innerState() })
    let offsetBefore = cache[0].offset

    // One decode step as the loop builds it; the probe uses a copy so the loop state is untouched.
    var probe = loop
    let token = probe.step(previous: probe.y)
    let tokenDot = exportToDot([token])
    let rootsDot = exportToDot([token] + (cacheEval ? cache.flatMap { $0.state } : []))
    let tokenCounts = primitiveCounts(dot: tokenDot)
    let rootsCounts = primitiveCounts(dot: rootsDot)
    try tokenDot.write(toFile: path + ".token.dot", atomically: true, encoding: .utf8)
    // The probe appended to the caches lazily; evaluate nothing from it and rebuild the caches
    // instead of continuing on a mutated cache.
    _ = token

    let cache2 = try context.model.newCache(parameters: nil)
    var loop2 = try CustomTokenLoop(
        input: input, model: context.model, cache: cache2, sampler: ArgMaxSampler(),
        prefill: PrefillParameters(stepSize: opts.prefillStep, chunking: chunking),
        maxTokens: 1 << 30, cacheEval: cacheEval)
    var steps: [[String: Any]] = []
    for _ in 0 ..< 12 {
        let t = loop2.next()!
        let st = cache2[0].innerState()
        steps.append([
            "token": t, "offset": cache2[0].offset,
            "k_capacity": st[0].dim(2),
            "k_addr": String(bufferAddress(st[0]), radix: 16),
            "v_addr": String(bufferAddress(st[1]), radix: 16),
        ])
    }
    let total = { (c: [String: Int]) in c.values.reduce(0, +) }
    let out: [String: Any] = [
        "variant": variant,
        "loop": "custom", "cache_eval": cacheEval ? "on" : "off",
        "prompt_len": prompt.count, "cache_offset_at_probe": offsetBefore,
        "first_tokens": ids,
        "step_graph_token_root": ["total": total(tokenCounts), "by_primitive": tokenCounts],
        "step_graph_eval_roots": [
            "roots": 1 + (cacheEval ? cache.flatMap { $0.state }.count : 0),
            "total": total(rootsCounts), "by_primitive": rootsCounts,
        ],
        "layer0_kv_buffers_after_each_item": steps,
        "note":
            "addresses are read after .item, which waits for the in-flight step; a constant address within one capacity block is consistent with in-place SliceUpdate (allocator reuse not excluded)",
    ]
    let data = try JSONSerialization.data(
        withJSONObject: out, options: [.sortedKeys, .prettyPrinted])
    try data.write(to: URL(fileURLWithPath: path))
}

// MARK: - T-0008 public generate() path

/// Thread-safe record of (token id, monotonic ns) taken inside the generation worker.
final class TokenRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var ids: [Int] = []
    private var stamps: [UInt64] = []
    init(capacity: Int) {
        ids.reserveCapacity(capacity)
        stamps.reserveCapacity(capacity)
    }
    func record(_ id: Int) {
        let t = now()
        lock.lock()
        ids.append(id)
        stamps.append(t)
        lock.unlock()
    }
    func reset() {
        lock.lock()
        ids.removeAll(keepingCapacity: true)
        stamps.removeAll(keepingCapacity: true)
        lock.unlock()
    }
    func snapshot() -> (ids: [Int], stamps: [UInt64]) {
        lock.lock()
        defer { lock.unlock() }
        return (ids, stamps)
    }
}

/// Wraps the upstream detokenizer the public path creates per sequence
/// (TokenStreamDecoder.swift:97 and :144) and records each id as it is appended (:132).
/// Generation (Evaluate.swift:3599) carries text only, so this is the only public hook that
/// sees token ids on the generate() path. Cost: one lock + two appends per token.
struct RecordingDetokenizer: StreamingDetokenizer {
    var inner: any StreamingDetokenizer
    let recorder: TokenRecorder
    mutating func append(token: Int) {
        recorder.record(token)
        inner.append(token: token)
    }
    mutating func next() -> String? { inner.next() }
    mutating func finish() -> String? { inner.finish() }
}

/// Delegates everything to the real tokenizer except: makeStreamingDetokenizer (records ids)
/// and, with --eos off, eosToken = nil so Tokenizer.eosTokenId (Tokenizer.swift:41) is nil and
/// buildStopTokenIds (Evaluate.swift:2102) cannot add it.
struct BenchTokenizer: MLXLMCommon.Tokenizer {
    let base: any MLXLMCommon.Tokenizer
    let recorder: TokenRecorder
    let hideEOS: Bool
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        base.encode(text: text, addSpecialTokens: addSpecialTokens)
    }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        base.decode(tokenIds: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }
    func convertTokenToId(_ token: String) -> Int? { base.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { base.convertIdToToken(id) }
    func makeStreamingDetokenizer() -> any StreamingDetokenizer {
        RecordingDetokenizer(inner: base.makeStreamingDetokenizer(), recorder: recorder)
    }
    var bosToken: String? { base.bosToken }
    var eosToken: String? { hideEOS ? nil : base.eosToken }
    var unknownToken: String? { base.unknownToken }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        try base.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: additionalContext)
    }
}

func sha256Hex(_ s: String) -> String {
    SHA256.hash(data: Data(s.utf8)).map { String(format: "%02x", $0) }.joined()
}

func runGenerateTrial(
    context loaded: ModelContext, input: LMInput, loadS: Double
) async throws -> [String: Any] {
    let recorder = TokenRecorder(capacity: opts.genLen)
    let realEOS = loaded.tokenizer.eosTokenId
    var context = loaded
    let configBefore = [
        "eos_token_ids": Array(context.configuration.eosTokenIds).sorted(),
        "extra_eos_tokens": Array(context.configuration.extraEOSTokens).sorted(),
        "stop_strings": Array(context.configuration.effectiveStopStrings).sorted(),
        "tokenizer_eos_id": realEOS.map { $0 as Any } ?? NSNull(),
        "unknown_token_id": context.tokenizer.unknownTokenId.map { $0 as Any } ?? NSNull(),
        "tool_call_format": context.configuration.toolCallFormat.map { "\($0)" as Any } ?? NSNull(),
        "reasoning_config": context.configuration.reasoningConfig.map { "\($0)" as Any }
            ?? NSNull(),
    ] as [String: Any]
    if opts.eos == "off" {
        // Every stop-token source read by buildStopTokenIds (Evaluate.swift:2102-2117) plus the
        // decoded stop-string filter (ModelConfiguration.effectiveStopStrings, :121).
        context.configuration.eosTokenIds = []
        context.configuration.extraEOSTokens = []
        context.configuration.stopStrings = []
    }
    context.tokenizer = BenchTokenizer(
        base: loaded.tokenizer, recorder: recorder, hideEOS: opts.eos == "off")

    var params = GenerateParameters(maxTokens: opts.genLen, temperature: 0)
    params.prefill = PrefillParameters(stepSize: opts.prefillStep, chunking: chunking)
    if let s = opts.kvScheme, !kvIsStock(s) { params.kvScheme = s }  // EXP-0026

    var text = ""
    var reasoning = ""
    var eventStamps: [UInt64] = []
    var firstEvent: UInt64? = nil
    var toolCalls = 0
    var rejectedToolCalls = 0
    var info: GenerateCompletionInfo? = nil

    // ttft_s: from the generate() call until the consumer receives the first text event.
    let tStart = now()
    let stream = try MLXLMCommon.generate(
        input: input, cache: nil, parameters: params, context: context)
    for await event in stream {
        let t = now()
        switch event {
        case .chunk(let s):
            text += s
            eventStamps.append(t)
            if firstEvent == nil { firstEvent = t }
        case .reasoning(let s):
            reasoning += s
            eventStamps.append(t)
            if firstEvent == nil { firstEvent = t }
        case .toolCall:
            toolCalls += 1
            eventStamps.append(t)
            if firstEvent == nil { firstEvent = t }
        case .rejectedToolCall:
            rejectedToolCalls += 1
            eventStamps.append(t)
            if firstEvent == nil { firstEvent = t }
        case .info(let i):
            info = i
        default:
            break
        }
    }
    let tEnd = now()

    let (ids, stamps) = recorder.snapshot()
    let produced = info?.generationTokenCount ?? -1
    let idsComplete = ids.count == produced && produced == opts.genLen
    let msFrom = { (ts: [UInt64]) in ts.map { Double($0 &- tStart) / 1e6 } }
    var out: [String: Any] = [
        "runtime": "mlx-swift-lm",
        "api": "generate",
        "variant": variant,
        "mlx_swift_lm_commit": mlxSwiftLMCommit,
        "mlx_swift_version": mlxSwiftVersion,
        "mlx_swift_revision": mlxSwiftRevision,
        "model_dir": opts.modelDir,
        "prompt_len": prompt.count,
        "prompt_source": opts.promptIdsFile ?? "default:(i*7919+13)%20000+1000",
        "gen_len": opts.genLen,
        "prefill_step": opts.prefillStep,
        "prefill_chunking": opts.chunking,
        "wired_limit_bytes": wiredLimit.map { $0 as Any } ?? NSNull(),
        "sampler": "GenerateParameters(temperature: 0)",
        "eos_ignored": opts.eos == "off",
        "stop_config_loaded": configBefore,
        "tokenizer": "swift-transformers AutoTokenizer via #huggingFaceTokenizerLoader",
        "load_s": loadS,
        "generated_tokens": produced,
        "recorded_token_ids": ids.count,
        "ids_complete": idsComplete,
        "stop_reason": info.map { "\($0.stopReason)" as Any } ?? NSNull(),
        "tool_calls": toolCalls,
        "rejected_tool_calls": rejectedToolCalls,
        // Consumer side: after the AsyncStream hop. Text events can lag tokens (the detokenizer
        // holds partial UTF-8, the stop/tool filters buffer), so counts differ from tokens.
        "ttft_event_s": firstEvent.map { secs(tStart, $0) as Any } ?? NSNull(),
        "event_times_ms": msFrom(eventStamps),
        "stream_end_s": secs(tStart, tEnd),
        // Worker side: stamped when the detokenizer receives the id, right after iterator.next()
        // (.item()) and the stop-token check, so it is the closest match to iterator-mode stamps.
        // ttft_s has the iterator-mode definition (first id on the CPU) so the harness maps it as is.
        "ttft_s": stamps.first.map { secs(tStart, $0) as Any } ?? NSNull(),
        "token_times_ms": msFrom(stamps),
        "prefill_tps": stamps.first.map { Double(prompt.count) / secs(tStart, $0) as Any }
            ?? NSNull(),
        "decode_tps": stamps.count > 1
            ? Double(stamps.count - 1) / secs(stamps[0], stamps[stamps.count - 1]) as Any
            : NSNull(),
        // Upstream's own numbers (Evaluate.swift:3338-3352, :3509): generationTime runs from the
        // first token to after onGenerationEnd, tokensPerSecond = count / that (not count - 1).
        "upstream_decode_tps": info.map { $0.tokensPerSecond as Any } ?? NSNull(),
        "upstream_prompt_time_s": info.map { $0.promptTime as Any } ?? NSNull(),
        "upstream_generation_time_s": info.map { $0.generateTime as Any } ?? NSNull(),
        "text_sha256": sha256Hex(text),
        "reasoning_sha256": sha256Hex(reasoning),
        "text_chars": text.count,
        "peak_mem_bytes": Memory.peakMemory,
        "active_mem_bytes_end": Memory.activeMemory,
        "cache_mem_bytes_end": Memory.cacheMemory,
    ]
    out["token_ids"] = idsComplete ? ids : NSNull()
    if produced != opts.genLen {
        out["error"] =
            "generate() produced \(produced) tokens, wanted \(opts.genLen) (stop_reason above); "
            + "pick a prompt that does not stop early"
    } else if !idsComplete {
        out["error"] =
            "recorded \(ids.count) ids for \(produced) tokens (reasoning delimiters bypass the "
            + "detokenizer, TokenStreamDecoder.swift:127-131); compare text_sha256 instead"
    }
    return out
}

func runTrial() async throws -> [String: Any] {
    if opts.api == "probe" || opts.api == "spec" {  // spec: EXP-0029, a {"type": "spec"} trial (SpecCore.swift)
        return try await runMacProbe()  // ProbeMac.swift; loads the model only for probes that need it
    }
    // load_s: from the load call until all weights are evaluated.
    let tLoad0 = now()
    // generate mode needs real detokenization: swift-transformers AutoTokenizer from the model
    // directory (offline; MLXHuggingFace/Macros.swift:65, expansion HuggingFaceIntegrationMacros.swift:132-152).
    let tokenizerLoader: any TokenizerLoader =
        opts.api != "iterator" && opts.api != "native" && !(opts.api == "kvdump" && opts.kvDumpOpts["--kv-chat"] == nil)
        ? #huggingFaceTokenizerLoader() : NoOpTokenizerLoader()
    let context = try await LLMModelFactory.shared.load(
        from: URL(fileURLWithPath: opts.modelDir), using: tokenizerLoader)
    eval(context.model)
    let tLoad1 = now()

    if opts.api == "chat-replay" || opts.api == "oscilla-replay" {
        return try await runChatReplay(context: context, loadS: secs(tLoad0, tLoad1))
    }
    if opts.api == "prefill" {
        return try runPrefillTrial(context: context, prompt: prompt, loadS: secs(tLoad0, tLoad1))
    }
    if opts.api == "kvdump" {
        return try await runKVDump(context: context, prompt: prompt, loadS: secs(tLoad0, tLoad1))
    }
    if opts.api == "native" {  // EXP-0031 (NativeMode.swift)
        return try runNativeTrial(context: context, prompt: prompt, loadS: secs(tLoad0, tLoad1), loadEnd: tLoad1)
    }
    if opts.api == "iterator", let scheme = opts.kvScheme {
        // EXP-0026: explicit scheme (incl. "stock") -> upstream TokenIterator(parameters:), instrumented.
        var r = try kvSchemeIteratorTrial(
            model: context.model, prompt: prompt, genLen: opts.genLen, prefillStep: opts.prefillStep,
            chunking: chunking, scheme: scheme)
        r["variant"] = variant
        r["loop"] = "upstream"
        r["cache_eval"] = "on"
        r["stream"] = "default"
        r["mlx_swift_lm_commit"] = mlxSwiftLMCommit
        r["mlx_swift_version"] = mlxSwiftVersion
        r["mlx_swift_revision"] = mlxSwiftRevision
        r["model_dir"] = opts.modelDir
        r["prompt_source"] = opts.promptIdsFile ?? "default:(i*7919+13)%20000+1000"
        r["prefill_chunking"] = opts.chunking
        r["wired_limit_bytes"] = wiredLimit.map { $0 as Any } ?? NSNull()
        r["load_s"] = secs(tLoad0, tLoad1)
        return r
    }
    let input = LMInput(tokens: MLXArray(prompt))
    if opts.api == "generate" {
        var r = try await runGenerateTrial(context: context, input: input, loadS: secs(tLoad0, tLoad1))
        if let scheme = opts.kvScheme {
            // generate() owns its cache; the scheme in effect is read from a separate, untimed 2-token iterator
            // with the same parameters (same plan, same conversion), after the measured run.
            r["kv_scheme_requested"] = scheme
            let check = try kvSchemeIteratorTrial(
                model: context.model, prompt: prompt, genLen: 2, prefillStep: opts.prefillStep,
                chunking: chunking, scheme: scheme)
            r["kv_scheme_in_effect"] = check["kv_scheme_in_effect"]
            r["kv_cache_end"] = check["kv_cache_end"]
            r["kv_scheme_readback_source"] = "separate untimed 2-token TokenIterator(parameters:) after the run"
        }
        return r
    }
    if let path = opts.dumpGraph {
        try dumpGraph(path: path, context: context, input: input, cacheEval: opts.cacheEval == "on")
        return ["variant": variant, "dump_graph": path]
    }
    let params = GenerateParameters(maxTokens: opts.genLen, temperature: 0)
    var stamps: [UInt64] = []
    var ids: [Int] = []
    stamps.reserveCapacity(opts.genLen)
    ids.reserveCapacity(opts.genLen)
    var prefillTime: Double = .nan

    // EXP-0033 --warm-requests N: N untimed identical requests first (upstream iterator path only, checked in parse).
    var coldFirst: UInt64? = nil
    for _ in 0 ..< opts.warmRequests {
        var w = try TokenIterator(
            input: input, model: context.model, cache: nil, processor: nil, sampler: params.sampler(),
            prefill: PrefillParameters(stepSize: opts.prefillStep, chunking: chunking), maxTokens: opts.genLen)
        while let _ = w.next() { if coldFirst == nil { coldFirst = now() } }
    }

    // ttft_s: from iterator construction until the first token id is on the CPU.
    let tStart = now()
    func generate() throws {
        let prefill = PrefillParameters(stepSize: opts.prefillStep, chunking: chunking)
        if opts.loop == "upstream" {
            var iterator = try TokenIterator(
                input: input, model: context.model, cache: nil, processor: nil,
                sampler: params.sampler(), prefill: prefill, maxTokens: opts.genLen)
            prefillTime = iterator.promptPrefillTime
            // next() returns Int via .item(): each value is materialized when returned. EOS is ignored.
            while let tok = iterator.next() {
                ids.append(tok)
                stamps.append(now())
            }
        } else {
            var loop = try CustomTokenLoop(
                input: input, model: context.model,
                cache: try context.model.newCache(parameters: nil),
                sampler: params.sampler(), prefill: prefill, maxTokens: opts.genLen,
                cacheEval: opts.cacheEval == "on")
            while let tok = loop.next() {
                ids.append(tok)
                stamps.append(now())
            }
        }
    }
    if opts.stream == "dedicated" {
        try Stream.withNewDefaultStream(device: .gpu) { try generate() }
    } else {
        try generate()
    }
    precondition(ids.count == opts.genLen, "iterator stopped early")

    let ttft = secs(tStart, stamps[0])
    let decodeSpan = secs(stamps[0], stamps[stamps.count - 1])
    return [
        "runtime": "mlx-swift-lm",
        "api": "iterator",
        "variant": variant,
        "loop": opts.loop,
        "cache_eval": opts.cacheEval,
        "stream": opts.stream,
        "mlx_swift_lm_commit": mlxSwiftLMCommit,
        "mlx_swift_version": mlxSwiftVersion,
        "mlx_swift_revision": mlxSwiftRevision,
        "model_dir": opts.modelDir,
        "prompt_len": prompt.count,
        "prompt_source": opts.promptIdsFile ?? "default:(i*7919+13)%20000+1000",
        "gen_len": opts.genLen,
        "prefill_step": opts.prefillStep,
        "prefill_chunking": opts.chunking,
        "wired_limit_bytes": wiredLimit.map { $0 as Any } ?? NSNull(),
        "sampler": "ArgMaxSampler",
        "eos_ignored": true,
        "load_s": secs(tLoad0, tLoad1),
        "ttft_s": ttft,
        "warm_requests": opts.warmRequests,
        "ttft_cold_s": secs(tLoad1, coldFirst ?? stamps[0]),
        "ttft_cold_definition": "end of model load -> first token id of the process's first request",
        "iterator_prompt_prefill_time_s": prefillTime.isNaN ? NSNull() : prefillTime as Any,
        "prefill_tps": Double(prompt.count) / ttft,
        "decode_tps": opts.genLen > 1 ? Double(opts.genLen - 1) / decodeSpan : NSNull(),
        "peak_mem_bytes": Memory.peakMemory,
        "active_mem_bytes_end": Memory.activeMemory,
        "cache_mem_bytes_end": Memory.cacheMemory,
        "phys_footprint_peak_bytes": physFootprintBytes().map { $0.peak as Any } ?? NSNull(),  // EXP-0033: process lifetime peak
        "phys_footprint_end_bytes": physFootprintBytes().map { $0.now as Any } ?? NSNull(),
        "token_times_ms": stamps.map { Double($0 &- tStart) / 1e6 },
        "token_ids": ids,
    ]
}

var result: [String: Any]
if let wiredLimit {
    result = try await Memory.withWiredLimit(wiredLimit) { try await runTrial() }
} else {
    result = try await runTrial()
}
if opts.api == "native" {  // EXP-0058: the switches this native run decoded under (flags already applied)
    let env = ProcessInfo.processInfo.environment
    result["spec_switches"] = Dictionary(uniqueKeysWithValues: specSwitchNames.compactMap { n in env[n].map { (n, $0) } })
}
if let bad = firstInvalidJSONPath(jsonSafe(result)) {
    FileHandle.standardError.write(Data("result: invalid value at \(bad)\n".utf8))
    exit(4)
}
let data = try JSONSerialization.data(withJSONObject: jsonSafe(result), options: [.sortedKeys])
print(String(decoding: data, as: UTF8.self))
if result["error"] != nil {
    FileHandle.standardError.write(Data("BaselineBench: \(result["error"]!)\n".utf8))
    exit(3)
}

// MARK: - EXP-0017 stage A: --api chat-replay (STAGED, NOT BUILT)
//
// Replays a fixture (bench/agent_workloads/W*.json, key "replay") turn by turn through the real
// ChatSession path at mlx-swift-lm 1ca761b. Assistant turns are FORCED: a LogitProcessor masks every
// logit except the next token of the fixture's `forced_text` (then <|im_end|>), so the session's own
// parser, ledger (ChatSession.swift:264-308), reuse policy (PromptCacheReusePolicy.swift:221-228),
// trim/rebuild application (ChatSession.swift:1600-1725) and template re-render all run unmodified.
// Fidelity cost: forced decoding still runs one model step per assistant token (decode time is real
// but irrelevant); a token-forcing processor adds one `where` per step. The prefill path is untouched.
//
// Per generation it logs: rendered prompt tokens (upstream .info: cached + prefilled), tokens reused
// (cachedPromptTokenCount, Evaluate.swift:3436), tokens re-prefilled (promptTokenCount), inferred policy
// decision, TTFT (call -> first token id on the worker), upstream promptTime, and the oracle minimum
// computed independently: the runner renders the same transcript with tokenizer.applyChatTemplate and
// takes the longest common prefix with its own mirror of the ledger (previous prompt + forced ids).
// `render_mismatch` flags any turn where the mirror's prompt length differs from upstream's total.
//
// Events (--event, repeatable, step index K is 0-based):
//   cancel@K      at step K stop consuming after --cancel-after tokens, synchronize(), then replay K.
//   relaunch@K    before step K replace the session with ChatSession(context, history: mirror) (cold app
//                 relaunch with a persisted transcript; no KV persisted -- upstream default).
//   snapshot@K    before step K time saveCache(to:) + loadPromptCacheSnapshot(url:) (bytes, seconds);
//                 the restored raw cache is NOT used for later turns (it has no transcript, see
//                 ChatSession.swift:2306-2312), only measured.
// Interleave (--transcript2 FILE --interleave separate|fork): alternate steps of two transcripts;
//   separate = two independent sessions; fork = session 2 = session1.fork(history: []) after step 0.

/// Forces a fixed token sequence. Value type, so ChatSession's per-generation factory and the
/// speculative copy() semantics (Evaluate.swift:66-69) hold.
struct ForcedTokenProcessor: LogitProcessor {
    let ids: [Int]
    var position = 0
    mutating func prompt(_ prompt: MLXArray) {}
    func process(logits: MLXArray) -> MLXArray {
        let id = position < ids.count ? ids[position] : ids[ids.count - 1]
        let vocab = logits.dim(-1)
        let keep = MLXArray(Int32(0) ..< Int32(vocab)) .== MLXArray(Int32(id))
        return MLX.where(keep, logits, MLXArray(-Float.infinity).asType(logits.dtype))
    }
    mutating func didSample(token: MLXArray) { position += 1 }
}

/// JSON (Foundation) -> the Sendable dictionaries the tokenizer's template API takes.
func sendableJSON(_ x: Any) -> any Sendable {
    switch x {
    case let d as [String: Any]: return d.mapValues { sendableJSON($0) } as [String: any Sendable]
    case let a as [Any]: return a.map { sendableJSON($0) } as [any Sendable]
    case let s as String: return s
    case let n as NSNumber:
        return CFGetTypeID(n) == CFBooleanGetTypeID() ? n.boolValue as any Sendable : n.doubleValue == n.doubleValue.rounded() ? n.intValue as any Sendable : n.doubleValue as any Sendable
    default: return ""
    }
}

/// Fixture message dict -> Chat.Message (user / tool / assistant-with-calls; no reasoning, which
/// is package-level upstream -- fixtures never rewrite history containing reasoning).
func chatMessage(_ m: [String: Any]) -> Chat.Message {
    let content = m["content"] as? String ?? ""
    switch m["role"] as? String {
    case "user": return .user(content)
    case "system": return .system(content)
    case "tool": return .tool(content, name: m["name"] as? String)
    default:
        let calls = (m["tool_calls"] as? [[String: Any]])?.compactMap { c -> ToolCall? in
            guard let f = c["function"] as? [String: Any], let name = f["name"] as? String else { return nil }
            let args = (f["arguments"] as? [String: Any] ?? [:]).mapValues { sendableJSON($0) }
            return ToolCall(function: .init(name: name, arguments: args))
        }
        return .assistant(content, toolCalls: (calls?.isEmpty ?? true) ? nil : calls)
    }
}

func longestCommonPrefix(_ a: [Int], _ b: [Int]) -> Int {
    var n = 0
    while n < a.count && n < b.count && a[n] == b[n] { n += 1 }
    return n
}

struct ReplayEvents {
    var cancel = Set<Int>(), relaunch = Set<Int>(), snapshot = Set<Int>(), terminate = Set<Int>()
    var restore = Set<Int>()  // EXP-0019 stage 3: relaunch restoring a saved prompt cache (upstream API)
    init(_ specs: [String]) {
        for s in specs {
            let p = s.split(separator: "@")
            guard p.count == 2, let k = Int(p[1]) else { usage() }
            switch p[0] {
            case "cancel": cancel.insert(k)
            case "relaunch": relaunch.insert(k)
            case "snapshot": snapshot.insert(k)
            case "restore": restore.insert(k)
            case "terminate": terminate.insert(k)  // consumer stops iterating (stream dropped), no Task cancel
            default: usage()
            }
        }
    }
}

/// The session under test: upstream ChatSession (chat-replay) or OscillaSession (oscilla-replay).
enum ReplayArm {
    case chat(ChatSession)
    case oscilla(OscillaSession)
}

/// One replayed conversation: its session, its fixture and its mirror of what upstream renders.
final class ReplayLane {
    let name: String
    let steps: [[String: Any]]
    let enableThinking: Bool
    var arm: ReplayArm
    var mirror: [[String: Any]] = []  // fixture-format messages, system excluded
    var mirrorLedger: [Int] = []
    var next = 0
    var rawRestored = false  // session built from a raw prompt-cache snapshot (no transcript)
    init(name: String, fixture: [String: Any], arm: ReplayArm) {
        self.name = name
        self.steps = fixture["replay"] as? [[String: Any]] ?? []
        self.enableThinking = fixture["enable_thinking"] as? Bool ?? true
        self.arm = arm
    }
}

func loadFixture(_ path: String) throws -> [String: Any] {
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    guard let w = try JSONSerialization.jsonObject(with: data) as? [String: Any] else { usage() }
    return w
}


/// R7: the session's ledger must equal prompt + recorded ids and every layer offset must equal it.
func oscillaSelfCheck(_ s: OscillaSession) async -> [String: Any] {
    let snap = await s.snapshotForTesting()
    return [
        "has_cache": snap.cache != nil,
        "ledger_tokens": snap.ledger.count,
        "layer_offsets_equal_ledger": !snap.layerOffsets.isEmpty
            && snap.layerOffsets.allSatisfy { $0 == snap.ledger.count },
        "ledger_equals_prompt_plus_recorded": snap.ledger == snap.lastPrompt + snap.lastRecorded,
        "last_prompt_tokens": snap.lastPrompt.count,
        "last_recorded_tokens": snap.lastRecorded.count,
        "build_trace_length_equals_ledger": traceLengthMatches(snap),
    ]
}

func traceLengthMatches(_ snap: OscillaSessionSnapshot) -> Any {
    guard let t = snap.buildTrace else { return NSNull() }
    let length: Int = t.last.map { e in e[0] + (e.count == 3 ? e[2] : e[1]) } ?? 0
    return length == snap.ledger.count
}

func sha256OfLogits(_ x: MLXArray) -> String {
    let bytes = x.asType(.float32).asData(access: .copy).data
    return SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
}

/// Max |logit difference|, KL(ref || other), per-position argmax of both, the reference's top-2
/// gap, flips classified as near-ties (gap <= tieEps, the promoted `tie_eps`) or not, and logits
/// hashes (R8a, N2).
func logitMetrics(ref: MLXArray, other: MLXArray, tieEps: Double) -> [String: Any] {
    let a = ref.asType(.float32)
    let b = other.asType(.float32)
    let la = logSoftmax(a, axis: -1)
    let lb = logSoftmax(b, axis: -1)
    let kl = (exp(la) * (la - lb)).sum(axis: -1)
    let maxAbs = MLX.abs(a - b).max().item(Float.self)
    let argA = a.argMax(axis: -1).reshaped(-1).asArray(Int32.self).map(Int.init)
    let argB = b.argMax(axis: -1).reshaped(-1).asArray(Int32.self).map(Int.init)
    let top2 = sorted(a, axis: -1)[0..., 0..., (-2)...].reshaped(-1, 2).asArray(Float.self)
    let gaps = stride(from: 0, to: top2.count, by: 2).map { Double(top2[$0 + 1] - top2[$0]) }
    var flips: [[String: Any]] = []
    for i in argA.indices where argA[i] != argB[i] {
        flips.append(["position": i, "ref_argmax": argA[i], "other_argmax": argB[i],
                      "ref_top2_gap": gaps[i], "near_tie": gaps[i] <= tieEps])
    }
    return [
        "max_abs_logit_diff": Double(maxAbs),
        "kl_mean": Double(kl.mean().item(Float.self)),
        "kl_max": Double(kl.max().item(Float.self)),
        "argmax_agreement": Double(argA.indices.filter { argA[$0] == argB[$0] }.count) / Double(max(1, argA.count)),
        "bit_identical": sha256OfLogits(a) == sha256OfLogits(b),
        "ref_sha256": sha256OfLogits(a),
        "other_sha256": sha256OfLogits(b),
        "ref_argmax": argA,
        "other_argmax": argB,
        "ref_top2_gap": gaps,
        "flips": flips,
        "tie_eps": tieEps,
        "flips_not_near_tie": flips.filter { ($0["near_tie"] as? Bool) == false }.count,
    ]
}

/// `tie_eps` from the promoted thresholds file (a top-level `tie_eps: <number>` line).
func readTieEps(_ path: String) -> Double {
    guard let text = try? String(contentsOfFile: path, encoding: .utf8) else {
        FileHandle.standardError.write(Data("cannot read \(path)\n".utf8))
        exit(2)
    }
    for line in text.split(separator: "\n") {
        let t = line.trimmingCharacters(in: .whitespaces)
        if t.hasPrefix("tie_eps:"),
            let v = Double(t.dropFirst("tie_eps:".count).split(separator: "#")[0]
                .trimmingCharacters(in: .whitespaces))
        {
            return v
        }
    }
    FileHandle.standardError.write(Data("no tie_eps in \(path)\n".utf8))
    exit(2)
}

// MARK: - T-0014 kv_reuse_check/1 emission

func runnerCommit() -> String {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/bin/git")
    p.arguments = ["-C", FileManager.default.currentDirectoryPath, "rev-parse", "HEAD"]
    let pipe = Pipe()
    p.standardOutput = pipe
    p.standardError = FileHandle.nullDevice
    guard (try? p.run()) != nil else { return "unknown" }
    p.waitUntilExit()
    return String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        .trimmingCharacters(in: .whitespacesAndNewlines)
}

func modelName(_ dir: String) -> String {
    dir.split(separator: "/").first { $0.hasPrefix("models--") }.map {
        String($0.dropFirst("models--".count))
    } ?? URL(fileURLWithPath: dir).lastPathComponent
}

/// Per position, over the full vocabulary, in float32: max |a - b|, KL(softmax(b) || softmax(a)) in
/// nats, top-1 of each side and b's top-1 minus top-2 logit.
func kvPositions(a: MLXArray, b: MLXArray) -> [[String: Any]] {
    let fa = a.asType(.float32).reshaped(-1, a.dim(-1))
    let fb = b.asType(.float32).reshaped(-1, b.dim(-1))
    let maxAbs = MLX.abs(fa - fb).max(axis: -1).asArray(Float.self)
    let la = logSoftmax(fa, axis: -1)
    let lb = logSoftmax(fb, axis: -1)
    let kl = (exp(lb) * (lb - la)).sum(axis: -1).asArray(Float.self)
    let aTop = fa.argMax(axis: -1).asArray(Int32.self)
    let bTop = fb.argMax(axis: -1).asArray(Int32.self)
    let top2 = sorted(fb, axis: -1)[0..., (-2)...].asArray(Float.self)
    return (0 ..< maxAbs.count).map { i in
        [
            "pos": i, "max_abs": Double(maxAbs[i]), "kl_b_a": Double(kl[i]),
            "b_top1": Int(bTop[i]), "a_top1": Int(aTop[i]),
            "b_gap": Double(top2[2 * i + 1] - top2[2 * i]),
        ]
    }
}

/// Replaces Optionals hidden in `Any` (nil -> NSNull, some -> value) so JSONSerialization accepts them.
func jsonSafe(_ x: Any) -> Any {
    let m = Mirror(reflecting: x)
    if m.displayStyle == .optional {
        guard let child = m.children.first else { return NSNull() }
        return jsonSafe(child.value)
    }
    if let d = x as? [String: Any] { return d.mapValues(jsonSafe) }
    if let a = x as? [Any] { return a.map(jsonSafe) }
    return x
}

/// Path of the first value JSONSerialization would reject (diagnostic).
func firstInvalidJSONPath(_ x: Any, _ path: String = "$") -> String? {
    if let d = x as? [String: Any] {
        for (k, v) in d { if let p = firstInvalidJSONPath(v, path + "." + k) { return p } }
        return nil
    }
    if let a = x as? [Any] {
        for (i, v) in a.enumerated() { if let p = firstInvalidJSONPath(v, path + "[\(i)]") { return p } }
        return nil
    }
    return JSONSerialization.isValidJSONObject([x]) ? nil : "\(path): \(type(of: x))"
}

func writeJSON(_ obj: [String: Any], _ path: String) throws {
    let safe = jsonSafe(obj)
    if let bad = firstInvalidJSONPath(safe) {
        FileHandle.standardError.write(Data("writeJSON \(path): invalid value at \(bad)\n".utf8))
        exit(4)
    }
    let data = try JSONSerialization.data(withJSONObject: safe, options: [.sortedKeys])
    try data.write(to: URL(fileURLWithPath: path))
}

func dumpLogits(_ x: MLXArray, _ path: String) throws {
    let f = x.asType(.float32)
    try f.asData(access: .copy).data.write(to: URL(fileURLWithPath: path + ".f32"))
    try writeJSON(["shape": f.shape, "dtype": "float32", "layout": "row-major [1, T, V]"], path + ".json")
}

// main.swift globals below the top-level run code are not yet initialized when that code runs, so
// this is a lazily initialized static.
enum KVRun { static let commit = runnerCommit() }

/// Writes one kv_reuse_check/1 file per arm for the check taken before `step`.
func emitKVReuseCheck(
    session: OscillaSession, model: any LanguageModel, step: Int, promptIds: [Int], forcedIds: [Int],
    observed: [String: Any]?
) async throws {
    let snap = await session.snapshotForTesting()
    guard let copy = snap.cache, let trace = snap.buildTrace else { return }
    let out = opts.kvCheckOut!
    try FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
    let lcp = longestCommonPrefix(promptIds, snap.ledger)
    let cont = Array((Array(promptIds[min(lcp, promptIds.count)...]) + forcedIds).prefix(opts.kvPositions))
    let event: [String: Any] = [
        "kind": opts.kvEventKind,
        "at_step": opts.kvEventAt.map { $0 as Any } ?? NSNull(),
        "after_tokens": opts.kvEventAfter.map { $0 as Any } ?? NSNull(),
        "delay_ms": opts.kvEventDelayMs.map { $0 as Any } ?? NSNull(),
        // what actually happened at the event step, from the session's own observation
        "observed": observed.map { $0 as Any } ?? NSNull(),
    ]
    let tag = opts.kvArm == "candidate" ? "\(opts.kvEventKind)@\(opts.kvEventAt ?? -1)" : "noevent"
    let noEventMeta: [String: Any] = ["kind": "none", "at_step": NSNull(), "after_tokens": NSNull(), "delay_ms": NSNull()]
    func base(arm: String) -> [String: Any] {
        let ev: [String: Any] = arm == "candidate" ? event : noEventMeta
        return [
            "schema": "kv_reuse_check/1", "workload": opts.kvWorkload, "model": modelName(opts.modelDir),
            "step": step, "arm": arm, "event": ev,
            "ledger_len": snap.ledger.count, "continuation_tokens": cont.count,
            "runner_commit": KVRun.commit, "mlx_swift_lm_commit": mlxSwiftLMCommit,
            "variant": variant, "prefill_step": 512,
        ]
    }
    func freeRun(_ aCache: [KVCache], _ aLogits: MLXArray, _ bCache: [KVCache], _ bLogits: MLXArray)
        -> Any
    {
        guard opts.kvFreeRun > 0 else { return NSNull() }
        let a = OscillaBenchReference.greedy(model: model, cache: aCache, lastLogits: aLogits, count: opts.kvFreeRun)
        let b = OscillaBenchReference.greedy(model: model, cache: bCache, lastLogits: bLogits, count: opts.kvFreeRun)
        let r: [String: Any] = [
            "after": "teacher-forced continuation",
            "a_tokens": a.tokens, "b_tokens": b.tokens,
            // reference's own top-1 minus top-2 at each of its free-run positions
            "b_gaps": b.gaps,
        ]
        return r
    }

    // candidate / control: a = the session's cache, b = fresh_prepare_512.
    let aLogits = OscillaBenchReference.teacherForced(model: model, cache: copy.cache, continuation: cont)
    let fresh = try OscillaBenchReference.freshPrepare(
        model: model, ledger: snap.ledger, continuation: cont, prefillStep: 512)
    var obj = base(arm: opts.kvArm)
    obj["a"] = ["kind": "session_incremental", "build_trace": trace, "build_trace_log": snap.buildTraceLog ?? [],
                "logit_sha256": sha256OfLogits(aLogits)]
    obj["b"] = ["kind": "fresh_prepare_512", "build_trace": fresh.buildTrace, "logit_sha256": sha256OfLogits(fresh.logits)]
    var noEvent: Any = NSNull()
    if opts.kvArm == "candidate", let dir = opts.kvControlDir {
        let path = "\(dir)/\(opts.kvWorkload)_control_noevent_step\(step).json"
        if let d = FileManager.default.contents(atPath: path),
            let c = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
            let a = c["a"] as? [String: Any]
        {
            noEvent = a["build_trace"] ?? NSNull()
        }
    }
    obj["noevent_build_trace"] = opts.kvArm == "candidate" ? noEvent : NSNull()
    obj["positions"] = kvPositions(a: aLogits, b: fresh.logits)
    obj["free_run"] = freeRun(copy.cache, aLogits, fresh.cache, fresh.logits)
    let stem = "\(out)/\(opts.kvWorkload)_\(opts.kvArm)_\(tag)_step\(step)"
    try writeJSON(obj, stem + ".json")
    if opts.kvDumpLogitsAt == step {
        try dumpLogits(aLogits, stem + "_a")
        try dumpLogits(fresh.logits, stem + "_b")
    }

    // yardstick: a = fixed_2048, b = fixed_512 (same ledger, same continuation).
    if opts.kvYardstick {
        let f512 = try OscillaBenchReference.fixedChunks(model: model, ledger: snap.ledger, continuation: cont, step: 512)
        let f2048 = try OscillaBenchReference.fixedChunks(model: model, ledger: snap.ledger, continuation: cont, step: 2048)
        var y = base(arm: "yardstick")
        y["a"] = ["kind": "fixed_2048", "build_trace": f2048.buildTrace, "logit_sha256": sha256OfLogits(f2048.logits)]
        y["b"] = ["kind": "fixed_512", "build_trace": f512.buildTrace, "logit_sha256": sha256OfLogits(f512.logits)]
        y["noevent_build_trace"] = NSNull()
        y["positions"] = kvPositions(a: f2048.logits, b: f512.logits)
        y["free_run"] = freeRun(f2048.cache, f2048.logits, f512.cache, f512.logits)
        try writeJSON(y, "\(out)/\(opts.kvWorkload)_yardstick_noevent_step\(step).json")
    }
}

/// Prefill `prefix` into a fresh cache in chunks of `step`, then return logits for `cont`.
func rebuildLogits(model: any LanguageModel, prefix: [Int], cont: [Int], step: Int) throws -> MLXArray {
    let cache = try model.newCache(parameters: nil)
    var i = 0
    while i < prefix.count {
        let chunk = prefix[i ..< min(i + step, prefix.count)].map { Int32($0) }
        _ = model(LMInput.Text(tokens: MLXArray(chunk).expandedDimensions(axis: 0)), cache: cache, state: nil)
        eval(cache.flatMap { $0.state })
        i += step
    }
    return teacherForced(model: model, cache: cache, cont: cont)
}

func teacherForced(model: any LanguageModel, cache: [KVCache], cont: [Int]) -> MLXArray {
    let out = model(
        LMInput.Text(tokens: MLXArray(cont.map { Int32($0) }).expandedDimensions(axis: 0)),
        cache: cache, state: nil)
    eval(out.logits)
    return out.logits
}

func runChatReplay(context loaded: ModelContext, loadS: Double) async throws -> [String: Any] {
    let oscilla = opts.api == "oscilla-replay"
    let recorder = TokenRecorder(capacity: 1 << 16)
    var context = loaded
    context.tokenizer = BenchTokenizer(base: loaded.tokenizer, recorder: recorder, hideEOS: false)
    let tokenizer = context.tokenizer
    let model = context.model
    guard let imEnd = tokenizer.convertTokenToId("<|im_end|>") else { usage() }
    var params = GenerateParameters(maxTokens: 4096, temperature: 0)
    params.prefill = PrefillParameters(stepSize: opts.prefillStep, chunking: chunking)
    let container = ModelContainer(context: context)
    let events = ReplayEvents(opts.events)

    func makeArm(_ think: Bool, history: [Chat.Message]? = nil) async throws -> ReplayArm {
        let extra: [String: any Sendable] = ["enable_thinking": think]
        if oscilla {
            let s = try! OscillaSession(container, parameters: params, additionalContext: extra)
            if opts.kvCheckSteps != nil { try await s.enableBuildTraceForTesting() }
            if let history { await s.replaceTranscript(history) }
            return .oscilla(s)
        }
        if let history {
            return .chat(ChatSession(context, history: history, generateParameters: params, additionalContext: extra))
        }
        return .chat(ChatSession(container, generateParameters: params, additionalContext: extra))
    }

    let fxA = try loadFixture(opts.transcript!)
    var lanes = [ReplayLane(name: "A", fixture: fxA, arm: try await makeArm(fxA["enable_thinking"] as? Bool ?? true))]
    if let t2 = opts.transcript2 {
        let fx = try loadFixture(t2)
        lanes.append(ReplayLane(name: "B", fixture: fx, arm: try await makeArm(fx["enable_thinking"] as? Bool ?? true)))
    }
    var rows: [[String: Any]] = []
    var forkPending = opts.interleave == "fork" && lanes.count == 2
    var logitCheck: [String: Any]? = nil
    var kvEventObserved: [String: Any]? = nil
    var freeRun: [String: Any]? = nil

    var globalStep = 0
    replayLoop: while lanes.contains(where: { $0.next < $0.steps.count }) {
        for lane in lanes where lane.next < lane.steps.count {
            let k = lane.next
            let step = lane.steps[k]
            var row: [String: Any] = ["lane": lane.name, "step": k, "global_step": globalStep]
            let system = step["system"] as? String ?? ""
            let toolsJSON = step["tools"] as? [[String: Any]]
            let tools: [ToolSpec]? = toolsJSON?.map { $0.mapValues { sendableJSON($0) } }

            // --- events before the step
            if events.snapshot.contains(k) {
                if case .chat(let session) = lane.arm {
                    let url = FileManager.default.temporaryDirectory
                        .appendingPathComponent("exp0017-\(lane.name)-\(k).safetensors")
                    let t0 = now()
                    try await session.saveCache(to: url)
                    let t1 = now()
                    let snap = try loadPromptCacheSnapshot(url: url)
                    eval(snap.cache.flatMap { $0.state })  // loads are lazy (KVCache.swift:2436)
                    let t2 = now()
                    let bytes = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int) ?? -1
                    row["snapshot"] = ["save_s": secs(t0, t1), "load_eval_s": secs(t1, t2), "bytes": bytes as Any]
                    try? FileManager.default.removeItem(at: url)
                } else {
                    row["snapshot"] = "unsupported (no persistence in B1)"
                }
            }
            if let rewrite = step["history_rewrite"] as? [[String: Any]] {
                // Compaction: replace history while keeping the cache.
                switch lane.arm {
                case .chat(let session): lane.arm = .chat(await session.fork(history: rewrite.map(chatMessage)))
                case .oscilla(let session): await session.replaceTranscript(rewrite.map(chatMessage))
                }
                lane.mirror = rewrite
                row["event_history_rewrite"] = rewrite.count
            }
            if events.relaunch.contains(k) {
                lane.arm = try await makeArm(lane.enableThinking, history: lane.mirror.map(chatMessage))
                lane.mirrorLedger = []
                row["event_relaunch"] = true
            }
            if events.restore.contains(k), case .chat(let old) = lane.arm {
                // Relaunch the way upstream documents restoring a cache (ChatSession.swift, "Initialize the
                // ChatSession with a pre-built KV cache" / promptCache init): saveCache(to:) before the
                // relaunch, loadPromptCacheSnapshot(url:) after, ChatSession(_:promptCache:...) with
                // instructions and tools nil (the cache already encodes them). The session then continues
                // by fragments (no transcript), so the oracle columns no longer describe this lane.
                let url = FileManager.default.temporaryDirectory
                    .appendingPathComponent("exp0019-restore-\(lane.name)-\(k)-\(ProcessInfo.processInfo.processIdentifier).safetensors")
                try await old.saveCache(to: url)
                let snap = try loadPromptCacheSnapshot(url: url)
                try? FileManager.default.removeItem(at: url)
                let extra: [String: any Sendable] = ["enable_thinking": lane.enableThinking]
                lane.arm = .chat(ChatSession(container, promptCache: snap, generateParameters: params, additionalContext: extra))
                lane.rawRestored = true
                row["event_restore"] = true
            }
            if forkPending && lane.name == "B" {
                if case .chat(let a) = lanes[0].arm {
                    lane.arm = .chat(await a.fork(history: []))
                    row["event_fork_from_A"] = true
                } else {
                    row["event_fork_from_A"] = "unsupported (no prefix store in B1)"
                }
                forkPending = false
            }
            switch lane.arm {
            case .chat(let session):
                if !lane.rawRestored {
                    session.instructions = system.isEmpty ? nil : system
                    session.tools = tools
                }
            case .oscilla(let session):
                await session.configure(instructions: system.isEmpty ? nil : system, tools: tools)
            }

            let send = step["send"] as? [[String: Any]] ?? []
            let forcedText = step["forced_text"] as? String ?? ""
            let forcedIds = tokenizer.encode(text: forcedText, addSpecialTokens: false) + [imEnd]

            // --- oracle: independent render + LCP against the runner's ledger mirror
            let sendJSON = send.map { $0.mapValues { sendableJSON($0) } }
            var rendered: [[String: any Sendable]] = []
            if !system.isEmpty { rendered.append(["role": "system", "content": system]) }
            rendered += lane.mirror.map { $0.mapValues { sendableJSON($0) } } + sendJSON
            let promptIds = try tokenizer.applyChatTemplate(
                messages: rendered, tools: tools, additionalContext: ["enable_thinking": lane.enableThinking])
            let lcp = longestCommonPrefix(promptIds, lane.mirrorLedger)
            row["oracle_prompt_tokens"] = promptIds.count
            row["oracle_lcp"] = lcp
            row["oracle_min_prefill"] = promptIds.count - lcp
            row["mirror_ledger_tokens"] = lane.mirrorLedger.count

            // --- T-0014: kv_reuse raw data before this step
            if oscilla, let steps = opts.kvCheckSteps, steps.contains(k), case .oscilla(let session) = lane.arm {
                try await emitKVReuseCheck(
                    session: session, model: model, step: k, promptIds: promptIds, forcedIds: forcedIds,
                    observed: kvEventObserved)
            }

            // --- correctness: incrementally built session cache vs from-scratch rebuilds
            if oscilla, opts.logitCheckAt == k, logitCheck == nil, case .oscilla(let session) = lane.arm {
                let snap = await session.snapshotForTesting()
                if let copy = snap.cache {
                    // Same token sequence two ways: the session's incrementally built cache (exactly
                    // `snap.ledger`) vs one-shot rebuilds of `snap.ledger`; then teacher-force the
                    // next fixture tokens (this step's prompt suffix + reply) on each.
                    let lcpOracle = longestCommonPrefix(promptIds, snap.ledger)
                    let cont = Array(
                        (Array(promptIds[min(lcpOracle, promptIds.count)...]) + forcedIds)
                            .prefix(opts.logitCheckTokens))
                    let cand = teacherForced(model: model, cache: copy.cache, cont: cont)
                    let r512 = try rebuildLogits(model: model, prefix: snap.ledger, cont: cont, step: 512)
                    let r2048 = try rebuildLogits(model: model, prefix: snap.ledger, cont: cont, step: 2048)
                    let lo = max(0, lcpOracle - 8)
                    let tieEps = readTieEps(opts.thresholdsFile!)
                    logitCheck = [
                        "step": k, "ledger_tokens": snap.ledger.count, "continuation_tokens": cont.count,
                        "oracle_prompt_lcp_with_ledger": lcpOracle,
                        "ledger_text_at_divergence": tokenizer.decode(
                            tokenIds: Array(snap.ledger[lo ..< min(lcpOracle + 12, snap.ledger.count)]),
                            skipSpecialTokens: false),
                        "oracle_text_at_divergence": tokenizer.decode(
                            tokenIds: Array(promptIds[lo ..< min(lcpOracle + 12, promptIds.count)]),
                            skipSpecialTokens: false),
                        "yardstick_rebuild512_vs_rebuild2048": logitMetrics(ref: r512, other: r2048, tieEps: tieEps),
                        "candidate_vs_rebuild512": logitMetrics(ref: r512, other: cand, tieEps: tieEps),
                        "candidate_vs_rebuild2048": logitMetrics(ref: r2048, other: cand, tieEps: tieEps),
                    ]
                    // Print every flip (stderr; stdout stays one JSON line).
                    for key in ["yardstick_rebuild512_vs_rebuild2048", "candidate_vs_rebuild512", "candidate_vs_rebuild2048"] {
                        let m = (logitCheck?[key] as? [String: Any]) ?? [:]
                        for f in (m["flips"] as? [[String: Any]]) ?? [] {
                            FileHandle.standardError.write(Data(
                                "logit_check \(key): flip at position \(f["position"]!) top2_gap \(f["ref_top2_gap"]!) near_tie(tie_eps=\(tieEps)) \(f["near_tie"]!)\n".utf8))
                        }
                    }
                } else {
                    logitCheck = ["step": k, "error": "session has no cache"]
                }
            }

            // --- the measured turn (optionally cancelled first)
            let isFreeRun = opts.freeRunAt == k
            func runTurn(cancelAfter: Int?, terminateAfter: Int? = nil) async throws -> [String: Any] {
                let forced = forcedIds
                var p = params
                p.maxTokens = isFreeRun ? opts.freeRunTokens : forced.count + 4
                let components =
                    isFreeRun
                    ? GenerationComponents()
                    : GenerationComponents(logitProcessorFactory: { ForcedTokenProcessor(ids: forced) })
                recorder.reset()
                var obsIndexBefore = 0
                if case .oscilla(let session) = lane.arm {
                    obsIndexBefore = await session.lastTurnObservationForTesting().turnIndex
                }
                // Consumer runs in its own Task so a cancel can land mid-generation even when
                // the stream emits nothing yet (tool-call text is buffered until complete).
                final class Box: @unchecked Sendable {
                    var cached: Int?
                    var prefilled: Int?
                    var promptTime: Double?
                    var rebuilt: Bool?
                    var cancelledStats: Bool?
                    var firstEvent: UInt64?
                    var done = false
                }
                let box = Box()
                let tStart = now()
                let consumer: Task<Void, Error>
                switch lane.arm {
                case .chat(let session):
                    session.components = components
                    session.generateParameters.maxTokens = p.maxTokens
                    let stream = session.streamDetails(to: send.map(chatMessage))
                    consumer = Task {
                        defer { box.done = true }
                        for try await g in stream {
                            if let n = terminateAfter, recorder.snapshot().ids.count >= n { break }
                            switch g {
                            case .info(let i):
                                box.cached = i.cachedPromptTokenCount
                                box.prefilled = i.promptTokenCount
                                box.promptTime = i.promptTime
                            default: if box.firstEvent == nil { box.firstEvent = now() }
                            }
                        }
                    }
                case .oscilla(let session):
                    try await session.configureGeneration(parameters: p, components: components)
                    let stream = session.respond(to: send.map(chatMessage))
                    consumer = Task {
                        defer { box.done = true }
                        for try await e in stream {
                            if let n = terminateAfter, recorder.snapshot().ids.count >= n { break }
                            switch e {
                            case .stats(let st):
                                box.cached = st.reusedTokens
                                box.prefilled = st.prefilledTokens
                                box.rebuilt = st.rebuildReason != nil
                                box.cancelledStats = st.cancelled
                            case .completionInfo(let i): box.promptTime = i.promptTime
                            default: if box.firstEvent == nil { box.firstEvent = now() }
                            }
                        }
                    }
                }
                if let c = cancelAfter {
                    if let ms = opts.cancelDelayMs {
                        try await Task.sleep(nanoseconds: UInt64(ms) * 1_000_000)
                    } else {
                        while !box.done && recorder.snapshot().ids.count < c {
                            try await Task.sleep(nanoseconds: 200_000)
                        }
                    }
                    consumer.cancel()
                }
                _ = await consumer.result
                if cancelAfter != nil || terminateAfter != nil {
                    switch lane.arm {
                    case .chat(let session): await session.synchronize()
                    case .oscilla(let session): await session.synchronize()
                    }
                }
                let tEnd = now()
                let (ids, stamps) = recorder.snapshot()
                var selfCheck: Any = NSNull()
                var lastStats: Any = NSNull()
                var observed: Any = NSNull()
                if case .oscilla(let session) = lane.arm {
                    let o = await session.lastTurnObservationForTesting()
                    let started = o.turnIndex > obsIndexBefore
                    observed = [
                        "turn_started": started,
                        "prefilled_tokens": started ? o.prefilledTokens : 0,
                        "suffix_tokens": started && o.planned ? o.suffixTokens as Any : NSNull(),
                        "generated_tokens": started ? o.generatedTokens : 0,
                        "cancelled": started && o.cancelled,
                        "parser_rejected": started && o.parserRejectedToolCall,
                        "ledger_len_before": started ? o.ledgerLenBefore as Any : NSNull(),
                        "ledger_len_after": o.ledgerLenAfter,
                        "cache_offset_after": o.cacheOffsetAfter.map { $0 as Any } ?? NSNull(),
                    ] as [String: Any]
                    selfCheck = await oscillaSelfCheck(session)
                    if let st = await session.lastStats {
                        lastStats = [
                            "cancelled": st.cancelled, "prompt_tokens": st.promptTokens,
                            "reused_tokens": st.reusedTokens, "prefilled_tokens": st.prefilledTokens,
                            "generated_tokens": st.generatedTokens,
                        ] as [String: Any]
                    }
                }
                return [
                    "oscilla_self_check": selfCheck,
                    "oscilla_last_stats": lastStats,
                    "observed": observed,
                    "oscilla_turn_cancelled": box.cancelledStats.map { $0 as Any } ?? NSNull(),
                    "ttft_s": stamps.first.map { secs(tStart, $0) as Any } ?? NSNull(),
                    "ttft_event_s": box.firstEvent.map { secs(tStart, $0) as Any } ?? NSNull(),
                    "turn_s": secs(tStart, tEnd),
                    "cached_prompt_tokens": box.cached.map { $0 as Any } ?? NSNull(),
                    "prefilled_tokens": box.prefilled.map { $0 as Any } ?? NSNull(),
                    "upstream_prompt_time_s": box.promptTime.map { $0 as Any } ?? NSNull(),
                    "oscilla_rebuilt": box.rebuilt.map { $0 as Any } ?? NSNull(),
                    "generated_ids": ids.count,
                    "recorded_ids": isFreeRun ? ids : NSNull(),
                    "forced_ids_match": isFreeRun
                        ? NSNull() : Array(ids.prefix(forced.count)) == Array(forced.prefix(ids.count)),
                ]
            }
            if events.cancel.contains(k) {
                row["cancelled_attempt"] = try await runTurn(cancelAfter: opts.cancelAfter)
            }
            if events.terminate.contains(k) {
                row["terminated_attempt"] = try await runTurn(cancelAfter: nil, terminateAfter: opts.cancelAfter)
            }
            let m = try await runTurn(cancelAfter: nil)
            row.merge(m) { $1 }
            if opts.kvEventAt == k, oscilla {
                switch opts.kvEventKind {
                case "rejected_tool_call":
                    let o = (m["observed"] as? [String: Any]) ?? [:]
                    kvEventObserved = [
                        "parser_rejected": o["parser_rejected"] ?? NSNull(),
                        "ledger_len_before": o["ledger_len_before"] ?? NSNull(),
                        "ledger_len_after": o["ledger_len_after"] ?? NSNull(),
                    ]
                case "cancel_midstream", "cancel_prefill", "cancel_before_start":
                    let a = (row["cancelled_attempt"] as? [String: Any])?["observed"] as? [String: Any]
                    kvEventObserved = a.map { o in
                        [
                            "turn_started": o["turn_started"] ?? NSNull(),
                            "prefilled_tokens": o["prefilled_tokens"] ?? NSNull(),
                            "suffix_tokens": o["suffix_tokens"] ?? NSNull(),
                            "generated_tokens": o["generated_tokens"] ?? NSNull(),
                            "ledger_len_after": o["ledger_len_after"] ?? NSNull(),
                            "cache_offset_after": o["cache_offset_after"] ?? NSNull(),
                        ] as [String: Any]
                    }
                case "stream_dropped":
                    let a = (row["terminated_attempt"] as? [String: Any])?["observed"] as? [String: Any]
                    kvEventObserved = a
                default:
                    break
                }
            }
            let cached = m["cached_prompt_tokens"] as? Int ?? -1
            let prefilled = m["prefilled_tokens"] as? Int ?? -1
            let total = cached + prefilled
            row["prompt_tokens"] = total
            row["render_mismatch"] = total != promptIds.count
            // Decision inferred from public counters (ChatSession's enum is internal).
            let previousLedger = lane.mirrorLedger.count
            row["decision_inferred"] =
                cached == 0 ? (previousLedger == 0 ? "prefillAll" : "rebuild")
                : cached == previousLedger ? "appendSuffix"
                : cached < previousLedger ? "trimOrRestore" : "unknown"
            row["wasted_prefill_tokens"] = prefilled - (promptIds.count - lcp)
            rows.append(row)
            if isFreeRun {
                freeRun = ["step": k, "tokens": m["recorded_ids"] ?? NSNull()]
                break replayLoop
            }

            // --- advance mirrors exactly as the upstream ledger does (prompt + processed gen ids;
            // the final <|im_end|> is not counted)
            lane.mirrorLedger = promptIds + Array(forcedIds.dropLast())
            lane.mirror += send
            if let a = step["assistant"] as? [String: Any] { lane.mirror.append(a) }
            lane.next += 1
            globalStep += 1
        }
    }
    let wasted = rows.compactMap { $0["wasted_prefill_tokens"] as? Int }.reduce(0, +)
    let prefilled = rows.compactMap { $0["prefilled_tokens"] as? Int }.reduce(0, +)
    let oracle = rows.compactMap { $0["oracle_min_prefill"] as? Int }.reduce(0, +)
    return [
        "runtime": oscilla ? "oscilla-session" : "mlx-swift-lm", "api": opts.api, "variant": variant,
        "mlx_swift_lm_commit": mlxSwiftLMCommit, "mlx_swift_version": mlxSwiftVersion,
        "mlx_swift_revision": mlxSwiftRevision, "model_dir": opts.modelDir,
        "transcript": opts.transcript!, "transcript2": opts.transcript2.map { $0 as Any } ?? NSNull(),
        "interleave": opts.interleave, "events": opts.events,
        "prefill_step": opts.prefillStep, "prefill_chunking": opts.chunking,
        "wired_limit_bytes": wiredLimit.map { $0 as Any } ?? NSNull(),
        "load_s": loadS,
        "sum_prefilled_tokens": prefilled, "sum_oracle_min_prefill": oracle,
        "sum_wasted_prefill_tokens": wasted,
        "render_mismatches": rows.filter { $0["render_mismatch"] as? Bool == true }.count,
        "turns": rows,
        "free_run": freeRun ?? NSNull(),
        "logit_check": logitCheck ?? NSNull(),
        "peak_mem_bytes": Memory.peakMemory,
    ]
}
