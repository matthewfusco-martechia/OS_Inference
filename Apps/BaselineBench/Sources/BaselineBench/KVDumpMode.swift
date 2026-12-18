// EXP-0026: --api kvdump. Teacher-forced logits under a KV scheme, for the quality gate (Mac only).
// Output: PREFIX.f32 (float32, row-major [rows, vocab]) + PREFIX.json (shape, targets, positions, scheme read-back);
// the same .f32/.json pair main.swift's dumpLogits writes. Reader: tools/kvdump_read.py.
//
// Context mode (--prompt-ids-file F --context-len N --dump-last K):
//   cache = model.newCache(parameters: P(scheme)); model.prepare(ids[0..<N-K]) (upstream chunked prefill, step
//   --prefill-step); the prepare remainder is forwarded with nextTokenLogits (as TokenIterator.prepare's first step);
//   then maybeQuantizeKVCache(scheme) - upstream's public entry to the same plan.apply TokenIterator.step runs after
//   every step. Row 0 = logits of that remainder forward (predicts ids[N-K]). Then for j in N-K ..< N-1: one-token
//   nextTokenLogits(ids[j]), plan apply again, row = its logits (predicts ids[j+1]). K rows, targets ids[N-K..<N].
//   With a TurboQuant scheme, row 0 comes from the raw (uncompressed) prefill, rows 1.. from the compressed decode
//   kernel, exactly as in generation. The stock scheme ("stock"/"bf16") gives the reference from the same code.
// Chat mode (--kv-chat FIXTURE): a bench/agent_workloads replay fixture through upstream ChatSession with
//   generateParameters.kvScheme = scheme; each assistant turn is forced to the fixture's forced_text + <|im_end|>
//   by a logit processor that records the unmodified logits of the first --dump-per-turn steps of every turn
//   before masking. Rows predict the forced ids; turn boundaries are in the JSON.
import CryptoKit
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

final class LogitRows: @unchecked Sendable {
    private let lock = NSLock()
    private(set) var rows: [MLXArray] = []
    var turnStart: [Int] = []
    func add(_ a: MLXArray) { lock.lock(); rows.append(a); lock.unlock() }
    var count: Int { lock.lock(); defer { lock.unlock() }; return rows.count }
}

struct RecordingForcedProcessor: LogitProcessor {
    let ids: [Int]
    let limit: Int
    let sink: LogitRows
    var position = 0
    mutating func prompt(_ prompt: MLXArray) {}
    func process(logits: MLXArray) -> MLXArray {
        if position < limit && position < ids.count {
            let row = logits.reshaped(-1).asType(.float32)
            eval(row)  // now: a lazy row would keep this step's whole graph alive
            sink.add(row)
        }
        let id = position < ids.count ? ids[position] : ids[ids.count - 1]
        let keep = MLXArray(Int32(0) ..< Int32(logits.dim(-1))) .== MLXArray(Int32(id))
        return MLX.where(keep, logits, MLXArray(-Float.infinity).asType(logits.dtype))
    }
    mutating func didSample(token: MLXArray) { position += 1 }
}

/// Depth-limited reflection search for the first [KVCache] inside an object graph (read-only).
func kvFindCache(_ x: Any, depth: Int = 6) -> [KVCache]? {
    if let c = x as? [KVCache], !c.isEmpty { return c }
    guard depth > 0 else { return nil }
    for child in Mirror(reflecting: x).children {
        if let c = kvFindCache(child.value, depth: depth - 1) { return c }
    }
    return nil
}

func writeLogitRows(_ rows: [MLXArray], prefix: String, meta: [String: Any]) throws -> [String: Any] {
    let m = stacked(rows, axis: 0).asType(.float32)
    eval(m)
    let data = m.asData(access: .copy).data
    try data.write(to: URL(fileURLWithPath: prefix + ".f32"))
    var j = meta
    j["shape"] = m.shape
    j["dtype"] = "float32"
    j["layout"] = "row-major [rows, vocab]; row r = logits that predict targets[r]"
    j["f32_sha256"] = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    try writeJSON(j, prefix + ".json")
    return j
}

func runKVDump(context: ModelContext, prompt: [Int32], loadS: Double) async throws -> [String: Any] {
    let scheme = opts.kvScheme!
    let o = opts.kvDumpOpts
    let prefix = o["--dump-out"]!
    var base: [String: Any] = [
        "runtime": "mlx-swift-lm", "api": "kvdump", "variant": variant, "mlx_swift_lm_commit": mlxSwiftLMCommit,
        "mlx_swift_version": mlxSwiftVersion, "model_dir": opts.modelDir, "kv_scheme_requested": scheme,
        "prefill_step": opts.prefillStep, "prefill_chunking": opts.chunking, "load_s": loadS, "dump_prefix": prefix,
    ]
    if let fixture = o["--kv-chat"] {
        let perTurn = Int(o["--dump-per-turn"] ?? "64") ?? { usage() }()
        var r = try await kvDumpChat(context: context, fixture: fixture, scheme: scheme, perTurn: perTurn, prefix: prefix)
        for (k, v) in base { r[k] = v }
        return r
    }
    guard let nS = o["--context-len"], let n = Int(nS), let kS = o["--dump-last"], let k = Int(kS), k >= 1, n > k + 1
    else { usage() }
    guard prompt.count >= n else { return ["error": "prompt source has \(prompt.count) ids, need \(n)"] }
    let ids = Array(prompt[0 ..< n])
    let model = context.model
    let params = try kvParameters(
        scheme: scheme, maxTokens: 1, prefill: PrefillParameters(stepSize: opts.prefillStep, chunking: chunking))
    var cache = try model.newCache(parameters: params)
    func applyPlan() { if !kvIsStock(scheme) { maybeQuantizeKVCache(cache: &cache, kvBits: nil, kvScheme: scheme) } }
    guard case .tokens(let rem) = try model.prepare(
        LMInput(tokens: MLXArray(Array(ids[0 ..< n - k]))), cache: cache, state: nil, prefill: params.prefill)
    else { return ["error": "prepare returned logits; unsupported model"] }
    var rows: [MLXArray] = []
    let l0 = model.nextTokenLogits(LMInput.Text(tokens: rem.tokens.reshaped(1, -1)), cache: cache, state: nil).logits
    rows.append(l0[0, -1].asType(.float32))
    eval(rows[0])
    applyPlan()
    let rbAfterPrefill = kvReadback(cache)
    var compressedAtRow: Any = NSNull()
    for j in (n - k) ..< (n - 1) {
        let l = model.nextTokenLogits(.init(tokens: MLXArray([ids[j]])[.newAxis]), cache: cache, state: nil).logits
        applyPlan()
        let row = l[0, -1].asType(.float32)
        eval(row)
        rows.append(row)
        if compressedAtRow is NSNull, cache.contains(where: { ($0 as? TurboQuantKVCache)?.isCompressed == true }) {
            compressedAtRow = rows.count - 1
        }
    }
    let rbEnd = kvReadback(cache)
    var meta = base
    meta["mode"] = "context"
    meta["prompt_source"] = opts.promptIdsFile ?? "default:(i*7919+13)%20000+1000"
    meta["context_len"] = n
    meta["dump_last"] = k
    meta["fed_ids_sha256"] = probeSHA256Ints(ids.map(Int.init))
    meta["targets"] = ids[(n - k)...].map(Int.init)
    meta["positions"] = Array((n - k - 1) ..< (n - 1))
    meta["row0_source"] = "prefill remainder forward (raw cache)"
    meta["kv_compressed_at_row"] = compressedAtRow
    meta["kv_cache_after_prefill"] = rbAfterPrefill
    meta["kv_cache_end"] = rbEnd
    meta["kv_scheme_in_effect"] = kvSchemeInEffect(rbEnd)
    var r = try writeLogitRows(rows, prefix: prefix, meta: meta)
    if let t = o["--kv-trim-check"], let tn = Int(t), tn > 0 {
        r["trim_check"] = try kvTrimCheck(
            model: model, prompt: Array(ids[0 ..< n - k]), extra: Array(ids[(n - k) ..< n]), n: min(tn, k),
            scheme: scheme, prefillStep: opts.prefillStep)
    }
    try writeJSON(r, prefix + ".json")
    return r
}

func kvDumpChat(context: ModelContext, fixture: String, scheme: String, perTurn: Int, prefix: String) async throws
    -> [String: Any]
{
    let fx = try loadFixture(fixture)
    let tokenizer = context.tokenizer
    guard let imEnd = tokenizer.convertTokenToId("<|im_end|>") else { usage() }
    let think = fx["enable_thinking"] as? Bool ?? true
    var params = try kvParameters(
        scheme: scheme, maxTokens: 4096, prefill: PrefillParameters(stepSize: opts.prefillStep, chunking: chunking))
    params.temperature = 0
    let session = ChatSession(
        ModelContainer(context: context), generateParameters: params,
        additionalContext: ["enable_thinking": think])
    let sink = LogitRows()
    var targets: [Int] = []
    var turns: [[String: Any]] = []
    let steps = fx["replay"] as? [[String: Any]] ?? []
    for (k, step) in steps.enumerated() {
        let system = step["system"] as? String ?? ""
        let toolsJSON = step["tools"] as? [[String: Any]] ?? fx["tools"] as? [[String: Any]]
        session.instructions = system.isEmpty ? nil : system
        session.tools = toolsJSON?.map { $0.mapValues { sendableJSON($0) } }
        let forced = tokenizer.encode(text: step["forced_text"] as? String ?? "", addSpecialTokens: false) + [imEnd]
        let start = sink.count
        session.components = GenerationComponents(logitProcessorFactory: {
            RecordingForcedProcessor(ids: forced, limit: perTurn, sink: sink)
        })
        session.generateParameters.maxTokens = forced.count + 4
        var prompt: Int? = nil
        var cached: Int? = nil
        for try await g in session.streamDetails(to: (step["send"] as? [[String: Any]] ?? []).map(chatMessage)) {
            if case .info(let i) = g { prompt = i.promptTokenCount; cached = i.cachedPromptTokenCount }
        }
        let recorded = sink.count - start
        targets += Array(forced.prefix(recorded))
        turns.append([
            "step": k, "rows_start": start, "rows": recorded, "forced_tokens": forced.count,
            "prompt_tokens": prompt.map { $0 as Any } ?? NSNull(), "cached_prompt_tokens": cached.map { $0 as Any } ?? NSNull(),
            "forced_ids_sha256": probeSHA256Ints(forced),
        ])
    }
    let rb = kvFindCache(session).map(kvReadback)
    var meta: [String: Any] = [
        "mode": "chat", "fixture": fixture, "enable_thinking": think, "dump_per_turn": perTurn,
        "targets": targets, "turns": turns,
        "kv_cache_end": rb ?? ["error": "ChatSession cache not readable by reflection"],
        "kv_scheme_in_effect": rb.map(kvSchemeInEffect) ?? "not readable",
    ]
    meta["path"] = "ChatSession.streamDetails with forced replies (upstream session, cache reuse across turns)"
    return try writeLogitRows(sink.rows, prefix: prefix, meta: meta)
}
