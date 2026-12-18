// EXP-0031 CLI: native Metal Qwen3-0.6B-4bit forward, token ids in, token ids (and optionally logits) out.
//
// oscilla-native --input IN.json --out OUT.json [--logits OUT.f32] [--model DIR] [--max-context N]
//   IN.json:  {"prompt_ids": [int], "gen": int, "teacher_tokens": [int] (optional),
//              "prefill_cache": path (optional, round 2 "mlx-prefill" mode)}
//   Modes: without prefill_cache ("native-prompt" mode) the whole prompt is processed by native single-token steps
//   (round 1). With prefill_cache ("mlx-prefill" mode) the KV cache of the first n prompt positions, computed by stock
//   MLX, is copied once into the native cache (k.<l>/v.<l> bf16 [n, 8, 128]); remaining prompt tokens are native
//   steps. If n == len(prompt) the file must also hold `first_logits` (bf16 [vocab], MLX's logits for generated
//   position 0, from the same prefill call), which are used for position 0. The step on the last prompt token gives generated
//   position 0. Position i+1 is fed teacher_tokens[i] when given (teacher forcing), else the native argmax.
//   OUT.json: {"prompt_ids", "tokens" (fed-back ids, length gen), "argmax" (native argmax per position),
//              "max_context", "weights_no_copy"}
//   OUT.f32:  gen x vocab little-endian float32 logits (bf16 values widened exactly), row i = position i.
// Engines: --engine step (round 1: re-encode and wait every token) | plan (S3: static plan, GPU feed-back,
//   --inflight K steps in flight, one command buffer per step); --stop id,id stops at a generated id (plan engine).
// Deterministic: no sampling, no randomness; same input -> same output.
import Foundation
import OscillaCore

func fail(_ m: String) -> Never {
    FileHandle.standardError.write((m + "\n").data(using: .utf8)!)
    exit(2)
}

let args = Array(CommandLine.arguments.dropFirst())
@MainActor func opt(_ name: String) -> String? {
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    return args[i + 1]
}
guard let inPath = opt("--input"), let outPath = opt("--out") else {
    fail("usage: oscilla-native --input IN.json --out OUT.json [--logits OUT.f32] [--model DIR] [--max-context N]")
}
struct Input: Decodable {
    let prompt_ids: [Int]
    let gen: Int
    let teacher_tokens: [Int]?
    let prefill_cache: String?
    let verify_tokens: [Int]?
}
let input: Input
do { input = try JSONDecoder().decode(Input.self, from: Data(contentsOf: URL(fileURLWithPath: inPath))) } catch {
    fail("bad input: \(error)")
}
guard !input.prompt_ids.isEmpty, input.gen >= 1 else { fail("need a non-empty prompt and gen >= 1") }
if let t = input.teacher_tokens, t.count < input.gen { fail("teacher_tokens shorter than gen") }
guard let modelDir = opt("--model").map({ URL(fileURLWithPath: $0) }) ?? NativeQwen3.defaultModelDirectory() else {
    fail("model directory not found; pass --model")
}
let needed = input.prompt_ids.count + max(input.gen, input.verify_tokens?.count ?? 0)
let engine = opt("--engine") ?? "step"  // step: round-1 per-step encode + wait; plan: S3 static plan
guard engine == "step" || engine == "plan" else { fail("--engine step|plan") }
let inflight = opt("--inflight").flatMap(Int.init) ?? 1
let stopIds = Set((opt("--stop") ?? "").split(separator: ",").compactMap { Int($0) })
let maxContext = opt("--max-context").flatMap(Int.init) ?? ((needed + 255) / 256 * 256)
guard maxContext >= needed else { fail("max-context \(maxContext) < prompt + gen = \(needed)") }

do {
    let m = try NativeQwen3(modelDirectory: modelDir, maxContext: maxContext)
    let logitsPath = opt("--logits")
    var logitsHandle: FileHandle? = nil
    if let lp = logitsPath {
        FileManager.default.createFile(atPath: lp, contents: nil)
        logitsHandle = FileHandle(forWritingAtPath: lp)
    }
    func dumpLogits(_ given: [Float]? = nil) {
        guard let h = logitsHandle else { return }
        var l = given ?? m.logits()
        h.write(Data(bytes: &l, count: l.count * 4))
    }
    let P_ = input.prompt_ids
    var next: UInt32 = 0
    var prefillN = 0, handoffBytes = 0
    var firstLogits: [Float]? = nil
    var prefillFile: SafeTensorsFile? = nil
    if let pc = input.prefill_cache {
        let f = try SafeTensorsFile(url: URL(fileURLWithPath: pc), device: m.ctx.device, requireGPUAlignment: false)
        prefillFile = f
        handoffBytes = try m.loadPrefill(file: f)
        prefillN = m.position
        guard prefillN <= input.prompt_ids.count else { fail("prefill cache longer than the prompt") }
        if prefillN == input.prompt_ids.count {
            let fl = try f.floats("first_logits")
            firstLogits = fl
            var bi = 0
            for i in 1 ..< fl.count where fl[i] > fl[bi] { bi = i }  // ties -> lowest id
            next = UInt32(bi)
        }
    }
    _ = prefillFile
    if let vt = input.verify_tokens {
        // S5 verify mode: after the prompt (MLX handoff or native steps for the rest), ONE M-row forward of vt;
        // writes M logits rows to --logits and the row argmaxes / GPU accept result to OUT.json.
        for t in P_[prefillN...] where prefillN < P_.count { _ = try m.step(token: UInt32(t)) }
        let v = try VerifyRunner(model: m)
        let pos0 = m.position
        try v.forward(vt.map { UInt32($0) })
        if let h = logitsHandle {
            for r in 0 ..< vt.count {
                var row = v.logitsRow(r).map { bf16ToFloat($0) }
                h.write(Data(bytes: &row, count: row.count * 4))
            }
            try h.close()
        }
        let res = v.result.contents().bindMemory(to: UInt32.self, capacity: 2)
        let o: [String: Any] = ["mode": "verify", "verify_tokens": vt, "pos0": pos0, "row_argmax": v.argmaxRows(vt.count).map { Int($0) },
                                "accepted": Int(res[0]), "next": Int(res[1]), "dispatches": v.lastDispatchCount,
                                "metal_math": m.ctx.mathMode]
        try JSONSerialization.data(withJSONObject: o, options: [.sortedKeys]).write(to: URL(fileURLWithPath: outPath))
        exit(0)
    }
    var argmax: [Int] = []
    var tokens: [Int] = []
    let P = input.prompt_ids, G = input.gen, teacher = input.teacher_tokens
    var stats: [String: Any] = [:]
    if engine == "step" {
        for t in P[prefillN...] { next = try m.step(token: UInt32(t)) }
        argmax = [Int(next)]
        tokens = [teacher?[0] ?? Int(next)]
        dumpLogits(firstLogits)
        for i in 1 ..< G {
            next = try m.step(token: UInt32(tokens[i - 1]))
            argmax.append(Int(next))
            tokens.append(teacher.map { i < $0.count ? $0[i] : Int(next) } ?? Int(next))
            dumpLogits()
        }
    } else {
        // Static plan, K steps in flight; the GPU feeds each argmax (or the forced token) to the next step.
        let runner = try PlanRunner(model: m, inflight: inflight)
        let nPrompt = P.count - prefillN  // native prompt steps (0 when MLX prefilled the whole prompt)
        let first: UInt32
        let steps: Int
        let genOffset: Int  // generated position of step i is i - genOffset
        if nPrompt == 0 {
            argmax = [Int(next)]
            tokens = [teacher?[0] ?? Int(next)]
            dumpLogits(firstLogits)
            first = UInt32(tokens[0])
            steps = G - 1
            genOffset = -1
        } else {
            first = UInt32(P[prefillN])
            steps = nPrompt + G - 1
            genOffset = nPrompt - 1
        }
        argmax.reserveCapacity(G)
        tokens.reserveCapacity(G)
        var widen = [Float](repeating: 0, count: logitsHandle == nil ? 0 : m.config.vocab_size)
        let heapBefore = mstats().bytes_used
        let cbBefore = runner.commandBuffers
        try runner.run(
            first: first, steps: steps,
            forced: { i in
                let g = i - genOffset  // generated position produced by step i
                if g < 0 { return P[prefillN + i + 1] }
                return teacher.map { g < $0.count ? $0[g] : nil } ?? nil
            },
            onResult: { i, tok, lp in
                let g = i - genOffset
                if g >= 0 {
                    argmax.append(Int(tok))
                    tokens.append(teacher.map { g < $0.count ? $0[g] : Int(tok) } ?? Int(tok))
                    if let h = logitsHandle {
                        for j in 0 ..< widen.count { widen[j] = bf16ToFloat(lp[j]) }
                        widen.withUnsafeBytes { h.write(Data($0)) }
                    }
                    if stopIds.contains(Int(tok)) { return false }
                }
                return true
            })
        stats = [
            "engine": "plan", "inflight": inflight, "steps": steps,
            "dispatches_per_step_one_pass": runner.plan.dispatchesOnePass,
            "dispatches_per_step_two_pass": runner.plan.dispatchesTwoPass,
            "command_buffers": runner.commandBuffers - cbBefore,
            "heap_bytes_in_use_growth": Int(mstats().bytes_used) - Int(heapBefore),
            "impression_only_encode_share": runner.wallSeconds > 0 ? runner.encodeSeconds / runner.wallSeconds : 0,
        ]
    }
    try logitsHandle?.close()
    let out: [String: Any] = [
        "prompt_ids": input.prompt_ids, "tokens": tokens, "argmax": argmax, "max_context": maxContext,
        "weights_no_copy": m.weights.noCopy, "model_dir": modelDir.path,
        "mode": input.prefill_cache == nil ? "native-prompt" : "mlx-prefill", "prefill_positions": prefillN,
        "handoff_bytes": handoffBytes, "engine": engine, "compile_seconds_impression": m.ctx.compileSeconds,
        "plan_stats": stats,
    ]
    try JSONSerialization.data(withJSONObject: out, options: [.sortedKeys]).write(to: URL(fileURLWithPath: outPath))
} catch {
    fail("error: \(error)")
}
