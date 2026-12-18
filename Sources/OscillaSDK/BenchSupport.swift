// Benchmark/test support (SPI only, T-0014). Not part of the public API.
//
// TracingModel wraps an LLMModel so every forward call that extends a cache is recorded as
// (cache offset before, tokens fed). It conforms to LLMModel itself, so upstream's default
// `LLMModel.prepare` (MLXLLM/LLMModel.swift:25-64) runs unchanged with `self` = the wrapper and its chunk
// forwards are observed; every forward is delegated to the wrapped model with the same inputs, so the
// arithmetic is the same (checked in the runner by comparing logit hashes with tracing on and off).
// Only models that use the default LLMModel.prepare are traced faithfully (Qwen3 does); a model that
// overrides prepare would be traced through the default instead, so tracing is refused for non-LLMModel
// models and documented for overrides.
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import OscillaRuntime

/// Thread-safe list of forward calls (written from the generation task, read by the actor).
final class ForwardRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var calls: [(Int, Int)] = []
    func record(offsetBefore: Int, tokensFed: Int) {
        lock.withLock { calls.append((offsetBefore, tokensFed)) }
    }
    func drain() -> [(Int, Int)] {
        lock.withLock {
            defer { calls = [] }
            return calls
        }
    }
}

final class TracingModel: Module, LLMModel {
    let inner: any LanguageModel
    let recorder: ForwardRecorder

    init(_ inner: any LanguageModel, recorder: ForwardRecorder) {
        self.inner = inner
        self.recorder = recorder
        super.init()
    }

    private func note(_ tokens: MLXArray, _ cache: [KVCache]?) {
        recorder.record(offsetBefore: cache?.first?.offset ?? 0, tokensFed: tokens.dim(-1))
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        note(inputs, cache)
        return inner(inputs, cache: cache)
    }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        note(input.tokens, cache)
        return inner(input, cache: cache, state: state)
    }

    func nextTokenLogits(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        note(input.tokens, cache)
        return inner.nextTokenLogits(input, cache: cache, state: state)
    }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try inner.newCache(parameters: parameters)
    }

    var loraLayers: [Module] { (inner as? LoRAModel)?.loraLayers ?? [] }
    var toolCallFormat: ToolCallFormat? { inner.toolCallFormat }
    var reasoningConfig: ReasoningConfig? { inner.reasoningConfig }
}

/// One reference build for the kv_reuse check: logits for `continuation` after building `ledger`
/// into a fresh cache, and the effective build trace of that cache.
@_spi(OscillaBench)
public struct OscillaRebuild: @unchecked Sendable {
    public let logits: MLXArray
    public let buildTrace: [[Int]]
    public let cache: [KVCache]
}

@_spi(OscillaBench)
public enum OscillaBenchReference {
    /// "fresh_prepare_512": what a fresh session produces for `ledger`: one cold prefill through
    /// upstream `model.prepare` (step `prefillStep`, balanced chunking), the remainder fed the way
    /// TokenIterator's first step feeds it (`nextTokenLogits`), then `continuation` teacher-forced.
    public static func freshPrepare(
        model: any LanguageModel, ledger: [Int], continuation: [Int], prefillStep: Int = 512
    ) throws -> OscillaRebuild {
        guard model is any LLMModel else {
            throw OscillaSessionError.unsupportedCacheType("tracing needs an LLMModel")
        }
        let recorder = ForwardRecorder()
        let traced = TracingModel(model, recorder: recorder)
        let cache = try model.newCache(parameters: nil)
        let input = LMInput(tokens: MLXArray(ledger.map { Int32($0) }))
        let prefill = PrefillParameters(stepSize: prefillStep, chunking: .balanced)
        switch try traced.prepare(input, cache: cache, state: nil, prefill: prefill) {
        case .tokens(let rest):
            if rest.tokens.size > 0 {
                let out = withPreparedCache(cache, lengths: rest.sequenceLengths) {
                    traced.nextTokenLogits(rest[text: .newAxis], cache: cache, state: nil)
                }
                eval(out.logits)
                eval(cache.flatMap { $0.state })
            }
        case .logits(let out):
            eval(out.logits)
        }
        var trace = BuildTrace()
        for (o, n) in recorder.drain() { trace.forward(offsetBefore: o, tokensFed: n) }
        let logits = teacherForced(model: model, cache: cache, continuation: continuation)
        return OscillaRebuild(logits: logits, buildTrace: trace.effectiveJSON, cache: cache)
    }

    /// "fixed_<step>": `ledger` fed in plain chunks of `step` through the model's forward (the yardstick
    /// arms), then `continuation` teacher-forced.
    public static func fixedChunks(
        model: any LanguageModel, ledger: [Int], continuation: [Int], step: Int
    ) throws -> OscillaRebuild {
        let cache = try model.newCache(parameters: nil)
        var trace = BuildTrace()
        var i = 0
        while i < ledger.count {
            let chunk = ledger[i ..< min(i + step, ledger.count)].map { Int32($0) }
            trace.forward(offsetBefore: i, tokensFed: chunk.count)
            _ = model(LMInput.Text(tokens: MLXArray(chunk).expandedDimensions(axis: 0)), cache: cache, state: nil)
            eval(cache.flatMap { $0.state })
            i += step
        }
        let logits = teacherForced(model: model, cache: cache, continuation: continuation)
        return OscillaRebuild(logits: logits, buildTrace: trace.effectiveJSON, cache: cache)
    }

    /// One forward of `continuation` on `cache`: logits [1, T, V] (the cache is extended).
    public static func teacherForced(model: any LanguageModel, cache: [KVCache], continuation: [Int])
        -> MLXArray
    {
        let out = model(
            LMInput.Text(tokens: MLXArray(continuation.map { Int32($0) }).expandedDimensions(axis: 0)),
            cache: cache, state: nil)
        eval(out.logits)
        return out.logits
    }

    /// Greedy continuation from a cache whose last fed position produced `lastLogits` [1, T, V].
    /// Returns the tokens and, at each step, the top-1 minus top-2 logit of the distribution the
    /// token was chosen from.
    public static func greedy(
        model: any LanguageModel, cache: [KVCache], lastLogits: MLXArray, count: Int
    ) -> (tokens: [Int], gaps: [Double]) {
        var tokens: [Int] = []
        var gaps: [Double] = []
        var logits = lastLogits[0..., -1, 0...].asType(.float32)
        for _ in 0 ..< count {
            let t = logits.argMax(axis: -1).item(Int.self)
            let top2 = sorted(logits, axis: -1)[0..., (-2)...].asArray(Float.self)
            tokens.append(t)
            gaps.append(Double(top2[1] - top2[0]))
            let out = model.nextTokenLogits(
                LMInput.Text(tokens: MLXArray([Int32(t)]).expandedDimensions(axis: 0)), cache: cache,
                state: nil)
            logits = out.logits[0..., -1, 0...].asType(.float32)
        }
        return (tokens, gaps)
    }
}
