// OscillaSession: a chat session that owns its KV cache and the exact token ledger (ADR 0003,
// EXP-0017 stage B increment 1, revision 1). Dense KVCacheSimple caches only; no KV quantization,
// no persistence, no prefix store, no template changes.
//
// Per turn: render the whole transcript with the model's processor (the same UserInputProcessor path
// ChatSession uses) -> longest common prefix with the ledger -> trim the cache to it -> prefill the
// suffix -> generate through the public generateTask (upstream detokenizer, reasoning and tool-call
// parsing) with a TokenIteratorProtocol wrapper that records every token the iterator returns.
// After the generation Task has finished, the cache offset is the truth the ledger is reconciled to.
//
// Ordering and cancellation (R3/R4): each `respond` call takes a ticket when it is called; turns run
// strictly in call order. A turn's settings (instructions, tools, generation parameters, template
// options) are snapshotted when the turn starts, so `configure` during a turn applies to the next one.
// Each turn has its own cancellation scope: terminating the stream it returned (or cancelling the
// task consuming it) cancels exactly that turn, whether it is queued or running. There is no
// session-wide cancel.
// Known limitation (ADR 0003): prefill runs synchronously on the session actor. Upstream checks
// cancellation between prefill chunks (PrefillParameters.swift:157), so a cancel during prefill takes
// effect at the next chunk boundary (default 512 tokens); the cache keeps the chunks already done and
// the ledger is set to exactly that prefix. Until then the actor (configure, snapshot) is blocked.
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import OscillaRuntime

/// Why a turn discarded the cache and prefilled the whole prompt.
public enum OscillaRebuildReason: Sendable, Equatable {
    /// The cache length did not match the token ledger (e.g. after an internal failure).
    case cacheLedgerMismatch
    /// The new prompt shares no prefix with what the cache holds.
    case noCommonPrefix
    /// The cache could not rewind far enough.
    case trimLimit
    /// A trim was applied short.
    case trimFailed
    case emptyPrompt
}

/// Per-turn accounting.
public struct OscillaTurnStats: Sendable, Equatable {
    /// Tokens of the rendered prompt.
    public var promptTokens: Int
    /// Prompt tokens served from the cache.
    public var reusedTokens: Int
    /// Prompt tokens prefilled this turn.
    public var prefilledTokens: Int
    /// Generated tokens that the cache now holds (includes the stop token when one was generated).
    public var generatedTokens: Int
    /// Set when the turn discarded the cache.
    public var rebuildReason: OscillaRebuildReason?
    /// The turn was cancelled (its stream was terminated) after it started.
    public var cancelled: Bool
    /// Seconds spent in prefill (synchronous part of the iterator set-up).
    public var prefillSeconds: Double
    /// Seconds from the start of the turn to the first generated token, nil if none.
    public var timeToFirstTokenSeconds: Double?
}

/// Streamed output of one turn.
public enum OscillaEvent: Sendable {
    case text(String)
    case reasoning(String)
    case toolCall(ToolCall)
    case rejectedToolCall(RejectedToolCall)
    /// Upstream completion info (timings; its prompt count is the prefilled suffix only).
    case completionInfo(GenerateCompletionInfo)
    /// Last event of every turn that started, including cancelled ones.
    case stats(OscillaTurnStats)
}

public enum OscillaSessionError: LocalizedError, Sendable, Equatable {
    case emptyPrompt
    /// A generation parameter that makes upstream build anything other than a plain full-precision
    /// `KVCacheSimple` (KV quantization or compression, a bounded window). Upstream would replace or
    /// bound the cache layers inside the iterator, which this session does not hold. The associated
    /// value names the refused parameter: `kvBits`, `kvScheme`, `kvCache` or `maxKVSize`.
    case unsupportedCacheParameter(String)
    /// The model's cache has a layer type this session cannot trim exactly (hybrid, recurrent,
    /// rotating, quantized...). Only `KVCacheSimple` is supported.
    case unsupportedCacheType(String)

    public var errorDescription: String? {
        switch self {
        case .emptyPrompt: "The rendered prompt is empty."
        case .unsupportedCacheParameter(let name):
            "OscillaSession supports only a plain full-precision KV cache; GenerateParameters.\(name) is not supported yet."
        case .unsupportedCacheType(let t):
            "OscillaSession supports only KVCacheSimple caches; this model uses \(t)."
        }
    }
}

/// A chat session whose KV cache survives cancellation and rejected tool calls.
public actor OscillaSession {
    private let container: ModelContainer
    private var instructions: String?
    private var tools: [ToolSpec]?
    private var additionalContext: [String: any Sendable]?
    private var parameters: GenerateParameters
    private var components = GenerationComponents()

    private var transcript: [[String: any Sendable]] = []  // system message excluded
    private var cache: [KVCache]? = nil
    private var ledger = TokenLedger()
    private var lastPrompt: [Int] = []
    private var lastRecorded: [Int] = []

    private nonisolated let tickets = TicketDispenser()
    private nonisolated let gate = TurnGate()

    /// Stats of the turn in progress, kept current so a cancelled turn can still report them (N3).
    private var partialStats: OscillaTurnStats?

    /// What actually happened in the latest turn that started (T-0014, bench SPI only).
    private var observation = OscillaTurnObservation()
    private var turnsStarted = 0

    /// Build trace (T-0014, bench SPI only): nil recorder = tracing off (the default).
    private var forwardRecorder: ForwardRecorder?
    private var buildTrace = BuildTrace()

    /// Statistics of the most recent turn that started.
    public private(set) var lastStats: OscillaTurnStats?

    /// - Throws: ``OscillaSessionError/unsupportedCacheParameter(_:)`` when `parameters` asks for a
    ///   cache other than plain full-precision `KVCacheSimple`.
    public init(
        _ container: ModelContainer,
        instructions: String? = nil,
        tools: [ToolSpec]? = nil,
        parameters: GenerateParameters = .init(),
        additionalContext: [String: any Sendable]? = nil
    ) throws {
        try Self.checkCacheParameters(parameters)
        self.container = container
        self.instructions = instructions
        self.tools = tools
        self.parameters = parameters
        self.additionalContext = additionalContext
    }

    /// Change the system instructions and/or tools. Applies from the next turn that starts.
    public func configure(instructions: String?, tools: [ToolSpec]?) {
        self.instructions = instructions
        self.tools = tools
    }

    /// Generation parameters and components (e.g. a logit processor). Applies from the next turn
    /// that starts.
    /// - Throws: ``OscillaSessionError/unsupportedCacheParameter(_:)`` when `parameters` asks for a
    ///   cache other than plain full-precision `KVCacheSimple`.
    public func configureGeneration(
        parameters: GenerateParameters, components: GenerationComponents = .init()
    ) throws {
        try Self.checkCacheParameters(parameters)
        self.parameters = parameters
        self.components = components
    }

    /// Wait until every turn requested before this call has finished.
    public nonisolated func synchronize() async {
        await gate.waitUntilServed(upTo: tickets.issued)
    }

    /// Replace the transcript (e.g. compaction), in order with turns requested before it. The cache is
    /// kept; the next turn trims it to the longest common prefix with the new rendering.
    public nonisolated func replaceTranscript(_ messages: [Chat.Message]) async {
        let raw = messages.map { DefaultMessageGenerator().generate(message: $0) }
        let ticket = tickets.take()
        await gate.wait(for: ticket)
        await setTranscript(raw)
        await gate.finish(ticket)
    }

    private func setTranscript(_ raw: [[String: any Sendable]]) {
        transcript = raw
    }

    /// Append `messages` (user or tool results) and stream the reply.
    ///
    /// Turns run in call order. Terminating the returned stream, or cancelling the task that consumes
    /// it, cancels this turn only: a queued turn finishes with `CancellationError` without running; a
    /// running turn stops generating and ends with a `.stats` event marked cancelled. A cancelled turn
    /// leaves the transcript as it was; its KV state stays reusable.
    public nonisolated func respond(to messages: [Chat.Message])
        -> AsyncThrowingStream<OscillaEvent, Error>
    {
        let pending = messages.map { DefaultMessageGenerator().generate(message: $0) }
        let ticket = tickets.take()
        return AsyncThrowingStream { continuation in
            let task = Task {
                await self.gate.wait(for: ticket)
                if Task.isCancelled {
                    continuation.finish(throwing: CancellationError())
                } else {
                    await self.runTurn(pending, continuation)
                }
                await self.gate.finish(ticket)
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Convenience: one user message.
    public nonisolated func respond(to prompt: String) -> AsyncThrowingStream<OscillaEvent, Error> {
        respond(to: [.user(prompt)])
    }

    // MARK: - Turn

    /// Settings in force for one turn, read once when it starts.
    private struct TurnSettings {
        let instructions: String?
        let tools: [ToolSpec]?
        let additionalContext: [String: any Sendable]?
        let parameters: GenerateParameters
        let components: GenerationComponents
    }

    /// Refuses every parameter combination for which upstream builds anything but a plain
    /// full-precision `KVCacheSimple` (KVCachePlan.swift:565-615, Evaluate.swift:184-225):
    /// `kvCache` (typed configuration), `kvScheme` (overrides kvBits), `kvBits`, and `maxKVSize`
    /// (rotating window; a mid-session change would otherwise be ignored while the existing
    /// KVCacheSimple is reused). `kvGroupSize`/`quantizedKVStart` alone have no effect upstream.
    static func checkCacheParameters(_ p: GenerateParameters) throws {
        if p.kvCache != nil { throw OscillaSessionError.unsupportedCacheParameter("kvCache") }
        if p.kvScheme != nil { throw OscillaSessionError.unsupportedCacheParameter("kvScheme") }
        if p.kvBits != nil { throw OscillaSessionError.unsupportedCacheParameter("kvBits") }
        if p.maxKVSize != nil { throw OscillaSessionError.unsupportedCacheParameter("maxKVSize") }
    }

    private func runTurn(
        _ pending: [[String: any Sendable]],
        _ continuation: AsyncThrowingStream<OscillaEvent, Error>.Continuation
    ) async {
        let settings = TurnSettings(
            instructions: instructions, tools: tools, additionalContext: additionalContext,
            parameters: parameters, components: components)
        partialStats = OscillaTurnStats(
            promptTokens: 0, reusedTokens: 0, prefilledTokens: 0, generatedTokens: 0,
            rebuildReason: nil, cancelled: false, prefillSeconds: 0, timeToFirstTokenSeconds: nil)
        turnsStarted += 1
        observation = OscillaTurnObservation(turnIndex: turnsStarted, ledgerLenBefore: ledger.count)
        defer {
            partialStats = nil
            observation.ledgerLenAfter = ledger.count
            observation.cacheOffsetAfter = cache.flatMap { Self.alignedOffset($0) }
            observation.cancelled = lastStats?.cancelled ?? false
        }
        do {
            try Self.checkCacheParameters(settings.parameters)
            let stats = try await turn(pending, settings, continuation)
            lastStats = stats
            continuation.yield(.stats(stats))
            continuation.finish()
        } catch {
            // Every turn that started reports final stats, including one cancelled before or during
            // prefill (then generatedTokens == 0 and prefilledTokens counts the chunks kept).
            if error is CancellationError, var stats = partialStats {
                stats.cancelled = true
                lastStats = stats
                continuation.yield(.stats(stats))
            }
            continuation.finish(throwing: error)
        }
    }

    private func turn(
        _ pending: [[String: any Sendable]],
        _ s: TurnSettings,
        _ continuation: AsyncThrowingStream<OscillaEvent, Error>.Continuation
    ) async throws -> OscillaTurnStats {
        let tStart = DispatchTime.now().uptimeNanoseconds
        let generator = DefaultMessageGenerator()
        var rendered: [[String: any Sendable]] = []
        if let i = s.instructions { rendered.append(["role": "system", "content": i]) }
        rendered += transcript + pending

        let processor = await container.processor
        let tokenizer = await container.tokenizer
        let configuration = await container.configuration
        let model = await container.perform { context in UncheckedBox(context.model) }

        let prepared = try await processor.prepare(
            input: UserInput(messages: rendered, tools: s.tools, additionalContext: s.additionalContext))
        let prompt = prepared.text.tokens.flattened().asArray(Int.self)
        guard !prompt.isEmpty else { throw OscillaSessionError.emptyPrompt }
        partialStats?.promptTokens = prompt.count
        try Task.checkCancellation()

        // Plan against what the cache really holds.
        var cache = try self.cache ?? Self.newCache(model, s.parameters).value
        try Self.requireSupported(cache)
        let offset = Self.alignedOffset(cache)
        var plan = ledger.plan(
            prompt: prompt, cacheOffset: offset ?? -1,
            maxTrimCount: cache.map(\.maxTrimCount).min() ?? 0)
        if !plan.rebuild && plan.trimCount > 0 {
            let trimmed = trimPromptCache(cache, numTokens: plan.trimCount)
            if trimmed != plan.trimCount || Self.alignedOffset(cache) != plan.reusedTokens {
                plan = TurnPlan(
                    reusedTokens: 0, trimCount: 0, rebuild: true,
                    rebuildReason: .trimFailed(applied: trimmed, requested: plan.trimCount))
            }
        }
        if plan.rebuild {
            cache = try Self.newCache(model, s.parameters).value
            ledger.clear()
            buildTrace.reset()
        } else if plan.trimCount > 0 {
            buildTrace.trim(to: plan.reusedTokens)
        }
        ledger.applied(plan, prompt: prompt)
        observation.planned = true
        observation.promptTokens = prompt.count
        observation.reusedTokens = plan.reusedTokens
        observation.suffixTokens = prompt.count - plan.reusedTokens
        self.cache = cache

        // Prefill the suffix and generate.
        let suffix = prompt[plan.reusedTokens...].map { Int32($0) }
        let recorder = TokenRecorder()
        let primed =
            configuration.reasoningConfig.map {
                ReasoningEventEmitter.promptEndsInsideReasoning(
                    promptTokens: prompt, config: $0, tokenizer: tokenizer)
            } ?? false
        let tPrefill = DispatchTime.now().uptimeNanoseconds
        let started: (AsyncStream<Generation>, Task<Void, Never>)
        do {
            let runModel: UncheckedBox<any LanguageModel> =
                forwardRecorder.map { UncheckedBox(TracingModel(model.value, recorder: $0)) } ?? model
            started = try Self.startGeneration(
                suffix: suffix, model: runModel, cache: UncheckedBox(cache),
                parameters: s.parameters, components: s.components, configuration: configuration,
                tokenizer: tokenizer, tools: s.tools, primed: primed, recorder: recorder)
        } catch {
            // Upstream prefill checks cancellation between chunks (PrefillParameters.swift:157) and
            // throws with the chunks done so far already in the cache: keep exactly that prefix.
            lastPrompt = prompt
            lastRecorded = []
            partialStats?.reusedTokens = plan.reusedTokens
            partialStats?.rebuildReason = plan.rebuildReason.map(Self.publicReason)
            if let after = Self.alignedOffset(cache), after >= plan.reusedTokens, after <= prompt.count {
                ledger = TokenLedger(tokens: Array(prompt[..<after]))
                partialStats?.prefilledTokens = after - plan.reusedTokens
                observation.prefilledTokens = after - plan.reusedTokens
            } else {
                ledger.clear()
                self.cache = nil
            }
            syncBuildTrace()
            throw error
        }
        let (stream, task) = started
        let prefillSeconds = Double(DispatchTime.now().uptimeNanoseconds - tPrefill) / 1e9

        var content = ""
        var reasoning = ""
        var calls: [ToolCall] = []
        var rejected = false
        for await event in stream {
            if Task.isCancelled { break }
            switch event {
            case .chunk(let t):
                content += t
                continuation.yield(.text(t))
            case .reasoning(let t):
                reasoning += t
                continuation.yield(.reasoning(t))
            case .toolCall(let call):
                calls.append(call)
                continuation.yield(.toolCall(call))
            case .rejectedToolCall(let r):
                rejected = true
                continuation.yield(.rejectedToolCall(r))
            case .info(let info):
                continuation.yield(.completionInfo(info))
            default:
                break
            }
        }
        let cancelled = Task.isCancelled
        if cancelled { task.cancel() }
        // The generation loop stops at its next per-token cancellation check; the cache is only
        // read after it has finished.
        await task.value

        // Reconcile the ledger with what the cache really holds.
        let recorded = recorder.ids
        lastPrompt = prompt
        lastRecorded = recorded
        var generatedCommitted = 0
        if let after = Self.alignedOffset(cache) {
            switch ledger.reconcile(prompt: prompt, recorded: recorded, cacheOffset: after) {
            case .aligned(let committed, let excess):
                generatedCommitted = committed
                observation.prefilledTokens = prompt.count - plan.reusedTokens
                observation.generatedTokens = committed
                if excess > 0 && trimPromptCache(cache, numTokens: excess) != excess {
                    ledger.clear()
                    self.cache = nil
                }
            case .invalid:
                self.cache = nil
            }
        } else {
            ledger.clear()
            self.cache = nil
        }
        if let c = self.cache, Self.alignedOffset(c) != ledger.count {
            ledger.clear()
            self.cache = nil
        }
        syncBuildTrace()
        observation.parserRejectedToolCall = rejected

        // Transcript: a cancelled turn leaves it unchanged. A rejected tool call stays as plain
        // assistant text (decoded from the generated IDs), so the template re-renders what the
        // model wrote. Known issue (ADR 0003): reasoning before </think> is dropped from that
        // message, so a thinking-model turn re-prefills from there (cost, not correctness).
        if !cancelled {
            var assistant: [String: any Sendable]
            if rejected {
                var ids = recorded
                if let last = ids.last, Self.isStop(last, configuration, tokenizer) { ids.removeLast() }
                var raw = tokenizer.decode(tokenIds: ids, skipSpecialTokens: false)
                if let r = raw.range(of: "</think>", options: .backwards) {
                    raw = String(raw[r.upperBound...])
                    while raw.first == "\n" { raw.removeFirst() }
                }
                assistant = ["role": "assistant", "content": raw]
            } else {
                assistant = generator.generate(
                    message: .assistant(content, toolCalls: calls.isEmpty ? nil : calls))
                if !reasoning.isEmpty { assistant["reasoning_content"] = reasoning }
            }
            transcript += pending
            transcript.append(assistant)
        }

        let firstToken = recorder.firstStamp.map { Double($0 - tStart) / 1e9 }
        return OscillaTurnStats(
            promptTokens: prompt.count,
            reusedTokens: plan.reusedTokens,
            prefilledTokens: prompt.count - plan.reusedTokens,
            generatedTokens: generatedCommitted,
            rebuildReason: plan.rebuildReason.map(Self.publicReason),
            cancelled: cancelled,
            prefillSeconds: prefillSeconds,
            timeToFirstTokenSeconds: firstToken)
    }

    private static func publicReason(_ r: RebuildReason) -> OscillaRebuildReason {
        switch r {
        case .ledgerMismatch: .cacheLedgerMismatch
        case .emptyPrompt: .emptyPrompt
        case .trimBeyondLimit: .trimLimit
        case .noCommonPrefix: .noCommonPrefix
        case .trimFailed: .trimFailed
        }
    }

    /// Only exact `KVCacheSimple` layers can be trimmed to any prefix in O(1) (R2).
    private static func requireSupported(_ cache: [KVCache]) throws {
        if let bad = cache.first(where: { type(of: $0) != KVCacheSimple.self }) {
            throw OscillaSessionError.unsupportedCacheType(String(describing: type(of: bad)))
        }
    }

    private nonisolated static func newCache(
        _ model: UncheckedBox<any LanguageModel>, _ parameters: GenerateParameters
    ) throws -> UncheckedBox<[KVCache]> {
        UncheckedBox(try model.value.newCache(parameters: parameters))
    }

    /// Starts prefill + generation. The model and cache are handed to the generation task, which
    /// owns them until it finishes; the actor awaits that task before touching the cache again.
    /// Prefill runs synchronously inside `TokenIterator.init` here (cancellable between chunks only).
    private nonisolated static func startGeneration(
        suffix: [Int32], model: UncheckedBox<any LanguageModel>, cache: UncheckedBox<[KVCache]>,
        parameters: GenerateParameters, components: GenerationComponents,
        configuration: ModelConfiguration, tokenizer: any Tokenizer,
        tools: [ToolSpec]?, primed: Bool, recorder: TokenRecorder
    ) throws -> (AsyncStream<Generation>, Task<Void, Never>) {
        let iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray(suffix)), model: model.value, cache: cache.value,
            parameters: parameters, components: components)
        return generateTask(
            promptTokenCount: suffix.count,
            modelConfiguration: configuration,
            tokenizer: tokenizer,
            iterator: RecordingTokenIterator(inner: iterator, recorder: recorder),
            tools: tools,
            toolCallPolicy: parameters.toolCallPolicy,
            reasoningPrimedInside: primed)
    }

    /// Benchmark/test hook: ledger, the last turn's prompt and recorded ids, per-layer offsets and an
    /// independent copy of the cache. Waits for turns requested before the call.
    @_spi(OscillaBench)
    public func snapshotForTesting() async -> OscillaSessionSnapshot {
        await synchronize()
        return OscillaSessionSnapshot(
            ledger: ledger.tokens, lastPrompt: lastPrompt, lastRecorded: lastRecorded,
            layerOffsets: cache?.map(\.offset) ?? [],
            cache: cache.map { OscillaCacheCopy(cache: $0.map { $0.copy() }) },
            buildTrace: forwardRecorder == nil ? nil : buildTrace.effectiveJSON,
            buildTraceLog: forwardRecorder == nil
                ? nil
                : buildTrace.log.map {
                    switch $0 {
                    case .forward(let o, let n): "\(o)+\(n)"
                    case .trim(let l): "trim \(l)"
                    case .reset: "reset"
                    }
                })
    }

    /// Moves recorded forward calls into the trace, then makes it describe exactly what the cache holds:
    /// trimmed to the ledger (excess after a cancel or stop token), or reset if the cache was dropped.
    private func syncBuildTrace() {
        guard let recorder = forwardRecorder else { return }
        for (o, n) in recorder.drain() { buildTrace.forward(offsetBefore: o, tokensFed: n) }
        if cache == nil {
            buildTrace.reset()
        } else if buildTrace.length > ledger.count {
            buildTrace.trim(to: ledger.count)
        }
    }

    /// Bench hook: record a build trace from now on (wraps the model in a recording forwarder; the
    /// forwards are delegated unchanged). Must be enabled before the first turn.
    @_spi(OscillaBench)
    public func enableBuildTraceForTesting() async throws {
        let isLLM = await container.perform { context in context.model is any LLMModel }
        guard isLLM else { throw OscillaSessionError.unsupportedCacheType("build trace needs an LLMModel") }
        forwardRecorder = ForwardRecorder()
        buildTrace = BuildTrace()
    }

    /// Bench hook: what actually happened in the latest turn that started (`turnIndex` counts turns
    /// that started; a turn cancelled while queued does not start and leaves it unchanged).
    @_spi(OscillaBench)
    public func lastTurnObservationForTesting() async -> OscillaTurnObservation {
        await synchronize()
        return observation
    }

    /// Test hook: the generation parameters in force for the next turn.
    @_spi(OscillaBench)
    public func generationParametersForTesting() -> GenerateParameters { parameters }

    /// The common attention-cache length, or nil when layers disagree.
    private static func alignedOffset(_ cache: [KVCache]) -> Int? {
        let offsets = cache.map(\.offset)
        guard let first = offsets.first else { return 0 }
        return offsets.allSatisfy { $0 == first } ? first : nil
    }

    private static func isStop(_ id: Int, _ c: ModelConfiguration, _ t: any Tokenizer) -> Bool {
        id == t.eosTokenId || c.eosTokenIds.contains(id)
            || c.extraEOSTokens.contains(where: { t.convertTokenToId($0) == id })
    }
}

// MARK: - Helpers

/// An independent copy of a session's KV cache (benchmark/test SPI).
@_spi(OscillaBench)
public struct OscillaCacheCopy: @unchecked Sendable {
    public let cache: [KVCache]
}

/// Observed facts of one turn (bench SPI, T-0014), filled from the session's own state.
@_spi(OscillaBench)
public struct OscillaTurnObservation: Sendable, Equatable {
    public var turnIndex = 0
    public var ledgerLenBefore = 0
    public var planned = false
    public var promptTokens = 0
    public var reusedTokens = 0
    /// Tokens the turn had to prefill (prompt - reused); 0 if cancelled before planning.
    public var suffixTokens = 0
    public var prefilledTokens = 0
    public var generatedTokens = 0
    public var cancelled = false
    /// Upstream's tool-call parser rejected a tool-call-shaped reply in this turn.
    public var parserRejectedToolCall = false
    public var ledgerLenAfter = 0
    public var cacheOffsetAfter: Int? = nil

    init() {}
    init(turnIndex: Int, ledgerLenBefore: Int) {
        self.turnIndex = turnIndex
        self.ledgerLenBefore = ledgerLenBefore
    }
}

/// Session internals for benchmark/test checks (SPI).
@_spi(OscillaBench)
public struct OscillaSessionSnapshot: Sendable {
    public let ledger: [Int]
    public let lastPrompt: [Int]
    public let lastRecorded: [Int]
    public let layerOffsets: [Int]
    public let cache: OscillaCacheCopy?
    /// Effective build trace ([offset, fed] or [offset, fed, kept]); nil when tracing is off.
    public let buildTrace: [[Int]]?
    /// Full trace log ("offset+fed", "trim L", "reset"); nil when tracing is off.
    public let buildTraceLog: [String]?
}

/// Holder for values that are only touched inside the session actor (model, caches).
struct UncheckedBox<T>: @unchecked Sendable {
    let value: T
    init(_ value: T) { self.value = value }
}

/// Every token id the iterator returns, in order (lock-protected: written by the generation task).
final class TokenRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [Int] = []
    private var first: UInt64?
    func append(_ id: Int) {
        let t = DispatchTime.now().uptimeNanoseconds
        lock.lock()
        storage.append(id)
        if first == nil { first = t }
        lock.unlock()
    }
    var ids: [Int] {
        lock.lock()
        defer { lock.unlock() }
        return storage
    }
    var firstStamp: UInt64? {
        lock.lock()
        defer { lock.unlock() }
        return first
    }
}

/// Wraps TokenIterator and records each token `next()` returns. Every returned token has already
/// been fed to the model (TokenIterator.next builds the step for the previous token before
/// returning it), so the recorded ids are exactly the generated tokens the cache holds, in order,
/// including reasoning delimiters, tool-call tokens and the stop token.
///
/// Uses only the public TokenIteratorProtocol. `LogitProcessor.didEmit` was not usable: the loop calls
/// it only when the iterator reports a reasoning-token count (Evaluate.swift:3219, :3285), which
/// needs a package-level protocol.
struct RecordingTokenIterator: TokenIteratorProtocol {
    var inner: TokenIterator
    let recorder: TokenRecorder

    mutating func next() -> Int? {
        let token = inner.next()
        if let token { recorder.append(token) }
        return token
    }

    var maxTokens: Int? { inner.maxTokens }
    var tokenCount: Int { inner.tokenCount }
    var promptPrefillTime: TimeInterval { inner.promptPrefillTime }
    var state: LMOutput.State? { inner.state }
    var lastLogProbabilities: DeferredTokenLogProbabilities? { inner.lastLogProbabilities }
    var evictedTokenCount: Int { inner.evictedTokenCount }
    var reasoningTokenCount: Int? { inner.reasoningTokenCount }
    mutating func recordEmittedToken(_ token: Int) { inner.recordEmittedToken(token) }
    mutating func discardGeneratedToken() { inner.discardGeneratedToken() }
}
