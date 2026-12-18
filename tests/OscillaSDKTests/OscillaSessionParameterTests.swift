// EXP-0017 B1 rev2 (N1, N3): OscillaSession refuses cache-changing parameters and reports final stats
// for a turn cancelled before prefill. No weights, no GPU work: the model is a stub that is never
// called, the processor is a stub that blocks until the test cancels the turn.
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@_spi(OscillaBench) @testable import OscillaSDK

/// A LanguageModel that must never run: these tests stop before any forward pass.
private final class NeverRunModel: Module, LanguageModel {
    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        fatalError("NeverRunModel was called")
    }
    func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        fatalError("NeverRunModel.newCache was called")
    }
    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        fatalError("NeverRunModel.prepare was called")
    }
}

private struct StubTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.unicodeScalars.map { Int($0.value) } }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [1, 2, 3] }
}

/// Counts prepare calls; optionally blocks until cancelled, then returns a 3-token prompt.
private final class StubProcessor: UserInputProcessor, @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    var calls: Int { lock.withLock { count } }
    let blockUntilCancelled: Bool
    init(blockUntilCancelled: Bool) { self.blockUntilCancelled = blockUntilCancelled }
    func prepare(input: UserInput) async throws -> LMInput {
        lock.withLock { count += 1 }
        if blockUntilCancelled {
            while !Task.isCancelled { try? await Task.sleep(nanoseconds: 1_000_000) }
        }
        return LMInput(tokens: MLXArray([Int32(1), 2, 3]))
    }
}

private func makeContainer(_ processor: StubProcessor) -> ModelContainer {
    ModelContainer(
        context: ModelContext(
            configuration: ModelConfiguration(id: "stub"), model: NeverRunModel(),
            processor: processor, tokenizer: StubTokenizer()))
}

private func refused(_ make: (inout GenerateParameters) -> Void) -> GenerateParameters {
    var p = GenerateParameters(maxTokens: 4, temperature: 0)
    make(&p)
    return p
}

/// One parameter per case: (name in the error, parameters).
private let refusedCases: [(String, GenerateParameters)] = [
    ("kvBits", refused { $0.kvBits = 4 }),
    ("kvScheme", refused { $0.kvScheme = "turbo8v3" }),
    ("kvCache", refused { $0.kvCache = KVCacheConfiguration(strategy: .fullPrecision) }),
    ("maxKVSize", refused { $0.maxKVSize = 1024 }),
]

final class OscillaSessionParameterTests: XCTestCase {
    func testCheckCacheParameters_refusesEachParameterByName() throws {
        for (name, p) in refusedCases {
            XCTAssertThrowsError(try OscillaSession.checkCacheParameters(p), name) { error in
                XCTAssertEqual(error as? OscillaSessionError, .unsupportedCacheParameter(name))
            }
        }
        XCTAssertNoThrow(try OscillaSession.checkCacheParameters(GenerateParameters()))
        // Group size / quantization start alone build a full-precision cache upstream.
        var benign = GenerateParameters()
        benign.kvGroupSize = 32
        benign.quantizedKVStart = 128
        XCTAssertNoThrow(try OscillaSession.checkCacheParameters(benign))
    }

    func testInit_refusesEachParameter() {
        for (name, p) in refusedCases {
            XCTAssertThrowsError(
                try OscillaSession(makeContainer(StubProcessor(blockUntilCancelled: false)), parameters: p),
                name
            ) { error in
                XCTAssertEqual(error as? OscillaSessionError, .unsupportedCacheParameter(name))
            }
        }
    }

    func testConfigureGeneration_refusesEachParameter_andLeavesStateUntouched() async throws {
        let processor = StubProcessor(blockUntilCancelled: false)
        let base = GenerateParameters(maxTokens: 7, temperature: 0)
        let session = try OscillaSession(makeContainer(processor), parameters: base)
        let before = await session.snapshotForTesting()
        for (name, p) in refusedCases {
            do {
                try await session.configureGeneration(parameters: p)
                XCTFail("\(name) accepted")
            } catch {
                XCTAssertEqual(error as? OscillaSessionError, .unsupportedCacheParameter(name))
            }
            let after = await session.snapshotForTesting()
            XCTAssertEqual(after.ledger, before.ledger, name)
            XCTAssertEqual(after.layerOffsets, before.layerOffsets, name)
            XCTAssertEqual(after.cache == nil, before.cache == nil, name)
            let inForce = await session.generationParametersForTesting()
            XCTAssertEqual(inForce.maxTokens, 7, name)
            XCTAssertNil(inForce.kvBits, name)
            XCTAssertNil(inForce.kvScheme, name)
            XCTAssertNil(inForce.kvCache, name)
            XCTAssertNil(inForce.maxKVSize, name)
        }
        XCTAssertEqual(processor.calls, 0)
    }

    /// N3: a turn cancelled after it started but before prefill ends with a final stats event
    /// (cancelled, nothing prefilled or generated), and the session state is untouched.
    func testTurnCancelledBeforePrefill_emitsFinalStats() async throws {
        let processor = StubProcessor(blockUntilCancelled: true)
        let session = try OscillaSession(makeContainer(processor), parameters: GenerateParameters())
        let stream = session.respond(to: "hello")
        final class Box: @unchecked Sendable {
            var stats: [OscillaTurnStats] = []
            var error: Error?
        }
        let box = Box()
        let consumer = Task {
            do {
                for try await event in stream {
                    if case .stats(let s) = event { box.stats.append(s) }
                }
            } catch { box.error = error }
        }
        // Wait until the turn has started (it is inside prepare), then cancel it.
        while processor.calls == 0 { try await Task.sleep(nanoseconds: 1_000_000) }
        consumer.cancel()
        await consumer.value
        await session.synchronize()

        let last = await session.lastStats
        XCTAssertEqual(last?.cancelled, true)
        XCTAssertEqual(last?.prefilledTokens, 0)
        XCTAssertEqual(last?.generatedTokens, 0)
        let snap = await session.snapshotForTesting()
        XCTAssertEqual(snap.ledger, [])
        XCTAssertNil(snap.cache)
        // The stream may or may not still deliver the event to a cancelled consumer; lastStats is
        // the contract. If it was delivered, it must be the same final stats.
        if let delivered = box.stats.last { XCTAssertEqual(delivered, last) }
    }
}
