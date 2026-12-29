import Foundation
import Tokenizers

final class TokenSink {
    let push: (UInt32) -> Bool
    init(_ push: @escaping (UInt32) -> Bool) { self.push = push }
}

/// Experimental CPU scheduling for the extended Qwen3-14B prompt adapter.
public enum PromptSplit: Sendable { case off, columns, grouped }

/// One serial Qwen3 conversation. A new instance starts an independent conversation.
public final class Oscilla {
    private let reader: PromptReader
    private let tokenizer: any Tokenizers.Tokenizer
    private var history: [UInt32] = []
    private var busy = false

    package var kvAllocatedBytes: Int { reader.allocatedBytes }
    package var splitProjectionCount: Int { reader.splitCount?.value ?? 0 }
    package var overlappedAttentionCount: Int { reader.splitCount?.overlaps ?? 0 }

    public init(directory: URL, kvBits: Int = 16, densePrefill: Bool = false,
                splitPrefill: PromptSplit = .off) async throws {
        guard splitPrefill == .off || (!densePrefill && kvBits == 4) else {
            throw EngineError("Split prefill requires a 4-bit cache and excludes dense prefill")
        }
        tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        reader = try await PromptReader(directory: directory, kvBits: kvBits, densePrefill: densePrefill,
                                        splitPrefill: splitPrefill)
    }

    private func turn(_ text: String) throws -> [UInt32] {
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw EngineError("Empty prompt")
        }
        let encoded = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": text]], tools: nil,
            additionalContext: ["enable_thinking": false])
        return encoded.map(UInt32.init)
    }

    public func ask(_ prompt: String, maxTokens: Int = 512, onText: @escaping (String) -> Void) throws {
        let tokens = try nextPrompt(prompt)
        _ = try generate(tokens, limit: maxTokens, fixed: false, onText: onText)
    }

    /// Start a new conversation in this session. With extended Qwen3 affine4,
    /// identical whole prompt chunks can be reused. No prior answer is appended.
    public func askIndependent(_ prompt: String, maxTokens: Int = 512, onText: @escaping (String) -> Void) throws {
        _ = try generate(turn(prompt), limit: maxTokens, fixed: false, independent: true, onText: onText)
    }

    package func nextPrompt(_ prompt: String) throws -> [UInt32] {
        history + (try turn(prompt))
    }

    /// Benchmarks pass frozen ids and require a fixed output length, including EOS.
    package func generate(_ prompt: [UInt32], limit: Int, fixed: Bool, independent: Bool = false,
                          onToken: @escaping () -> Void = {},
                          onText: @escaping (String) -> Void) throws -> (ids: [UInt32], reused: Int) {
        guard !busy else { throw EngineError("Cannot start a second turn while streaming") }
        busy = true
        defer { busy = false }
        var generated: [UInt32] = [], pending: [Int] = []
        let tokenizer = self.tokenizer
        let sink = TokenSink { token in
            if !fixed && (token == 151645 || token == 151643) { return false }
            onToken()
            generated.append(token)
            pending.append(Int(token))
            let text = tokenizer.decode(tokens: pending, skipSpecialTokens: true)
            if !text.hasSuffix("\u{FFFD}") {
                if !text.isEmpty { onText(text) }
                pending.removeAll(keepingCapacity: true)
            }
            return true
        }
        let reused = try reader.generate(prompt, limit: limit, independent: independent, sink: sink)
        if !pending.isEmpty { onText(tokenizer.decode(tokens: pending, skipSpecialTokens: true)) }
        // Qwen3 ChatML closes every assistant turn with im_end and a newline.
        history = prompt + generated + [151645, 198]
        return (generated, reused)
    }
}
