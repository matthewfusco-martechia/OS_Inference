import Foundation
import OscillaCore
import OscillaSessionKit

private struct Usage: Error, CustomStringConvertible {
    let description: String
    init(_ message: String = """
        Usage
          oscilla ask "prompt" [--max-tokens N] [--follow-up "question"]
          oscilla chat [--max-tokens N] [--prompt-file PATH]
          oscilla probe FILE.ids.json [--max-tokens N] [--follow-up "question"] [--stop-at-eos]
          oscilla probe FILE.ids.json [--independent-ids FILE.ids.json ...] [--max-tokens N]

        All modes accept --kv-bits 16 (default) or --kv-bits 4 (experimental affine cache).
        Add --dense-prefill to test transient BF16 projections on Qwen3-14B.
        Use --split-prefill with --kv-bits 4 to test CPU/GPU projections on extended Qwen3-14B.
        Use --grouped-prefill instead to overlap attention in groups of four prompt chunks.
        Set OSCILLA_MODEL_DIR to a local aligned Qwen3 4-bit model directory.
        """) { description = message }
}

@main
struct Command {
    static func main() async {
        do { try await run() }
        catch {
            FileHandle.standardError.write(Data("oscilla: \(error)\n".utf8))
            exit(1)
        }
    }

    static func run() async throws {
        var args = CommandLine.arguments.dropFirst().makeIterator()
        guard let mode = args.next() else { throw Usage() }
        if mode == "--help" || mode == "-h" { print(Usage()); return }
        guard ["ask", "chat", "probe"].contains(mode) else { throw Usage() }
        let input = mode == "chat" ? "" : args.next()
        guard let input else { throw Usage() }
        var limit = mode == "probe" ? 64 : 512
        var kvBits = 16
        var promptFile: String?
        var follow: String?
        var independentFiles: [String] = []
        var stopAtEOS = false
        var densePrefill = false
        var splitPrefill = PromptSplit.off
        while let flag = args.next() {
            if flag == "--dense-prefill" { densePrefill = true; continue }
            if flag == "--split-prefill" || flag == "--grouped-prefill" {
                guard splitPrefill == .off else { throw Usage("Choose one projection mode") }
                splitPrefill = flag == "--split-prefill" ? .columns : .grouped
                continue
            }
            if mode == "probe" && flag == "--stop-at-eos" { stopAtEOS = true; continue }
            guard let value = args.next() else { throw Usage() }
            switch flag {
            case "--independent-ids" where mode == "probe" && follow == nil:
                independentFiles.append(value)
            case "--prompt-file" where mode == "chat" && promptFile == nil:
                promptFile = value
            case "--kv-bits":
                guard let bits = Int(value), bits == 4 || bits == 16 else { throw Usage("Expected --kv-bits 4 or 16") }
                kvBits = bits
            case "--max-tokens":
                guard let n = Int(value), n > 0 else { throw Usage("Expected a positive token count") }
                limit = n
            case "--follow-up" where mode != "chat" && follow == nil && independentFiles.isEmpty: follow = value
            default: throw Usage()
            }
        }
        guard let path = ProcessInfo.processInfo.environment["OSCILLA_MODEL_DIR"], !path.isEmpty else {
            throw Usage("Set OSCILLA_MODEL_DIR to the local Qwen3 folder")
        }
        let session = try await Oscilla(directory: URL(fileURLWithPath: path), kvBits: kvBits,
                                        densePrefill: densePrefill, splitPrefill: splitPrefill)
        func stream(_ text: String) { FileHandle.standardOutput.write(Data(text.utf8)) }
        func ask(_ text: String) throws {
            try session.ask(text, maxTokens: limit, onText: stream)
            stream("\n")
        }
        if mode == "ask" {
            try ask(input)
            if let follow { try ask(follow) }
        } else if mode == "chat" {
            if let promptFile {
                // A large prompt may exceed the OS argument or interactive line limit.
                try ask(String(contentsOf: URL(fileURLWithPath: promptFile), encoding: .utf8))
            }
            while true {
                if isatty(STDIN_FILENO) != 0 { stream("> ") }
                guard let line = readLine(), line != "/quit" else { break }
                if !line.isEmpty { try ask(line) }
            }
        } else {
            let data = try Data(contentsOf: URL(fileURLWithPath: input))
            let ids = try JSONDecoder().decode([UInt32].self, from: data)
            func runTurn(independent: Bool = false, _ prompt: () throws -> [UInt32]) throws -> [String: Any] {
                let start = DispatchTime.now().uptimeNanoseconds
                func elapsed() -> Double { Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9 }
                let tokens = try prompt()
                var first: Double?, visible: Double?, last = 0.0, text = ""
                let result = try session.generate(tokens, limit: limit, fixed: !stopAtEOS, independent: independent, onToken: {
                    last = elapsed()
                    if first == nil { first = last }
                }, onText: { piece in
                    text += piece
                    if visible == nil && !piece.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        visible = elapsed()
                    }
                })
                let memory = ProcessMemorySnapshot.take()
                return [
                    "engine": "oscilla-cpp-metal", "prefill": "mlx", "prompt_ids": tokens,
                    "dense_prefill": densePrefill, "split_prefill": splitPrefill != .off, "prefill_step": 2048,
                    "grouped_prefill": splitPrefill == .grouped,
                    "overlapped_attention": session.overlappedAttentionCount,
                    "split_projections": session.splitProjectionCount,
                    "kv_bits": kvBits, "kv_allocated_bytes": session.kvAllocatedBytes,
                    "token_ids": result.ids, "reused_tokens": result.reused, "text": text,
                    "ttft_s": first as Any, "first_text_s": visible as Any,
                    "decode_tps": last > (first ?? last) ? Double(result.ids.count - 1) / (last - (first ?? 0)) : 0,
                    "phys_footprint_peak_bytes": memory.physFootprintPeak, "resident_bytes": memory.residentSize
                ]
            }
            var output = try runTurn { ids }
            if !independentFiles.isEmpty {
                output["independent"] = try independentFiles.map { path in
                    let bytes = try Data(contentsOf: URL(fileURLWithPath: path))
                    let question = try JSONDecoder().decode([UInt32].self, from: bytes)
                    return try runTurn(independent: true) { question }
                }
            }
            if let follow { output["follow_up"] = try runTurn { try session.nextPrompt(follow) } }
            let json = try JSONSerialization.data(withJSONObject: output, options: [.sortedKeys])
            FileHandle.standardOutput.write(json)
            stream("\n")
        }
    }
}
