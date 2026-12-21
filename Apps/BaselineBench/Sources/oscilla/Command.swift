import Foundation
import OscillaCore
import OscillaSessionKit

private struct Usage: Error, CustomStringConvertible {
    let description: String
    init(_ message: String = """
        Usage
          oscilla ask "prompt" [--max-tokens N] [--follow-up "question"]
          oscilla chat [--max-tokens N]
          oscilla probe FILE.ids.json [--max-tokens N] [--follow-up "question"] [--stop-at-eos]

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
        var follow: String?
        var stopAtEOS = false
        while let flag = args.next() {
            if mode == "probe" && flag == "--stop-at-eos" { stopAtEOS = true; continue }
            guard let value = args.next() else { throw Usage() }
            switch flag {
            case "--max-tokens":
                guard let n = Int(value), n > 0 else { throw Usage("Expected a positive token count") }
                limit = n
            case "--follow-up" where mode != "chat" && follow == nil: follow = value
            default: throw Usage()
            }
        }
        guard let path = ProcessInfo.processInfo.environment["OSCILLA_MODEL_DIR"], !path.isEmpty else {
            throw Usage("Set OSCILLA_MODEL_DIR to the local Qwen3 folder")
        }
        let session = try await Oscilla(directory: URL(fileURLWithPath: path))
        func stream(_ text: String) { FileHandle.standardOutput.write(Data(text.utf8)) }
        func ask(_ text: String) throws {
            try session.ask(text, maxTokens: limit, onText: stream)
            stream("\n")
        }
        if mode == "ask" {
            try ask(input)
            if let follow { try ask(follow) }
        } else if mode == "chat" {
            while true {
                if isatty(STDIN_FILENO) != 0 { stream("> ") }
                guard let line = readLine(), line != "/quit" else { break }
                if !line.isEmpty { try ask(line) }
            }
        } else {
            let data = try Data(contentsOf: URL(fileURLWithPath: input))
            let ids = try JSONDecoder().decode([UInt32].self, from: data)
            func runTurn(_ prompt: () throws -> [UInt32]) throws -> [String: Any] {
                let start = DispatchTime.now().uptimeNanoseconds
                func elapsed() -> Double { Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9 }
                let tokens = try prompt()
                var first: Double?, visible: Double?, last = 0.0, text = ""
                let result = try session.generate(tokens, limit: limit, fixed: !stopAtEOS, onToken: {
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
                    "token_ids": result.ids, "reused_tokens": result.reused, "text": text,
                    "ttft_s": first as Any, "first_text_s": visible as Any,
                    "decode_tps": last > (first ?? last) ? Double(result.ids.count - 1) / (last - (first ?? 0)) : 0,
                    "phys_footprint_peak_bytes": memory.physFootprintPeak, "resident_bytes": memory.residentSize
                ]
            }
            var output = try runTurn { ids }
            if let follow { output["follow_up"] = try runTurn { try session.nextPrompt(follow) } }
            let json = try JSONSerialization.data(withJSONObject: output, options: [.sortedKeys])
            FileHandle.standardOutput.write(json)
            stream("\n")
        }
    }
}
