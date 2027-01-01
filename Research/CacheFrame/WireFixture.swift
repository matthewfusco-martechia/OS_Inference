#if !REUSE_WIRE151_SYNTHETIC || !os(macOS) || !arch(arm64)
#error("Model-free Wire151 fixture only")
#endif
import Foundation

private struct EngineError: Error {
    let reason: String
    init(_ reason: String) { self.reason = reason }
}

// Fixture-only substitutions for the arm constant and OS PID in Packet.swift.in.
private func packet151(_ arm: UInt64, _ state: Data, _ words: [UInt64]) throws -> Data {
    guard arm < 3, state.count == 32, words.count == 84,
          [99,0,1,2,3,12,13] == stride(from: 0, to: 84, by: 12).map({ words[$0] })
    else { throw EngineError("Invalid pressure observation") }
    var packet = Data("OS144V1\0".utf8)
    func put(_ word: UInt64) {
        var little = word.littleEndian
        Swift.withUnsafeBytes(of: &little) { packet.append(contentsOf: $0) }
    }
    for word in [arm,300 + arm,4097,4096,5632,259522560,188743680] { put(word) }
    packet.append(state)
    for word in words { put(word) }
    packet.append(contentsOf: "END144V1".utf8)
    guard packet.count == 776 else { throw EngineError("Invalid packet size") }
    return packet
}

@main
private struct WireFixture {
    private static func expectRefusal(_ arm: UInt64, _ state: Data, _ words: [UInt64]) throws {
        do {
            _ = try packet151(arm, state, words)
        } catch is EngineError {
            return
        }
        throw EngineError("Malformed packet accepted")
    }

    static func main() throws {
        guard CommandLine.arguments.count == 1 else { throw EngineError("No arguments") }
        let state = Data((0..<32).map { UInt8($0) })
        let codes: [UInt64] = [99,0,1,2,3,12,13]
        let offsets: [UInt64] = [620,640,650,690,1750,1880,1890]
        var output = Data()
        for arm in UInt64(0)...UInt64(2) {
            let start = (1 + 4 * arm) * 1_000_000_000
            var words: [UInt64] = []
            for i in codes.indices {
                let t = start + offsets[i] * 1_000_000
                var limit: UInt64 = 0
                if arm > 0 && i > 0 { limit = 2 << 30 }
                if arm == 2 && (2...5).contains(i) { limit = 192 << 20 }
                words.append(contentsOf: [codes[i], t, t+1, limit, 200, 10, 260, 150, 310, 200, 270, t+5])
            }
            try expectRefusal(3, state, words)
            try expectRefusal(arm, Data(state.dropLast()), words)
            try expectRefusal(arm, state, Array(words.dropLast()))
            var reordered = words
            reordered.swapAt(12, 24)
            try expectRefusal(arm, state, reordered)
            output.append(try packet151(arm, state, words))
        }
        guard output.count == 2328 else { throw EngineError("Invalid corpus size") }
        try FileHandle.standardOutput.write(contentsOf: output)
    }
}
