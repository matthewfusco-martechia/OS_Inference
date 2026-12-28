// Isolated Qwen3-14B history attention. Inputs and causal chunk boundaries
// match M5AttentionBench. Every timed path starts with the same affine4 cache.
import Darwin
import Foundation
import MLX

private struct AttentionFailure: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

@main
private enum NextAttentionBench {
    static let methods = ["mlx"] + M5AttentionNext.modes
    static let scale = pow(Float(128), -0.5)
    static let rounds = [[0,1,3,2], [1,2,0,3], [2,3,1,0], [3,0,2,1],
                         [0,2,3,1], [2,1,0,3], [1,3,2,0], [3,0,1,2]]

    static func measure(_ n: Int, _ start: Int, _ phase: String, _ device: String) throws {
        let m = min(n == 8192 ? 2048 : 2044, n - 1 - start)
        let end = start + m, capacity = ((n + 64 + 1024 + 511) / 512) * 512
        let seed = 27 + start + n
        func random(_ shape: [Int], _ i: Int) -> MLXArray {
            MLXRandom.normal(shape, key: MLXRandom.key(UInt64(seed + i))).asType(.bfloat16)
        }
        func packed(_ i: Int) throws -> [MLXArray] {
            // The unused tail differs from live K/V, exposing reads past
            // the history boundary as well as wrong physical head pitches.
            let (w, s, b) = quantized(random([1, 8, capacity, 128], i), groupSize: 64, bits: 4)
            guard let b else { throw AttentionFailure("Missing affine biases") }
            let result = [w, s, b]
            eval(result)
            return result
        }
        let state = try packed(1) + packed(2)
        let q = random([1, m, 40, 128], 3).transposed(0, 2, 1, 3)
        let k = random([1, m, 8, 128], 4).transposed(0, 2, 1, 3)
        let v = random([1, m, 8, 128], 5).transposed(0, 2, 1, 3)
        eval(q, k, v)

        func dense(_ i: Int, _ current: MLXArray) -> MLXArray {
            let rows = (0..<3).map { state[i+$0][.ellipsis, ..<end, 0...] }
            let result = dequantized(rows[0], scales: rows[1], biases: rows[2],
                                     groupSize: 64, bits: 4, dtype: .bfloat16)
            result[.ellipsis, start..<end, 0...] = current
            return result
        }
        func output(_ method: String) throws -> MLXArray {
            if method == "mlx" {
                return MLXFast.scaledDotProductAttention(queries: q, keys: dense(0, k),
                    values: dense(3, v), scale: scale, mask: .causal)
            }
            guard let y = M5AttentionNext.run(method, q, state, k, v, start, scale)
            else { throw AttentionFailure("Unexpected fallback in \(method)") }
            return y
        }
        func differences(_ actual: MLXArray, _ expected: MLXArray) throws -> Int {
            guard actual.shape == expected.shape, actual.dtype == .bfloat16, expected.dtype == .bfloat16
            else { throw AttentionFailure("Wrong comparison shape or dtype") }
            return (actual.view(dtype: .uint16) .!= expected.view(dtype: .uint16))
                .asType(.int32).sum().item(Int.self)
        }
        // Validate all dense elements before timing. Attention output alone
        // could hide a small conversion error through final BF16 rounding.
        // The M5 resident mode uses the same conversion as vector.
        try autoreleasepool {
            let expected = [dense(0, k), dense(3, v)]
            eval(expected)
            guard expected.allSatisfy({ isFinite($0).all().item(Bool.self) })
            else { throw AttentionFailure("Nonfinite reference K/V") }
            for name in M5AttentionNext.modes where name != "resident" {
                guard let result = M5AttentionNext.convert(name, state, k, v, start)
                else { throw AttentionFailure("Unavailable conversion in \(name)") }
                eval(result)
                for i in 0..<2 {
                    let diff = try differences(result[i].transposed(0, 2, 1, 3), expected[i])
                    if diff != 0 {
                        throw AttentionFailure("Conversion \(name) at \(start) buffer \(i) differs in \(diff) values")
                    }
                }
            }
        }
        guard M5AttentionNext.run("unknown", q, state, k, v, start, scale) == nil,
              M5AttentionNext.run("vector", q, state, k, v, capacity, scale) == nil,
              M5AttentionNext.run("vector", q, state, k, v, 0, scale) == nil,
              M5AttentionNext.run("vector", q, Array(state.dropLast()), k, v, start, scale) == nil,
              M5AttentionNext.run("vector", q, state, k, v, start, .nan) == nil,
              M5AttentionNext.run("vector", q.asType(.float32), state, k, v, start, scale) == nil
        else { throw AttentionFailure("Unsupported input passed the fallback guard") }

        let ref = try output("mlx")
        eval(ref)
        guard ref.shape == q.shape, ref.dtype == .bfloat16, isFinite(ref).all().item(Bool.self)
        else { throw AttentionFailure("Invalid MLX reference") }
        func check(_ y: MLXArray) throws -> (diff: Int, bad: Int) {
            let diff = try differences(y, ref)
            return (diff, y.size - isFinite(y).asType(.int32).sum().item(Int.self))
        }
        var warmDiff = [String: Int](), warmNonfinite = [String: Int]()
        for name in methods {
            let counts = try autoreleasepool { try check(output(name)) }
            warmDiff[name] = counts.diff
            warmNonfinite[name] = counts.bad
        }
        var trials = [[String: Any]]()
        var beforeBytes = [Int](), peakBytes = [Int]()
        for order in rounds {
            for i in order {
                try autoreleasepool {
                    let method = methods[i]
                    MLX.Stream.gpu.synchronize()
                    let before = Memory.activeMemory
                    Memory.peakMemory = 0
                    let begin = DispatchTime.now().uptimeNanoseconds
                    let y = try output(method)
                    eval(y)
                    MLX.Stream.gpu.synchronize()
                    let ns = DispatchTime.now().uptimeNanoseconds - begin
                    let peak = Memory.peakMemory
                    let counts = try check(y)
                    beforeBytes.append(before)
                    peakBytes.append(peak)
                    trials.append([
                        "method": method, "ns": ns,
                        "bf16_diff_count": counts.diff, "nonfinite_count": counts.bad,
                        "mlx_peak_growth_bytes": max(0, peak - before),
                    ])
                }
            }
        }
        let row: [String: Any] = [
            "phase": phase, "device": device, "ram_bytes": ProcessInfo.processInfo.physicalMemory,
            "methods": methods, "n": n, "start": start, "m": m, "capacity": capacity,
            "seed": seed, "values": ref.size, "warmup_bf16_diff_count": warmDiff,
            "warmup_nonfinite_count": warmNonfinite, "mlx_active_before": beforeBytes,
            "mlx_peak_active": peakBytes, "trials": trials,
        ]
        var line = try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys])
        line.append(10)
        FileHandle.standardOutput.write(line)
    }

    static func run() throws {
        let args = CommandLine.arguments
        guard args.count == 2, ["screen", "full"].contains(args[1]),
              let device = M5AttentionNext.device, methods.count == 4,
              MLX.Device.defaultDevice().deviceType == .gpu
        else { throw AttentionFailure("Run screen|full on the M5 Pro (48 GiB) or M4 (24 GiB)") }
        for n in [8192, 32704] {
            let width = n == 8192 ? 2048 : 2044
            let starts = Array(stride(from: width, to: n-1, by: width))
            for start in args[1] == "full" ? starts : [starts[0], starts[starts.count-1]] {
                try autoreleasepool { try measure(n, start, args[1], device) }
                Memory.clearCache()
            }
        }
    }

    static func main() {
        do {
            try run()
        } catch {
            FileHandle.standardError.write(Data("Attention probe failed: \(error)\n".utf8))
            exit(EXIT_FAILURE)
        }
    }
}
