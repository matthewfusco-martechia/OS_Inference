// Compile with the checkpoint helpers from M5UnifiedPairBench.swift.
// sed -e '/^@main/,$d' -e 's/^private //' M5UnifiedPairBench.swift > Checkpoint.swift
// Run with OSCILLA_MODEL_DIR set to the same checkpoint as the pair probe.
import Darwin
import Foundation
import Metal
import MLX
import MLXLMCommon

@main
private enum FusionProbe {
    static let names = ["mlx", "packed", "ffn", "fused"]
    static let projections = ["gate_proj", "up_proj"]
    static let k = 5120, n = 17408
    // Two appearances per slot and balanced predecessors within rounds.
    static let orders = [[0,1,3,2], [1,2,0,3], [2,3,1,0], [3,0,2,1],
                         [0,2,3,1], [2,1,0,3], [1,3,2,0], [3,0,1,2]]

    static func measure(_ gate: Product, _ up: Product, hashes: [String],
                        layer: Int, m: Int, phase: String) throws {
        let seed = 17 + k + m
        let x = MLXRandom.normal([1, m, k], key: MLXRandom.key(UInt64(seed))).asType(.bfloat16)
        eval(x)

        func original(_ p: Product) -> MLXArray {
            quantizedMM(x, p.weight, scales: p.scales, biases: p.biases,
                        transpose: true, groupSize: 64, bits: 4)
        }
        func packed(_ p: Product) -> MLXArray {
            M5Packed.run("naxlocal64", x, p.weight, p.scales, p.biases)
        }

        // Build a fresh graph on each call. Only the final activation escapes,
        // allowing the MLX control to donate either intermediate where possible.
        func activation(_ i: Int) throws -> MLXArray {
            switch i {
            case 0:
                return compiledSiluProduct(original(gate), original(up))
            case 1:
                return compiledSiluProduct(packed(gate), packed(up))
            case 2:
                guard let y = M5UnifiedFFN.run(packed(gate), packed(up))
                else { throw Failure("Standalone SwiGLU kernel unavailable") }
                return y
            case 3:
                guard let y = M5UnifiedFusion.run(x, gate, up)
                else { throw Failure("Fused gate/up and SwiGLU kernel unavailable") }
                return y
            default:
                throw Failure("Unknown fusion method")
            }
        }

        let ref = try activation(0)
        eval(ref)
        guard ref.shape == [1, m, n], ref.dtype == .bfloat16, isFinite(ref).all().item(Bool.self)
        else { throw Failure("Invalid original activation") }
        let bits = ref.view(dtype: .uint16)
        eval(bits)
        func check(_ y: MLXArray) throws -> (diff: Int, nonfinite: Int) {
            guard y.shape == ref.shape, y.dtype == .bfloat16
            else { throw Failure("Unexpected activation shape or dtype") }
            let diff = (bits .!= y.view(dtype: .uint16)).asType(.int32).sum().item(Int.self)
            let nonfinite = y.size - isFinite(y).asType(.int32).sum().item(Int.self)
            return (diff, nonfinite)
        }

        var warmDiff = [String: Int](), warmNonfinite = [String: Int]()
        for i in names.indices {
            let counts = try autoreleasepool { try check(activation(i)) }
            warmDiff[names[i]] = counts.diff
            warmNonfinite[names[i]] = counts.nonfinite
        }
        var trials = [[String: Any]]()
        var beforeBytes = [Int](), peakBytes = [Int]()
        for order in orders {
            for i in order {
                try autoreleasepool {
                    MLX.Stream.gpu.synchronize()
                    let before = Memory.activeMemory
                    Memory.peakMemory = 0
                    let begin = DispatchTime.now().uptimeNanoseconds
                    let y = try activation(i)
                    eval(y)
                    MLX.Stream.gpu.synchronize()
                    let ns = DispatchTime.now().uptimeNanoseconds - begin
                    let peak = Memory.peakMemory

                    // Capture the activation peak before allocating check tensors.
                    let counts = try check(y)
                    beforeBytes.append(before)
                    peakBytes.append(peak)
                    trials.append([
                        "method": names[i], "ns": ns,
                        "bf16_diff_count": counts.diff, "nonfinite_count": counts.nonfinite,
                        "mlx_peak_growth_bytes": max(0, peak - before),
                    ])
                }
            }
        }
        // Preserve mismatches for replay, including the last partial chunks.
        // The replay verifier decides eligibility only after all rows are read.
        let row: [String: Any] = [
            "phase": phase, "device": "Apple M5 Pro", "ram_bytes": ProcessInfo.processInfo.physicalMemory,
            "methods": names, "layer": layer, "projections": projections, "weights_sha256": hashes,
            "m": m, "k": k, "n": n, "seed": seed, "values": m * n, "input": "normal_bf16",
            "warmup_bf16_diff_count": warmDiff, "warmup_nonfinite_count": warmNonfinite,
            "mlx_active_before": beforeBytes, "mlx_peak_active": peakBytes, "trials": trials,
        ]
        var line = try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys])
        line.append(10)
        FileHandle.standardOutput.write(line)
    }

    static func run() throws {
        let args = CommandLine.arguments
        guard args.count == 2, ["screen", "full"].contains(args[1]),
              MTLCreateSystemDefaultDevice()?.name == "Apple M5 Pro",
              MLX.Device.defaultDevice().deviceType == .gpu,
              let path = ProcessInfo.processInfo.environment["OSCILLA_MODEL_DIR"], !path.isEmpty
        else { throw Failure("Run OSCILLA_MODEL_DIR=../qwen/profile bench screen|full on Apple M5 Pro") }
        let checkpoint = try Checkpoint(path)
        let files = try checkpoint.views()
        let screen = args[1] == "screen"
        let layers = screen ? [0] : [0, 19, 38]
        let rows = screen ? [2048, 2043] : [2048, 2047, 2044, 2043]
        for layer in layers {
            let loaded = try projections.map {
                try checkpoint.load("model.layers.\(layer).mlp." + $0, files: files, n: n)
            }
            for m in rows {
                try autoreleasepool {
                    try measure(loaded[0].0, loaded[1].0, hashes: loaded.map { $0.1 },
                                layer: layer, m: m, phase: args[1])
                }
                Memory.clearCache()
            }
        }
        MLX.Stream.gpu.synchronize()
    }

    static func main() {
        do {
            try run()
        } catch {
            FileHandle.standardError.write(Data("Fusion probe failed: \(error)\n".utf8))
            exit(EXIT_FAILURE)
        }
    }
}
