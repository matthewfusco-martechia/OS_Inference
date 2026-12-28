// Compile with M5UnifiedPair.swift and the verified packedmore M5Packed
// and M5PackedSource files. Run with OSCILLA_MODEL_DIR set to the checkpoint.
import CryptoKit
import Darwin
import Foundation
import Metal
import MLX
import OscillaEngine
import OscillaKernels

private typealias Product = M5UnifiedPair.Product
private struct Failure: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

private final class Checkpoint {
    let handle: OpaquePointer
    let tensors: [String: OscTensor]

    init(_ directory: String) throws {
        guard let h = osc_open(directory, KernelSource.all) else {
            throw Failure(String(cString: osc_error()))
        }
        let c = osc_config(h)
        guard c.hidden == 5120, c.intermediate == 17408, c.layers == 40, c.heads == 40,
              c.kv_heads == 8, c.yarn_factor == 4, osc_shard_count(h) == 2 else {
            osc_close(h)
            throw Failure("Unexpected Qwen3 checkpoint")
        }
        var entries = [String: OscTensor]()
        for i in 0..<osc_tensor_count(h) {
            let t = osc_tensor(h, i)
            entries[String(cString: t.name)] = t
        }
        handle = h
        tensors = entries
    }
    deinit { osc_close(handle) }

    // Bind each page-aligned shard once. Views keep the checkpoint alive.
    func views() throws -> [MLXArray] {
        try (0..<osc_shard_count(handle)).map { index -> MLXArray in
            let s = osc_shard(handle, index)
            guard let p = s.data, s.bytes % 4 == 0 else { throw Failure("Invalid checkpoint shard") }
            return MLXArray(rawPointer: p, [s.bytes / 4], dtype: .uint32) { [self] in
                withExtendedLifetime(self) {}
            }
        }
    }

    func load(_ name: String, files: [MLXArray], n: Int) throws -> (Product, String) {
        var digest = SHA256()
        func read(_ suffix: String, packed: Bool) throws -> MLXArray {
            let columns = packed ? 640 : 80
            let size = n * columns * (packed ? 4 : 2)
            guard let t = tensors[name + "." + suffix], t.packed == packed,
                  Int(t.rows) == n, Int(t.columns) == columns, files.indices.contains(t.shard),
                  t.byte_offset >= 0, t.byte_offset % 4 == 0 else { throw Failure("Invalid " + name) }
            let shard = osc_shard(handle, t.shard)
            guard let p = shard.data, t.byte_offset <= shard.bytes - size else {
                throw Failure("Invalid extent for " + name)
            }
            digest.update(bufferPointer: UnsafeRawBufferPointer(start: p.advanced(by: t.byte_offset), count: size))
            let lo = t.byte_offset / 4
            let view = files[t.shard][lo..<(lo + size / 4)]
            return (packed ? view : view.view(dtype: .bfloat16)).reshaped(n, columns)
        }
        let pair = try Product(weight: read("weight", packed: true),
                               scales: read("scales", packed: false), biases: read("biases", packed: false))
        eval(pair.weight, pair.scales, pair.biases)
        return (pair, digest.finalize().map { String(format: "%02x", $0) }.joined())
    }
}

@main private enum PairProbe {
    static let names = ["packed", "separate", "pairZ", "pairX"]
    // Each method appears twice in each slot, with balanced predecessors.
    static let orders = [[0,1,3,2], [1,2,0,3], [2,3,1,0], [3,0,2,1],
                         [0,2,3,1], [2,1,0,3], [1,3,2,0], [3,0,1,2]]

    static func measure(_ products: [Product], hashes: [String], layer: Int, roles: [String],
                        m: Int, n: Int, phase: String) throws {
        let seed = 17 + 5120 + m
        let x = MLXRandom.normal([1, m, 5120], key: MLXRandom.key(UInt64(seed))).asType(.bfloat16)
        eval(x)
        func outputs(_ method: Int) throws -> [MLXArray] {
            switch method {
            case 0:
                return products.map {
                    quantizedMM(x, $0.weight, scales: $0.scales, biases: $0.biases,
                                transpose: true, groupSize: 64, bits: 4)
                }
            case 1:
                return products.map { M5Packed.run("naxlocal64", x, $0.weight, $0.scales, $0.biases) }
            default:
                guard let result = M5UnifiedPair.run(names[method], x, products[0], products[1]) else {
                    throw Failure("Paired dispatch was unavailable")
                }
                return result
            }
        }
        let reference = try outputs(0)
        eval(reference)
        guard reference.count == 2, reference.allSatisfy({
            $0.shape == [1, m, n] && $0.dtype == .bfloat16 && isFinite($0).all().item(Bool.self)
        }) else { throw Failure("Invalid reference outputs") }
        let bits = reference.map { $0.view(dtype: .uint16) }
        eval(bits)
        func differences(_ y: [MLXArray]) throws -> [Int] {
            guard y.count == 2, y.allSatisfy({ $0.shape == [1, m, n] && $0.dtype == .bfloat16 })
            else { throw Failure("Unexpected output shape or dtype") }
            return y.indices.map { i in
                (bits[i] .!= y[i].view(dtype: .uint16)).asType(.int32).sum().item(Int.self)
            }
        }
        var warm = [String: [Int]]()
        for i in names.indices {
            warm[names[i]] = try autoreleasepool { try differences(outputs(i)) }
        }
        var trials = [[String: Any]]()
        for order in orders {
            for i in order {
                try autoreleasepool {
                    MLX.Stream.gpu.synchronize()
                    let before = Memory.activeMemory
                    Memory.peakMemory = 0
                    let begin = DispatchTime.now().uptimeNanoseconds
                    let y = try outputs(i)
                    eval(y)
                    MLX.Stream.gpu.synchronize()
                    let ns = DispatchTime.now().uptimeNanoseconds - begin
                    let peak = Memory.peakMemory
                    let diff = try differences(y)
                    trials.append(["method":names[i], "ns":ns, "bf16_diff_count":diff.reduce(0, +),
                                   "bf16_diff_by_output":diff, "mlx_active_before":before,
                                   "mlx_peak_active":peak, "mlx_peak_growth_bytes":max(0, peak - before)])
                }
            }
        }
        let row: [String: Any] = [
            "phase":phase, "device":"Apple M5 Pro", "ram_bytes":ProcessInfo.processInfo.physicalMemory,
            "methods":names, "layer":layer, "projections":roles, "weights_sha256":hashes,
            "m":m, "k":5120, "n":n, "seed":seed, "values":2*m*n, "input":"normal_bf16",
            "warmup_bf16_diff_count":warm.mapValues { $0.reduce(0, +) },
            "warmup_bf16_diff_by_output":warm, "trials":trials
        ]
        var data = try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys])
        data.append(10)
        FileHandle.standardOutput.write(data)
    }

    static func main() throws {
        let args = CommandLine.arguments
        guard args.count == 2, ["screen", "full"].contains(args[1]),
              MTLCreateSystemDefaultDevice()?.name == "Apple M5 Pro",
              let path = ProcessInfo.processInfo.environment["OSCILLA_MODEL_DIR"], !path.isEmpty
        else { throw Failure("Run OSCILLA_MODEL_DIR=../qwen/profile bench screen|full on Apple M5 Pro") }
        let screen = args[1] == "screen"
        let checkpoint = try Checkpoint(path)
        let files = try checkpoint.views()
        let layers = screen ? [0] : [0, 19, 38]
        let rows = screen ? [2048, 2043] : [2048, 2047, 2044, 2043]
        let pairs = [("mlp", ["gate_proj", "up_proj"], 17408), ("self_attn", ["k_proj", "v_proj"], 1024)]
        for layer in layers {
            for (block, roles, n) in pairs {
                let loaded = try roles.map {
                    try checkpoint.load("model.layers.\(layer).\(block)." + $0, files: files, n: n)
                }
                for m in rows {
                    try autoreleasepool {
                        try measure(loaded.map { $0.0 }, hashes: loaded.map { $0.1 }, layer: layer,
                                    roles: roles, m: m, n: n, phase: args[1])
                    }
                    Memory.clearCache()
                }
            }
        }
        MLX.Stream.gpu.synchronize()
    }
}
