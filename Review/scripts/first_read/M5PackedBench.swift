// Standalone, one candidate per process. From the disposable pbench with
// the same Release bundle links as M5Products in the m5packed directory:
//   swiftc -O -whole-module-optimization -parse-as-library -swift-version 5 \
//     -package-name BaselineBench -target arm64-apple-macos14.0 -I lib \
//     -I headers/Cmlx -I headers/shims -I headers/c inputs/M5PackedBench.swift \
//     inputs/M5Packed.swift inputs/M5PackedSource.swift lib/*.o \
//     -Xlinker -dead_strip -Xlinker -rpath -Xlinker /usr/lib/swift -lc++ \
//     -framework Accelerate -framework Metal -o m5packed/bench
//   OSCILLA_MODEL_DIR=../qwen/profile m5packed/bench screen nax64 > nax64-screen.jsonl
//   OSCILLA_MODEL_DIR=../qwen/profile m5packed/bench full nax64 > nax64-full.jsonl
// m5_packed_report.py replays the measurements and compares candidates.
import CryptoKit
import Darwin
import Foundation
import Metal
import MLX
import OscillaEngine
import OscillaKernels

private struct BenchError: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

private struct Projection {
    let w, s, b: MLXArray
    let sha256: String
}

// Use the original engine's mapped shard storage. Retaining this owner in
// the MLXArray finalizers keeps the source addresses valid through eval.
private final class MappedCheckpoint {
    let handle: OpaquePointer

    init(_ path: String) throws {
        guard let h = osc_open(path, KernelSource.all) else {
            throw BenchError(String(cString: osc_error()))
        }
        handle = h
    }
    deinit { osc_close(handle) }

    func projections(layers: [Int]) throws -> [String: Projection] {
        let c = osc_config(handle)
        guard c.hidden == 5120, c.intermediate == 17408, c.kv_heads == 8, c.layers == 40,
              c.heads == 40, c.yarn_factor == 4, osc_shard_count(handle) == 2 else {
            throw BenchError("Expected the extended Qwen3-14B checkpoint")
        }
        let shards = (0..<osc_shard_count(handle)).map { osc_shard(handle, $0) }
        let files = try shards.map { shard -> MLXArray in
            guard let p = shard.data, shard.bytes % 4 == 0 else { throw BenchError("Invalid shard") }
            return MLXArray(rawPointer: p, [shard.bytes/4], dtype: .uint32) { [self] in
                withExtendedLifetime(self) {}
            }
        }
        var tensors: [String: OscTensor] = [:]
        for i in 0..<osc_tensor_count(handle) {
            let t = osc_tensor(handle, i)
            tensors[String(cString: t.name)] = t
        }
        var result: [String: Projection] = [:]
        for layer in layers {
            for role in ["gate_proj", "up_proj"] {
                let name = "model.layers.\(layer).mlp.\(role)"
                var digest = SHA256()
                func read(_ key: String, packed: Bool) throws -> MLXArray {
                    let columns = packed ? 640 : 80
                    let bytes = 17408 * columns * (packed ? 4 : 2)
                    guard let t = tensors[name + "." + key], t.packed == packed, t.rows == 17408,
                          Int(t.columns) == columns, files.indices.contains(t.shard),
                          let p = shards[t.shard].data, t.byte_offset % 4 == 0, t.byte_offset >= 0,
                          t.byte_offset <= shards[t.shard].bytes - bytes else {
                        throw BenchError("Unexpected affine4 tensor \(name).\(key)")
                    }
                    // Bind cross-mode comparisons to these exact weight, scale and bias bytes.
                    digest.update(bufferPointer: UnsafeRawBufferPointer(
                        start: p.advanced(by: t.byte_offset), count: bytes))
                    let start = t.byte_offset/4
                    let raw = files[t.shard][start..<(start + bytes/4)]
                    let data = packed ? raw : raw.view(dtype: .bfloat16)
                    return data.reshaped(17408, columns)
                }
                let w = try read("weight", packed: true)
                let s = try read("scales", packed: false)
                let b = try read("biases", packed: false)
                eval(w, s, b)
                let hex = digest.finalize().map { String(format: "%02x", $0) }.joined()
                result[name] = Projection(w: w, s: s, b: b, sha256: hex)
            }
        }
        return result
    }
}

@main private enum M5PackedBench {
    // Each method occurs twice in each slot and precedes each other method equally.
    static let orders = [[0,1,2], [1,2,0], [2,0,1], [2,1,0], [1,0,2], [0,2,1]]

    static func measure(_ p: Projection, layer: Int, role: String, m: Int,
                        mode: String, phase: String, device: String) throws {
        let (k, n) = (5120, 17408)
        let seed = 17 + k + m
        let x = MLXRandom.normal([1, m, k], key: MLXRandom.key(UInt64(seed))).asType(.bfloat16)
        eval(x)
        let names = ["packed", "transient", mode]
        func product(_ method: Int) -> MLXArray {
            switch method {
            case 0:
                return quantizedMM(x, p.w, scales: p.s, biases: p.b, transpose: true, groupSize: 64, bits: 4)
            case 1:
                let dense = dequantized(p.w, scales: p.s, biases: p.b, groupSize: 64, bits: 4, dtype: .bfloat16)
                return matmul(x, dense.T)
            default:
                return M5Packed.run(mode, x, p.w, p.s, p.b)
            }
        }
        let reference = product(0)
        eval(reference)
        guard reference.shape == [1, m, n], reference.dtype == .bfloat16,
              isFinite(reference).all().item(Bool.self) else {
            throw BenchError("Invalid packed reference")
        }
        let bits = reference.view(dtype: .uint16)
        eval(bits)
        func differences(_ y: MLXArray) throws -> Int {
            guard y.shape == reference.shape, y.dtype == reference.dtype else {
                throw BenchError("Output shape or dtype changed")
            }
            // Include signed zeros. Every nonfinite value also differs from the finite control.
            return (bits .!= y.view(dtype: .uint16)).asType(.int32).sum().item(Int.self)
        }
        var warmup: [String: Int] = [:]
        for i in names.indices {
            warmup[names[i]] = try autoreleasepool { try differences(product(i)) }
        }
        var trials: [[String: Any]] = []
        for order in orders {
            for i in order {
                try autoreleasepool {
                    MLX.Stream.gpu.synchronize()
                    let before = Memory.activeMemory
                    Memory.peakMemory = 0
                    let start = DispatchTime.now().uptimeNanoseconds
                    let y = product(i)
                    eval(y)
                    MLX.Stream.gpu.synchronize()
                    let ns = DispatchTime.now().uptimeNanoseconds - start
                    // Capture allocator counters before the comparison creates temporaries.
                    let peak = Memory.peakMemory
                    let active = Memory.activeMemory
                    let cache = Memory.cacheMemory
                    let diff = try differences(y)
                    trials.append(["method": names[i], "ns": ns, "bf16_diff_count": diff,
                                   "mlx_active_before": before, "mlx_peak_active": peak,
                                   "mlx_active_after": active, "mlx_cached_after": cache])
                }
            }
        }
        var usage = rusage()
        guard getrusage(RUSAGE_SELF, &usage) == 0 else { throw BenchError("getrusage failed") }
        // Darwin's ru_maxrss is in bytes, cumulative for this process across
        // all methods, configuration, JIT compilation and correctness checks.
        let row: [String: Any] = [
            "phase": phase, "mode": mode, "device": device, "ram_bytes": ProcessInfo.processInfo.physicalMemory,
            "os": ProcessInfo.processInfo.operatingSystemVersionString,
            "layer": layer, "projection": role, "m": m, "n": n, "k": k,
            "input": "normal_bf16", "seed": seed, "values": reference.size,
            "weights_sha256": p.sha256, "affine4_bytes": p.w.nbytes + p.s.nbytes + p.b.nbytes,
            "weight_bytes_bf16": 2*k*n, "process_peak_rss_bytes": usage.ru_maxrss,
            "warmup_bf16_diff_count": warmup, "trials": trials
        ]
        var line = try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys])
        line.append(10)
        FileHandle.standardOutput.write(line)
    }

    static func main() throws {
        let args = CommandLine.arguments
        guard args.count == 3, ["screen", "full"].contains(args[1]), M5Packed.modes.contains(args[2]),
              let path = ProcessInfo.processInfo.environment["OSCILLA_MODEL_DIR"], !path.isEmpty else {
            throw BenchError("Usage: OSCILLA_MODEL_DIR=../qwen/profile bench screen|full MODE \(M5Packed.modes)")
        }
        guard let device = MTLCreateSystemDefaultDevice(), device.name == "Apple M5 Pro" else {
            throw BenchError("Expected Apple M5 Pro")
        }
        let screen = args[1] == "screen"
        let layers = screen ? [0] : [0, 19, 38]
        let views = try MappedCheckpoint(path).projections(layers: layers)
        for layer in layers {
            for role in ["gate_proj", "up_proj"] {
                let name = "model.layers.\(layer).mlp.\(role)"
                guard let p = views[name] else { throw BenchError("No \(name)") }
                let rows = screen ? [role == "gate_proj" ? 2048 : 2043] : [2048, 2047, 2044, 2043]
                for m in rows {
                    try autoreleasepool {
                        try measure(p, layer: layer, role: role, m: m, mode: args[2],
                                    phase: args[1], device: device.name)
                    }
                    Memory.clearCache()
                }
            }
        }
        MLX.Stream.gpu.synchronize()
    }
}
