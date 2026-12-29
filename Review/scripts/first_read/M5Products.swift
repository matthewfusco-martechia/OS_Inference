// From pbench, with this file copied into inputs/, using the original Release libraries
//   mkdir -p m5products
//   for b in ../qwen/Apps/BaselineBench/.build/xcode/Build/Products/Release/*.bundle; do
//       ln -sfn "../$b" "m5products/$(basename "$b")"
//   done
//   swiftc -O -whole-module-optimization -parse-as-library -swift-version 5 \
//     -package-name BaselineBench -target arm64-apple-macos14.0 -I lib \
//     -I headers/Cmlx -I headers/shims -I headers/c inputs/M5Products.swift lib/*.o \
//     -Xlinker -dead_strip -Xlinker -rpath -Xlinker /usr/lib/swift -lc++ \
//     -framework Accelerate -framework Metal -o m5products/products
//   OSCILLA_MODEL_DIR=../qwen/profile m5products/products 0 > products.jsonl
//
// The optional layer index defaults to 0. The final layer's FFN is lazy during
// prefill. Inputs are deterministic synthetic BF16 activations. Only preexpanded
// excludes weight expansion from its timer, as a limit for dense products.
import Foundation
import MLX
import OscillaEngine
import OscillaKernels

private struct ProductError: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

// Use the same mapped data and lifetime as NativeHandle.promptModel. Only the
// selected layer's nine arrays become inputs to the product experiments.
private final class Checkpoint {
    let handle: OpaquePointer

    init(_ directory: String) throws {
        guard let model = osc_open(directory, KernelSource.all) else {
            throw ProductError(String(cString: osc_error()))
        }
        handle = model
    }
    deinit { osc_close(handle) }

    func mlp(_ layer: Int) throws -> [String: MLXArray] {
        let c = osc_config(handle)
        guard c.hidden == 5120, c.intermediate == 17408, c.kv_heads == 8,
              c.layers == 40, c.heads == 40, c.yarn_factor == 4 else {
            throw ProductError("Expected the extended Qwen3-14B profile")
        }
        let files = (0..<osc_shard_count(handle)).map { index in
            let s = osc_shard(handle, index)
            return MLXArray(rawPointer: s.data!, [s.bytes / 4], dtype: .uint32) { [self] in
                withExtendedLifetime(self) {}
            }
        }
        let prefix = "model.layers.\(layer).mlp."
        var views: [String: MLXArray] = [:]
        for index in 0..<osc_tensor_count(handle) {
            let t = osc_tensor(handle, index)
            let name = String(cString: t.name)
            guard name.hasPrefix(prefix) else { continue }
            let rows = Int(t.rows), columns = Int(t.columns)
            let start = t.byte_offset / 4, words = rows * columns / (t.packed ? 1 : 2)
            let raw = files[t.shard][start..<(start + words)]
            let data = t.packed ? raw : raw.view(dtype: .bfloat16)
            views[String(name.dropFirst(prefix.count))] = data.reshaped(rows, columns)
        }
        return views
    }
}

@main private enum M5Products {
    // All six permutations. Each method occupies each slot twice.
    static let names = ["packed", "transient", "preexpanded"]
    static let orders = [[0,1,2], [1,2,0], [2,0,1], [2,1,0], [1,0,2], [0,2,1]]

    static func measure(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray,
                        layer: Int, projection: String, m: Int) throws {
        let n = w.dim(0), k = w.dim(1) * 8
        let seed = 17 + k + m
        let x = MLXRandom.normal([1, m, k], key: MLXRandom.key(UInt64(seed))).asType(.bfloat16)
        func expand() -> MLXArray {
            dequantized(w, scales: s, biases: b, groupSize: 64, bits: 4, dtype: .bfloat16)
        }
        let dense = expand()
        eval(x, dense)
        func product(_ route: Int) -> MLXArray {
            switch route {
            case 0: return quantizedMM(x, w, scales: s, biases: b, transpose: true, groupSize: 64, bits: 4)
            case 1: return matmul(x, expand().T)
            default: return matmul(x, dense.T)
            }
        }

        let reference = product(0)
        eval(reference)
        guard reference.dtype == .bfloat16, reference.shape == [1, m, n],
              isFinite(reference).all().item(Bool.self) else {
            throw ProductError("Invalid packed reference")
        }
        let bits = reference.view(dtype: .uint16)
        func differences(_ output: MLXArray) throws -> Int {
            guard output.dtype == reference.dtype, output.shape == reference.shape else {
                throw ProductError("Product shape or dtype changed")
            }
            // Integer views also catch a change in the sign of zero.
            return (bits .!= output.view(dtype: .uint16)).asType(.int32).sum().item(Int.self)
        }
        var diffs = [0, try differences(product(1)), try differences(product(2))]
        var samples = Array(repeating: [Double](), count: 3)
        for order in orders {
            for route in order {
                try autoreleasepool {
                    MLX.Stream.gpu.synchronize()
                    let start = DispatchTime.now().uptimeNanoseconds
                    let y = product(route)
                    eval(y)
                    let elapsed = DispatchTime.now().uptimeNanoseconds - start
                    samples[route].append(Double(elapsed) / 1e6)
                    let diff = try differences(y)
                    diffs[route] = max(diffs[route], diff)
                }
            }
        }
        var row: [String: Any] = [
            "layer": layer, "projection": projection, "m": m, "n": n, "k": k,
            "seed": seed, "input": "normal_bf16", "weight_bytes_bf16": dense.nbytes,
            "values": reference.size, "all_exact": diffs.allSatisfy { $0 == 0 },
            "orders": orders.map { order in order.map { names[$0] } }
        ]
        for (i, name) in names.enumerated() {
            let sorted = samples[i].sorted()
            row[name + "_ms"] = (sorted[2] + sorted[3]) / 2
            row[name + "_samples_ms"] = samples[i]
            row[name + "_max_bf16_diff_count"] = diffs[i]
        }
        var line = try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys])
        line.append(10)
        FileHandle.standardOutput.write(line)
    }

    static func main() throws {
        let args = CommandLine.arguments
        guard args.count <= 2, let layer = Int(args.count == 2 ? args[1] : "0"),
              (0..<39).contains(layer), let path = ProcessInfo.processInfo.environment["OSCILLA_MODEL_DIR"],
              !path.isEmpty else {
            throw ProductError("Usage: OSCILLA_MODEL_DIR=../qwen/profile m5products/products [0...38]")
        }
        let views = try Checkpoint(path).mlp(layer)
        for projection in ["gate_proj", "up_proj", "down_proj"] {
            let (k, n) = projection == "down_proj" ? (17408, 5120) : (5120, 17408)
            guard let w = views[projection + ".weight"], let s = views[projection + ".scales"],
                  let b = views[projection + ".biases"], w.shape == [n, k / 8],
                  s.shape == [n, k / 64], b.shape == s.shape, w.dtype == .uint32,
                  s.dtype == .bfloat16, b.dtype == .bfloat16 else {
                throw ProductError("Unexpected affine4 weight metadata for \(projection)")
            }
            eval(w, s, b)
            for m in [2048, 2047, 2044, 2043] {
                try autoreleasepool {
                    try measure(w, s, b, layer: layer, projection: projection, m: m)
                }
                Memory.clearCache()
            }
        }
        MLX.Stream.gpu.synchronize()
    }
}
