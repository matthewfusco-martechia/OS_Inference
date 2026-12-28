// Experimental causal SDPA bridge. Compile with the generated
// M5AttentionSource.swift in either the isolated probe or the session module.
import CryptoKit
import Darwin
import Foundation
import Metal
import MLX

enum M5Attention {
    static let modes = ["nax64"]

    static let supportedHost: Bool = {
        var name = [CChar](repeating: 0, count: 256)
        var size = name.count
        let status = name.withUnsafeMutableBytes {
            sysctlbyname("machdep.cpu.brand_string", $0.baseAddress, &size, nil, 0)
        }
        guard status == 0, size > 1, size <= name.count, name[size-1] == 0 else { return false }
        return String(cString: name) == "Apple M5 Pro"
            && ProcessInfo.processInfo.physicalMemory == (UInt64(48) << 30)
            && MTLCreateSystemDefaultDevice()?.name == "Apple M5 Pro"
    }()

    // The experiment runner certifies the full shards. At model construction
    // also bind the adapter to the same Qwen3-14B affine4 configuration and index.
    static func matchesProfile(_ config: Data, _ directory: URL) -> Bool {
        func digest(_ data: Data) -> String {
            SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        }
        guard supportedHost,
              digest(config) == "f6a86cac8d4814282861df89eea3ddfe6a80d9e953bb5d1bcf717bd8be030fc2",
              let index = try? Data(contentsOf: directory.appendingPathComponent("model.safetensors.index.json"))
        else { return false }
        return digest(index) == "eb522fa2269e4a958bf625765bccde4a0677895a09eed23cdd8d1760dfc0259c"
    }

    private static let kernel = MLXFast.metalKernel(
        name: "oscilla_m5_attention_nax64",
        inputNames: M5AttentionSource.inputs, outputNames: M5AttentionSource.outputs,
        source: M5AttentionSource.body, header: M5AttentionSource.header,
        ensureRowContiguous: false)

    // Pass the six physical affine4 buffers from packed.innerState(), in K/V
    // order followed within each by scales and biases. Trimmed views have a
    // different head pitch. The live Q, K and V are unit-stride in D and may
    // be transposed across heads and tokens. Their actual strides are read
    // in Metal, since Swift-side strides are unstable before MLX evaluation.
    static func run(_ mode: String, _ queries: MLXArray, _ state: [MLXArray],
                    _ keys: MLXArray, _ values: MLXArray, _ start: Int, _ scale: Float) -> MLXArray? {
        guard modes.contains(mode), queries.ndim == 4, state.count == 6, state[0].ndim == 4,
              queries.dtype == .bfloat16, keys.dtype == .bfloat16, values.dtype == .bfloat16,
              scale.isFinite, scale > 0 else { return nil }
        let m = queries.dim(2), capacity = state[0].dim(2)
        guard [2048, 2047, 2044, 2043].contains(m), queries.shape == [1, 40, m, 128],
              keys.shape == [1, 8, m, 128], values.shape == keys.shape,
              capacity <= 131072, start >= 0, start <= capacity - m,
              supportedHost, MLX.Device.defaultDevice().deviceType == .gpu else { return nil }
        for i in state.indices {
            let codes = i % 3 == 0
            guard state[i].shape == [1, 8, capacity, codes ? 16 : 2],
                  state[i].dtype == (codes ? .uint32 : .bfloat16) else { return nil }
        }
        let inputs = [queries, keys, values] + state + [MLXArray([Int32(start)]), MLXArray([scale])]
        let y = kernel(inputs, grid: (((m + 63) / 64) * 32, 160, 1), threadGroup: (32, 4, 1),
                       outputShapes: [[1, m, 40, 128]], outputDTypes: [.bfloat16])[0]
        // Return the public attention layout. Qwen's transpose back to token
        // order for its output projection then cancels this view.
        return y.transposed(0, 2, 1, 3)
    }
}
