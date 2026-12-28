// Opt-in experiments for the 40-query-head, 8-KV-head Qwen3-14B prompt path.
// The session still owns the model/profile and request checks. Returning nil
// lets the cache wrapper take the ordinary path on the already-appended rows.
import Foundation
import Metal
import MLX

enum M5AttentionNext {
    static let device = MTLCreateSystemDefaultDevice()?.name
    static let modes: [String] = {
        let ram = ProcessInfo.processInfo.physicalMemory
        if device == "Apple M5 Pro", ram == UInt64(48) << 30,
           !M5AttentionNextSource.resident.isEmpty {
            return ["token", "vector", "resident"]
        }
        if device == "Apple M4", ram == UInt64(24) << 30 {
            return ["token", "vector", "tile"]
        }
        return []
    }()

    // Prior single-pass converter. It expands one word each of K/V per
    // thread, then MLX runs its stock causal attention over the two views.
    private static let token = MLXFast.metalKernel(
        name: "oscilla_m5_staged_kv_token",
        inputNames: M5AttentionNextSource.inputs, outputNames: M5AttentionNextSource.outputs,
        source: M5AttentionNextSource.token, ensureRowContiguous: false)

    // Decode two adjacent words with one scale/bias read. A 16-channel
    // segment never straddles an affine group. Read the two 32-bit words
    // before unpacking their byte pairs. Adjacent lanes store two aligned
    // vectors each, covering the full token without a trailing partial word.
    private static let conversion = """
        METAL_FUNC void oscilla_expand16(
            const device uint* codes, const device bfloat16_t* scales,
            const device bfloat16_t* biases, const device bfloat16_t* live,
            const constant int64_t* strides, device bfloat16_t* dense,
            uint x, uint row, uint past, uint capacity) {
          const uint head = x >> 3, segment = x & 7u;
          const uint dst = (row * 64u + x) * 2u;
          if (row < past) {
            const uint src = ((head * capacity + row) * 8u + segment) * 2u;
            const uint2 words = uint2(codes[src], codes[src + 1u]);
            const bfloat16_t s = scales[src >> 3], b = biases[src >> 3];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) {
              const uchar4 bytes = as_type<uchar4>(words[i]);
              const uchar4 low = bytes & uchar4(15), high = bytes >> uchar4(4);
              vec<bfloat16_t, 8> part;
              #pragma clang loop unroll(full)
              for (uint j = 0; j < 4; ++j) {
                part[2*j] = s * low[j] + b;
                part[2*j + 1] = s * high[j] + b;
              }
              ((device vec<bfloat16_t, 8>*)dense)[dst+i] = part;
            }
          } else {
            const int64_t pos = head * strides[1] + (row - past) * strides[2]
                + segment * 16u * strides[3];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) {
              vec<bfloat16_t, 8> part;
              #pragma clang loop unroll(full)
              for (uint j = 0; j < 8; ++j) {
                part[j] = live[pos + (8*i + j) * strides[3]];
              }
              ((device vec<bfloat16_t, 8>*)dense)[dst+i] = part;
            }
          }
        }
        """

    private static func makeConverter(_ split: Bool) -> MLXFast.MLXFastKernel {
        let key = """
            oscilla_expand16(keyCodes, keyScales, keyBias, currentK, currentK_strides,
                             denseK, x, row, past, capacity);
            """
        let value = """
            oscilla_expand16(valCodes, valScales, valBias, currentV, currentV_strides,
                             denseV, x, row, past, capacity);
            """
        let dispatch = split ? "if (lane < 64u) { \(key) } else { \(value) }" : key + "\n" + value
        return MLXFast.metalKernel(
            name: split ? "oscilla_kv16_split" : "oscilla_kv16_joint",
            inputNames: M5AttentionNextSource.inputs, outputNames: M5AttentionNextSource.outputs,
            source: """
                const uint row = thread_position_in_grid.y, lane = thread_position_in_grid.x;
                const uint x = lane & 63u, capacity = uint(keyCodes_shape[2]);
                const uint past = uint(bounds[0]);
                \(dispatch)
                """,
            header: conversion, ensureRowContiguous: false)
    }

    private static let vector = makeConverter(false)
    private static let tile = makeConverter(true)

    // This static is never initialized on an M4. Hold a thread-local Q
    // panel across all 32-key updates, retaining the native NAX reduction.
    private static let resident = MLXFast.metalKernel(
        name: "oscilla_m5_q_resident",
        inputNames: ["q", "tokenK", "tokenV", "scaleIn"], outputNames: ["resultRows"],
        source: """
            oscilla_q_resident<bfloat16_t>(
                q, tokenK, tokenV, resultRows, q_shape[2], tokenK_shape[1], scaleIn[0],
                q_strides, threadgroup_position_in_grid, simdgroup_index_in_threadgroup);
            """,
        header: M5AttentionNextSource.resident, ensureRowContiguous: false)

    // Use the six complete, contiguous physical buffers from innerState().
    // The two live tensors may have different head and token pitches.
    static func convert(_ mode: String, _ state: [MLXArray], _ keys: MLXArray,
                        _ values: MLXArray, _ start: Int) -> [MLXArray]? {
        guard modes.contains(mode), MLX.Device.defaultDevice().deviceType == .gpu,
              keys.ndim == 4, state.count == 6, state[0].ndim == 4,
              keys.dtype == .bfloat16, values.dtype == .bfloat16 else { return nil }
        let m = keys.dim(2), capacity = state[0].dim(2)
        guard [2048, 2047, 2044, 2043].contains(m), keys.shape == [1, 8, m, 128],
              keys.shape == values.shape, start > 0, start <= capacity - m,
              capacity <= 131072 else { return nil }
        for i in state.indices {
            let codes = i % 3 == 0
            guard state[i].shape == [1, 8, capacity, codes ? 16 : 2],
                  state[i].dtype == (codes ? .uint32 : .bfloat16) else { return nil }
        }
        let end = start + m, shape = [1, end, 8, 128]
        let kernel: MLXFast.MLXFastKernel
        let threads: Int
        switch mode {
        case "token": kernel = token; threads = 128
        case "vector", "resident": kernel = vector; threads = 64
        case "tile": kernel = tile; threads = 128
        default: return nil
        }
        let bounds = MLXArray([Int32(start), Int32(end)])
        return kernel(state + [keys, values, bounds], grid: (threads, end, 1), threadGroup: (threads, 1, 1),
                      outputShapes: [shape, shape], outputDTypes: [.bfloat16, .bfloat16])
    }

    // Same input order as M5Attention.run. Q is the RoPE output with unit
    // stride in D. Avoid querying unevaluated Swift-side array strides.
    static func run(_ mode: String, _ q: MLXArray, _ state: [MLXArray], _ keys: MLXArray,
                    _ values: MLXArray, _ start: Int, _ scale: Float) -> MLXArray? {
        guard q.ndim == 4, q.shape == [1, 40, q.dim(2), 128], q.dtype == .bfloat16,
              keys.ndim == 4, keys.dim(2) == q.dim(2), scale.isFinite, scale > 0,
              let dense = convert(mode, state, keys, values, start) else { return nil }
        if mode == "resident" {
            let m = q.dim(2)
            return resident([q, dense[0], dense[1], MLXArray([scale])],
                            grid: (((m + 63) / 64) * 32, 160, 1), threadGroup: (32, 4, 1),
                            outputShapes: [[1, m, 40, 128]], outputDTypes: [.bfloat16])[0]
                .transposed(0, 2, 1, 3)
        }
        return MLXFast.scaledDotProductAttention(
            queries: q, keys: dense[0].transposed(0, 2, 1, 3), values: dense[1].transposed(0, 2, 1, 3),
            scale: scale, mask: .causal)
    }
}
