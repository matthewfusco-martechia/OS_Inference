// EXP-0031 kernel family: embedding lookup of one token from a 4-bit group-64 quantized table, dequantized.
//
// Reads the token id from a GPU buffer (so a later round can feed the argmax output back without the host).
// Dequantization written as MLX's affine_dequantize for 4 bits (mlx/backend/metal/kernels/quantized.h, MIT,
// Copyright Apple Inc.): out = scale * q + bias computed in T. Grid: K / 8 threads (one uint32 word each).
extension KernelSource {
    static let embedding = #"""
    template <typename T, int GROUP>
    [[kernel]] void embed_q4(
        const device uint32_t* w [[buffer(0)]],
        const device T* scales [[buffer(1)]],
        const device T* biases [[buffer(2)]],
        const device uint32_t* token [[buffer(3)]],
        device T* out [[buffer(4)]],
        constant int& K [[buffer(5)]],
        uint i [[thread_position_in_grid]]) {
      const size_t row = token[0];
      const size_t oindex = size_t(i) * 8;
      T scale = scales[row * (K / GROUP) + oindex / GROUP];
      T bias = biases[row * (K / GROUP) + oindex / GROUP];
      uint val = w[row * (K / 8) + i];
      for (int j = 0; j < 8; j++) {
        uint8_t d = (val >> (4 * j)) & 0x0f;
        out[oindex + j] = scale * d + bias;
      }
    }

    // Static-plan variant (S3): embedding lookup fused with layer 0's input RMSNorm, one threadgroup of K / N_READS
    // threads. Each value is dequantised exactly as embed_q4 does (elementwise, so the thread mapping does not change
    // it), stored to x, and normalised from the same T values exactly as rms_norm (rms_norm_tail). The token id is
    // read on the GPU from the token ring slot bound at buffer 3.
    template <typename T, int GROUP, int N_READS>
    [[kernel]] void embed_rms_norm(
        const device uint32_t* w [[buffer(0)]],
        const device T* scales [[buffer(1)]],
        const device T* biases [[buffer(2)]],
        const device uint32_t* token [[buffer(3)]],
        const device T* nw [[buffer(4)]],
        device T* x [[buffer(5)]],
        device T* out [[buffer(6)]],
        constant int& K [[buffer(7)]],
        constant float& eps [[buffer(8)]],
        uint gid [[threadgroup_position_in_grid]],
        uint lid [[thread_position_in_threadgroup]],
        uint simd_lane_id [[thread_index_in_simdgroup]],
        uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
      threadgroup float local_inv_mean[1];
      threadgroup float local_sums[32];
      // S5: threadgroup g handles input row g (token[g]); decode dispatches one threadgroup.
      const size_t row = token[gid];
      x += size_t(gid) * K;
      out += size_t(gid) * K;
      float acc = 0;
      float thread_x[N_READS];
      const bool active = int(lid) * N_READS < K;
      const uint o = lid * N_READS;
      if (active) {
        for (int i = 0; i < N_READS; i++) {
          const size_t idx = o + i;
          T scale = scales[row * (K / GROUP) + idx / GROUP];
          T bias = biases[row * (K / GROUP) + idx / GROUP];
          uint val = w[row * (K / 8) + idx / 8];
          uint8_t d = (val >> (4 * (idx % 8))) & 0x0f;
          T v = scale * d + bias;
          x[idx] = v;
          thread_x[i] = v;
          acc += thread_x[i] * thread_x[i];
        }
      }
      rms_norm_tail<T, N_READS>(thread_x, acc, nw + o, out + o, eps, uint(K), active, local_inv_mean, local_sums,
          simd_lane_id, simd_group_id);
    }

    template [[host_name("embed_rms_norm_g64_n4_bf16")]] [[kernel]] void embed_rms_norm<bfloat16_t, 64, 4>(
        const device uint32_t*, const device bfloat16_t*, const device bfloat16_t*, const device uint32_t*,
        const device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, constant int&, constant float&, uint, uint,
        uint, uint);

    template [[host_name("embed_q4_g64_bf16")]] [[kernel]] void embed_q4<bfloat16_t, 64>(
        const device uint32_t*, const device bfloat16_t*, const device bfloat16_t*, const device uint32_t*,
        device bfloat16_t*, constant int&, uint);
    """#
}
