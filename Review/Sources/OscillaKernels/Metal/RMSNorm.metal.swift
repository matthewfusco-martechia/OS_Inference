// EXP-0031 kernel family: RMSNorm over rows of length D <= 4096 (input norm, post-attention norm, q_norm, k_norm,
// final norm).
//
// Arithmetic order deliberately identical to MLX's rms_single_row (mlx/backend/metal/kernels/rms_norm.metal, MIT,
// Copyright Apple Inc.): N_READS values per thread, fp32 sum of squares, simd_sum, cross-simdgroup sum through
// threadgroup memory (zero-initialised 32 slots, then simd_sum), precise::rsqrt(sum / D + eps), and the output
// `w * T(x * inv)` computed in T. Threadgroup size = ceil(D / N_READS) rounded up to 32, as MLX dispatches it.
// Requires D % N_READS == 0 (checked on the host). One threadgroup per row.
extension KernelSource {
    static let rmsNorm = #"""
    template <typename T, int N_READS>
    [[kernel]] void rms_norm(
        const device T* x [[buffer(0)]],
        const device T* w [[buffer(1)]],
        device T* out [[buffer(2)]],
        constant float& eps [[buffer(3)]],
        constant uint& axis_size [[buffer(4)]],
        uint gid [[threadgroup_position_in_grid]],
        uint lid [[thread_position_in_threadgroup]],
        uint simd_lane_id [[thread_index_in_simdgroup]],
        uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
      threadgroup float local_inv_mean[1];
      threadgroup float local_sums[32];

      float acc = 0;
      float thread_x[N_READS];
      const bool active = lid * N_READS < axis_size;
      x += gid * size_t(axis_size) + lid * N_READS;
      w += lid * N_READS;
      if (active) {
        for (int i = 0; i < N_READS; i++) {
          thread_x[i] = x[i];
          acc += thread_x[i] * thread_x[i];
        }
      }
      acc = simd_sum(acc);
      if (simd_group_id == 0) {
        local_sums[simd_lane_id] = 0;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (simd_lane_id == 0) {
        local_sums[simd_group_id] = acc;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (simd_group_id == 0) {
        acc = simd_sum(local_sums[simd_lane_id]);
        if (simd_lane_id == 0) {
          local_inv_mean[0] = metal::precise::rsqrt(acc / axis_size + eps);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      out += gid * size_t(axis_size) + lid * N_READS;
      if (active) {
        for (int i = 0; i < N_READS; i++) {
          out[i] = w[i] * static_cast<T>(thread_x[i] * local_inv_mean[0]);
        }
      }
    }

    // Shared tail of the fused variants below: identical reduction and output to rms_norm above, starting from the
    // thread's N_READS values already in registers (as float, from T values).
    template <typename T, int N_READS>
    METAL_FUNC void rms_norm_tail(
        thread float* thread_x, float acc, const device T* w, device T* out, float eps, uint axis_size, bool active,
        threadgroup float* local_inv_mean, threadgroup float* local_sums, uint simd_lane_id, uint simd_group_id) {
      acc = simd_sum(acc);
      if (simd_group_id == 0) {
        local_sums[simd_lane_id] = 0;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (simd_lane_id == 0) {
        local_sums[simd_group_id] = acc;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (simd_group_id == 0) {
        acc = simd_sum(local_sums[simd_lane_id]);
        if (simd_lane_id == 0) {
          local_inv_mean[0] = metal::precise::rsqrt(acc / axis_size + eps);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (active) {
        for (int i = 0; i < N_READS; i++) {
          out[i] = w[i] * static_cast<T>(thread_x[i] * local_inv_mean[0]);
        }
      }
    }

    // Static-plan variant (S3): residual add fused with the following RMSNorm, one row. h = a + b is computed in T
    // and stored (as the separate add kernel does), then normalised from the same T values (as rms_norm reading h
    // does). Bit-identical to add followed by rms_norm.
    template <typename T, int N_READS>
    [[kernel]] void add_rms_norm(
        const device T* a [[buffer(0)]],
        const device T* b [[buffer(1)]],
        const device T* w [[buffer(2)]],
        device T* h [[buffer(3)]],
        device T* out [[buffer(4)]],
        constant float& eps [[buffer(5)]],
        constant uint& axis_size [[buffer(6)]],
        uint gid [[threadgroup_position_in_grid]],
        uint lid [[thread_position_in_threadgroup]],
        uint simd_lane_id [[thread_index_in_simdgroup]],
        uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
      threadgroup float local_inv_mean[1];
      threadgroup float local_sums[32];
      float acc = 0;
      float thread_x[N_READS];
      const bool active = lid * N_READS < axis_size;
      const uint o = gid * axis_size + lid * N_READS;  // S5: threadgroup g = row g
      if (active) {
        for (int i = 0; i < N_READS; i++) {
          T hv = a[o + i] + b[o + i];
          h[o + i] = hv;
          thread_x[i] = hv;
          acc += thread_x[i] * thread_x[i];
        }
      }
      rms_norm_tail<T, N_READS>(thread_x, acc, w + lid * N_READS, out + o, eps, axis_size, active, local_inv_mean,
          local_sums, simd_lane_id, simd_group_id);
    }

    // Static-plan variant (S3): q_norm and k_norm in one dispatch: rows [0, nq) of q with wq, then rows of k with wk.
    template <typename T, int N_READS>
    [[kernel]] void rms_norm_qk(
        const device T* q [[buffer(0)]],
        const device T* k [[buffer(1)]],
        const device T* wq [[buffer(2)]],
        const device T* wk [[buffer(3)]],
        device T* qn [[buffer(4)]],
        device T* kn [[buffer(5)]],
        constant float& eps [[buffer(6)]],
        constant uint& axis_size [[buffer(7)]],
        constant uint& nq [[buffer(8)]],
        uint gid [[threadgroup_position_in_grid]],
        uint lid [[thread_position_in_threadgroup]],
        uint simd_lane_id [[thread_index_in_simdgroup]],
        uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
      threadgroup float local_inv_mean[1];
      threadgroup float local_sums[32];
      const bool isq = gid < nq;
      const uint row = isq ? gid : gid - nq;
      const device T* x = (isq ? q : k) + row * size_t(axis_size) + lid * N_READS;
      device T* out = (isq ? qn : kn) + row * size_t(axis_size) + lid * N_READS;
      const device T* w = (isq ? wq : wk) + lid * N_READS;
      float acc = 0;
      float thread_x[N_READS];
      const bool active = lid * N_READS < axis_size;
      if (active) {
        for (int i = 0; i < N_READS; i++) {
          thread_x[i] = x[i];
          acc += thread_x[i] * thread_x[i];
        }
      }
      rms_norm_tail<T, N_READS>(thread_x, acc, w, out, eps, axis_size, active, local_inv_mean, local_sums,
          simd_lane_id, simd_group_id);
    }

    template [[host_name("add_rms_norm_n4_bf16")]] [[kernel]] void add_rms_norm<bfloat16_t, 4>(
        const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*,
        device bfloat16_t*, constant float&, constant uint&, uint, uint, uint, uint);
    template [[host_name("rms_norm_qk_n4_bf16")]] [[kernel]] void rms_norm_qk<bfloat16_t, 4>(
        const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
        device bfloat16_t*, device bfloat16_t*, constant float&, constant uint&, constant uint&, uint, uint, uint,
        uint);

    template [[host_name("rms_norm_n4_bf16")]] [[kernel]] void rms_norm<bfloat16_t, 4>(
        const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, constant float&, constant uint&,
        uint, uint, uint, uint);
    """#
}
