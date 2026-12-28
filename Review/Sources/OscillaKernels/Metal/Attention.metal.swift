// EXP-0031 kernel family: attention of ONE query position over the KV cache, grouped-query (decode).
//
// Arithmetic identical to MLX's single-pass sdpa_vector (mlx/backend/metal/kernels/sdpa_vector.h, MIT, Copyright
// Apple Inc.), no mask, no sinks: one threadgroup per query head with BN simdgroups x 32 lanes; lane owns D/32
// dimensions; q pre-multiplied by the scale in fp32 (not re-rounded); simdgroup g visits keys g, g+BN, ...; online
// softmax with fast::exp in fp32; V accumulated in fp32; cross-simdgroup combine through threadgroup memory; one
// rounding to T.
// Two-pass variant (sdpa_two_pass_1 / _2): arithmetic identical to MLX's sdpa_vector_2pass_1 / sdpa_vector_2pass_2
// (same file), which MLX selects for long contexts with a device-dependent rule and block count; the host mirrors
// that rule (AttentionPolicy in MetalContext.swift) so the summation partition is the same as MLX's on the same GPU
// class. Pass 1: threadgroup per (kv head, block), one simdgroup per query head of the group, block b visits keys
// b, b + blocks, ...; writes the UNNORMALISED partial output rounded to T, plus fp32 running sum and max. Pass 2:
// one threadgroup per query head combines the partials exactly as MLX does. (MLX's TK-way prefetch in pass 1 only
// reorders loads, not arithmetic, so it is omitted.)
// S5: grid y indexes query rows m (M-row verify): row m reads queries/writes out at offset m * n_q_heads * D and
// attends to N + row_base + m keys (causal among the new rows, since row m's own K/V is at position pos + m). With
// one row (grid y = 1, row_base = 0) this is the decode kernel unchanged; for every row the arithmetic is the
// one-row kernel's at that key count.
// Cache layout is given by strides: element (pos, kv_head, j) at pos * seq_stride + kv_head * kv_head_stride + j.
// Grid: n_q_heads threadgroups of BN * 32 threads (BN = 32 -> 1024 threads).
extension KernelSource {
    static let attention = #"""
    template <typename T, int D, int BN>
    [[kernel]] void sdpa_one_query(
        const device T* queries [[buffer(0)]],
        const device T* keys [[buffer(1)]],
        const device T* values [[buffer(2)]],
        device T* out [[buffer(3)]],
        constant int& gqa_factor [[buffer(4)]],
        constant int& N0 [[buffer(5)]],
        constant uint& kv_head_stride [[buffer(6)]],
        constant uint& seq_stride [[buffer(7)]],
        constant float& scale [[buffer(8)]],
        constant int& row_base [[buffer(9)]],
        uint3 tid [[threadgroup_position_in_grid]],
        uint3 tpg [[threadgroups_per_grid]],
        uint simd_gid [[simdgroup_index_in_threadgroup]],
        uint simd_lid [[thread_index_in_simdgroup]]) {
      constexpr int BD = 32;
      constexpr int PER = D / BD;
      typedef float U;
      const int row = row_base + int(tid.y);
      const int N = N0 + row;
      queries += row * int(tpg.x) * D;
      out += row * int(tpg.x) * D;

      thread U q[PER];
      thread U k[PER];
      thread U o[PER];
      threadgroup U outputs[BN * BD];
      threadgroup U max_scores[BN];
      threadgroup U sum_exp_scores[BN];

      const int head = int(tid.x);
      const int kv_head = head / gqa_factor;
      queries += head * D + simd_lid * PER;
      keys += kv_head * kv_head_stride + simd_gid * seq_stride + simd_lid * PER;
      values += kv_head * kv_head_stride + simd_gid * seq_stride + simd_lid * PER;
      out += head * D + simd_gid * PER;

      for (int i = 0; i < PER; i++) {
        q[i] = static_cast<U>(scale) * queries[i];
      }
      for (int i = 0; i < PER; i++) {
        o[i] = 0;
      }

      U max_score = -numeric_limits<U>::max();
      U sum_exp_score = 0;

      for (int i = simd_gid; i < N; i += BN) {
        for (int j = 0; j < PER; j++) {
          k[j] = keys[j];
        }
        U score = 0;
        for (int j = 0; j < PER; j++) {
          score += q[j] * k[j];
        }
        score = simd_sum(score);

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;
        for (int j = 0; j < PER; j++) {
          o[j] = o[j] * factor + exp_score * values[j];
        }
        keys += BN * seq_stride;
        values += BN * seq_stride;
      }

      if (simd_lid == 0) {
        max_scores[simd_gid] = max_score;
        sum_exp_scores[simd_gid] = sum_exp_score;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      max_score = max_scores[simd_lid];
      U new_max = simd_max(max_score);
      U factor = fast::exp(max_score - new_max);
      sum_exp_score = simd_sum(sum_exp_scores[simd_lid] * factor);

      for (int i = 0; i < PER; i++) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (simd_lid == 0) {
        for (int i = 0; i < PER; i++) {
          out[i] = static_cast<T>(o[i]);
        }
      }
    }

    template <typename T, int D>
    [[kernel]] void sdpa_two_pass_1(
        const device T* queries [[buffer(0)]],
        const device T* keys [[buffer(1)]],
        const device T* values [[buffer(2)]],
        device T* partials [[buffer(3)]],
        device float* sums [[buffer(4)]],
        device float* maxs [[buffer(5)]],
        constant int& N0 [[buffer(6)]],
        constant uint& kv_head_stride [[buffer(7)]],
        constant uint& seq_stride [[buffer(8)]],
        constant float& scale [[buffer(9)]],
        constant int& row_base [[buffer(10)]],
        uint3 tptg [[threads_per_threadgroup]],
        uint3 tidtg [[thread_position_in_threadgroup]],
        uint3 tid [[threadgroup_position_in_grid]],
        uint3 tpg [[threadgroups_per_grid]],
        uint simd_lid [[thread_index_in_simdgroup]]) {
      constexpr int BD = 32;
      constexpr int PER = D / BD;
      typedef float U;
      thread U q[PER];
      thread U o[PER] = {0};

      const int kv_head = tid.x;
      const int block = tid.z;
      const int blocks = tpg.z;
      const int gqa_factor = tptg.y;
      const int q_head = gqa_factor * kv_head + tidtg.y;
      const int row = row_base + int(tid.y);  // S5: query row
      const int N = N0 + row;
      const int nq = int(tpg.x) * gqa_factor;
      queries += row * nq * D;
      partials += row * nq * blocks * D;
      sums += row * nq * blocks;
      maxs += row * nq * blocks;

      queries += q_head * D + simd_lid * PER;
      keys += kv_head * kv_head_stride + block * seq_stride + simd_lid * PER;
      values += kv_head * kv_head_stride + block * seq_stride + simd_lid * PER;
      partials += q_head * blocks * D + block * D + simd_lid * PER;
      sums += q_head * blocks + block;
      maxs += q_head * blocks + block;

      for (int i = 0; i < PER; i++) {
        q[i] = static_cast<U>(scale) * queries[i];
      }
      U max_score = -numeric_limits<U>::max();
      U sum_exp_score = 0;
      const int stride_tok = blocks * int(seq_stride);
      // EXP-0031 round 4: same loop structure as mlx-swift 0.33 (7ede4fd) sdpa_vector_2pass_1 (TK = 4 keys per
      // iteration with the K/V rows loaded to registers first, then a tail loop); the per-key arithmetic is the
      // same as before, but the compiler contracts the two loops differently, so the structure is mirrored.
      // Only in math mode "mixed" (macro set for its relaxed library); safe / relaxed keep the one-loop form.
      int i = block;
    #if defined(OSCILLA_SDPA_TK4)
      constexpr int TK = 4;
      for (; i + (TK - 1) * blocks < N; i += blocks * TK) {
        T k_reg[TK][PER];
        T v_reg[TK][PER];
        for (int t = 0; t < TK; t++) {
          const device T* kp = keys + t * stride_tok;
          for (int j = 0; j < PER; j++) {
            k_reg[t][j] = kp[j];
          }
        }
        for (int t = 0; t < TK; t++) {
          const device T* vp = values + t * stride_tok;
          for (int j = 0; j < PER; j++) {
            v_reg[t][j] = vp[j];
          }
        }
        for (int t = 0; t < TK; t++) {
          U score = 0;
          for (int j = 0; j < PER; j++) {
            score += q[j] * static_cast<U>(k_reg[t][j]);
          }
          score = simd_sum(score);
          U new_max = max(max_score, score);
          U factor = fast::exp(max_score - new_max);
          U exp_score = fast::exp(score - new_max);
          max_score = new_max;
          sum_exp_score = sum_exp_score * factor + exp_score;
          for (int j = 0; j < PER; j++) {
            o[j] = o[j] * factor + exp_score * static_cast<U>(v_reg[t][j]);
          }
        }
        keys += TK * stride_tok;
        values += TK * stride_tok;
      }
    #endif
      for (; i < N; i += blocks) {
        U score = 0;
        for (int j = 0; j < PER; j++) {
          score += q[j] * static_cast<U>(keys[j]);
        }
        score = simd_sum(score);
        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;
        for (int j = 0; j < PER; j++) {
          o[j] = o[j] * factor + exp_score * static_cast<U>(values[j]);
        }
        keys += stride_tok;
        values += stride_tok;
      }
      if (simd_lid == 0) {
        sums[0] = sum_exp_score;
        maxs[0] = max_score;
      }
      for (int i = 0; i < PER; i++) {
        partials[i] = static_cast<T>(o[i]);
      }
    }

    template <typename T, int D>
    [[kernel]] void sdpa_two_pass_2(
        const device T* partials [[buffer(0)]],
        const device float* sums [[buffer(1)]],
        const device float* maxs [[buffer(2)]],
        device T* out [[buffer(3)]],
        constant int& blocks [[buffer(4)]],
        constant int& row_base [[buffer(5)]],
        uint3 tid [[threadgroup_position_in_grid]],
        uint3 tpg [[threadgroups_per_grid]],
        uint simd_gid [[simdgroup_index_in_threadgroup]],
        uint simd_lid [[thread_index_in_simdgroup]]) {
      constexpr int BN = 32;
      constexpr int BD = 32;
      constexpr int PER = D / BD;
      typedef float U;
      thread U o[PER] = {0};
      threadgroup U outputs[BN * BD];

      const int row = row_base + int(tid.y);  // S5: query row
      const int nq = int(tpg.x);
      partials += row * nq * blocks * D;
      sums += row * nq * blocks;
      maxs += row * nq * blocks;
      out += row * nq * D;
      const int head = tid.x;
      partials += head * blocks * D + simd_gid * D + simd_lid * PER;
      sums += head * blocks;
      maxs += head * blocks;
      out += head * D + simd_gid * PER;

      U sum_exp_score = 0.0;
      U max_score = -numeric_limits<U>::max();
      for (int b = 0; b < blocks / BN; ++b) {
        max_score = max(max_score, maxs[simd_lid + BN * b]);
      }
      max_score = simd_max(max_score);
      for (int b = 0; b < blocks / BN; ++b) {
        U factor = fast::exp(maxs[simd_lid + BN * b] - max_score);
        sum_exp_score += factor * sums[simd_lid + BN * b];
      }
      sum_exp_score = simd_sum(sum_exp_score);
      for (int b = 0; b < blocks / BN; ++b) {
        U factor = fast::exp(maxs[simd_gid] - max_score);
        for (int i = 0; i < PER; i++) {
          o[i] += factor * static_cast<U>(partials[i]);
        }
        maxs += BN;
        sums += BN;
        partials += BN * D;
      }
      for (int i = 0; i < PER; i++) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (simd_lid == 0) {
        for (int i = 0; i < PER; i++) {
          out[i] = static_cast<T>(o[i]);
        }
      }
    }

    template [[host_name("sdpa_two_pass_1_d128_bf16")]] [[kernel]] void sdpa_two_pass_1<bfloat16_t, 128>(
        const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*,
        device float*, device float*, constant int&, constant uint&, constant uint&, constant float&, constant int&,
        uint3, uint3, uint3, uint3, uint);
    template [[host_name("sdpa_two_pass_2_d128_bf16")]] [[kernel]] void sdpa_two_pass_2<bfloat16_t, 128>(
        const device bfloat16_t*, const device float*, const device float*, device bfloat16_t*, constant int&, constant int&,
        uint3, uint3, uint, uint);

    template [[host_name("sdpa_one_query_d128_bn32_bf16")]] [[kernel]] void sdpa_one_query<bfloat16_t, 128, 32>(
        const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*,
        constant int&, constant int&, constant uint&, constant uint&, constant float&, constant int&, uint3, uint3, uint,
        uint);
    """#
}
