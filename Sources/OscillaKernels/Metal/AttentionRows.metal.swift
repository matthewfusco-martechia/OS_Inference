// EXP-0037 K2 kernel family: attention of MT query ROWS x G query heads of one GQA group over the KV cache, for the
// M-row verify forward, with each K / V element loaded once per simdgroup for every (row, head) of the tile.
// Derived from: mlx/backend/metal/kernels/sdpa_vector.h (MIT, Copyright Apple Inc.), through the EXP-0031 kernels in
// Attention.metal.swift (sdpa_one_query, sdpa_two_pass_1).
//
// Identity contract: every (row, head) of a tile performs EXACTLY the operations of the one-query kernel for that row
// (sdpa_one_query or sdpa_two_pass_1 with grid y = 1 at key count N0 + row): the same keys per simdgroup / block, the
// same increasing key order, the same per-key expressions (q pre-scaled in fp32, score = sum_j q[j] * k[j] in j order,
// simd_sum, online softmax with fast::exp, o[j] = o[j] * factor + exp_score * v[j] in fp32), and, for the one-pass
// kernel, the same cross-simdgroup combine and rounding. Rows of a tile have key counts Nlo, Nlo + 1, ...; key i is
// applied to row rr only if i < Nlo + rr (uniform per simdgroup), which skips exactly the keys the one-query kernel of
// that row never visits. Only the loads are shared. In a safe build this is the same IEEE sequence per (row, head); in
// a relaxed build (math mode "mixed") the compiler may contract a body holding several updates differently, so
// identity there is an empirical property of a compiler, checked by AttentionRowsTests and the engine row tests.
// Two-pass, mode "mixed" (OSCILLA_SDPA_TK4): sdpa_two_pass_1 runs a TK = 4 loop while i + 3 * blocks < N, then a tail
// loop, and the relaxed compiler contracts the two loop bodies differently. The tile mirrors that per row: TK = 4
// groups shared by all rows while i + 3 * blocks < Nlo (every row of the tile is then still in its TK = 4 loop), then
// each row finishes in its own loop shape from that key (TK = 4 groups while i + 3 * blocks < N_row, then the tail).
//
// sdpa_rows_one_pass: grid (n_kv_heads, ceil(rows / MT)); BN = 32 simdgroups x 32 lanes (the one-query partition).
// Roofline note (EXP-0037 lab, Mac, development only): the per-row kernels are memory-bound at one row (C = 4096: about
// 470 MB of K / V per verify row over 28 layers, about 250 GB/s) and instruction-bound for added rows (their K / V comes
// from cache); sharing a load between the two heads of a GQA group removes load / convert instructions per (row, head).
// sdpa_rows_two_pass_1: grid (n_kv_heads, ceil(rows / MT), blocks); one simdgroup; writes the partials, sums and maxs
// in the layout sdpa_two_pass_2 reads (unchanged pass 2). Queries / outputs: [row][q_head][D], q_head = kv_head * G + g.
extension KernelSource {
    static let attentionRows = #"""
    template <typename T, int D, int BN, int G, int MT>
    [[kernel]] void sdpa_rows_one_pass(
        const device T* queries [[buffer(0)]],
        const device T* keys [[buffer(1)]],
        const device T* values [[buffer(2)]],
        device T* out [[buffer(3)]],
        constant int& rows [[buffer(4)]],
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
      const int nq = int(tpg.x) * G;
      const int kv_head = int(tid.x);
      const int r0 = int(tid.y) * MT;
      const int nr = min(MT, rows - r0);
      const int Nlo = N0 + row_base + r0;

      thread U q[MT][G][PER];
      thread U o[MT][G][PER];
      thread U max_score[MT][G];
      thread U sum_exp_score[MT][G];
      thread U k[PER];
      thread T v[PER];
      threadgroup U outputs[BN * BD];
      threadgroup U max_scores[BN];
      threadgroup U sum_exp_scores[BN];

      for (int rr = 0; rr < MT; rr++) {
        const int row = row_base + r0 + min(rr, nr - 1);
        for (int g = 0; g < G; g++) {
          const device T* qp = queries + (row * nq + kv_head * G + g) * D + simd_lid * PER;
          for (int i = 0; i < PER; i++) {
            q[rr][g][i] = static_cast<U>(scale) * qp[i];
          }
          for (int i = 0; i < PER; i++) {
            o[rr][g][i] = 0;
          }
          max_score[rr][g] = -numeric_limits<U>::max();
          sum_exp_score[rr][g] = 0;
        }
      }

      const device T* kp = keys + kv_head * kv_head_stride + simd_gid * seq_stride + simd_lid * PER;
      const device T* vp = values + kv_head * kv_head_stride + simd_gid * seq_stride + simd_lid * PER;
      const int Nmax = Nlo + nr - 1;
      for (int i = simd_gid; i < Nmax; i += BN) {
        for (int j = 0; j < PER; j++) {
          k[j] = kp[j];
        }
        for (int j = 0; j < PER; j++) {
          v[j] = vp[j];
        }
        for (int rr = 0; rr < MT; rr++) {
          if (rr < nr && i < Nlo + rr) {
            for (int g = 0; g < G; g++) {
              U score = 0;
              for (int j = 0; j < PER; j++) {
                score += q[rr][g][j] * k[j];
              }
              score = simd_sum(score);

              U new_max = max(max_score[rr][g], score);
              U factor = fast::exp(max_score[rr][g] - new_max);
              U exp_score = fast::exp(score - new_max);
              max_score[rr][g] = new_max;
              sum_exp_score[rr][g] = sum_exp_score[rr][g] * factor + exp_score;
              for (int j = 0; j < PER; j++) {
                o[rr][g][j] = o[rr][g][j] * factor + exp_score * v[j];
              }
            }
          }
        }
        kp += BN * seq_stride;
        vp += BN * seq_stride;
      }

      for (int rr = 0; rr < MT; rr++) {
        if (rr >= nr) {
          break;
        }
        const int row = row_base + r0 + rr;
        for (int g = 0; g < G; g++) {
          if (simd_lid == 0) {
            max_scores[simd_gid] = max_score[rr][g];
            sum_exp_scores[simd_gid] = sum_exp_score[rr][g];
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          U ms = max_scores[simd_lid];
          U new_max = simd_max(ms);
          U factor = fast::exp(ms - new_max);
          U se = simd_sum(sum_exp_scores[simd_lid] * factor);

          thread U r[PER];
          for (int i = 0; i < PER; i++) {
            outputs[simd_lid * BD + simd_gid] = o[rr][g][i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            r[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
            r[i] = se == 0 ? r[i] : (r[i] / se);
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          if (simd_lid == 0) {
            device T* op = out + (row * nq + kv_head * G + g) * D + simd_gid * PER;
            for (int i = 0; i < PER; i++) {
              op[i] = static_cast<T>(r[i]);
            }
          }
        }
      }
    }

    // One per-key online-softmax update of state (q, o, max_score, sum_exp_score) with key k and value v, written as
    // sdpa_two_pass_1 writes it (k and v converted to U inside the expressions).
    #define OSCILLA_ROWS_UPDATE(QQ, OO, MX, SM, KEXPR, VEXPR)                 \
      {                                                                        \
        U score = 0;                                                           \
        for (int j = 0; j < PER; j++) {                                        \
          score += QQ[j] * static_cast<U>(KEXPR);                              \
        }                                                                      \
        score = simd_sum(score);                                               \
        U new_max = max(MX, score);                                            \
        U factor = fast::exp(MX - new_max);                                    \
        U exp_score = fast::exp(score - new_max);                              \
        MX = new_max;                                                          \
        SM = SM * factor + exp_score;                                          \
        for (int j = 0; j < PER; j++) {                                        \
          OO[j] = OO[j] * factor + exp_score * static_cast<U>(VEXPR);          \
        }                                                                      \
      }

    template <typename T, int D, int G, int MT>
    [[kernel]] void sdpa_rows_two_pass_1(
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
        constant int& rows [[buffer(11)]],
        uint3 tid [[threadgroup_position_in_grid]],
        uint3 tpg [[threadgroups_per_grid]],
        uint simd_lid [[thread_index_in_simdgroup]]) {
      constexpr int BD = 32;
      constexpr int PER = D / BD;
      typedef float U;
      const int kv_head = int(tid.x);
      const int block = int(tid.z);
      const int blocks = int(tpg.z);
      const int nq = int(tpg.x) * G;
      const int r0 = int(tid.y) * MT;
      const int nr = min(MT, rows - r0);
      const int Nlo = N0 + row_base + r0;

      thread U q[MT][G][PER];
      thread U o[MT][G][PER];
      thread U max_score[MT][G];
      thread U sum_exp_score[MT][G];
      for (int rr = 0; rr < MT; rr++) {
        const int row = row_base + r0 + min(rr, nr - 1);
        for (int g = 0; g < G; g++) {
          const device T* qp = queries + (row * nq + kv_head * G + g) * D + simd_lid * PER;
          for (int i = 0; i < PER; i++) {
            q[rr][g][i] = static_cast<U>(scale) * qp[i];
          }
          for (int i = 0; i < PER; i++) {
            o[rr][g][i] = 0;
          }
          max_score[rr][g] = -numeric_limits<U>::max();
          sum_exp_score[rr][g] = 0;
        }
      }
      const device T* kbase = keys + kv_head * kv_head_stride + simd_lid * PER;
      const device T* vbase = values + kv_head * kv_head_stride + simd_lid * PER;
      int i = block;
    #if defined(OSCILLA_SDPA_TK4)
      const int stride_tok = blocks * int(seq_stride);
      constexpr int TK = 4;
      for (; i + (TK - 1) * blocks < Nlo; i += blocks * TK) {
        T k_reg[TK][PER];
        T v_reg[TK][PER];
        for (int t = 0; t < TK; t++) {
          const device T* kp = kbase + i * int(seq_stride) + t * stride_tok;
          for (int j = 0; j < PER; j++) {
            k_reg[t][j] = kp[j];
          }
        }
        for (int t = 0; t < TK; t++) {
          const device T* vp = vbase + i * int(seq_stride) + t * stride_tok;
          for (int j = 0; j < PER; j++) {
            v_reg[t][j] = vp[j];
          }
        }
        for (int rr = 0; rr < MT; rr++) {
          if (rr < nr) {
            for (int g = 0; g < G; g++) {
              for (int t = 0; t < TK; t++) {
                OSCILLA_ROWS_UPDATE(q[rr][g], o[rr][g], max_score[rr][g], sum_exp_score[rr][g], k_reg[t][j], v_reg[t][j])
              }
            }
          }
        }
      }
      for (int rr = 0; rr < MT; rr++) {
        if (rr < nr) {
          const int N = Nlo + rr;
          int ii = i;
          for (; ii + (TK - 1) * blocks < N; ii += blocks * TK) {
            T k_reg[TK][PER];
            T v_reg[TK][PER];
            for (int t = 0; t < TK; t++) {
              const device T* kp = kbase + ii * int(seq_stride) + t * stride_tok;
              for (int j = 0; j < PER; j++) {
                k_reg[t][j] = kp[j];
              }
            }
            for (int t = 0; t < TK; t++) {
              const device T* vp = vbase + ii * int(seq_stride) + t * stride_tok;
              for (int j = 0; j < PER; j++) {
                v_reg[t][j] = vp[j];
              }
            }
            for (int g = 0; g < G; g++) {
              for (int t = 0; t < TK; t++) {
                OSCILLA_ROWS_UPDATE(q[rr][g], o[rr][g], max_score[rr][g], sum_exp_score[rr][g], k_reg[t][j], v_reg[t][j])
              }
            }
          }
          for (; ii < N; ii += blocks) {
            const device T* kp = kbase + ii * int(seq_stride);
            const device T* vp = vbase + ii * int(seq_stride);
            for (int g = 0; g < G; g++) {
              OSCILLA_ROWS_UPDATE(q[rr][g], o[rr][g], max_score[rr][g], sum_exp_score[rr][g], kp[j], vp[j])
            }
          }
        }
      }
    #else
      const int Nmax = Nlo + nr - 1;
      for (; i < Nmax; i += blocks) {
        const device T* kp = kbase + i * int(seq_stride);
        const device T* vp = vbase + i * int(seq_stride);
        T kr[PER];
        T vr[PER];
        for (int j = 0; j < PER; j++) {
          kr[j] = kp[j];
        }
        for (int j = 0; j < PER; j++) {
          vr[j] = vp[j];
        }
        for (int rr = 0; rr < MT; rr++) {
          if (rr < nr && i < Nlo + rr) {
            for (int g = 0; g < G; g++) {
              OSCILLA_ROWS_UPDATE(q[rr][g], o[rr][g], max_score[rr][g], sum_exp_score[rr][g], kr[j], vr[j])
            }
          }
        }
      }
    #endif
      for (int rr = 0; rr < MT; rr++) {
        if (rr < nr) {
          const int row = row_base + r0 + rr;
          for (int g = 0; g < G; g++) {
            const int base = (row * nq + kv_head * G + g) * blocks + block;
            if (simd_lid == 0) {
              sums[base] = sum_exp_score[rr][g];
              maxs[base] = max_score[rr][g];
            }
            device T* pp = partials + base * D + simd_lid * PER;
            for (int j = 0; j < PER; j++) {
              pp[j] = static_cast<T>(o[rr][g][j]);
            }
          }
        }
      }
    }
    #undef OSCILLA_ROWS_UPDATE

    // Production instantiations: MT = 1 (both query heads of a GQA group per K / V load). EXP-0037 lab: MT = 2 / 4 / 8
    // are bit-identical in a safe build but NOT in the relaxed build of math mode "mixed" (one-pass MT 4, two-pass
    // MT >= 2 differ from the per-row kernels on 75-80% of lab cases), and slower than MT = 1 at every M on the Mac.
    // AttentionRowsTests compiles them in a lab library when asked (OSCILLA_EXP0037_DIAG=1).
    template [[host_name("sdpa_rows_one_pass_d128_bn32_g2_mt1_bf16")]] [[kernel]] void
    sdpa_rows_one_pass<bfloat16_t, 128, 32, 2, 1>(
        const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, constant int&,
        constant int&, constant uint&, constant uint&, constant float&, constant int&, uint3, uint3, uint, uint);
    template [[host_name("sdpa_rows_two_pass_1_d128_g2_mt1_bf16")]] [[kernel]] void
    sdpa_rows_two_pass_1<bfloat16_t, 128, 2, 1>(
        const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, device float*,
        device float*, constant int&, constant uint&, constant uint&, constant float&, constant int&, constant int&,
        uint3, uint3, uint);
    """#
}
