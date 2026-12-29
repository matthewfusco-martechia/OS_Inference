// EXP-0041 kernel family: 4-bit group-64 affine matrix x M input rows for the M-row verify forward, with every weight
// word, scale and bias loaded ONCE per tile of MT input rows and every nibble decoded to fp32 once per tile.
//
// Arithmetic per (output row n, input row m) is EXACTLY qmv_q4's (QMV.metal.swift; order of MLX's qmv_fast,
// mlx/backend/metal/kernels/quantized.h, MIT, Copyright Apple Inc.): lane l of a simdgroup takes K values
// [b * 512 + 16 l, b * 512 + 16 l + 16) of block b; x is pre-divided by 16^j so that nibble j is used in place from its
// uint16; per 4-value chunk i (i = 0..3 in order) `accum += (x0 * W0 + x1 * W1 + x2 * W2 + x3 * W3)` and
// `sum += float(x0) + float(x1) + float(x2) + float(x3)`, written as the same source expressions; per block
// `result += s * accum + sum * b`; blocks in increasing order; simd_sum; one bf16 rounding. W_j = float(int(w) & mask_j)
// is the value qmv_q4 multiplies by (an exact small integer), only decoded once and reused for MT input rows.
// Each (row, input row) has its own accumulators; nothing is reduced across input rows.
// Identity holds by construction in a SAFE build (no reassociation; contraction only inside one source expression,
// and the expressions are qmv_q4's): EXP-0041 lab, every shape of Qwen3-0.6B / 1.7B, M = 1..33, all tiles identical.
// Math mode mixed compiles this family safe (MetalContext.relaxedInMixed). In a RELAXED build the compiler reorders
// the chunk loop and rows differ (lab: all tiles); VerifyRunner therefore uses this family only in safe / mixed.
//
// Loop order (register-lean, EXP-0041 lab "qr_chunk"): for each block, for each chunk i: x of the MT input rows (4
// values each, pre-scaled) and their sums; then for each of the ROWS output rows, the uint16 of chunk i decoded once
// and applied to the MT rows. Live per lane: 4 MT x values, MT sums, 2 ROWS MT accumulators / results.
// ACCESS COUNT per call: every weight word, scale and bias is loaded ceil(M / MT) times (once per tile; tiles run on
// grid x), independent of the tile's row count; x: each simdgroup reads its tile's MT x K inputs once.
//
// Up to three matrices sharing x and K in one dispatch, as qmv_q4_multi (q/k/v, gate/up): global row g picks the
// matrix by bounds (n0, n0 + n1); matrix 0 out y0 + m * n0, matrix 1 out y1 + m * n1, matrix 2 (V) into the cache
// slot of position pos + m with qmv_q4_multi's head map (y2_head = (head size, head stride)). A single matrix is
// bounds = (N, N). Input row m of the tile is tid.x * MT + t; rows >= M (last tile) read input row M - 1 and are not
// stored. M = params.n (the verify params record {pos, M, ...}).
// Grid: (ceil(M / MT), (n0 + n1 + n2) / (SG * ROWS)) threadgroups of SG * 32 threads. Requires K % 512 == 0, matrix
// boundaries and head size multiples of SG * ROWS (host-checked).
// Template parameters: GROUP (64), SG (simdgroups per threadgroup), ROWS (output rows per simdgroup), MT (input rows
// per tile).
extension KernelSource {
    static let qmmRows = #"""
    template <typename T, int GROUP, int SG, int ROWS, int MT>
    [[kernel]] void qmm_q4_rows(
        const device uint32_t* w0 [[buffer(0)]],
        const device T* s0 [[buffer(1)]],
        const device T* b0 [[buffer(2)]],
        device T* y0 [[buffer(3)]],
        const device uint32_t* w1 [[buffer(4)]],
        const device T* s1 [[buffer(5)]],
        const device T* b1 [[buffer(6)]],
        device T* y1 [[buffer(7)]],
        const device uint32_t* w2 [[buffer(8)]],
        const device T* s2 [[buffer(9)]],
        const device T* b2 [[buffer(10)]],
        device T* y2 [[buffer(11)]],
        const device T* x [[buffer(12)]],
        constant int& K [[buffer(13)]],
        constant int2& bounds [[buffer(14)]],
        constant int& y2_slot_stride [[buffer(15)]],
        constant OscillaStepParams& params [[buffer(16)]],
        constant int2& y2_head [[buffer(17)]],
        uint3 tid [[threadgroup_position_in_grid]],
        uint sgid [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
      constexpr int VPT = 16;
      constexpr int BLOCK = VPT * 32;
      constexpr int SCALE_STEP = GROUP / VPT;
      const int M = params.n;
      const int row_bytes = K / 2;
      const int row_groups = K / GROUP;
      const int g0 = int(tid.y) * (SG * ROWS) + int(sgid) * ROWS;
      const int m0 = int(tid.x) * MT;

      const device uint32_t* w;
      const device T* scales;
      const device T* biases;
      device T* y;
      int row0;
      int out0;     // output index of row0 within one input row's output
      int ystride;  // elements between the outputs of consecutive input rows
      if (g0 < bounds.x) {
        w = w0; scales = s0; biases = b0; y = y0; row0 = g0; out0 = row0; ystride = bounds.x;
      } else if (g0 < bounds.y) {
        w = w1; scales = s1; biases = b1; y = y1; row0 = g0 - bounds.x; out0 = row0; ystride = bounds.y - bounds.x;
      } else {
        w = w2; scales = s2; biases = b2; y = y2 + size_t(params.pos) * size_t(y2_slot_stride);
        row0 = g0 - bounds.y;
        const int h = row0 / y2_head.x;
        out0 = h * y2_head.y + (row0 - h * y2_head.x);
        ystride = y2_slot_stride;
      }

      const device uint8_t* ws = (const device uint8_t*)w + row0 * row_bytes + int(lane) * (VPT / 2);
      const device T* sc = scales + row0 * row_groups + int(lane) / SCALE_STEP;
      const device T* bi = biases + row0 * row_groups + int(lane) / SCALE_STEP;
      int xo[MT];
      for (int t = 0; t < MT; t++) {
        xo[t] = min(m0 + t, M - 1) * K + int(lane) * VPT;
      }

      float result[ROWS][MT];
      for (int r = 0; r < ROWS; r++) {
        for (int t = 0; t < MT; t++) {
          result[r][t] = 0;
        }
      }

      for (int k = 0; k < K; k += BLOCK) {
        float accum[ROWS][MT];
        float sum[MT];
        for (int t = 0; t < MT; t++) {
          sum[t] = 0;
          for (int r = 0; r < ROWS; r++) {
            accum[r][t] = 0;
          }
        }
        for (int i = 0; i < VPT / 4; i++) {
          float xt[MT][4];
          for (int t = 0; t < MT; t++) {
            const device T* xq = x + xo[t] + k + 4 * i;
            sum[t] += float(xq[0]) + float(xq[1]) + float(xq[2]) + float(xq[3]);
            xt[t][0] = xq[0];
            xt[t][1] = xq[1] / 16.0f;
            xt[t][2] = xq[2] / 256.0f;
            xt[t][3] = xq[3] / 4096.0f;
          }
          for (int r = 0; r < ROWS; r++) {
            const int wq = ((const device uint16_t*)(ws + r * row_bytes))[i];
            const float wd0 = float(wq & 0x000f);
            const float wd1 = float(wq & 0x00f0);
            const float wd2 = float(wq & 0x0f00);
            const float wd3 = float(wq & 0xf000);
            for (int t = 0; t < MT; t++) {
              accum[r][t] +=
                  (xt[t][0] * wd0 + xt[t][1] * wd1 +
                   xt[t][2] * wd2 + xt[t][3] * wd3);
            }
          }
        }
        for (int r = 0; r < ROWS; r++) {
          float s = sc[r * row_groups];
          float b = bi[r * row_groups];
          for (int t = 0; t < MT; t++) {
            result[r][t] += s * accum[r][t] + sum[t] * b;
          }
        }
        ws += BLOCK / 2;
        sc += BLOCK / GROUP;
        bi += BLOCK / GROUP;
      }

      for (int r = 0; r < ROWS; r++) {
        for (int t = 0; t < MT; t++) {
          float v = simd_sum(result[r][t]);
          if (lane == 0 && m0 + t < M) {
            y[size_t(m0 + t) * size_t(ystride) + out0 + r] = static_cast<T>(v);
          }
        }
      }
    }

    #define OSCILLA_QMM_ROWS_INST(SG, ROWS, MT) \
      template [[host_name("qmm_q4_rows_g64_sg" #SG "_r" #ROWS "_mt" #MT "_bf16")]] [[kernel]] void \
      qmm_q4_rows<bfloat16_t, 64, SG, ROWS, MT>( \
          const device uint32_t*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, \
          const device uint32_t*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, \
          const device uint32_t*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, \
          const device bfloat16_t*, constant int&, constant int2&, constant int&, constant OscillaStepParams&, \
          constant int2&, uint3, uint, uint);
    OSCILLA_QMM_ROWS_INST(2, 4, 2)
    OSCILLA_QMM_ROWS_INST(2, 4, 4)
    OSCILLA_QMM_ROWS_INST(2, 4, 8)
    """#
}
