// EXP-0031 S5 kernel family: 4-bit group-64 quantized matrix x M input rows (M = 1..MMAX, verification of drafted
// tokens), weights read ONCE per call for all M rows. Up to three matrices sharing x and K in one dispatch (q/k/v,
// gate/up), as qmv_q4_multi.
//
// Arithmetic per (output row n, input row m) is EXACTLY qmv_q4's for input x_m (same lane-to-K mapping, same x
// pre-scaling by 16^-i, same per-group `s * accum + sum * b`, same fp32 order across blocks, same simd_sum, one bf16
// rounding) - so every output row is bit-identical to the one-row decode matvec on that row. The order of those
// operations is MLX's qmv_fast (mlx/backend/metal/kernels/quantized.h, MIT, Apple); the "load the weight chunk once,
// apply it to every input row from registers" structure is the one of EXP-0028's stopped prototype
// (exp/EXP-0028-mrow-kernel cf4011e, QMMMultiRow.swift), of mlx-dspark's small_m_qmm.py (MIT) and of MLX's
// qmv_wide_impl (quantized.h); the code is written for this project.
//
// ACCESS COUNT (per call, any M <= MMAX). Simdgroup g of threadgroup t owns rows R(t,g) = [row0, row0 + ROWS) of one
// matrix; in K-block b (512 values = 64 uint32 words per row) lane l loads the 4 uint16 halves of words 2l, 2l + 1 of
// each of its ROWS rows, once, into registers (wv). (t, g, r, b, l, half) -> (row, word, half) is a bijection onto
// all N x K/8 words of the matrix, and the M loop only reads the registers, so EVERY PACKED WORD IS LOADED EXACTLY
// ONCE PER CALL, independent of M. Scales and biases: lane l loads scales[row, b*8 + l/4] and biases[...] once per
// (row, block), i.e. every scale and bias address is loaded by 4 lanes in the same instruction (a broadcast, as in
// qmv_fast) and by no other instruction, once per call independent of M. x: every simdgroup reads all M x K inputs
// once per call (M x K x 2 bytes, cache-resident). y: M x N stores.
// Grid: (1, (n0 + n1 + n2) / (SG * ROWS)) threadgroups of SG * 32 threads. Requires K % 512 == 0, matrix boundaries
// multiples of SG * ROWS, M <= MMAX (host-checked).
extension KernelSource {
    static let qmm = #"""
    struct OscillaVerifyParams {
      int pos;      // position of input row 0 (cache length before the call)
      int m;        // number of rows M
      int pad0;
      int pad1;
    };

    template <typename T, int GROUP, int SG, int ROWS, int MMAX>
    [[kernel]] void qmm_q4_mrow(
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
        constant int3& ystride [[buffer(15)]],
        constant OscillaVerifyParams& params [[buffer(16)]],
        uint3 tid [[threadgroup_position_in_grid]],
        uint sgid [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
      constexpr int VPT = 16;
      constexpr int BLOCK = VPT * 32;
      constexpr int SCALE_STEP = GROUP / VPT;
      const int M = params.m;
      const int row_bytes = K / 2;
      const int row_groups = K / GROUP;
      const int g0 = int(tid.y) * (SG * ROWS) + int(sgid) * ROWS;

      const device uint32_t* w;
      const device T* scales;
      const device T* biases;
      device T* y;
      int row0, ys;
      if (g0 < bounds.x) {
        w = w0; scales = s0; biases = b0; y = y0; row0 = g0; ys = ystride.x;
      } else if (g0 < bounds.y) {
        w = w1; scales = s1; biases = b1; y = y1; row0 = g0 - bounds.x; ys = ystride.y;
      } else {
        // matrix 2 (v) writes into the KV-cache slots of positions pos .. pos + M - 1 (ystride.z = kv stride)
        w = w2; scales = s2; biases = b2; y = y2 + params.pos * ystride.z; row0 = g0 - bounds.y; ys = ystride.z;
      }

      const device uint8_t* ws = (const device uint8_t*)w + row0 * row_bytes + int(lane) * (VPT / 2);
      const device T* sc = scales + row0 * row_groups + int(lane) / SCALE_STEP;
      const device T* bi = biases + row0 * row_groups + int(lane) / SCALE_STEP;

      float result[ROWS][MMAX];
      for (int r = 0; r < ROWS; r++) {
        for (int m = 0; m < MMAX; m++) {
          result[r][m] = 0;
        }
      }
      for (int k = 0; k < K; k += BLOCK) {
        // Weights, scales, biases of this block: loaded once, used for all M rows.
        uint16_t wv[ROWS][VPT / 4];
        float s[ROWS];
        float b[ROWS];
        for (int r = 0; r < ROWS; r++) {
          const device uint16_t* wr = (const device uint16_t*)(ws + r * row_bytes);
          for (int i = 0; i < VPT / 4; i++) {
            wv[r][i] = wr[i];
          }
          s[r] = sc[r * row_groups];
          b[r] = bi[r * row_groups];
        }
        for (int m = 0; m < M; m++) {
          const device T* xp = x + m * K + k + int(lane) * VPT;
          float xt[VPT];
          float sum = 0;
          for (int i = 0; i < VPT; i += 4) {
            sum += float(xp[i]) + float(xp[i + 1]) + float(xp[i + 2]) + float(xp[i + 3]);
            xt[i] = xp[i];
            xt[i + 1] = xp[i + 1] / 16.0f;
            xt[i + 2] = xp[i + 2] / 256.0f;
            xt[i + 3] = xp[i + 3] / 4096.0f;
          }
          for (int r = 0; r < ROWS; r++) {
            float accum = 0;
            for (int i = 0; i < VPT / 4; i++) {
              accum +=
                  (xt[4 * i] * (wv[r][i] & 0x000f) + xt[4 * i + 1] * (wv[r][i] & 0x00f0) +
                   xt[4 * i + 2] * (wv[r][i] & 0x0f00) + xt[4 * i + 3] * (wv[r][i] & 0xf000));
            }
    #if defined(OSCILLA_MATH_RELAXED)
            // Relaxed math lets the compiler contract qmv_q4's `result += s * accum + sum * b` as it likes, and it
            // chooses differently for this kernel; this is the form it chooses for qmv_q4 (bisected on the Mac,
            // macOS 27.2 Metal compiler: rows bit-identical over all 28 layers). [HW-VALIDATE] on other compilers/GPUs.
            result[r][m] = fma(s[r], accum, fma(sum, b[r], result[r][m]));
    #else
            result[r][m] += s[r] * accum + sum * b[r];
    #endif
          }
        }
        ws += BLOCK / 2;
        sc += BLOCK / GROUP;
        bi += BLOCK / GROUP;
      }
      for (int r = 0; r < ROWS; r++) {
        for (int m = 0; m < M; m++) {
          float v = simd_sum(result[r][m]);
          if (lane == 0) {
            y[m * ys + row0 + r] = static_cast<T>(v);
          }
        }
      }
    }

    template [[host_name("qmm_q4_mrow_g64_sg2_r4_m16_bf16")]] [[kernel]] void qmm_q4_mrow<bfloat16_t, 64, 2, 4, 16>(
        const device uint32_t*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*,
        const device uint32_t*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*,
        const device uint32_t*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*,
        const device bfloat16_t*, constant int&, constant int2&, constant int3&, constant OscillaVerifyParams&, uint3,
        uint, uint);
    """#
}
