// EXP-0031 kernel family: 4-bit group-64 affine quantized matrix-vector product, one input row (decode).
//
// y[n] = sum_k x[k] * (scales[n, k/64] * q[n, k] + biases[n, k/64]),  W packed as uint32 [N, K/8], element k of a
// row is nibble (k % 8) of word (k / 8), lowest nibble first (layout: experiments/EXP-0010/kernel/fused_swiglu.py).
//
// Arithmetic order deliberately identical to MLX's qmv_fast (mlx/backend/metal/kernels/quantized.h, MIT,
// Copyright Apple Inc.: qmv_fast_impl, load_vector<bits=4>, qdot<bits=4>), so that the bf16 result is bit-identical
// to MLX's decode matvec (DESIGN.md s5): each of the 32 lanes of a simdgroup takes 16 consecutive K values per
// 512-wide block; x is pre-divided by 16^i so each nibble is used in place from a uint16 half-word; per group
// `scale * accum + bias * sum(x)` in fp32; lane partials summed over blocks in fp32; simd_sum; one bf16 rounding.
// Code written for this project; the order of floating-point operations is what is borrowed.
//
// Template parameters: GROUP (quantization group), SG (simdgroups per threadgroup), ROWS (rows per simdgroup).
// Grid: (M, N / (SG * ROWS)) threadgroups of SG * 32 threads. Requires K % 512 == 0 and N % (SG * ROWS) == 0
// (checked on the host).
// EXP-0037 (K1 of EXP-0035): grid x is the input row, as in MLX's qmv (quantized.cpp: grid (M, N / 8, B);
// quantized.h qmv_fast_impl: x += tid.x * in_vec_size, y += tid.x * out_vec_size). Input row m is x + m * K, its output
// row y + m * N with N = threadgroups_per_grid.y * SG * ROWS (rows contiguous, [M][N]). One-row decode dispatches grid
// x = 1, so tid.x = 0 and every address and every floating-point operation is what it was. An M-row dispatch runs the
// same compiled function per row with only the base addresses moved, so each row is bit-identical to a one-row
// dispatch on that row by construction (same pipeline, same instructions, same order).
extension KernelSource {
    static let qmv = #"""
    template <typename T, int GROUP, int SG, int ROWS>
    [[kernel]] void qmv_q4(
        const device uint32_t* w [[buffer(0)]],
        const device T* scales [[buffer(1)]],
        const device T* biases [[buffer(2)]],
        const device T* x [[buffer(3)]],
        device T* y [[buffer(4)]],
        constant int& K [[buffer(5)]],
        uint3 tid [[threadgroup_position_in_grid]],
        uint3 tpg [[threadgroups_per_grid]],
        uint sgid [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
      constexpr int VPT = 16;             // values per lane per block: two uint32 packs
      constexpr int BLOCK = VPT * 32;     // 512 K values per simdgroup step
      constexpr int SCALE_STEP = GROUP / VPT;
      const int row_bytes = K / 2;
      const int row_groups = K / GROUP;
      const int row0 = int(tid.y) * (SG * ROWS) + int(sgid) * ROWS;
      // EXP-0037: input row tid.x (0 in decode).
      x += size_t(tid.x) * size_t(K);
      y += size_t(tid.x) * size_t(int(tpg.y) * (SG * ROWS));

      const device uint8_t* ws = (const device uint8_t*)w + row0 * row_bytes + int(lane) * (VPT / 2);
      const device T* sc = scales + row0 * row_groups + int(lane) / SCALE_STEP;
      const device T* bi = biases + row0 * row_groups + int(lane) / SCALE_STEP;
      const device T* xp = x + int(lane) * VPT;

      float xt[VPT];
      float result[ROWS];
      for (int r = 0; r < ROWS; r++) {
        result[r] = 0;
      }

      for (int k = 0; k < K; k += BLOCK) {
        float sum = 0;
        for (int i = 0; i < VPT; i += 4) {
          sum += float(xp[i]) + float(xp[i + 1]) + float(xp[i + 2]) + float(xp[i + 3]);
          xt[i] = xp[i];
          xt[i + 1] = xp[i + 1] / 16.0f;
          xt[i + 2] = xp[i + 2] / 256.0f;
          xt[i + 3] = xp[i + 3] / 4096.0f;
        }
        for (int r = 0; r < ROWS; r++) {
          const device uint16_t* wr = (const device uint16_t*)(ws + r * row_bytes);
          float s = sc[r * row_groups];
          float b = bi[r * row_groups];
          float accum = 0;
          for (int i = 0; i < VPT / 4; i++) {
            accum +=
                (xt[4 * i] * (wr[i] & 0x000f) + xt[4 * i + 1] * (wr[i] & 0x00f0) +
                 xt[4 * i + 2] * (wr[i] & 0x0f00) + xt[4 * i + 3] * (wr[i] & 0xf000));
          }
          result[r] += s * accum + sum * b;
        }
        ws += BLOCK / 2;
        sc += BLOCK / GROUP;
        bi += BLOCK / GROUP;
        xp += BLOCK;
      }

      for (int r = 0; r < ROWS; r++) {
        result[r] = simd_sum(result[r]);
        if (lane == 0) {
          y[row0 + r] = static_cast<T>(result[r]);
        }
      }
    }

    // Static-plan variant (S3): up to three matrices that share the input x and K in ONE dispatch (q/k/v, gate/up).
    // Global row g selects the matrix by the row boundaries n0, n0 + n1; each simdgroup's ROWS rows lie inside one
    // matrix (boundaries are multiples of SG * ROWS, checked on the host), and the per-row arithmetic is exactly
    // qmv_q4's, so results are bit-identical to separate dispatches. Matrix 2's output may be offset by
    // pos * y2_slot_stride elements, with pos read from the step-parameter buffer (v written into its KV-cache slot).
    // EXP-0033 part 4: matrix 2's row r goes to (r / y2_head.x) * y2_head.y + r % y2_head.x (head size, head stride):
    // y2_head = (D, D) for the position-major native cache (the same addresses as before), (D, capacity * D) for MLX's
    // head-major storage. A simdgroup's ROWS rows never straddle a head (head size is a multiple of ROWS, host-checked).
    // EXP-0037: grid x is the input row m, as in qmv_q4: x + m * K; matrix 0 out y0 + m * n0, matrix 1 out y1 + m * n1
    // (rows of each output contiguous, n0 = bounds.x, n1 = bounds.y - bounds.x); matrix 2 (v) into the slot of position
    // pos + m with the head mapping above (so an M-row verify appends V in either cache layout). Decode: tid.x = 0.
    struct OscillaStepParams {
      int pos;
      int n;
      int forced_next;
      uint next_slot;
    };

    template <typename T, int GROUP, int SG, int ROWS>
    [[kernel]] void qmv_q4_multi(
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
      const int row_bytes = K / 2;
      const int row_groups = K / GROUP;
      const int g0 = int(tid.y) * (SG * ROWS) + int(sgid) * ROWS;
      const int m = int(tid.x);  // EXP-0037: input row (0 in decode)
      x += size_t(m) * size_t(K);

      const device uint32_t* w;
      const device T* scales;
      const device T* biases;
      device T* y;
      int row0;
      int out0;  // output index of row0 in y
      if (g0 < bounds.x) {
        w = w0; scales = s0; biases = b0; y = y0 + size_t(m) * size_t(bounds.x); row0 = g0; out0 = row0;
      } else if (g0 < bounds.y) {
        w = w1; scales = s1; biases = b1; y = y1 + size_t(m) * size_t(bounds.y - bounds.x); row0 = g0 - bounds.x;
        out0 = row0;
      } else {
        w = w2; scales = s2; biases = b2; y = y2 + size_t(params.pos + m) * size_t(y2_slot_stride);
        row0 = g0 - bounds.y;
        const int h = row0 / y2_head.x;
        out0 = h * y2_head.y + (row0 - h * y2_head.x);
      }

      const device uint8_t* ws = (const device uint8_t*)w + row0 * row_bytes + int(lane) * (VPT / 2);
      const device T* sc = scales + row0 * row_groups + int(lane) / SCALE_STEP;
      const device T* bi = biases + row0 * row_groups + int(lane) / SCALE_STEP;
      const device T* xp = x + int(lane) * VPT;

      float xt[VPT];
      float result[ROWS];
      for (int r = 0; r < ROWS; r++) {
        result[r] = 0;
      }
      for (int k = 0; k < K; k += BLOCK) {
        float sum = 0;
        for (int i = 0; i < VPT; i += 4) {
          sum += float(xp[i]) + float(xp[i + 1]) + float(xp[i + 2]) + float(xp[i + 3]);
          xt[i] = xp[i];
          xt[i + 1] = xp[i + 1] / 16.0f;
          xt[i + 2] = xp[i + 2] / 256.0f;
          xt[i + 3] = xp[i + 3] / 4096.0f;
        }
        for (int r = 0; r < ROWS; r++) {
          const device uint16_t* wr = (const device uint16_t*)(ws + r * row_bytes);
          float s = sc[r * row_groups];
          float b = bi[r * row_groups];
          float accum = 0;
          for (int i = 0; i < VPT / 4; i++) {
            accum +=
                (xt[4 * i] * (wr[i] & 0x000f) + xt[4 * i + 1] * (wr[i] & 0x00f0) +
                 xt[4 * i + 2] * (wr[i] & 0x0f00) + xt[4 * i + 3] * (wr[i] & 0xf000));
          }
          result[r] += s * accum + sum * b;
        }
        ws += BLOCK / 2;
        sc += BLOCK / GROUP;
        bi += BLOCK / GROUP;
        xp += BLOCK;
      }
      for (int r = 0; r < ROWS; r++) {
        result[r] = simd_sum(result[r]);
        if (lane == 0) {
          y[out0 + r] = static_cast<T>(result[r]);
        }
      }
    }

    template [[host_name("qmv_q4_multi_g64_sg2_r4_bf16")]] [[kernel]] void qmv_q4_multi<bfloat16_t, 64, 2, 4>(
        const device uint32_t*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*,
        const device uint32_t*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*,
        const device uint32_t*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*,
        const device bfloat16_t*, constant int&, constant int2&, constant int&, constant OscillaStepParams&,
        constant int2&, uint3, uint, uint);

    template [[host_name("qmv_q4_g64_sg2_r4_bf16")]] [[kernel]] void qmv_q4<bfloat16_t, 64, 2, 4>(
        const device uint32_t*, const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
        device bfloat16_t*, constant int&, uint3, uint3, uint, uint);
    """#
}
