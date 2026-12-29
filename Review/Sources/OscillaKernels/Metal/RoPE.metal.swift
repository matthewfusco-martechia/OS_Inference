// EXP-0031 kernel family: rotary position embedding, non-traditional layout (rotate pairs (i, i + D/2)), one
// position, all heads. Used for q (out = separate buffer) and k (out = the K-cache slot of the current position,
// which is the KV append: DESIGN.md s2 step 8).
//
// Arithmetic identical to MLX's rope_single (mlx/backend/metal/kernels/rope.metal, MIT, Copyright Apple Inc.):
// inv_freq = exp2(-(i / (D/2)) * log2(base)) with log2(base) computed on the host in fp32, theta = float(offset) *
// inv_freq, fast::cos / fast::sin, rotation in fp32, one rounding to T.
// Grid: (D/2, n_heads) threads. Input heads are contiguous (stride D); output head stride is a parameter.
extension KernelSource {
    static let rope = #"""
    template <typename T>
    [[kernel]] void rope(
        const device T* in [[buffer(0)]],
        device T* out [[buffer(1)]],
        constant int& offset [[buffer(2)]],
        constant float& base [[buffer(3)]],
        constant uint& out_head_stride [[buffer(4)]],
        uint2 pos [[thread_position_in_grid]],
        uint2 grid [[threads_per_grid]]) {
      float d = static_cast<float>(pos.x) / static_cast<float>(grid.x);
      float inv_freq = metal::exp2(-d * base);
      float L = 1.0f * static_cast<float>(offset);
      float theta = L * inv_freq;
      float costheta = metal::fast::cos(theta);
      float sintheta = metal::fast::sin(theta);

      uint in1 = pos.x + pos.y * (2 * grid.x);
      uint in2 = in1 + grid.x;
      uint out1 = pos.x + pos.y * out_head_stride;
      uint out2 = out1 + grid.x;

      float x1 = static_cast<float>(in[in1]);
      float x2 = static_cast<float>(in[in2]);
      float rx1 = x1 * costheta - x2 * sintheta;
      float rx2 = x1 * sintheta + x2 * costheta;
      out[out1] = static_cast<T>(rx1);
      out[out2] = static_cast<T>(rx2);
    }

    // Static-plan variant (S3): q and k heads in ONE dispatch, position read from the step-parameter buffer; k heads
    // are written into the K-cache slot of that position (cache base + pos * kv_stride + head * k_head_stride; EXP-0033
    // part 4: k_head_stride = D for the position-major native cache, capacity * D for MLX's head-major storage).
    // Same arithmetic as rope. Grid: (D/2, nq + nkv).
    template <typename T>
    [[kernel]] void rope_qk(
        const device T* q [[buffer(0)]],
        const device T* k [[buffer(1)]],
        device T* q_out [[buffer(2)]],
        device T* k_cache [[buffer(3)]],
        constant int& offset [[buffer(4)]],
        constant float& base [[buffer(5)]],
        constant uint& nq [[buffer(6)]],
        constant uint& kv_stride [[buffer(7)]],
        constant uint& k_head_stride [[buffer(8)]],
        uint2 pos [[thread_position_in_grid]],
        uint2 grid [[threads_per_grid]]) {
      float d = static_cast<float>(pos.x) / static_cast<float>(grid.x);
      float inv_freq = metal::exp2(-d * base);
      float L = 1.0f * static_cast<float>(offset);
      float theta = L * inv_freq;
      float costheta = metal::fast::cos(theta);
      float sintheta = metal::fast::sin(theta);

      const bool isq = pos.y < nq;
      const uint head = isq ? pos.y : pos.y - nq;
      const device T* in = isq ? q : k;
      device T* out = isq ? q_out : (k_cache + size_t(offset) * kv_stride);
      uint in1 = pos.x + head * (2 * grid.x);
      uint in2 = in1 + grid.x;
      uint out1 = pos.x + head * (isq ? 2 * grid.x : k_head_stride);
      uint out2 = out1 + grid.x;

      float x1 = static_cast<float>(in[in1]);
      float x2 = static_cast<float>(in[in2]);
      float rx1 = x1 * costheta - x2 * sintheta;
      float rx2 = x1 * sintheta + x2 * costheta;
      out[out1] = static_cast<T>(rx1);
      out[out2] = static_cast<T>(rx2);
    }

    template [[host_name("rope_qk_bf16")]] [[kernel]] void rope_qk<bfloat16_t>(
        const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, constant int&,
        constant float&, constant uint&, constant uint&, constant uint&, uint2, uint2);

    // S5 variant: M rows (grid z = row m) at positions pos + m (pos from the verify parameters); q rows m of
    // [M][nq][D] in/out, k rows of [M][nkv][D] into the K-cache slot of position pos + m. Same arithmetic as rope.
    // Grid: (D/2, nq + nkv, M), so nkv = grid.y - nq.
    // EXP-0037 (request 1 of EXP-0035): K_HEAD_STRIDE = true reads buffer 8 as the K-cache head stride (cache base +
    // (pos + m) * kv_stride + head * k_head_stride, as rope_qk since EXP-0033 part 4: D for the position-major native
    // cache, capacity * D for MLX's head-major storage). K_HEAD_STRIDE = false keeps the EXP-0031 binding (buffer 8 =
    // nkv, now unused; head stride D) for the runner that still binds it. Address-only: arithmetic identical.
    template <typename T, bool K_HEAD_STRIDE>
    [[kernel]] void rope_qk_mrow(
        const device T* q [[buffer(0)]],
        const device T* k [[buffer(1)]],
        device T* q_out [[buffer(2)]],
        device T* k_cache [[buffer(3)]],
        constant int& pos0 [[buffer(4)]],
        constant float& base [[buffer(5)]],
        constant uint& nq [[buffer(6)]],
        constant uint& kv_stride [[buffer(7)]],
        constant uint& b8 [[buffer(8)]],
        uint3 pos [[thread_position_in_grid]],
        uint3 grid [[threads_per_grid]]) {
      const int offset = pos0 + int(pos.z);
      float d = static_cast<float>(pos.x) / static_cast<float>(grid.x);
      float inv_freq = metal::exp2(-d * base);
      float L = 1.0f * static_cast<float>(offset);
      float theta = L * inv_freq;
      float costheta = metal::fast::cos(theta);
      float sintheta = metal::fast::sin(theta);

      const bool isq = pos.y < nq;
      const uint head = isq ? pos.y : pos.y - nq;
      const uint hd = 2 * grid.x;
      const uint nkv = grid.y - nq;
      const uint k_head_stride = K_HEAD_STRIDE ? b8 : hd;
      const device T* in = isq ? (q + pos.z * nq * hd) : (k + pos.z * nkv * hd);
      device T* out = isq ? (q_out + pos.z * nq * hd) : (k_cache + size_t(offset) * kv_stride);
      uint in1 = pos.x + head * hd;
      uint in2 = in1 + grid.x;
      uint out1 = pos.x + head * (isq ? hd : k_head_stride);
      uint out2 = out1 + grid.x;

      float x1 = static_cast<float>(in[in1]);
      float x2 = static_cast<float>(in[in2]);
      float rx1 = x1 * costheta - x2 * sintheta;
      float rx2 = x1 * sintheta + x2 * costheta;
      out[out1] = static_cast<T>(rx1);
      out[out2] = static_cast<T>(rx2);
    }

    template [[host_name("rope_qk_mrow_bf16")]] [[kernel]] void rope_qk_mrow<bfloat16_t, false>(
        const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, constant int&,
        constant float&, constant uint&, constant uint&, constant uint&, uint3, uint3);

    template [[host_name("rope_qk_mrow_hs_bf16")]] [[kernel]] void rope_qk_mrow<bfloat16_t, true>(
        const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, constant int&,
        constant float&, constant uint&, constant uint&, constant uint&, uint3, uint3);

    template [[host_name("rope_bf16")]] [[kernel]] void rope<bfloat16_t>(
        const device bfloat16_t*, device bfloat16_t*, constant int&, constant float&, constant uint&, uint2, uint2);
    """#
}
