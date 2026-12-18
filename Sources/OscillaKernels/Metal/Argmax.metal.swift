// EXP-0031 kernel family: argmax over a vector (greedy sampling), ties -> lowest index (the reference harness rule
// `greedy_lowest`, and MLX's ArgMax reduce in arg_reduce.metal). One threadgroup of TG threads; each thread scans
// a strided slice keeping the first maximum, then a simdgroup and a threadgroup reduction with the same tie rule.
// The result is written to a uint32 buffer on the GPU. NaN inputs are not handled (not expected; round 1).
extension KernelSource {
    static let argmax = #"""
    template <typename T, int TG>
    [[kernel]] void argmax(
        const device T* x [[buffer(0)]],
        device uint32_t* result [[buffer(1)]],
        constant uint& n [[buffer(2)]],
        uint lid [[thread_position_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
      threadgroup float tv[TG / 32];
      threadgroup uint ti[TG / 32];
      float best = -INFINITY;
      uint bi = 0xffffffffu;
      for (uint i = lid; i < n; i += TG) {
        float v = static_cast<float>(x[i]);
        if (v > best) {  // strided ascending scan: the first maximum of this thread wins ties
          best = v;
          bi = i;
        }
      }
      for (ushort off = 16; off > 0; off /= 2) {
        float ov = simd_shuffle_down(best, off);
        uint oi = simd_shuffle_down(bi, off);
        if (ov > best || (ov == best && oi < bi)) {
          best = ov;
          bi = oi;
        }
      }
      if (lane == 0) {
        tv[sg] = best;
        ti[sg] = bi;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lid == 0) {
        float b = tv[0];
        uint idx = ti[0];
        for (int s = 1; s < TG / 32; s++) {
          if (tv[s] > b || (tv[s] == b && ti[s] < idx)) {
            b = tv[s];
            idx = ti[s];
          }
        }
        result[0] = idx;
      }
    }

    // Static-plan variant (S3): same reduction; writes the argmax to its ring slot and the NEXT step's input token
    // into the token ring (the forced token from the step parameters when >= 0 - prompt or teacher forcing - else the
    // argmax), so the next step's embedding reads it on the GPU. Step parameters: {pos, n, forced_next, next_slot}.
    template <typename T, int TG>
    [[kernel]] void argmax_step(
        const device T* x [[buffer(0)]],
        device uint32_t* result [[buffer(1)]],
        constant uint& n [[buffer(2)]],
        device uint32_t* token_ring [[buffer(3)]],
        constant int4& params [[buffer(4)]],
        uint lid [[thread_position_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
      threadgroup float tv[TG / 32];
      threadgroup uint ti[TG / 32];
      float best = -INFINITY;
      uint bi = 0xffffffffu;
      for (uint i = lid; i < n; i += TG) {
        float v = static_cast<float>(x[i]);
        if (v > best) {
          best = v;
          bi = i;
        }
      }
      for (ushort off = 16; off > 0; off /= 2) {
        float ov = simd_shuffle_down(best, off);
        uint oi = simd_shuffle_down(bi, off);
        if (ov > best || (ov == best && oi < bi)) {
          best = ov;
          bi = oi;
        }
      }
      if (lane == 0) {
        tv[sg] = best;
        ti[sg] = bi;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lid == 0) {
        float b = tv[0];
        uint idx = ti[0];
        for (int s = 1; s < TG / 32; s++) {
          if (tv[s] > b || (tv[s] == b && ti[s] < idx)) {
            b = tv[s];
            idx = ti[s];
          }
        }
        result[0] = idx;
        token_ring[uint(params.w)] = params.z >= 0 ? uint(params.z) : idx;
      }
    }

    template [[host_name("argmax_step_tg1024_bf16")]] [[kernel]] void argmax_step<bfloat16_t, 1024>(
        const device bfloat16_t*, device uint32_t*, constant uint&, device uint32_t*, constant int4&, uint, uint,
        uint);

    // S5: argmax of each of M rows (threadgroup g = row g; same reduction and tie rule as argmax) into result[2 + g].
    template <typename T, int TG>
    [[kernel]] void argmax_rows(
        const device T* x [[buffer(0)]],
        device uint32_t* result [[buffer(1)]],
        constant uint& n [[buffer(2)]],
        uint gid [[threadgroup_position_in_grid]],
        uint lid [[thread_position_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
      threadgroup float tv[TG / 32];
      threadgroup uint ti[TG / 32];
      x += size_t(gid) * n;
      float best = -INFINITY;
      uint bi = 0xffffffffu;
      for (uint i = lid; i < n; i += TG) {
        float v = static_cast<float>(x[i]);
        if (v > best) {
          best = v;
          bi = i;
        }
      }
      for (ushort off = 16; off > 0; off /= 2) {
        float ov = simd_shuffle_down(best, off);
        uint oi = simd_shuffle_down(bi, off);
        if (ov > best || (ov == best && oi < bi)) {
          best = ov;
          bi = oi;
        }
      }
      if (lane == 0) {
        tv[sg] = best;
        ti[sg] = bi;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lid == 0) {
        float b = tv[0];
        uint idx = ti[0];
        for (int s = 1; s < TG / 32; s++) {
          if (tv[s] > b || (tv[s] == b && ti[s] < idx)) {
            b = tv[s];
            idx = ti[s];
          }
        }
        result[2 + gid] = idx;
      }
    }

    // S5 accept step on the GPU (one thread, after argmax_rows in the same serial encoder): t[0..M-1] were fed
    // (t[0] = last accepted token, t[1..] = draft); argmax[m] is the model's token after t[m]. accepted = largest
    // a <= M - 1 with argmax[i] == t[i + 1] for all i < a; next = argmax[a]. result[0] = accepted, result[1] = next;
    // next is also written to token slot `next_slot` so a following call can read it on the GPU.
    [[kernel]] void verify_accept(
        device uint32_t* result [[buffer(0)]],
        const device uint32_t* tokens [[buffer(1)]],
        constant int& M [[buffer(2)]],
        device uint32_t* next_token [[buffer(3)]],
        uint tid [[thread_position_in_grid]]) {
      if (tid != 0) {
        return;
      }
      int a = 0;
      while (a < M - 1 && result[2 + a] == tokens[a + 1]) {
        a++;
      }
      result[0] = uint(a);
      result[1] = result[2 + a];
      next_token[0] = result[2 + a];
    }

    template [[host_name("argmax_rows_tg1024_bf16")]] [[kernel]] void argmax_rows<bfloat16_t, 1024>(
        const device bfloat16_t*, device uint32_t*, constant uint&, uint, uint, uint, uint);

    template [[host_name("argmax_tg1024_bf16")]] [[kernel]] void argmax<bfloat16_t, 1024>(
        const device bfloat16_t*, device uint32_t*, constant uint&, uint, uint, uint);
    """#
}
