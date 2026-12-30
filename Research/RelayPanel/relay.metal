// Isolated Metal 4 arithmetic probe. One grid block per 64 rows x 32 columns.
// Inputs and outputs are disjoint, contiguous buffers. Use exactly 128 threads.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

kernel void relay_panel(
    device bfloat* x [[buffer(0)]],
    const device uint* codes [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    device float* witness [[buffer(5)]],
    constant uint4& shape [[buffer(6)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const int M = int(shape.x), N = int(shape.y), K = int(shape.z);
  const int first = int(tile.y) * 64;
  const int base = min(first, M - 64) + int(sg) * 16;
  const int col = int(tile.x) * 32;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  using AX = metal::extents<int,16,16>;
  using BX = metal::extents<int,16,32>;
  using A = metal::tensor<device bfloat,AX,metal::tensor_inline>;
  using B = metal::tensor<threadgroup bfloat,BX,metal::tensor_inline>;
  mpp::tensor_ops::matmul2d<desc,metal::execution_simdgroup> op;
  auto acc = op.template get_destination_cooperative_tensor<A,B,float>();
  for (ushort i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) acc[i] = 0.0f;

  threadgroup bfloat bank[32 * 64];
  const int r = int(tid) / 4, off = int(tid % 4) * 16;
  for (int k = 0; k < K; k += 64) {
    const int meta = (col + r) * (K / 64) + k / 64;
    const float s = float(scales[meta]), b = float(biases[meta]);
    const int word = meta * 8 + off / 8;
    #pragma clang loop unroll(full)
    for (int t = 0; t < 2; ++t) {
      uint bits = codes[word + t];
      #pragma clang loop unroll(full)
      for (int j = 0; j < 8; ++j) {
        const uint byteBits = bits >> (4 * (j & ~1));
        const float v = j & 1 ? (s * 0.0625f) * float(byteBits & 240u)
                              : s * float(byteBits & 15u);
        bank[r * 64 + off + t * 8 + j] = bfloat(v + b);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (int step = 0; step < 64; step += 16) {
      A left(x + base * K + k + step, AX{}, metal::array<int,2>{1,K});
      B right(bank + step, BX{}, metal::array<int,2>{1,64});
      op.run(left, right, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto p = acc.get_multidimensional_index(i);
      const int row = base + p[1];
      if (row >= first && row < M && uint(p[0]) < 32u) {
        const int dest = row * N + col + p[0];
        if (shape.w) witness[dest] = acc[i];
        y[dest] = bfloat(acc[i]);
      }
    }
  }
}
