// Isolated M5 Pro FFN. Dispatch one group per destination tile.
// The stage embeds this source after MLXFast's normal utility preamble.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#ifndef METAL_FUNC
#define METAL_FUNC inline
#endif

// Each lane converts 32 weights. Two lanes in succession share an affine
// group. Keep the same high-nibble and low-nibble float expression and
// explicit BF16 rounding as the control's vector loader.
METAL_FUNC void expand32(
    const device uint* codes, const device bfloat* scales,
    const device bfloat* biases, device bfloat* output, uint lane) {
  const uint4 words = ((const device uint4*)codes)[lane];
  const float sk = float(scales[lane >> 1]);
  const float4 s = float4(sk, sk * 0.0625f, sk, sk * 0.0625f);
  const float4 b = float4(float(biases[lane >> 1]));
  const uint4 mask = uint4(15, 240, 15, 240);
  const uint4 shifts = uint4(0, 0, 8, 8);
  device vec<bfloat,4>* target = ((device vec<bfloat,4>*)output) + lane * 8u;
  #pragma clang loop unroll(full)
  for (short u = 0; u < 4; ++u) {
    const uint4 lo = uint4(words[u]) >> shifts;
    target[2*u] = vec<bfloat,4>(s * float4(lo & mask) + b);
    target[2*u+1] = vec<bfloat,4>(s * float4((lo >> 16) & mask) + b);
  }
}

// All 128 threads enter the same full reduction. The last tile starts
// up to five rows early. Only its original, disjoint rows can be stored.
// MPP's tensor view uses an unqualified bfloat in its layout traits.
// A and B are read-only operands. Only out and the audit arrays are written.
template <bool Pair, bool Audit>
METAL_FUNC void device_product(
    const device bfloat* x, const device bfloat* w, const device bfloat* u,
    device bfloat* out, device float* checkW, device float* checkU,
    int m, uint3 pos) {
  constexpr int K = Pair ? 5120 : 17408;
  constexpr int N = Pair ? 17408 : 5120;
  constexpr int W = Pair ? 32 : 64;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      64, W, static_cast<int>(metal::dynamic_extent), false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  using AX = metal::extents<int,K,64>;
  using BX = metal::extents<int,K,W>;
  using A = metal::tensor<device bfloat, AX, metal::tensor_inline>;
  using B = metal::tensor<device bfloat, BX, metal::tensor_inline>;
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
  // Keep the control's four-row-tile locality order.
  const int ix = int(pos.x) + (N/W)*int(pos.y & 3u);
  const int col0 = (ix / 4)*W;
  const int first = (int(pos.y & ~3u) + (ix & 3))*64;
  const int base = min(first, m-64);
  A a(const_cast<device bfloat*>(x + base*K), AX{});
  B b(const_cast<device bfloat*>(w + col0*K), BX{});
  auto leftResult = op.template get_destination_cooperative_tensor<A,B,float>();
  op.run(a,b,leftResult);
  if constexpr (Pair) {
    B upper(const_cast<device bfloat*>(u + col0*K), BX{});
    auto rightResult = op.template get_destination_cooperative_tensor<A,B,float>();
    op.run(a,upper,rightResult);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < leftResult.get_capacity(); ++i) {
      if (leftResult.is_valid_element(i)) {
        const auto p = leftResult.get_multidimensional_index(i);
        const int row = base + p[1];
        if (row >= first && row < m && uint(p[0]) < W) {
          const int dest = row*N + col0 + p[0];
          const bfloat g = static_cast<bfloat>(leftResult[i]);
          const bfloat up = static_cast<bfloat>(rightResult[i]);
          const auto e = 1 / (1 + metal::precise::exp(metal::abs(g)));
          const bfloat s = (g < 0) ? e : 1 - e;
          const bfloat activated = g * s;
          out[dest] = activated * up;
          if constexpr (Audit) {
            checkW[dest] = leftResult[i];
            checkU[dest] = rightResult[i];
          }
        }
      }
    }
  } else {
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < leftResult.get_capacity(); ++i) {
      if (leftResult.is_valid_element(i)) {
        const auto p = leftResult.get_multidimensional_index(i);
        const int row = base + p[1];
        if (row >= first && row < m && uint(p[0]) < W) {
          const int dest = row*N + col0 + p[0];
          out[dest] = static_cast<bfloat>(leftResult[i]);
          if constexpr (Audit) checkW[dest] = leftResult[i];
        }
      }
    }
  }
}
