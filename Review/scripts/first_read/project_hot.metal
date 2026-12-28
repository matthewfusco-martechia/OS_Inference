// Isolated arithmetic probe. The stager supplies the pinned NAX helper
// and expands one kernel per register shape and accumulator policy.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#ifndef METAL_FUNC
#define METAL_FUNC inline
#endif
#define STEEL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")

struct HotFrag {
  static constant constexpr const short kElemsPerFrag = 8;
  template <typename T> using dtype_frag_t = metal::vec<T, 8>;
  // @PINNED_HELPER
};

// @KERNEL_BEGIN
kernel void @NAME(
    const device float* lhs [[buffer(0)]],
    const device float* rhs [[buffer(1)]],
    device float* result [[buffer(2)]],
    constant uint& steps32 [[buffer(3)]],
    uint3 coord [[threadgroup_position_in_grid]],
    uint subgroupNo [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint n = @N;
  constexpr bool transpose_b = @TRANSPOSE;
  using AType = @LEFT;
  using BType = bfloat;
  using CType = float;
  const uint tile = coord.x * 4u + subgroupNo;
  const uint seed = tile & 7u;
  const uint baseRow = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
  const uint baseCol = (((lane >> 2) & 2u) | (lane & 1u)) * 4u;
  // Two different K=16 panels live in registers throughout the loop.
  // The inputs are loaded in the same order for both variants.
  vec<AType,8> aa[2];
  vec<BType,8> bb[2][n/16];
  STEEL_PRAGMA_UNROLL
  for (short i=0; i<8; ++i) {
    const uint r = baseRow + (i >> 2) * 8u;
    const uint c = baseCol + (i & 3u);
    STEEL_PRAGMA_UNROLL
    for (short s=0; s<2; ++s) {
      aa[s][i] = AType(lhs[(seed * 16u + r) * 32u + 16u*s + c]);
      STEEL_PRAGMA_UNROLL
      for (short p=0; p<n/16; ++p) {
        const uint col = 16u * p + (transpose_b ? r : c);
        const uint k = 16u * s + (transpose_b ? c : r);
        bb[s][p][i] = BType(rhs[(seed * n + col) * 32u + k]);
      }
    }
  }
  vec<float,8> accum[n/16];
  STEEL_PRAGMA_UNROLL
  for (short p=0; p<n/16; ++p) accum[p] = vec<float,8>(0.0f);
  // @DECLARE
  #pragma clang loop unroll(disable)
  for (uint t=0; t<steps32; ++t) {
    STEEL_PRAGMA_UNROLL
    for (short s=0; s<2; ++s) {
      // @STEP
    }
  }
  // @FINISH
  STEEL_PRAGMA_UNROLL
  for (short i=0; i<8; ++i) {
    const uint r = baseRow + (i >> 2) * 8u;
    const uint c = baseCol + (i & 3u);
    STEEL_PRAGMA_UNROLL
    for (short p=0; p<n/16; ++p)
      result[(tile*16u + r)*n + 16u*p + c] = accum[p][i];
  }
}
