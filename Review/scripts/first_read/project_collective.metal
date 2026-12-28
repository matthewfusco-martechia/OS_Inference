// Standalone experiment. One threadgroup owns all 64 rows, with
// ordinary tensor views on immutable shared operands and a cooperative
// FP32 result. The SDK requires single-SIMD scope for register inputs.
kernel void @NAME(
    const device float* lhs [[buffer(0)]],
    const device float* rhs [[buffer(1)]],
    device float* result [[buffer(2)]],
    constant uint& steps32 [[buffer(3)]],
    uint3 coord [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  using Left = @LEFT;
  constexpr int n = @N, cols = @COLS;
  constexpr bool transpose_b = @TRANSPOSE;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      64, cols, 16, false, transpose_b, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
  using AX = metal::extents<int,16,64>;
  using BX = metal::extents<int,@RIGHT_EXTENTS>;
  using CX = metal::extents<int,cols,64>;
  using A = metal::tensor<threadgroup Left, AX, metal::tensor_inline>;
  using B = metal::tensor<threadgroup bfloat, BX, metal::tensor_inline>;
  using C = metal::tensor<device float, CX, metal::tensor_inline>;

  const uint seed = coord.x & 7u;
  threadgroup Left a[2 * 64 * 16];
  threadgroup bfloat b[2 * n * 16];
  // Pack the two different 16-term steps once. Both arms use the same
  // 64 independent LHS rows and one common RHS for each threadgroup.
  for (uint i = lid; i < 64u * 32u; i += 128u) {
    const uint s = i / (64u*16u), r = (i/16u) % 64u, k = i % 16u;
    a[i] = Left(lhs[(seed*64u + r)*32u + s*16u + k]);
  }
  for (uint i = lid; i < n * 32u; i += 128u) {
    const uint s = i / (n*16u), off = i % (n*16u);
    const uint c = transpose_b ? off/16u : off%n;
    const uint k = transpose_b ? off%16u : off/n;
    b[i] = bfloat(rhs[(seed*n + c)*32u + s*16u + k]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // @INIT
  #pragma clang loop unroll(disable)
  for (uint t = 0; t < steps32; ++t) {
    STEEL_PRAGMA_UNROLL
    for (uint s = 0; s < 2; ++s) {
      A left(a + s*64*16, AX{});
      // @ACCUMULATE
    }
  }
  // @STORE
}
