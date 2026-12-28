// Identical dispatch, BF16 conversion, threadgroup input layout, output
// layout and K16 sequence. Each SIMD group owns exactly 1024 outputs.
kernel void proj_@METHOD(
    const device float* lhs [[buffer(0)]],
    const device float* rhs [[buffer(1)]],
    device float* result [[buffer(2)]],
    constant uint& steps32 [[buffer(3)]],
    uint3 coord [[threadgroup_position_in_grid]],
    uint subgroupNo [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
  constexpr int rows = @ROWS, panels = @PANELS;
  static_assert(rows * panels == 32, "one quadrant or two adjacent panels");
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      rows, 32, 16, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  using AX = metal::extents<int,16,rows>;
  using BX = metal::extents<int,16,32>;
  using CX = metal::extents<int,32,rows>;
  using A = metal::tensor<threadgroup bfloat, AX, metal::tensor_inline>;
  using B = metal::tensor<threadgroup bfloat, BX, metal::tensor_inline>;
  using C = metal::tensor<device float, CX, metal::tensor_inline>;

  const uint seed = coord.x & 7u;
  const uint row = (subgroupNo / (2u / panels)) * rows;
  const uint col = (subgroupNo % (2u / panels)) * panels * 32u;
  threadgroup bfloat a[2 * 64 * 16];
  threadgroup bfloat b[2 * 64 * 16];
  for (uint i = lid; i < 2u * 64u * 16u; i += 128u) {
    const uint s = i / 1024u, r = (i / 16u) % 64u, k = i % 16u;
    const uint loc = (seed * 64u + r) * 32u + s * 16u + k;
    a[i] = bfloat(lhs[loc]);
    b[i] = bfloat(rhs[loc]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Both inputs have K contiguous. The descriptor transposes the right
  // operand. Let the SDK handle the lane map of every cooperative tensor.
  // @INIT
  #pragma clang loop unroll(disable)
  for (uint t = 0; t < steps32; ++t) {
    // @STEP
  }
  // @STORE
}
