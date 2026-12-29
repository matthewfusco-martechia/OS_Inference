// Same seeds and 64x64 outputs as proj_rect. Keep both K16 panels hot.
kernel void proj_point(
    const device float* lhs [[buffer(0)]],
    const device float* rhs [[buffer(1)]],
    device float* result [[buffer(2)]],
    constant uint& steps32 [[buffer(3)]],
    uint3 coord [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  // Descriptor and tensor dimensions go from fastest to slowest.
  constexpr auto desc = convolution2d_descriptor(
      int4(64,64,1,1), int4(16,64,1,1), int2(1,1),
      convolution2d_activation_layout::nhwc, convolution2d_weights_layout::hwio,
      int2(1,1), int2(1,1), 1, true, convolution2d_descriptor::mode::multiply_accumulate);
  convolution2d<desc, metal::execution_simdgroups<4>> op;
  using AX = metal::extents<int,16,64,1,1>;
  using BX = metal::extents<int,64,16,1,1>;
  using CX = metal::extents<int,64,64,1,1>;
  using A = metal::tensor<threadgroup bfloat,AX,metal::tensor_inline>;
  using B = metal::tensor<threadgroup bfloat,BX,metal::tensor_inline>;
  using C = metal::tensor<device float,CX,metal::tensor_inline>;
  const uint seed = coord.x & 7u;
  threadgroup bfloat a[2048], b[2048];
  for (uint i = lid; i < 2048u; i += 128u) {
    const uint s = i / 1024u, r = (i / 16u) % 64u, k = i % 16u;
    const uint loc = (seed * 64u + r) * 32u + s * 16u + k;
    a[i] = bfloat(lhs[loc]);                        // NHWC
    b[s * 1024u + k * 64u + r] = bfloat(rhs[loc]); // HWIO
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  A x0(a,AX{}), x1(a+1024,AX{});
  B w0(b,BX{}), w1(b+1024,BX{});
  auto carry = op.template get_destination_cooperative_tensor<A,B,float>();
  STEEL_PRAGMA_UNROLL
  for (ushort i = 0; i < carry.get_capacity(); ++i)
    if (carry.is_valid_element(i)) carry[i] = 0.0f;
  #pragma clang loop unroll(disable)
  for (uint t = 0; t < steps32; ++t) {
    op.run(x0,w0,carry);
    op.run(x1,w1,carry);
  }
  C output(result + coord.x * 4096u, CX{});
  carry.store(output);
}
