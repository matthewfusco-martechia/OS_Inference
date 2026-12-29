// Sections for the complete, unmasked slabs only. The edges retain the
// original K16 products, including their bounds and causal predicates.
// @BEGIN
  static_assert(TQ == 1 && TD == 8 && TK == 2 && TV == 8,
                "One group owns 16 queries, 32 keys and 128 channels");
  constexpr auto scoreDesc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 128, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto valueDesc = mpp::tensor_ops::matmul2d_descriptor(
      16, 64, 32, false, false, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  using KeyExtent = metal::extents<int,128,32>;
  using ValueExtent = metal::extents<int,64,32>;
  using DirectK = metal::tensor<device bfloat,KeyExtent,metal::tensor_inline>;
  using DirectV = metal::tensor<device bfloat,ValueExtent,metal::tensor_inline>;
  mpp::tensor_ops::matmul2d<scoreDesc,metal::execution_simdgroup> qkOp;
  mpp::tensor_ops::matmul2d<valueDesc,metal::execution_simdgroup> pvOp;
  auto cq = qkOp.template get_left_input_cooperative_tensor<bfloat,bfloat,float>();
  auto cs = qkOp.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(cq)>,DirectK,float>();
  auto cp = pvOp.template get_left_input_cooperative_tensor<float,bfloat,float>();
  auto co = pvOp.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(cp)>,DirectV,float>();
  bool layoutOK = cq.get_capacity() == 64 && cs.get_capacity() == 16 &&
                  cp.get_capacity() == 16 && co.get_capacity() == 32;
  if (layoutOK) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 64; ++i) layoutOK = layoutOK && cq.is_valid_element(i);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 16; ++i)
      layoutOK = layoutOK && cs.is_valid_element(i) && cp.is_valid_element(i);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 32; ++i) layoutOK = layoutOK && co.is_valid_element(i);
  }
  layoutOK = metal::simd_all(layoutOK);
  if (layoutOK) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 64; ++i) cq[i] = qPanel.elems()[i];
  }
// @QK
    if (layoutOK) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 16; ++i) cs[i] = 0.0f;
      DirectK keyView(const_cast<device bfloat*>(K),KeyExtent{},metal::array<int,2>{1,1024});
      qkOp.run(cq,keyView,cs);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 16; ++i) Stile.elems()[i] = cs[i];
    } else {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 16; ++i) Stile.elems()[i] = as_type<float>(0x7fc00000u);
    }

// @PV
    if (layoutOK) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 16; ++i) cp[i] = Stile.elems()[i];
    }
    STEEL_PRAGMA_UNROLL
    for (short side = 0; side < 2; ++side) {
      if (side == 1) threadgroup_barrier(mem_flags::mem_none);
      if (layoutOK) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 32; ++i) co[i] = Otile.elems()[32*side+i];
        DirectV valueView(const_cast<device bfloat*>(V + 64*side),
                          ValueExtent{},metal::array<int,2>{1,1024});
        pvOp.run(cp,valueView,co);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 32; ++i) Otile.elems()[32*side+i] = co[i];
      } else {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 32; ++i) Otile.elems()[32*side+i] = as_type<float>(0x7fc00000u);
      }
    }
