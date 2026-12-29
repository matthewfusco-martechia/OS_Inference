// One caller-owned 64-deep panel per collective. The generator supplies
// either the unchanged affine loader or an independent synthetic RHS.
// @BEGIN
  constexpr auto panelDesc = mpp::tensor_ops::matmul2d_descriptor(
      64, 64, 64, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  using PanelExt = metal::extents<int,64,64>;
  using PanelX = metal::tensor<device bfloat,PanelExt,metal::tensor_inline>;
  using PanelW = metal::tensor<threadgroup bfloat,PanelExt,metal::tensor_inline>;
  mpp::tensor_ops::matmul2d<panelDesc,metal::execution_simdgroups<4>> panelOp;
  auto carry = panelOp.template get_destination_cooperative_tensor<PanelX,PanelW,float>();
  STEEL_PRAGMA_UNROLL
  for (ushort j = 0; j < carry.get_capacity(); ++j) {
    if (carry.is_valid_element(j)) carry[j] = 0.0f;
  }
// @STEP
    // Both input views are read-only. Tensor layout traits require
    // unqualified element types. Strides are counts of BF16 words.
    PanelX panelA(const_cast<device bfloat*>(x + base * K + k),
                  PanelExt{}, metal::array<int,2>{1,K});
    PanelW panelB(Ws + (it & 1) * tile_size,
                  PanelExt{}, metal::array<int,2>{1,72});
    panelOp.run(panelA, panelB, carry);
// @PLAIN
  STEEL_PRAGMA_UNROLL
  for (ushort j = 0; j < carry.get_capacity(); ++j) {
    if (carry.is_valid_element(j)) {
      const auto p = carry.get_multidimensional_index(j);
      const int row = base + p[1];
      if (row >= y_row && row < M && uint(p[0]) < 64u)
        y[row*N + y_col + p[0]] = static_cast<U>(carry[j]);
    }
  }
// @PAIR
  // The final K iteration already fenced all panel reads. One dead bank
  // now holds the two BF16 casts for the fused epilogue. No extra buffer.
  STEEL_PRAGMA_UNROLL
  for (ushort j = 0; j < carry.get_capacity(); ++j) {
    if (carry.is_valid_element(j)) {
      const auto p = carry.get_multidimensional_index(j);
      const int r = p[1], c = p[0];
      if (uint(r) < 64u && uint(c) < 64u) {
        Ws[r*64 + c] = static_cast<bfloat16_t>(carry[j]);
        // @AUDIT
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int lane = int(simd_gid)*32 + int(simd_lid);
  STEEL_PRAGMA_UNROLL
  for (short f = 0; f < 16; ++f) {
    const int i = lane + f*128;
    const int r = i / 32, c = i % 32;
    const int row = base + r;
    if (row >= y_row && row < M) {
      const bfloat16_t g = Ws[r*64 + c];
      const bfloat16_t u = Ws[r*64 + c + 32];
      const auto e = 1 / (1 + metal::precise::exp(metal::abs(g)));
      const bfloat16_t s = (g < 0) ? e : 1 - e;
      const bfloat16_t activated = g * s;
      y[row*N + y_col + c] = activated * u;
    }
  }
// @AUDIT_CODE
        const int row = base + r;
        if (row >= y_row && row < M) {
          const int dest = row*N + y_col + (c % 32);
          if (c < 32) gateCheck[dest] = carry[j];
          else upCheck[dest] = carry[j];
        }
