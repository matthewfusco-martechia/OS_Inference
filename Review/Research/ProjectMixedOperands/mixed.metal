// The parent generator injects these three sections into both packed helpers.
// A and C retain their original lane order. MPP gathers the right operand
// via its ordinary, transposed, stride-72 view into the current shared bank.
// @BEGIN
  constexpr auto mixedDesc = mpp::tensor_ops::matmul2d_descriptor(
      16, 64, 16, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  using MixedShape = metal::extents<int, 16, 64>;
  using MixedRHS = metal::tensor<threadgroup bfloat, MixedShape, metal::tensor_inline>;
  mpp::tensor_ops::matmul2d<mixedDesc, metal::execution_simdgroup> mixedOp;
  auto mixedA = mixedOp.template get_left_input_cooperative_tensor<bfloat,bfloat,float>();
  auto mixedC = mixedOp.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(mixedA)>, MixedRHS, float>();
  bool mixedOK = mixedA.get_capacity() == 8 && mixedC.get_capacity() == 32;
  if (mixedOK) {
    STEEL_PRAGMA_UNROLL
    for (short p = 0; p < 8; ++p)
      mixedOK = mixedOK && mixedA.is_valid_element(p);
    STEEL_PRAGMA_UNROLL
    for (short p = 0; p < 32; ++p)
      mixedOK = mixedOK && mixedC.is_valid_element(p);
  }
  mixedOK = metal::simd_all(mixedOK);
  if (mixedOK) {
    STEEL_PRAGMA_UNROLL
    for (short p = 0; p < 32; ++p) mixedC[p] = 0.0f;
  }
// @STEP
      if (mixedOK) {
        STEEL_PRAGMA_UNROLL
        for (short s = 0; s < 4; ++s) {
          STEEL_PRAGMA_UNROLL
          for (short p = 0; p < 4; ++p) {
            mixedA[p] = a_cur[s][0][0][p];
            mixedA[p + 4] = a_cur[s][0][1][p];
          }
          MixedRHS mixedB(Ws + (it & 1) * tile_size + 16 * s, MixedShape{},
                          metal::array<int,2>{1,72});
          mixedOp.run(mixedA, mixedB, mixedC);
        }
      }
// @FINISH
  // Invalid layout still crosses every original barrier. Poisoning the
  // result forces the independent byte oracle to decline this candidate.
  STEEL_PRAGMA_UNROLL
  for (short f = 0; f < 4; ++f) {
    STEEL_PRAGMA_UNROLL
    for (short p = 0; p < 8; ++p) {
      Dtile.frag_at(0, f)[p] =
          mixedOK ? mixedC[f * 8 + p] : as_type<float>(0x7fc00000u);
    }
  }
