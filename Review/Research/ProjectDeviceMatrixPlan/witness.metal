// Generate two kernels. One uses the actual K16 helper, the other the
// same K64 collective section as the real operator. Check all prefixes.
  const device bfloat* x = probeLeft;
  const bool stress = probeMode[0] != 0u;
  const int lid = int(thread_position_in_grid.x);
  const int sg = int(simdgroup_index_in_threadgroup);
  const int K = 192, base = 0, tile_size = 4608;
  threadgroup bfloat Ws[2*4608];
  // @DECL
  for (int it = 0; it < 3; ++it) {
    const int k = it*64;
    const int bank = (it & 1)*tile_size;
    for (int t = lid; t < tile_size; t += 128) {
      const int col = t / 72, kk = t % 72;
      int v = (kk == ((17*col + it + 3) % 64)) ? (col+1)*(it+1) : 0;
      if (stress) {
        v = col < 8 ? ((col & 1) ? -1 : 1)
                    : ((col*19 + (k+kk)*13 + (col*kk)%29) % 251 - 125);
      }
      Ws[bank+t] = bfloat(kk < 64 ? v : -213);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // @RUN
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
// @OLD_DECL
  using LeftFrag = BaseNAXFrag::dtype_frag_t<bfloat>;
  metal::vec<float,8> sum16[4];
  STEEL_PRAGMA_UNROLL
  for (short j = 0; j < 4; ++j) sum16[j] = metal::vec<float,8>(0.0f);
// @OLD_RUN
    STEEL_PRAGMA_UNROLL
    for (short s = 0; s < 4; ++s) {
      LeftFrag lhs;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 8; ++i) {
        const short2 rc = BaseNAXFrag::get_coord(i);
        lhs[i] = x[(sg * 16 + rc.y)*K + k + 16*s + rc.x];
      }
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 4; j += 2) {
        LeftFrag w0, w1;
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 8; ++i) {
          const short2 rc = BaseNAXFrag::get_coord(i);
          const int b = bank + (j*16 + rc.y)*72 + 16*s + rc.x;
          w0[i] = Ws[b];
          w1[i] = Ws[b + 16*72];
        }
        BaseNAXFrag::mma(sum16[j], sum16[j+1], lhs, metal::bool_constant<false>{},
                         w0, w1, metal::bool_constant<true>{});
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 4; ++j) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 8; ++i) {
        const short2 rc = BaseNAXFrag::get_coord(i);
        probeRows[it*4096 + (sg*16 + rc.y)*64 + j*16 + rc.x] = sum16[j][i];
      }
    }
// @NEW_WRITE
    STEEL_PRAGMA_UNROLL
    for (ushort j = 0; j < carry.get_capacity(); ++j) {
      if (carry.is_valid_element(j)) {
        const auto p = carry.get_multidimensional_index(j);
        if (uint(p[0]) < 64u && uint(p[1]) < 64u)
          probeRows[it*4096 + p[1]*64 + p[0]] = carry[j];
      }
    }
