// Same 16 x 64 output per SIMD group as the installed helper. One caller
// owns an output throughout K. Use documented loads/stores for lane mapping.
kernel void classic@SUFFIX(
    const device bfloat* lhs [[buffer(0)]],
    const device bfloat* rhs [[buffer(1)]],
    device float* result [[buffer(2)]],
    constant uint& steps32 [[buffer(3)]],
    uint3 coord [[threadgroup_position_in_grid]],
    uint subgroupNo [[simdgroup_index_in_threadgroup]]) {
  const uint tile = coord.x * 4u + subgroupNo;
  const uint seed = tile & 7u;
  simdgroup_bfloat8x8 a[4][2], b[4][8];
  simdgroup_float8x8 c[2][8];
  STEEL_PRAGMA_UNROLL
  for (short part=0; part<4; ++part) {
    STEEL_PRAGMA_UNROLL
    for (short i=0; i<2; ++i)
      simdgroup_load(a[part][i], lhs + (seed * 16u + 8u*i)*32u + 8u*part, 32);
    STEEL_PRAGMA_UNROLL
    for (short j=0; j<8; ++j)
      simdgroup_load(b[part][j], rhs + (seed * 64u + 8u*j)*32u + 8u*part, 32, ulong2(0), true);
  }
  STEEL_PRAGMA_UNROLL
  for (short i=0; i<2; ++i) {
    STEEL_PRAGMA_UNROLL
    for (short j=0; j<8; ++j) c[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
  }
  #pragma clang loop unroll(disable)
  for (uint t=0; t<steps32; ++t) {
    STEEL_PRAGMA_UNROLL
    for (short s=0; s<2; ++s) {
      STEEL_PRAGMA_UNROLL
      for (short h=0; h<2; ++h) {
        STEEL_PRAGMA_UNROLL
        for (short i=0; i<2; ++i) {
          STEEL_PRAGMA_UNROLL
          for (short j=0; j<8; ++j)
            simdgroup_multiply_accumulate(c[i][j],a[2*s+h][i],b[2*s+h][j],c[i][j]);
        }
      }
      // @CHECK
    }
  }
  // @FINAL
}
// @STORE
  STEEL_PRAGMA_UNROLL
  for (short i=0; i<2; ++i) {
    STEEL_PRAGMA_UNROLL
    for (short j=0; j<8; ++j)
      simdgroup_store(c[i][j], result + (@TILE)*1024u + 8u*i*64u + 8u*j, 64);
  }
// @CAST
kernel void cast_trace(const device float* src [[buffer(0)]],
                       device bfloat* dst [[buffer(1)]],
                       uint at [[thread_position_in_grid]]) {
  dst[at]=bfloat(src[at]);
}
