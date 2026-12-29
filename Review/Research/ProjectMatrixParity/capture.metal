
// Append to the registered projection helper. One SIMD group owns the full
// accumulator, updating in K16 order and writing after every call.
kernel void capture_prefixes(
    const device bfloat* packed [[buffer(0)]],
    device float* snapshots [[buffer(1)]],
    constant uint& panels [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
  const uint col = (((lane >> 2) & 2u) | (lane & 1u)) * 4u;
  vec<float,8> c0(0.f), c1(0.f);
  #pragma clang loop unroll(disable)
  for (uint j=0; j<panels; ++j) {
    const device bfloat* a = packed + j*768u;
    const device bfloat* b = a + 256u;
    vec<bfloat,8> av,b0,b1;
    STEEL_PRAGMA_UNROLL
    for (uint i=0; i<8; ++i) {
      const uint index = (row + (i>>2)*8u)*16u + col + (i&3u);
      av[i] = a[index];
      b0[i] = b[index];
      b1[i] = b[index+256u];
    }
    HotFrag::mma(c0,c1,av,metal::false_type{},b0,b1,metal::true_type{});
    STEEL_PRAGMA_UNROLL
    for (uint i=0; i<8; ++i) {
      const uint out = j*512u + (row + (i>>2)*8u)*32u + col + (i&3u);
      snapshots[out] = c0[i];
      snapshots[out+16u] = c1[i];
    }
  }
}
