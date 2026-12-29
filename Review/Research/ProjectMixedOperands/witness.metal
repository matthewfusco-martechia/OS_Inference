// One complete 64-row tile. Every output is a small integer times a power
// of two. A probe-only write after each K16 exposes all four prefixes.
  const uint mixedID = uint(thread_position_in_grid.x);
  const uint mixedSG = uint(simdgroup_index_in_threadgroup);
  threadgroup bfloat Ws[2 * 64 * 72];
  for (uint j = mixedID; j < 64u * 72u; j += 128u) {
    const uint row = j / 72u, k = j % 72u;
    const float scale = float(1u << (9u * (row / 16u)));
    const float u = (k % 16u == row % 16u) ? float(1u + k / 16u) : 0.0f;
    Ws[j] = bfloat(-5.0f);
    Ws[64u * 72u + j] = (k < 64u) ? bfloat(u * scale) : bfloat(-7.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // @BEGIN
  mixedOK = metal::simd_all(mixedOK && mixedSG < 4u &&
      mixedID == 32u * mixedSG + uint(thread_index_in_simdgroup));
  STEEL_PRAGMA_UNROLL
  for (short s = 0; s < 4; ++s) {
    if (mixedOK) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 8; ++i) {
        const short2 rc = BaseNAXFrag::get_coord(i);
        const float v = float(witnessSeed[0] + uint(rc.x) + 16u * uint(rc.y));
        mixedA[i] = bfloat(v * float(1u << (8u * (mixedSG & 3u) + uint(s))));
      }
      MixedRHS mixedB(Ws + 64 * 72 + 16 * s, MixedShape{}, metal::array<int,2>{1,72});
      mixedOp.run(mixedA, mixedB, mixedC);
    }
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 32; ++i)
      witnessRows[mixedID * 128u + 32u * uint(s) + uint(i)] =
          mixedOK ? mixedC[i] : -1.0f;
  }
