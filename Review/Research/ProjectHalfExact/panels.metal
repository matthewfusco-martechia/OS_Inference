// One certificate for a complete 16-by-N output panel at a single K16 step.
// A zero of either sign places no constraint. Other BF16 values must scale
// into normal binary16, including every participating lane's right operand.
inline void hx_limit(bfloat v, bool left, thread int& lo, thread int& hi) {
  const ushort mag = as_type<ushort>(v) & 0x7fffu;
  if (mag) {
    const int e = int(mag >> 7);
    lo = max(lo, left ? 113-e : e-142);
    hi = min(hi, left ? 142-e : e-113);
  }
}
inline half hx_recode(bfloat v, int d) {
  const ushort w = as_type<ushort>(v);
  const int m = int(w & 0x7fffu);
  const uint h = m ? uint((m + (d - 112)*128)*8) : 0u;
  return as_type<half>(ushort((w & 0x8000u) | h));
}

// @ENTRY
kernel void @NAME(
    const device @LEFT* lhs [[buffer(0)]],
    const device @RIGHT* rhs [[buffer(1)]],
    device float* result [[buffer(2)]],
    constant uint& k [[buffer(3)]],
    device uint* path [[buffer(4)]],
    uint3 coord [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr bool transpose_b = @TRANSPOSE;
  constexpr uint n = @N;
  const uint tile = coord.x * 4u + sg;
  const uint seed = tile & 7u;
  const uint row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
  const uint col = (((lane >> 2) & 2u) | (lane & 1u)) * 4u;
  using AType = @LEFT;
  using BType = @RIGHT;
  vec<AType,8> a[2];
  vec<BType,8> b[2][n/16];
  vec<float,8> c[n/16];
  STEEL_PRAGMA_UNROLL
  for (short p=0; p<n/16; ++p) c[p]=vec<float,8>(0.0f);
  // @ONCE
  uint converted = 0;
  #pragma clang loop unroll(disable)
  for (uint t=0; t<k/32; ++t) {
    STEEL_PRAGMA_UNROLL
    for (short s=0; s<2; ++s) {
      const uint step = 2u*t + uint(s);
      // @EACH
      // @OP
      // @TRACE
    }
  }
  // @OUT
}

// @READ
  STEEL_PRAGMA_UNROLL
  for (short i=0; i<8; ++i) {
    const uint r = row + (uint(i)>>2)*8u;
    const uint u = col + (uint(i)&3u);
    a[s][i] = lhs[(seed*16u+r)*@PITCH + base + u];
    STEEL_PRAGMA_UNROLL
    for (short p=0; p<n/16; ++p) {
      const uint j = 16u*uint(p) + (transpose_b ? r : u);
      b[s][p][i] = rhs[(seed*n+j)*@PITCH + base + (transpose_b ? u : r)];
    }
  }

// @GUARD
  int lo = @MIN, hi = @MAX;
  STEEL_PRAGMA_UNROLL
  for (short i=0; i<8; ++i) {
    // @LIMIT_LEFT
    STEEL_PRAGMA_UNROLL
    for (short p=0; p<n/16; ++p) hx_limit(b[s][p][i], false, lo, hi);
  }
  lo = simd_max(lo);
  hi = simd_min(hi);
  // All 32 lanes agree. Never switch method within one dot update.
  uint outcome = 1u;
  if (lo <= hi) {
    const int shift = clamp(0,lo,hi);
    outcome = uint(16+shift);
    ++converted;
    vec<@EXACTLEFT,8> x;
    vec<half,8> w[n/16];
    STEEL_PRAGMA_UNROLL
    for (short i=0; i<8; ++i) {
      x[i] = @RECODE_LEFT;
      STEEL_PRAGMA_UNROLL
      for (short p=0; p<n/16; ++p) w[p][i] = hx_recode(b[s][p][i], -shift);
    }
    // @HALF
  } else {
    // @BF
  }

// @DOT
  STEEL_PRAGMA_UNROLL
  for (short p=0; p<n/16; p+=2) {
    HotFrag::mma(c[p], c[p+1], @X, metal::false_type{},
                 @W[p], @W[p+1], metal::bool_constant<transpose_b>{});
  }

// @WRITE
  if (!lane) path[@OFFSET] = @ROUTE;
  STEEL_PRAGMA_UNROLL
  for (short i=0; i<8; ++i) {
    const uint r = row+(uint(i)>>2)*8u;
    const uint u = col+(uint(i)&3u);
    STEEL_PRAGMA_UNROLL
    for (short p=0; p<n/16; ++p)
      result[((@OFFSET)*16u + r)*n + 16u*uint(p) + u] = c[p][i];
  }
