  // The original NAX float accumulators have 16 x 16 fragments.
  // Round to BF16 exactly as the packed store would. Add the residual
  // only after that conversion. Every participating lane owns 2 x 4
  // elements per fragment, with rows spaced eight positions apart.
  static_assert(BM == 64 && SM == 16 && TM == 1 && BN == 64,
                "Only the verified 64-column NAX route");
  static_assert(metal::is_same_v<U, bfloat16_t>, "Preserve BF16 rounding");
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 2; ++i) {
    const int r = int(sc.y) + 8 * i;
    if (r < rows) {
      const int row = (y_row + sm + r) * N + y_col + sc.x;
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 4; ++j) {
        const int at = row + 16 * j;
        const auto part = Dtile.frag_at(0, j);
        vec<U,4> rounded;
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; ++c) {
          rounded[c] = static_cast<U>(part[4*i + c]);
        }
        const auto previous = *(const device vec<U,4>*)(residual + at);
        *(device vec<U,4>*)(y + at) = previous + rounded;
      }
    }
  }
}
