// One SIMD group owns sixteen output channels, each with one affine group
// of 64 coefficients at this K step. Two 16-lane halves produce two rows
// each round. The FP32 NAX inputs and the padded tile pitch are unchanged.
struct QuantizedBlockLoaderStaged {
  static_assert(bits == 4 && group_size == 64 && BROWS == 64 && BCOLS == 64,
                "64-by-64 affine4 only");
  static_assert(tgp_size == 128 && dst_ld == 72 && sizeof(T) == 2, "M5 projection only");
  const ushort lane;
  const ushort row0;
  const int pitch;
  const device ushort* src;
  const device T* scales;
  const device T* biases;
  ushort packets[8];
  uint metadata;

  QuantizedBlockLoaderStaged(
      const device uint8_t* src_, const device T* scales_, const device T* biases_,
      const int src_ld, ushort simd_group_id, ushort simd_lane_id) thread
      : lane(simd_lane_id),
        row0(simd_group_id * 16),
        pitch(src_ld / 4),
        src((const device ushort*)src_ + (row0 + (lane >> 4)) * pitch + (lane & 15)),
        scales(scales_ + (row0 + (lane >> 1)) * (src_ld / 64)),
        biases(biases_ + (row0 + (lane >> 1)) * (src_ld / 64)) {}

  void fetch(const int k) thread {
    // Retain the control's two lanes per pair of metadata scalars. Each
    // half reads 32 contiguous code bytes for a different output channel.
    metadata = as_type<uint>(vec<T,2>(scales[k / 64], biases[k / 64]));
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 8; ++i)
      packets[i] = src[(k / 4) + (2 * i) * pitch];
  }

  void store(threadgroup T* dst) const thread {
    const ushort code = lane & 15;
    const ushort table = lane & 16;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 8; ++i) {
      const ushort r = 2 * i + (lane >> 4);
      const uint pair = metal::simd_shuffle(metadata, ushort(2 * r));
      const auto ab = as_type<vec<T,2>>(pair);
      const T level = T(float(code) * float(ab[0]) + float(ab[1]));
      const ushort word = as_type<ushort>(level);
      ushort4 result;
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 4; ++j) {
        const ushort index = table | ((packets[i] >> (4 * j)) & 15);
        result[j] = metal::simd_shuffle(word, index);
      }
      *(threadgroup vec<T,4>*)(dst + (row0+r) * dst_ld + 4*code) =
          as_type<vec<T,4>>(result);
    }
  }
};
