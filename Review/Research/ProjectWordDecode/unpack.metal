    // Four bytes in each little-endian word, one code from each byte per mask.
    const float4 lowScale = float4(sk);
    const float4 highScale = float4(sk * 0.0625f);
    const float4 offset = float4(float(bias));
    STEEL_PRAGMA_UNROLL
    for (short u = 0; u < n_words; ++u) {
        const uint packet = raw[u];
        const uchar4 lowBytes = as_type<uchar4>(packet & 0x0f0f0f0fu);
        const uchar4 highBytes = as_type<uchar4>(packet & 0xf0f0f0f0u);
        const float4 even = lowScale * float4(lowBytes) + offset;
        const float4 odd = highScale * float4(highBytes) + offset;
        out4[2*u] = vec<T,4>(float4(even.x, odd.x, even.y, odd.y));
        out4[2*u+1] = vec<T,4>(float4(even.z, odd.z, even.w, odd.w));
    }
