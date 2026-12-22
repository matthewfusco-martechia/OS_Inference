// Each lane in SIMD group zero handles one source. Preserve the order
// of the partial sums within each source and of the softmax denominator.
if (sg == 0) {
    int src = min(int(lane), int(NS) - 1);
    int start = src * (@QUERIES@ + 1);
    float sumsq = 0.f;
    for (int g = 0; g < NSG; ++g) sumsq += red[g][start];
    float norm = rsqrt(sumsq / float(H) + 1e-6f);
    if (lane < uint(NS)) inv[src] = norm;
    float scale = rsqrt(float(H));
    for (int q = 0; q < @QUERIES@; ++q) {
        float d = 0.f;
        for (int g = 0; g < NSG; ++g) d += red[g][start + 1 + q];
        float score = d * norm * scale;
        float largest = -INFINITY;
        for (int i = 0; i < NS; ++i)
            largest = max(largest, simd_shuffle(score, ushort(i)));
        float e = exp(score - largest);
        float z = 0.f;
        for (int i = 0; i < NS; ++i) z += simd_shuffle(e, ushort(i));
        if (lane < uint(NS)) @OUTPUT@ = e / z;
    }
}
