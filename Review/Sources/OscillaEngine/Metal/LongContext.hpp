#pragma once
// Qwen3 non-traditional RoPE. The prompt adapter evaluates the YaRN table once
// with MLX. Round the magnitude adjustment before applying the rotation.
static const char *longContext = R"metal(
kernel void osc_yarn(
    device const bfloat *q [[buffer(0)]], device const bfloat *k [[buffer(1)]],
    device bfloat *outQ [[buffer(2)]], device bfloat *outK [[buffer(3)]],
    constant uint& position [[buffer(4)]], device const float *frequencies [[buffer(5)]],
    constant uint& heads [[buffer(6)]], constant uint& stride [[buffer(7)]],
    constant uint& headStride [[buffer(8)]], constant float& gain [[buffer(9)]],
    uint2 id [[thread_position_in_grid]]) {
    const bool query = id.y < heads;
    const uint head = query ? id.y : id.y - heads;
    const uint src = head * 128 + id.x;
    device const bfloat *in = query ? q : k;
    device bfloat *out = query ? outQ + src : outK + head * headStride + position * stride + id.x;
    float angle = float(position) * (1.0f / frequencies[id.x]);
    float a = fast::cos(angle), b = fast::sin(angle);
    float x = float(bfloat(in[src] * bfloat(gain)));
    float y = float(bfloat(in[src + 64] * bfloat(gain)));
    // MLX rounds the sine products first, then fuses the cosine products
    // into their sums. Leaving contraction to the compiler can change K by
    // one BF16 step and eventually change the greedily chosen token.
    out[0] = bfloat(fma(x, a, -y * b));
    out[64] = bfloat(fma(y, a, x * b));
}

// One SIMD group per 64-value affine group. Each lane emits the two
// adjacent nibbles consumed by MLX's packed uint32 cache layout.
kernel void osc_cache_append4(
    device const bfloat *key [[buffer(0)]], device const bfloat *value [[buffer(1)]],
    device uchar *kc [[buffer(2)]], device bfloat *ks [[buffer(3)]], device bfloat *kb [[buffer(4)]],
    device uchar *vc [[buffer(5)]], device bfloat *vs [[buffer(6)]], device bfloat *vb [[buffer(7)]],
    constant uint& capacity [[buffer(8)]], constant uint& position [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    bool isValue = group.y != 0;
    device const bfloat *row = (isValue ? value : key) + 64 * group.x + lane * 2;
    float x = row[0], y = row[1];
    float low = simd_min(min(x, y)), high = simd_max(max(0.0f, max(x, y)));
    bool ascending = abs(low) > abs(high);
    float step = max((high - low) / 15.0f, 1.e-7f) * (ascending ? 1.0f : -1.0f);
    float edge = ascending ? low : high;
    float z = round(edge / step);
    float delta = z == 0 ? step : edge / z;
    float origin = z == 0 ? 0 : edge;
    uint dest = ((group.x / 2) * capacity + position) * 2 + group.x % 2;
    if (lane == 0) {
        (isValue ? vs : ks)[dest] = bfloat(delta);
        (isValue ? vb : kb)[dest] = bfloat(origin);
    }
    uint a = uint(clamp(round((x-origin)/delta), 0.0f, 15.0f));
    uint b = uint(clamp(round((y-origin)/delta), 0.0f, 15.0f));
    (isValue ? vc : kc)[dest * 32 + lane] = uchar(a | (b << 4));
}

// Four consecutive channels per lane. Pack scales and bias per half head.
inline float4 osc_unpack4(device const ushort *codes, device const bfloat *scales,
                         device const bfloat *offsets, uint index, uint lane) {
    uint halfHead = 2 * index + lane / 16;
    uint packed = codes[32 * index + lane];
    float4 x = float4((uint4(packed) >> uint4(0, 4, 8, 12)) & 15u);
    return x * float(scales[halfHead]) + float(offsets[halfHead]);
}

// Online softmax over interleaved token partitions. Read packed keys and
// values directly and use the existing BF16 pass two for the final merge.
kernel void osc_cache_attention4(
    device const bfloat *query [[buffer(0)]],
    device const ushort *kc [[buffer(1)]], device const bfloat *ks [[buffer(2)]],
    device const bfloat *kb [[buffer(3)]], device const ushort *vc [[buffer(4)]],
    device const bfloat *vs [[buffer(5)]], device const bfloat *vb [[buffer(6)]],
    device bfloat *partials [[buffer(7)]], device float *sums [[buffer(8)]],
    device float *maxima [[buffer(9)]], constant uint& length [[buffer(10)]],
    constant uint& capacity [[buffer(11)]], constant float& scale [[buffer(12)]],
    uint3 grid [[threadgroups_per_grid]], uint3 group [[threadgroup_position_in_grid]],
    uint3 shape [[threads_per_threadgroup]], uint3 tid [[thread_position_in_threadgroup]]) {
    uint head = group.x * shape.y + tid.y;
    uint slot = head * grid.z + group.z;
    uint lane = tid.x;
    float4 q;
    for (uint j = 0; j < 4; ++j) q[j] = scale * float(query[128*head + 4*lane + j]);
    float4 acc = 0;
    float sum = 0, peak = -numeric_limits<float>::max();
    for (uint t = group.z; t < length; t += grid.z) {
        uint index = group.x * capacity + t;
        float4 key = osc_unpack4(kc, ks, kb, index, lane);
        float4 val = osc_unpack4(vc, vs, vb, index, lane);
        float score = simd_sum(dot(q, key));
        float next = max(peak, score);
        float prev = fast::exp(peak - next), weight = fast::exp(score - next);
        acc = acc * prev + val * weight;
        sum = sum * prev + weight;
        peak = next;
    }
    if (lane == 0) { sums[slot] = sum; maxima[slot] = peak; }
    for (uint j = 0; j < 4; ++j) partials[128*slot + 4*lane + j] = bfloat(acc[j]);
}

// Qwen3-14B has five query heads for each KV head. One SIMD group loads and
// unpacks each cache row once and updates five independent softmax states.
// Keep the partition order and the pass-two layout of the generic kernel.
kernel void osc_cache_attention4_gqa5(
    device const bfloat *query [[buffer(0)]],
    device const ushort *kc [[buffer(1)]], device const bfloat *ks [[buffer(2)]],
    device const bfloat *kb [[buffer(3)]], device const ushort *vc [[buffer(4)]],
    device const bfloat *vs [[buffer(5)]], device const bfloat *vb [[buffer(6)]],
    device bfloat *partials [[buffer(7)]], device float *sums [[buffer(8)]],
    device float *maxima [[buffer(9)]], constant uint& length [[buffer(10)]],
    constant uint& capacity [[buffer(11)]], constant float& scale [[buffer(12)]],
    uint3 grid [[threadgroups_per_grid]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint block = group.z;
    const uint count = grid.z;
    const uint head = group.x * 5;
    float4 q[5], acc[5];
    float sum[5], peak[5];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 5; ++i) {
        for (uint j = 0; j < 4; ++j) q[i][j] = scale * float(query[128*(head+i) + 4*lane + j]);
        sum[i] = 0;
        peak[i] = -numeric_limits<float>::max();
        acc[i] = 0;
    }
    for (uint t = block; t < length; t += count) {
        uint index = group.x * capacity + t;
        float4 key = osc_unpack4(kc, ks, kb, index, lane);
        float4 val = osc_unpack4(vc, vs, vb, index, lane);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 5; ++i) {
            float score = simd_sum(dot(q[i], key));
            float next = max(peak[i], score);
            float prev = fast::exp(peak[i] - next), weight = fast::exp(score - next);
            acc[i] = acc[i] * prev + val * weight;
            sum[i] = sum[i] * prev + weight;
            peak[i] = next;
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 5; ++i) {
        uint slot = (head+i) * count + block;
        if (lane == 0) { sums[slot] = sum[i]; maxima[slot] = peak[i]; }
        for (uint j = 0; j < 4; ++j) partials[128*slot + 4*lane + j] = bfloat(acc[i][j]);
    }
}
)metal";
