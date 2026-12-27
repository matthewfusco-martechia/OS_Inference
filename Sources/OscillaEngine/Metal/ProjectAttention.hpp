#pragma once
// Opt-in sibling kernels for one immutable project prefix and a writable
// private suffix. Compile after LongContext.hpp to reuse osc_unpack4. Keep
// the standard decoder's entry points, source and compilation untouched.
static const char *projectAttention = R"metal(
// Online softmax over interleaved token partitions. Read packed keys and
// values directly and use the existing BF16 pass two for the final merge.
kernel void osc_project_attention4(
    device const bfloat *query [[buffer(0)]],
    device const ushort *kc [[buffer(1)]], device const bfloat *ks [[buffer(2)]],
    device const bfloat *kb [[buffer(3)]], device const ushort *vc [[buffer(4)]],
    device const bfloat *vs [[buffer(5)]], device const bfloat *vb [[buffer(6)]],
    device bfloat *partials [[buffer(7)]], device float *sums [[buffer(8)]],
    device float *maxima [[buffer(9)]], constant uint& length [[buffer(10)]],
    constant uint& capacity [[buffer(11)]], constant float& scale [[buffer(12)]],
    device const ushort *pkc [[buffer(13)]], device const bfloat *pks [[buffer(14)]],
    device const bfloat *pkb [[buffer(15)]], device const ushort *pvc [[buffer(16)]],
    device const bfloat *pvs [[buffer(17)]], device const bfloat *pvb [[buffer(18)]],
    constant uint& prefix [[buffer(19)]], constant uint& pitch [[buffer(20)]],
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
        const bool project = t < prefix;
        uint index = project ? group.x * pitch + t : group.x * capacity + (t - prefix);
        float4 key = osc_unpack4(project ? pkc : kc, project ? pks : ks, project ? pkb : kb, index, lane);
        float4 val = osc_unpack4(project ? pvc : vc, project ? pvs : vs, project ? pvb : vb, index, lane);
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
kernel void osc_project_attention4_gqa5(
    device const bfloat *query [[buffer(0)]],
    device const ushort *kc [[buffer(1)]], device const bfloat *ks [[buffer(2)]],
    device const bfloat *kb [[buffer(3)]], device const ushort *vc [[buffer(4)]],
    device const bfloat *vs [[buffer(5)]], device const bfloat *vb [[buffer(6)]],
    device bfloat *partials [[buffer(7)]], device float *sums [[buffer(8)]],
    device float *maxima [[buffer(9)]], constant uint& length [[buffer(10)]],
    constant uint& capacity [[buffer(11)]], constant float& scale [[buffer(12)]],
    device const ushort *pkc [[buffer(13)]], device const bfloat *pks [[buffer(14)]],
    device const bfloat *pkb [[buffer(15)]], device const ushort *pvc [[buffer(16)]],
    device const bfloat *pvs [[buffer(17)]], device const bfloat *pvb [[buffer(18)]],
    constant uint& prefix [[buffer(19)]], constant uint& pitch [[buffer(20)]],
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
        const bool project = t < prefix;
        uint index = project ? group.x * pitch + t : group.x * capacity + (t - prefix);
        float4 key = osc_unpack4(project ? pkc : kc, project ? pks : ks, project ? pkb : kb, index, lane);
        float4 val = osc_unpack4(project ? pvc : vc, project ? pvs : vs, project ? pvb : vb, index, lane);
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
