#pragma once
// D > 4096 cannot use D/4 threads. Match MLX rms_looped's order: four
// consecutive BF16 values per lane, then four more one group-width away.
// Reuse Oscilla's reduction and rounding for the first four outputs.
static const char *wideNorm = R"metal(
kernel void osc_wide_norm(
    device const bfloat *a [[buffer(0)]], device const bfloat *b [[buffer(1)]],
    device const bfloat *w [[buffer(2)]], device bfloat *residual [[buffer(3)]],
    device bfloat *normalized [[buffer(4)]], constant float& eps [[buffer(5)]],
    constant uint& width [[buffer(6)]], constant uint& addResidual [[buffer(7)]],
    uint tid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float inv[1], sums[32];
    float x[8], ss = 0;
    uint base = 4 * tid;
    for (uint block = 0; block < 2; ++block) {
        uint start = base + 4096 * block;
        if (start < width) {
            for (uint i = 0; i < 4; ++i) {
                uint j = start + i;
                bfloat value = addResidual ? bfloat(a[j] + b[j]) : a[j];
                if (addResidual) residual[j] = value;
                float v = float(value);
                x[block * 4 + i] = v;
                ss += v * v;
            }
        }
    }
    rms_norm_tail<bfloat, 4>(x, ss, w + base, normalized + base, eps, width, true,
                             inv, sums, lane, group);
    if (base + 4096 < width) {
        for (uint i = 0; i < 4; ++i) {
            uint j = base + 4096 + i;
            normalized[j] = w[j] * bfloat(x[4 + i] * inv[0]);
        }
    }
}
)metal";
