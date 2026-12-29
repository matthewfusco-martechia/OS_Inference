// Private staging prepends the exact MLX utils + packed vector header.
// Instantiate twice, once per destination type. Keep the reference K16 path.
kernel void mn_reference_@TYPE(
    const device uint* codes [[buffer(0)]],
    const device bfloat16_t* scales [[buffer(1)]],
    const device bfloat16_t* biases [[buffer(2)]],
    const device bfloat16_t* inputRows [[buffer(3)]],
    device @TYPE* outputs [[buffer(4)]],
    constant int* dims [[buffer(5)]],
    uint3 pos [[threadgroup_position_in_grid]],
    uint groupNo [[simdgroup_index_in_threadgroup]],
    uint laneNo [[thread_index_in_simdgroup]]) {
    const uint ix = pos.x + (uint(dims[1]) / 64u) * (pos.y & 3u);
    const uint3 tile = uint3(ix / 4u, (pos.y & ~3u) + (ix & 3u), 0);
    threadgroup bfloat16_t rhs[2 * 64 * 72];
    qmm_t_nax_staged_impl<bfloat16_t, 64, 4, @TYPE, 64, 64, 64, 16>(
        codes, scales, biases, inputRows, outputs, rhs,
        dims[0], dims[1], dims[2], dims[0], tile, groupNo, laneNo);
}
// @ONCE
kernel void mn_round(const device float* inRows [[buffer(0)]],
                     device bfloat16_t* outRows [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    outRows[i] = bfloat16_t(inRows[i]);
}
