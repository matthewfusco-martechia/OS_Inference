// Append inside the pinned MLXFast Metal context after the original vector
// qmm header and fused helper. The supervisor validates all resource extents,
// mode, profile, grid and receipts. d = {M,K,output row stride in words}.
inline uint3 splitBlock(uint3 g, uint n) {
    const uint ix = g.x + n * (g.y & 3u);
    return uint3(ix / 4u, (g.y & ~3u) + (ix & 3u), 0);
}

// Two short dispatches, one per role, each writing compact low columns only.
kernel void split_low8(
    device const uint* codes [[buffer(0)]],
    device const bfloat16_t* scales [[buffer(1)]],
    device const bfloat16_t* biases [[buffer(2)]],
    device const bfloat16_t* x [[buffer(3)]],
    device bfloat16_t* low [[buffer(4)]],
    constant int* d [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat16_t rhs[2 * 64 * 72];
    if ((d[0] != 2048 && d[0] != 2047) || d[1] != 5120 || d[2] != 15232 ||
        g.x >= 238 || g.y >= 32 || g.z) return;
    qmm_t_nax_staged_impl<bfloat16_t,64,4,bfloat16_t,64,64,64,16>(
        codes,scales,biases,x,low,rhs,d[1],d[2],d[0],d[1],splitBlock(g,238),sid,lane);
}

// One long dispatch. Keep full output pitch and original weights, changing
// only the number of live 32-column blocks and the corresponding swizzle.
kernel void split_low32(
    device const uint* gc [[buffer(0)]],
    device const bfloat16_t* gs [[buffer(1)]],
    device const bfloat16_t* gb [[buffer(2)]],
    device const uint* uc [[buffer(3)]],
    device const bfloat16_t* us [[buffer(4)]],
    device const bfloat16_t* ub [[buffer(5)]],
    device const bfloat16_t* x [[buffer(6)]],
    device bfloat16_t* active [[buffer(7)]],
    constant int* d [[buffer(8)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat16_t rhs[2 * 64 * 72];
    if ((d[0] != 2044 && d[0] != 2043) || d[1] != 5120 || d[2] != 17408 ||
        g.x >= 476 || g.y >= 32 || g.z) return;
    m5_gate_up_swiglu<bfloat16_t,64,4,bfloat16_t,64,64,64,16>(
        gc,gs,gb,uc,us,ub,x,active,rhs,d[1],d[2],d[0],d[1],splitBlock(g,476),sid,lane);
}

inline bfloat16_t splitActivation(bfloat16_t g, bfloat16_t u) {
    const auto e = 1 / (1 + metal::precise::exp(metal::abs(g)));
    const bfloat16_t s = (g < 0) ? e : 1 - e;
    const bfloat16_t activated = g * s;
    return activated * u;
}

// One writer per output word. No separate concatenate on either length.
kernel void split_join8(
    device const bfloat16_t* lowG [[buffer(0)]],
    device const bfloat16_t* lowU [[buffer(1)]],
    device const bfloat16_t* highG [[buffer(2)]],
    device const bfloat16_t* highU [[buffer(3)]],
    device bfloat16_t* active [[buffer(4)]],
    constant uint& m [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if ((m != 2048 && m != 2047) || i >= m*17408u) return;
    const uint r = i / 17408u, c = i % 17408u;
    if (c < 15232u) {
        const uint j = r*15232u + c;
        active[i] = splitActivation(lowG[j],lowU[j]);
    } else {
        const uint j = r*2176u + c - 15232u;
        active[i] = splitActivation(highG[j],highU[j]);
    }
}

// Only after split_low32 completes and the CPU releases its compact outputs.
kernel void split_join32(
    device const bfloat16_t* highG [[buffer(0)]],
    device const bfloat16_t* highU [[buffer(1)]],
    device bfloat16_t* active [[buffer(2)]],
    constant uint& m [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if ((m != 2044 && m != 2043) || i >= m*2176u) return;
    const uint j = (i/2176u)*17408u + 15232u + i%2176u;
    active[j] = splitActivation(highG[i],highU[i]);
}
