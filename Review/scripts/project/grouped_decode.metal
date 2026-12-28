    // One SIMD group per session. A group of S sessions cooperatively
    // expands S consecutive members of THIS block's strided subsequence.
    // Every reader consumes its own rows in increasing t, including the
    // last partial tile. Both barriers are uniform across the threadgroup.
    threadgroup float4 sharedK[32 * @S];
    threadgroup float4 sharedV[32 * @S];
    for (uint base = block; base < prefix; base += count * @S) {
        const uint source = base + session * count;
        const uint dest = session * 32 + lane;
        if (source < prefix) {
            const uint row = group.x * pitch + source;
            sharedK[dest] = osc_unpack4(pkc, pks, pkb, row, lane);
            sharedV[dest] = osc_unpack4(pvc, pvs, pvb, row, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(disable)
        for (uint s = 0; s < @S && base + s * count < prefix; ++s) {
            float4 key = sharedK[s * 32 + lane];
            float4 val = sharedV[s * 32 + lane];
            // @SOFTMAX
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // A prefix need not end at the same position within each partition.
    // Resume the original partition, never a freshly numbered suffix.
    const uint first = block < prefix ? block + ((prefix-block+count-1)/count)*count : block;
    for (uint t = first; t < length; t += count) {
        uint index = (session * 8 + group.x) * capacity + (t - prefix);
        float4 key = osc_unpack4(kc, ks, kb, index, lane);
        float4 val = osc_unpack4(vc, vs, vb, index, lane);
        // @SOFTMAX
    }
