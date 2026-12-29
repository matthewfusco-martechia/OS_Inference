// EXP-0033 kernel family: KV handoff copy (MLX prefill cache -> native decode cache). Pure data movement, no
// arithmetic: every 16-byte vector is copied unchanged, so the native cache is bit-identical to MLX's by construction.
//
// Source: one layer's K or V as MLX stores it for batch 1, element (head h, position p, j) at
// h * head_stride + p * pos_stride + j (strides in 16-byte vectors; j contiguous). KVCacheSimple's own storage
// [kvHeads][cap][headDim] has head_stride = cap * vpr, pos_stride = vpr; a single-chunk prefill can leave a
// position-major view (head_stride = vpr, pos_stride = kvHeads * vpr). Destination: the native position-major layout
// [pos][kvHeads][headDim] (NativeQwen3 kCache / vCache, one layer's region). Positions 0 ..< n are copied.
// vpr = vectors (uint4 = 8 bf16) per head row = headDim / 8. Grid: (vpr, n, kvHeads).
extension KernelSource {
    static let handoffCopy = #"""
    [[kernel]] void kv_handoff_copy_u4(
        const device uint4* src [[buffer(0)]],
        device uint4* dst [[buffer(1)]],
        constant uint& n [[buffer(2)]],
        constant uint& head_stride [[buffer(3)]],
        constant uint& pos_stride [[buffer(4)]],
        constant uint& heads [[buffer(5)]],
        constant uint& vpr [[buffer(6)]],
        uint3 gid [[thread_position_in_grid]]) {
      if (gid.x >= vpr || gid.y >= n || gid.z >= heads) { return; }
      dst[(gid.y * heads + gid.z) * vpr + gid.x] = src[gid.z * head_stride + gid.y * pos_stride + gid.x];
    }
    """#
}
