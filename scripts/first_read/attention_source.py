"""Adapt the installed MLX Steel causal kernel to an isolated MLXFast probe.
Keep the original reductions and head geometry. Never modify the checkout.
"""
from pathlib import Path
import sys

def one(s, old, new):
    if s.count(old) != 1:
        raise ValueError("MLX attention source differs at " + old[:46])
    return s.replace(old, new, 1)

def make(text):
    text = text.split('R"preamble(',1)[1].split(')preamble"',1)[0]
    end = text.index("[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void attention(")
    header = text[:end].rsplit("// clang-format off",1)[0]
    header = header[:header.index("constant bool align_Q")] + """
constant bool align_Q=false, align_K=false, has_mask=false, do_causal=true;
constant bool has_sinks=false, save_lse=false;
constant int window_size=0;
""" + header[header.index("constant bool has_window"):]
    source = text[end:].split("// Pacifying compiler",1)[1].split("// Split KV attention kernel",1)[0]
    source = source[:source.rindex("\n}")]
    source = one(source, "(void)lid;", "")
    source = one(source, "constexpr short padK = 16 / sizeof(T);",
                 "constexpr short padK = KPAD;")
    source = one(source, "constexpr short padV = 16 / sizeof(T);",
                 "constexpr short padV = VPAD;")
    # A set of five neighboring threadgroups covers the same causal
    # tile of all five query heads that share one pair of K/V heads.
    # Keep block bounds uniform at every threadgroup barrier.
    source=one(source,"const short row_group = simd_group_id / WN;",
               "const short row_group = shared_heads ? head_slot/5 : simd_group_id / WN;")
    # Interleave independent output columns. Each dot product still visits
    # both eight-key fragments in order, with the original causal mask.
    source = one(source, "for (short id = 0; id < TVh; id++) {", "for (short oi=0;oi<(STRIPE ? TK : TVh);oi++) {")
    source = one(source, "for (short ik = 0; ik < TK; ik++) {", """for (short ii=0;ii<(STRIPE ? TVh : TK);ii++) {
          const short id=STRIPE ? ii : oi;
          const short ik=STRIPE ? oi : ii;""")
    source = one(source, "(WN == 2) && (BK == 32 || sizeof(T) == 4)", "(REGQ == 1 || REGQ == 2)")
    source = one(source, 'static_assert(TQ == 1, "Check TQ");',
                 'static_assert(TQ == 1 || (TQ == 2 && !q_in_registers), "Check TQ");')
    # Q and K are already BF16. Only their input registers can be narrow.
    # Keep scores, V multiplication and both accumulators in Float.
    source = one(source, "metal::conditional_t<WN == 2, T, AccumType>",
                 "metal::conditional_t<(REGQ >= 2 && REGQ <= 4), T, AccumType>")
    source = one(source, "MMATile<MMAInType, 1, 1, MMAFrag_in_t> Vtile;",
                 "MMATile<AccumType, 1, 1, MMAFrag_acc_t> Vtile;")
    source = one(source, "threadgroup T* Vs = KV_smem;", """
    threadgroup T separateValues[SEPARATE ? tgp_mem_1 : 1];
    threadgroup T* Vs = SEPARATE ? separateValues : KV_smem;""")
    # K and V can use distinct storage. The barrier after the K load and
    # before the V multiply stays in place on both paths.
    source = one(source, "    threadgroup_barrier(mem_flags::mem_threadgroup);\n\n    // Load V blocks",
                 "    if constexpr (!SEPARATE) threadgroup_barrier(mem_flags::mem_threadgroup);\n\n    // Load V blocks")
    source = one(source, "    // Load K block and apply scale\n    threadgroup_barrier(mem_flags::mem_threadgroup);",
                 "    // Load K block and apply scale\n    if constexpr (!SEPARATE) threadgroup_barrier(mem_flags::mem_threadgroup);")
    source = source.replace("simdgroup_barrier(mem_flags::mem_none);",
                            "if constexpr (FENCE) simdgroup_barrier(mem_flags::mem_none);")
    # In the two-buffer variant, the barrier after loading K separates
    # the previous V reads from a new V load. Start the load before QK.
    first=source.index("    // Load V blocks")
    last=source.index("    // Do softmax",first)
    load=source[first:last]
    source=one(source,load,"    if constexpr (SEPARATE != 2) {\n"+load+"    }\n")
    anchor="    Stile.clear();\n\n    threadgroup_barrier(mem_flags::mem_threadgroup);"
    source=one(source,anchor,anchor+"\n    if constexpr (SEPARATE == 2) {\n"+load+"    }")
    # Two banks allow loading block k+1 while the group consumes block k.
    # A full threadgroup barrier at each iteration separates readers from
    # the next writer to a given bank. Keep the original final-block mask.
    source=one(source,"threadgroup T KV_smem[tgp_mem_s];",
               "threadgroup T KV_smem[BANKS*tgp_mem_s];")
    source=one(source,"threadgroup T separateValues[SEPARATE ? tgp_mem_1 : 1];",
               "threadgroup T separateValues[SEPARATE ? BANKS*tgp_mem_1 : 1];")
    start=source.index("    // Load K block and apply scale")
    stop=source.index("    STEEL_PRAGMA_UNROLL",start)
    top=source[start:stop]
    prefetch="""
      const int look=kb+1;
      if (look<kb_lim) {
        KBlockLoader aheadK(K+look*BK*params->K_strides[2],params->K_strides[2],
            KV_smem+(look&1)*tgp_mem_s,simd_group_id,simd_lane_id);
        if (look==params->NK_aligned) aheadK.load_safe(short2(BD,params->kL_rem));
        else aheadK.load_unsafe();
      }
"""
    value=prefetch.replace("KBlockLoader","VBlockLoader").replace("aheadK","aheadV").replace(
        "(K+look","(V+look").replace("K_strides","V_strides").replace(
        "KV_smem","separateValues").replace("tgp_mem_s","tgp_mem_1").replace("short2(BD","short2(BV")
    source=one(source,top,"""
    if constexpr (BANKS==2) {
      if (kb==0) {
        if (kb==params->NK_aligned) {
          loader_k.load_safe(short2(BD,params->kL_rem));
          loader_v.load_safe(short2(BV,params->kL_rem));
        } else {
          loader_k.load_unsafe();
          loader_v.load_unsafe();
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      Ks=KV_smem+(kb&1)*tgp_mem_s;
      Vs=separateValues+(kb&1)*tgp_mem_1;
      Stile.clear();
      if constexpr (AHEAD!=3) { """+prefetch+""" }
      if constexpr (AHEAD==1) { """+value+""" }
    } else {
"""+top+"    }\n")
    source=one(source,"    if constexpr (SEPARATE != 2) {",
        "    if constexpr (AHEAD==3) {"+prefetch+"}\n    if constexpr (AHEAD>=2) {"+value+
        "}\n    if constexpr (BANKS==1 && SEPARATE != 2) {")
    start=source.index("Otile.template row_bin_op<MulOp>(factor);")
    stop=source.index("for (short iq = 0; iq < TQ; iq++)",start)
    source=source[:start]+one(source[start:stop],"threadgroup_barrier(mem_flags::mem_threadgroup);",
               "if constexpr(BANKS==1) threadgroup_barrier(mem_flags::mem_threadgroup);")+source[stop:]
    # Each loader lane reads one contiguous fragment of a single key row.
    # Change its source exactly once, at the first current-chunk row for
    # that lane. An original 2,044-token boundary can bisect a 16-row tile.
    anchor="  for (int kb = kb_start; kb < kb_lim; kb++) {"
    source=one(source,anchor,anchor+"""
    if constexpr (MERGED) {
      static_assert(!MERGED || (BANKS==1 && WM==4 && BK==16 && REGQ==2 && GROUPING==0), "Merged geometry");
      const int row=kb*BK+int(loader_k.bi);
      if (row>=origin && row<origin+BK && row<n) {
        const int idx=(int(kv_head_idx)*qm+row-(kn-qm))*BD;
        loader_k.src=currentK+idx+int(loader_k.bj);
        loader_v.src=currentV+idx+int(loader_v.bj);
      }
    }
""")
    prefix = """
    using namespace mlx::steel;
    using T = bfloat16_t;
    using AccumType = float;
    using MaskType = T;
    constexpr int BANKS=AHEAD>0 ? 2 : 1;
    constexpr int BQ = WM*((REGQ == 3 || REGQ == 5) ? 16 : 8), BK=16, BD=128, BV=128, WN=1;
    const uint simd_lane_id=thread_index_in_simdgroup;
    const uint simd_group_id=simdgroup_index_in_threadgroup;
    const uint3 group=threadgroup_position_in_grid;
    constexpr bool shared_heads=GROUPING==1 || GROUPING==3;
    const uint head_slot=(group.x%5)*WM+simd_group_id;
    const uint blocks=(queryData_shape[2]+BQ-1)/BQ;
    const uint x=GROUPING ? group.x/5 : group.x;
    const uint y=GROUPING ? group.y*5+(shared_heads ? head_slot%5 : group.x%5) : group.y;
    const uint pos=5*group.x;
    const uint tile=MERGED ? panels[pos+4] : (GROUPING>=3 ? blocks-1-x : x);
    const uint3 tid=uint3(tile,y,group.z);
    const int lo=MERGED ? int(panels[pos]) : 0;
    const int origin=MERGED ? int(panels[pos+3]) : 0;
    const device T* Q=queryData+lo*BD;
    const device T* K=keyData;
    const device T* V=valueData;
    device T* O=outData+(MERGED ? (lo-int(panels[0]))*40*BV : 0);
    const device T* mask=nullptr;
    const device T* sinks=nullptr;
    device float* lse=nullptr;
    const thread AttnMaskParams* mask_params=nullptr;
    int qm=queryData_shape[2], kn=keyData_shape[2], h=queryData_shape[1], heads=keyData_shape[1];
    int m=MERGED ? int(panels[pos+1]) : qm, n=MERGED ? int(panels[pos+2]) : kn;
    const thread AttnParams geometry{
        1,h,BD,m,n,h/heads,scaleIn[0],
        (m+BQ-1)/BQ,(n+BK-1)/BK,m/BQ,n/BK,m%BQ,n%BK,n-m,
        {h*qm*BD,qm*BD,BD},{heads*kn*BD,kn*BD,BD},{heads*kn*BD,kn*BD,BD},
        {h*m*BV,MERGED ? BV : m*BV,MERGED ? h*BV : BV}
    };
    const thread AttnParams* params=&geometry;
"""
    return header, prefix+source

if __name__ == "__main__":
    root=Path(sys.argv[1])
    header,source=make(Path("quickfreshg2/.build/checkouts/mlx-swift/Source/Cmlx/mlx-generated/steel_attention.cpp").read_text())
    (root/"attention.h").write_text(header)
    (root/"attention.inc").write_text(source)
