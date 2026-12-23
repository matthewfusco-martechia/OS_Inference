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
    prefix = """
    using namespace mlx::steel;
    using T = bfloat16_t;
    using AccumType = float;
    using MaskType = T;
    constexpr int BQ = WM*((REGQ == 3 || REGQ == 5) ? 16 : 8), BK=16, BD=128, BV=128, WN=1;
    const uint simd_lane_id=thread_index_in_simdgroup;
    const uint simd_group_id=simdgroup_index_in_threadgroup;
    const uint3 tid=threadgroup_position_in_grid;
    const device T* Q=queryData;
    const device T* K=keyData;
    const device T* V=valueData;
    device T* O=outData;
    const device T* mask=nullptr;
    const device T* sinks=nullptr;
    device float* lse=nullptr;
    const thread AttnMaskParams* mask_params=nullptr;
    int m=queryData_shape[2], n=keyData_shape[2], h=queryData_shape[1], heads=keyData_shape[1];
    const thread AttnParams geometry{
        1,h,BD,m,n,h/heads,scaleIn[0],
        (m+BQ-1)/BQ,(n+BK-1)/BK,m/BQ,n/BK,m%BQ,n%BK,n-m,
        {h*m*BD,m*BD,BD},{heads*n*BD,n*BD,BD},{heads*n*BD,n*BD,BD},{h*m*BV,m*BV,BV}
    };
    const thread AttnParams* params=&geometry;
"""
    return header, prefix+source

if __name__ == "__main__":
    root=Path(sys.argv[1])
    header,source=make(Path("quickfreshg2/.build/checkouts/mlx-swift/Source/Cmlx/mlx-generated/steel_attention.cpp").read_text())
    (root/"attention.h").write_text(header)
    (root/"attention.inc").write_text(source)
