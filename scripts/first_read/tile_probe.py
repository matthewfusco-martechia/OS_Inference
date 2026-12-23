"""Generate M4-only MLX attention probes from the host's pinned open-source Steel template.
Usage on the M4: python3 tile_probe.py .../mlx-generated/steel_attention.cpp OUTPUT
"""
from pathlib import Path
import sys

def generate(path, out):
    content = path.read_text().split('R"preamble(\n', 1)[1]
    header = content[:content.index("constant bool align_Q ")]
    header += """constant bool has_mask=false, do_causal=true, has_sinks=false, save_lse=false;
constant int window_size=0;
constant bool has_window=false;
"""
    header += content[content.index("// True if the key"):content.index("// clang-format off", content.index("// True if the key"))]
    body = content.split("void attention(", 1)[1].split("// clang-format on", 1)[1]
    body = body.split("// Split KV attention kernel", 1)[0].rsplit("}",1)[0]
    body = body[:body.index("  if (save_lse)")] + body[body.index("  int kb_lim"):]
    body = body[:body.index("    // Other masking")] + body[body.index("    threadgroup_barrier", body.index("    // Other masking")):]
    body = body[:body.index("  if (has_sinks)")] + body[body.index("  // Loop over KV seq length"):]
    body = body[:body.index("  // Store the logsumexp")] + body[body.index("  // Store results"):]
    body = body.replace("constexpr bool q_in_registers = (WN == 2) && (BK == 32 || sizeof(T) == 4);",
                        "constexpr bool q_in_registers = QREG;")
    assert "QREG" in body
    body = body.replace("simdgroup_barrier(mem_flags::mem_none);",
                        "if constexpr (FENCE) simdgroup_barrier(mem_flags::mem_none);")
    prelude = """using T = bfloat16_t;
using AccumType = float;
constexpr int BD = 128, BV = 128, BK = 16, WN = 1, BQ = WM * 8;
const device T *Q=qq, *K=kk, *V=vv;
device T *O=oo;
const uint simd_lane_id=thread_index_in_simdgroup;
const uint simd_group_id=simdgroup_index_in_threadgroup;
const uint3 tid=threadgroup_position_in_grid;
const uint3 lid=thread_position_in_threadgroup;
const int ql=qq_shape[2], kl=kk_shape[2];
const bool align_Q=ql%BQ==0, align_K=kl%BK==0;
AttnParams meta = {1,40,128,ql,kl,5,scaleValue[0],(ql+BQ-1)/BQ,(kl+BK-1)/BK,
                     ql/BQ, kl/BK, ql%BQ,kl%BK,kl-ql,
                     {qq_strides[0], qq_strides[1], qq_strides[2]},
                     {kk_strides[0], kk_strides[1], kk_strides[2]},
                     {vv_strides[0], vv_strides[1], vv_strides[2]},
                     {40*ql*128, ql*128, 128}};
const thread AttnParams* params=&meta;
"""
    out.mkdir(exist_ok=True)
    (out / "probe.h").write_text(header)
    (out / "probe.metal").write_text(prelude + body)
if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
