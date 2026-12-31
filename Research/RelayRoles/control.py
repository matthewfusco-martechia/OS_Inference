"""Rebind the registered arithmetic to full row-major projection matrices."""
import ast
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]/"Review"
HELPER = "6da6be0cc180cfb1faffa5d31147e73d31485e0c5d5bc6c83e0892bcb4b7d8b2"


def pinned(path,digest):
    data=(ROOT/path).read_bytes()
    if sha256(data).hexdigest()!=digest:
        raise ValueError(path)
    return data.decode()


def source():
    src=pinned("Research/RegisteredSources/M5AttentionNextSource.swift",
               "7f15d58f1b7c5bd3102eec0241b3c75833956e56d8e2787415ee6851f2a2e040")
    pos=src.index("METAL_FUNC static constexpr void mma(")
    helper=src[src.rindex("  template <",0,pos):src.index("\n  }",pos)+4]
    if sha256(helper.encode()).hexdigest()!=HELPER:
        raise ValueError("changed arithmetic")
    head=pinned("scripts/first_read/project_hot.metal",
                "b03ffee758afb66f8ec96226f54a6a4ff88e1e215ee9546e4e44e965c1a3f443").split("// @KERNEL_BEGIN")[0]
    head=head.replace("// @PINNED_HELPER","// MLX NAX fragment helper, Copyright © 2025 Apple Inc.\n"+helper)
    capture=pinned("Research/ProjectMatrixParity/capture.metal",
                   "241f26e9f6cbaf90539edd76a43a8b9780073429faed02ef3bc0549757dcf4a3")
    lane=capture[capture.index("  const uint row"):capture.index("    const device bfloat* a")]
    update=capture[capture.index("    vec<bfloat"):capture.index("      const uint out")]
    update=update.replace("av[i] = a[index];","av[i] = x[(r+index/16)*K+16*j+index%16];")
    update=update.replace("b0[i] = b[index];","b0[i] = w[(c+index/16)*K+16*j+index%16];")
    update=update.replace("b1[i] = b[index+256u];","b1[i] = w[(c+16+index/16)*K+16*j+index%16];")
    fusion=pinned("scripts/first_read/m5_unified_fusion_source.py",
                  "113f546aac742acd5fad7705e7412cc144dff7d9124a24c7ee62f6c042de173f")
    ep,=[ast.literal_eval(a.value) for a in ast.parse(fusion).body
         if isinstance(a,ast.Assign) and getattr(a.targets[0],"id","")=="EPILOGUE"]
    act=ep[ep.index("      const auto e"):ep.index("      active.frag")].replace("bfloat16_t","bfloat")
    act=act.replace("metal::abs(g)","metal::abs(float(g))")
    act=act.replace("(g < 0) ? e : 1 - e;","bfloat((g < 0) ? e : 1 - e);")
    return head+"""
kernel void reference(const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
    device float* fp [[buffer(2)]], device bfloat* y [[buffer(3)]],
    device float* prefix [[buffer(4)]], constant uint4& shape [[buffer(5)]],
    uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r=tile.y*16, c=tile.x*32, M=shape.x, N=shape.y, K=shape.z, panels=K/16;
"""+lane+update+"""
      const uint dest=(r+row+(i>>2)*8)*N+c+col+(i&3);
      if (shape.w) {
        prefix[j*M*N+dest]=c0[i];
        prefix[j*M*N+dest+16]=c1[i];
      }
      if (j+1==panels) {
        fp[dest]=c0[i]; fp[dest+16]=c1[i];
        y[dest]=bfloat(c0[i]); y[dest+16]=bfloat(c1[i]);
      }
    }
  }
}
kernel void activate(const device bfloat* gate [[buffer(0)]], const device bfloat* up [[buffer(1)]],
    device bfloat* silu [[buffer(2)]], device bfloat* active [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
      const bfloat g=gate[i], u=up[i];
"""+act+"""
      silu[i]=activated;
      active[i]=activated*u;
}
"""


if __name__=="__main__":
    print(source(),end="")
