"""Stage a direct device-to-fragment Steel GEMM experiment on daytrim.

Keep mm_gpu.py beside this script. Start from a fresh sourcedayp copy
after ff_speed.py, ff_memory.py, ff_views.py and ff_trim.py. This overlay
calls mm_gpu.stage itself, so apply only mm_direct.py after ff_trim.py.

    python3 -I -B -S mm/mm_direct.py sourcedaymmdirect
    bash sourcedaymmdirect/build.sh daymmdirect

The default panel layout packs GPU weights once per use group. The rows
and shuffle layouts keep the original weights. Each fresh build selects
one variant. Read the four MMDIRECT records in the build's hidden.log.
Each timing includes any packing and all the products listed in mnk.
"""
import argparse
from pathlib import Path
import re
import runpy


gpu = runpy.run_path(str(Path(__file__).with_name("mm_gpu.py")))
change = gpu["change"]


# Steel's BlockMMA owns the same FP32 register tiles as in gemm_loop.
# Its sm and sn already include the 8-row/column SIMD-group offsets.
# In contrast, the reduction coordinate belongs to the lane alone.
DIRECT = '''
            static_assert(BM==64 && BN==64 && BK==16 && WM==2 && WN==2, "Unexpected direct GEMM tile");
            threadgroup T a[EDGE ? Layer::tgp_mem_size_a : 1];
            threadgroup T b[EDGE ? Layer::tgp_mem_size_b : 1];
            thread typename Layer::mma_t mm(sg,lane);
            device T *out=result+y*BM*n+x*BN;
            if (rows == BM) {
                using LaneFrag=BaseMMAFrag<float,8,8>;
                const short2 coord=LaneFrag::get_coord(ushort(lane));
                const device T* lhs=inputA+(y*BM+mm.sm)*k+coord.x;
@RHS@
                // Consume the two K=8 fragments in their original order.
                // Every read is from immutable device data. No values are
                // shared through threadgroup memory on this path.
                for(int base=0;base<k;base+=BK) {
                    STEEL_PRAGMA_UNROLL
                    for(short kk=0;kk<BK;kk+=8) {
                        const int pos=base+kk;
                        mm.Atile.template load<T,WM,1>(lhs+pos,k);
@LOAD@
                        tile_matmad(mm.Ctile,mm.Atile,mm.Btile,mm.Ctile);
                    }
                }
                mm.store_result(out,n);
            } else if constexpr (EDGE != 0) {
                // A partial last row tile always uses Steel's safe loop
                // and store with the matching physical B orientation.
                thread typename Layer::loader_a_t lhs(inputA+y*BM*k,k,a,sg,lane);
                thread typename Layer::loader_b_t rhs(inputB+x*BN*k,@LDB@,b,sg,lane);
                Layer::gemm_loop(a,b,k/BK,lhs,rhs,mm,rows,BN,0,LoopAlignment<false,true,true>{});
                mm.store_result_safe(out,n,short2(BN,rows));
            }
'''


LOADERS = {
    "panel": (
        "                const device T* rhs=inputB+x*BN*k+coord.y*BN+mm.sn;",
        "                        mm.Btile.template load<T,1,WN>(rhs+pos*BN,BN);",
    ),
    "rows": (
        "                const device T* rhs=inputB+(x*BN+mm.sn)*k+coord.y;",
        '''                        STEEL_PRAGMA_UNROLL
                        for(short j=0;j<BN/(8*WN);++j) {
                            LaneFrag::load(mm.Btile.frag_at(0,j),
                                rhs+j*8*WN*k+pos,Int<1>{},k);
                        }''',
    ),
    "shuffle": (
        '''                // In the pinned BaseMMAFrag::get_coord mapping, lane^2
                // toggles the low bit of coord.y and leaves coord.x fixed.
                const int odd=coord.y&1;
                const device T* rhs=inputB+(x*BN+mm.sn+odd)*k+(coord.y-odd);''',
        '''                        STEEL_PRAGMA_UNROLL
                        for(short j=0;j<BN/(8*WN);++j) {
                            // Read two adjacent BF16 values, widen using the
                            // Steel loader, then exchange the off-diagonal
                            // elements of each 2 x 2 square with lane^2.
                            float2 adjacent;
                            LaneFrag::load(adjacent,rhs+j*8*WN*k+pos,k,Int<1>{});
                            const float other=simd_shuffle_xor(odd ? adjacent.x : adjacent.y,ushort(2));
                            mm.Btile.frag_at(0,j)=odd ? float2(other,adjacent.y)
                                                      : float2(adjacent.x,other);
                        }''',
    ),
}


ROWS = '''    // Preserve a panel axis for the 8K down projection's edge
    // view. The two remaining axes are still in original row-major order.
    static func pack(_ w:MLXArray) -> MLXArray {
        let n=w.dim(0), k=w.dim(1)
        precondition(w.shape==[n,k] && w.dtype == .bfloat16 && n>0 && n%64==0)
        precondition((k==5120 || k==17408) && n*k<=150_000_000)
        return w.reshaped(n/64,64,k)
    }
'''


def direct_tiles(original, staged, layout):
    if not staged.startswith(original):
        raise ValueError("Original Steel comparison kernel changed")
    text = staged[len(original):]
    if layout != "panel":
        begin = text.index("    private static let transpose =")
        end = text.index("    static func weights(", begin)
        text = text[:begin] + ROWS + text[end:]
        text = change(text, "WM,WN,false,false,true,true,float>",
                      "WM,WN,false,true,true,true,float>")
        text = change(text, "rhs.shape==[panels,k,64]", "rhs.shape==[panels,64,k]")
        text = change(text, "The B loader reads a non-transposed K x 64 matrix per panel.",
                      "The B loader reads a row-major 64 x K matrix per panel.")
    text = change(text, 'name:"oscilla_prefill_nn_panel64"',
                  f'name:"oscilla_prefill_direct_{layout}"')
    text = change(text, '("SHIFT",shift)]', '("SHIFT",shift),("EDGE",m%64==0 ? 0 : 1)]')
    start = text.index("\n            threadgroup T a[Layer::tgp_mem_size_a];")
    stop = text.index('            """,header:header', start)
    rhs, load = LOADERS[layout]
    body = DIRECT.replace("@RHS@", rhs).replace("@LOAD@", load)
    body = body.replace("@LDB@", "BN" if layout == "panel" else "k")
    return original + text[:start] + body + text[stop:]


def checks(text, layout):
    text = change(text, 'print("MMGPU mismatch",name,unequal)',
                  'print("MMDIRECT_FAIL",name,unequal)')
    text = change(text, "Packed GPU matrix product differs from Steel",
                  "Direct GPU matrix product differs from Steel")
    text = change(text, 'print("MMGPU " +', 'print("MMDIRECT " +')
    packs, included = ("copies", "true") if layout == "panel" else ("0", "false")
    return change(text, '''            "mnk":mnk, "packs":copies, "unequal":unequal,
            "packing_included":true, "order":["old","packed","packed","old"],
            "old_ms":old, "packed_ms":packed''',
        f'''            "mnk":mnk, "layout":"{layout}", "packs":{packs}, "unequal":unequal,
            "packing_included":{included}, "order":["old","direct","direct","old"],
            "old_ms":old, "direct_ms":packed''')


def stage(src, layout="panel", shift=0, target="both"):
    if layout not in LOADERS:
        raise ValueError("Unknown register loading layout")
    original = src["Tiles.swift"]
    gpu["stage"](src, shift=shift, target=target)
    src["Tiles.swift"] = direct_tiles(original, src["Tiles.swift"], layout)
    src["check_hidden.swift"] = checks(src["check_hidden.swift"], layout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--layout", choices=tuple(LOADERS), default="panel")
    parser.add_argument("--shift", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--target", choices=("both", "gate", "down"), default="both")
    args = parser.parse_args()
    root = args.directory.resolve()
    if not re.fullmatch(r"sourcedaymm[a-z0-9]*", root.name):
        parser.error("Expected a fresh disposable sourcedaymm build folder")
    files = ("Tiles.swift", "M4Plan.swift", "LayerSchedule.swift", "check_hidden.swift")
    if any((root / name).is_symlink() or (root / name).stat().st_nlink != 1 for name in files):
        parser.error("Expected independent copies of the daytrim sources")
    src = {name: (root / name).read_text() for name in (*files, "stage.py")}
    stage(src, args.layout, args.shift, args.target)
    for name in files:
        (root / name).write_text(src[name])
    print("Staged direct GPU reads", args.layout, args.target, "shift", args.shift)


if __name__ == "__main__":
    main()
