"""Stage a private Qwen3 M5 NAX activation handoff from the resident-fused build.

From pbench, python3 -I -B -S "$SRC/project_frag_stage.py" then bash fragprobe2/build.sh.
Only compile the optional m5frags2 and m5frags2diag engines if the isolated comparison warrants it.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import re
import runpy


HERE = Path(__file__).resolve().parent
base = runpy.run_path(str(HERE/"schedule_stage.py"))
check,digest,encode = (base[k] for k in ("check","digest","encode"))
PINS = {"schedule_stage.py":"e5214960c3af109a000e9d1613897236b5ca6e253779b705ce17c9a2bf535bf4",
        "m5_next_barrier.py":"872d58ed90c298047bfd6470eeb6b8310c751a3cb8beee06b8c1be1a96c2191a"}
BUILD,PROBE,MARK = "m5frags2","fragprobe2","m5frags2-stage.json"
SHARED = ("M5Packed.swift","M5PackedSource.swift","M5UnifiedPair.swift","M5UnifiedFusion.swift",
          "M5UnifiedFusionSource.swift","ProjectFragments.swift","ProjectFragmentSource.swift")


def change(text,old,new):
    check(text.count(old)==1,"unexpected anchor "+old[:70])
    return text.replace(old,new)


def replace_span(text,left,right,new):
    start = text.index(left)
    stop = text.index(right,start)
    return change(text,text[start:stop],new)


def check_identifiers(src):
    # The first study failed when an MSL stage qualifier was used as a pointer.
    code = re.sub(r"//[^\n]*|/\*.*?\*/","",src,flags=re.S)
    check(not re.search(r"\bfragment\b",code),"reserved MSL identifier")


def kernels(files):
    # Preserve the original packed weight path and all dot products. Store
    # a 16x16 producer fragment as 32 adjacent vectors of eight bfloat16.
    up = files["M5UnifiedFusionSource.swift"].split('###"""')[1].split('"""###')[0]
    up = change(up,"m5_gate_up_swiglu(","osc_frag2_activation(")
    up = change(up,"  y += (y_row + sm) * static_cast<int64_t>(N) + y_col;",
                """  device frag_t* activationTiles = (device frag_t*)y
      + (y_row + sm) * static_cast<int64_t>(N/8) + (y_col/16)*32 + simd_lid;""")
    up = change(up,"""  if (rows == SM) {
    active.store(y, N);
  } else {
    active.store_rows(y, N, short(rows));
  }""","""  static_assert(SM == 16 && sizeof(frag_t) == 16, "Expected BF16 fragments");
  STEEL_PRAGMA_UNROLL
  for (short f = 0; f < 2; ++f) activationTiles[f * 32] = active.frag_at(0, f);""")
    vector = files["M5PackedSource.swift"].split('    static let vector = ###"""')[1]
    anchor = "METAL_FUNC void qmm_t_nax_staged_impl("
    check(vector.count(anchor)==1,"unexpected consumer")
    pos = vector.index(anchor)
    down = vector[vector.rindex("template <",0,pos):vector.index("\n}",pos)+2]
    down = change(down,anchor,"METAL_FUNC void osc_frag2_down(")
    down = replace_span(down,"  const device T* x0[TM];","  NAXTile<float, TM, BN / 16> Dtile;",
        """  static_assert(SM == 16 && TM == 1 && sizeof(frag_t) == 16, "Expected BF16 fragments");
  const device frag_t* activationTiles = (const device frag_t*)x
      + (y_row + sm) * static_cast<int64_t>(K/8) + simd_lid;

""")
    for v in ("cur","next"):
        down = change(down,f"vec<T, 4> a_{v}[BK / 16][TM][2];",f"frag_t a_{v}[BK / 16];")
    down = change(down,"""      STEEL_PRAGMA_UNROLL
      for (short m = 0; m < TM; m++) {
        a_cur[s][m][0] = *(const device vec<T, 4>*)(x0[m] + s * 16);
        a_cur[s][m][1] = *(const device vec<T, 4>*)(x1[m] + s * 16);
      }""","      a_cur[s] = activationTiles[s * 32];")
    down = change(down,"""        STEEL_PRAGMA_UNROLL
        for (short m = 0; m < TM; m++) {
          a_next[s][m][0] = *(const device vec<T, 4>*)(x0[m] + kn + s * 16);
          a_next[s][m][1] = *(const device vec<T, 4>*)(x1[m] + kn + s * 16);
        }""","        a_next[s] = activationTiles[(kn / 16 + s) * 32];")
    down = replace_span(down,"            frag_t a;\n","            BaseNAXFrag::mma(",
                        "            const frag_t a = a_cur[s];\n")
    down = change(down,"""        STEEL_PRAGMA_UNROLL
        for (short m = 0; m < TM; m++) {
          a_cur[s][m][0] = a_next[s][m][0];
          a_cur[s][m][1] = a_next[s][m][1];
        }""","        a_cur[s] = a_next[s];")
    for src in (up,down):
        check_identifiers(src)
        check(src.count("BaseNAXFrag::mma(")==1 and src.count("loader_w.fetch(")==2 and
              src.count("threadgroup_barrier(")==2,"changed accumulation")
    check("x0[" not in down and "x1[" not in down and "precise::exp" in up,"invalid handoff")
    return ('enum ProjectFragmentSource {\n    static let producer = ###"""\n'+up+
            '\n"""###\n    static let consumer = ###"""\n'+down+'\n"""###\n}\n')


def bridge(text):
    text = change(text,"        var fused: Int","""        var fragments = [Int](repeating: 0, count: 39)
        var fragmentTails = [Int](repeating: 0, count: 39)
        var fused: Int""")
    text = change(text,"            let active: MLXArray","""            let downProjection = block.products[Role.down.rawValue]
            if matrixPath == "fused", modes[Role.down.rawValue] == "naxlocal64",
               let gb = gateProjection.biases, let ub = upProjection.biases, let db = downProjection.biases,
               let pair = ProjectFragments.run(post,
                    M5UnifiedPair.Product(weight: gateProjection.weight, scales: gateProjection.scales, biases: gb),
                    M5UnifiedPair.Product(weight: upProjection.weight, scales: upProjection.scales, biases: ub),
                    M5UnifiedPair.Product(weight: downProjection.weight, scales: downProjection.scales, biases: db)) {
                hidden = residual + pair.output
                counts.projections[index * 5] += 1
                counts.fusionCalls[index] += 1
                counts.fragments[index] += 1
                if tail {
                    counts.tails[index * 5] += 1
                    counts.fusionTails[index] += 1
                    counts.fragmentTails[index] += 1
                }
                continue
            }
            // On a miss the parent computes the complete FFN. No opaque
            // activation may enter a stock projection or a KV cache.
            let active: MLXArray""")
    text = change(text,"        if counts.projections.allSatisfy",
        """        let handoffs = counts.fragments.reduce(0, +), last = counts.fragmentTails.reduce(0, +)
        if counts.fragments.allSatisfy({ $0 == chunks }), counts.fragmentTails.allSatisfy({ $0 == 1 }),
           counts.projections.allSatisfy""")
    return change(text,r'\(historyTails) \(counts.fused)\n"',
                  r'\(historyTails) \(counts.fused) fragments \(handoffs) \(last)\n"')


def generate(root):
    check(all(digest(HERE/k)==v for k,v in PINS.items()),"changed stager")
    data,probe = {},None
    for suffix in ("","diag"):
        parent,script,files,_ = base["parents"](root,32704,suffix)
        pin = base["AUDIT"][32704] if suffix else base["controls"]()["32704"]["reference"]["binary"]
        check(parent=="m5attnl"+suffix and digest(root/parent/"oscilla")==pin,"changed resident parent")
        files["ProjectFragments.swift"] = (HERE/"project_frag.swift").read_text()
        files["ProjectFragmentSource.swift"] = kernels(files)
        files["M5Unified.swift"] = bridge(files["M5Unified.swift"])
        common = {k:files[k] for k in SHARED}
        check(probe is None or probe==common,"diagnostic uses different kernels")
        probe = common
        name = BUILD+suffix
        script = change(script,'test "$bin" = "'+parent+'"','test "$bin" = "'+name+'"')
        script = change(script,"source"+parent+"/*.swift","source"+name+"/*.swift")
        script = change(script,'mkdir -p "$bin"','test ! -e "$bin" && test ! -L "$bin"\nmkdir "$bin"')
        data["build"+name+".sh"] = script.encode()
        data.update({"source"+name+"/"+k:v.encode() for k,v in files.items()})
    identity = sha256(encode({k:sha256(v.encode()).hexdigest() for k,v in probe.items()})).hexdigest()
    probe["FragmentBench.swift"] = change((HERE/"project_frag_bench.swift").read_text(),"@IDENTITY",identity)
    script = runpy.run_path(str(HERE/"m5_next_barrier.py"))["BUILD"]
    script = change(script,"bin=barriernext",'bin='+PROBE+'\ntest ! -e "$bin/bench" && test ! -L "$bin/bench"')
    script = change(script,'"$bin/M5AttentionNextSource.swift" "$bin/M5AttentionNext.swift" "$bin/M5AttentionNextBench.swift"',
                    '"$bin"/*.swift')
    probe["build.sh"] = script
    data.update({PROBE+"/"+k:v.encode() for k,v in probe.items()})
    meta = dict(identity=identity,sources={k:digest(HERE/k) for k in [*PINS,"project_frag.swift",
                "project_frag_stage.py","project_frag_bench.swift"]},
                staged={k:sha256(v).hexdigest() for k,v in data.items()})
    data[MARK] = encode(meta)
    return data


def stage(root,out):
    data = generate(root)
    for name in (BUILD,BUILD+"diag",*{s.split("/")[0] for s in data}):
        check(not (out/name).exists() and not (out/name).is_symlink(),"existing target "+name)
    for name,raw in data.items():
        path = out/name
        path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        with path.open("xb") as f:
            f.write(raw)
    return digest(out/MARK)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--output",type=Path,help="new scratch tree for source inspection")
    args = p.parse_args()
    print(stage(args.root.resolve(),(args.output or args.root).resolve()))
