"""Compose the frozen resident control with a single full-slab MPP path."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
STAG = HERE.parent/"ProjectStaggeredAttention"
PINS = {"stagger.py":"5e79a31a2d987b27bb06a4b5ec37b5e6e0e24392b9ad8a3833da39aaaf4224f2",
        "sources.py":"4fabca92186c4dfa3f85a61ddc235a3ab1eb5d9ccc931058e58b7e46a12aea0d",
        "Trace.swift.in":"e543b3f97f95ec6fa8cb8769e9ce20e25571feb28b9df0c88d849270dcd653f6",
        "journal.json":"7bc31e119d7250c574df456786203d27645b90dfee6604e5a3c568f0f202e4f0"}
for name,pin in PINS.items():
    path = STAG/name
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("Wrong prior harness")
old = runpy.run_path(str(STAG/"stagger.py"))
gen = old["gen"]
(check, read, change, digest, encode, section, FIRST, EDGE, BASE, BRIDGE, HEADER, BENCH, OBJECTS) = (
    gen[k] for k in ("check","read","change","digest","encode","section","FIRST","EDGE",
                     "BASE","BRIDGE","HEADER","BENCH","OBJECTS"))
PROBE = "slabschedule"
METHODS = ["resident","scheduled"]


def scheduled(text):
    body = read(HERE/"slab.metal").decode().split("// @BEGIN\n")[1]
    decl,body = body.split("// @QK\n")
    qk,pv = body.split("// @PV\n")
    loop = section(text,FIRST,EDGE)
    scale = section(loop,"    // Scale S","    // Do O = P @ V")
    start = loop[:loop.index("    Stile.clear();")+len("    Stile.clear();\n")]
    check(loop.count("::mma(")==2 and loop.count("tile.load(")==2 and
          loop.count("threadgroup_barrier(")==1 and "if (id == 4)" in loop and
          all(scale.count(term)==1 for term in ("row_reduce<MaxOp>","row_reduce<SumOp>",
              "row_bin_op<ExpSubOp>","row_bin_op<MulOp>","fast::exp2(","simdgroup_barrier(")),
          "Wrong baseline")
    live=decl+start+qk+scale+pv+"\n  }\n"
    check("16, 32, 128, false, true, true" in decl and "16, 64, 32, false, false, true" in decl
          and "simd_all(layoutOK)" in decl and live.count("metal::array<int,2>{1,1024}")==2
          and live.count("threadgroup_barrier(")==1 and live.count("simdgroup_barrier(")==1
          and "if (side == 1) threadgroup_barrier(" in pv and "side < 2" in pv
          and live.count("qkOp.run(")==live.count("pvOp.run(")==1 and
          "threadgroup " not in live and "return" not in live and "break;" not in live,
          "Changed schedule")
    new = change(text,loop,live)
    check(text[:text.index(FIRST)]==new[:new.index(decl)] and
          text[text.index(EDGE):]==new[new.index(EDGE):] and
          section(new,"    // Scale S","    if (layoutOK) {\n      STEEL_PRAGMA_UNROLL\n"
                  "      for (short i = 0; i < 16; ++i) cp[i]") == scale,
          "Changed query, masks, normalization or softmax")
    return new


def instrument(text,alt,wide):
    """Compare externally observable boundaries, never invent inside-MPP words."""
    text=change(text,"void oscilla_q_resident(","void osc_q_capture(")
    text=change(text,"uint3 tid, uint simd_group_id) {",
                     "uint3 tid, uint simd_group_id, uint auditLane, device uint* auditWords) {")
    text=change(text,"resultRows + (tid.x * BQ * 40 + tid.y) * BV;","resultRows;")
    check(text.count("int(5120)")==3,"Output stride")
    text=text.replace("int(5120)","int(128)")
    mask="0xffffffffu" if alt else "0u"

    def emit(offset,source,length):
        return ("\n    STEEL_PRAGMA_UNROLL\n"
                f"    for (short auditJ = 0; auditJ < {length}; ++auditJ) {{\n"
                f"      auditPtr[{offset} + auditJ] = as_type<uint>({source}[auditJ]) ^ {mask};\n"
                "    }\n")

    def capture(loop,edge):
        branch = "3u" if edge else ("(layoutOK ? 1u : 2u)" if wide else "0u")
        mark = """
    const uint auditSlot = uint(kb) * 128u + simd_group_id * 32u + auditLane;
    device uint* auditPtr = auditWords + auditSlot * 185u;
    auditPtr[184] = auditSlot * 4u + """+branch+";\n"
        loop = change(loop,"    // Scale S",mark+emit(0,"Stile.elems()",16)+"    // Scale S")
        for anchor,off,src,size in [
            ("      Stile.elems()[ii] *= float(scale2);\n    }",16,"Stile.elems()",16),
            ("    Stile.template row_reduce<MaxOp>(new_max);",32,"new_max",2),
            ("    Stile.template row_bin_op<ExpSubOp>(new_max);",34,"Stile.elems()",16),
            ("      max_score[i] = new_max[i];\n    }",50,"factor",2),
            ("      sum_score[i] = sum_score[i] * factor[i];\n    }",52,"sum_score",2),
            ("    Stile.template row_reduce<SumOp>(sum_score);",54,"sum_score",2),
            ("    Otile.template row_bin_op<MulOp>(factor);",56,"Otile.elems()",64),
        ]:
            loop=change(loop,anchor,anchor+emit(off,src,size))
        check(loop.endswith("\n  }\n"),"Unexpected PV finish")
        return loop[:-4]+emit(120,"Otile.elems()",64)+"  }\n"

    first,edge = section(text,FIRST,EDGE),section(text,EDGE,"  // Normalize output")
    text=change(change(text,first,capture(first,False)),edge,capture(edge,True))
    anchor="  Otile.template row_bin_op<MulOp>(rcp);"
    end="""
  device uint* auditPtr = auditWords + uint(kb_lim) * 128u * 185u
      + (simd_group_id * 32u + auditLane) * 66u;
"""
    return change(text,anchor,anchor+end+emit(0,"rcp",2)+emit(2,"Otile.elems()",64))


def headers(original):
    start,end='    static let resident = ###"""\n','\n"""###\n}\n'
    check(original.count(start)==1 and original.endswith(end),"Unexpected original header")
    text=original.split(start)[1][:-len(end)]
    candidate=scheduled(text)
    live=change(candidate,"void oscilla_q_resident(","void oscilla_q_scheduled(")
    parts=["enum M5ScheduledSource {"]
    for name,body in (("resident",live),("auditA",instrument(text,False,False)),
                      ("auditB",instrument(candidate,True,True)),
                      ("auditShort",instrument(text,True,False))):
        body=change(body,'#line 1 "M5AttentionNext.metal"',f'#line 1 "Schedule_{name}.metal"')
        check('"""###' not in body and "\\###" not in body and "\0" not in body,"Swift marker")
        parts.append(f'    static let {name} = ###"""\n'+body+'\n"""###')
    return "\n".join(parts+["}",""])


def names(text):
    return text.replace("Stagger","Scheduled").replace("staggered","scheduled")


def bridge(text):
    text=names(text)
    for a,b in (
        ("// Short shapes exercise the raw kernel only in the isolated audit.",
         "// Only the frozen long schedule can use this kernel."),
        ('mode == "resident", legal(q.dim(2), start),',
         'mode == "resident", q.dim(2) < 2047, legal(q.dim(2), start),'),
        ("private static func make(_ candidate: Bool)", "private static func make(_ candidate: Bool, short: Bool = false)"),
        ('candidate ? "osc_q_phase_capture" : "osc_q_base_capture"',
         'short ? "osc_s_short_capture" : (candidate ? "osc_s_wide_capture" : "osc_s_base_capture")'),
        ("candidate ? M5ScheduledSource.auditB : M5ScheduledSource.auditA",
         "short ? M5ScheduledSource.auditShort : (candidate ? M5ScheduledSource.auditB : M5ScheduledSource.auditA)"),
        ("private static let changed = make(true)", "private static let changed = make(true)\n"
          "    private static let unchanged = make(true, short: true)"),
        ("let b = capture(changed)","let b = capture(m > 2044 ? unchanged : changed)"),
        ("let phase: UInt32 = (i / 32) % 2 == 0 ? 1 : 2","let phase: UInt32 = m > 2044 ? 0 : 1")):
        text=change(text,a,b)
    check(text.count("361")==3 and text.count("360")==4,"Witness dimensions")
    return text.replace("361","185").replace("360","184")


def generate(parent):
    prev=old["generated"](parent)
    files={k:prev[k] for k in BASE}
    files["M5ScheduledSource.swift"]=headers(files[HEADER].decode()).encode()
    files["M5Scheduled.swift"]=bridge(prev["M5Stagger.swift"].decode()).encode()
    identity=digest(encode({k:digest(v) for k,v in files.items()}))
    bench=change(names(prev[BENCH].decode()),old["SOURCE"],identity)
    bench=change(bench,'                    : M5Scheduled.run("resident", q, state, k, v, start, scale)',
                       '                    : M5AttentionNext.run("resident", q, state, k, v, start, scale)')
    files[BENCH]=bench.encode()
    build=names(prev["build.sh"].decode().replace(old["PROBE"],PROBE))
    i=build.index("\n",build.index("<<'CHECK'"))+1
    j=build.index("\nCHECK\n",i)
    hashes={PROBE+"/"+k:digest(v) for k,v in files.items()}
    hashes.update({"lib/"+k:v for k,v in OBJECTS.items()})
    build=build[:i]+"\n".join(v+"  "+k for k,v in sorted(hashes.items()))+build[j:]
    check("stagger" not in build.lower() and "M5Scheduled.swift" in build,"Old build")
    files["build.sh"]=build.encode()
    files["manifest.json"]=encode(dict(
        schema=1,parent="m5attnl",parent_inputs=BASE,frozen_harness=PINS,
        generator=digest(read(HERE/"sources.py")),kernel=digest(read(HERE/"slab.metal")),
        source=identity,methods=METHODS,rounds=old["ROUNDS"],object_set=digest(encode(OBJECTS)),
        group=[32,4,1],shared_bytes=0,score=[16,32,128],values=[16,64,32],
        selector="G64 n=32704 only. Original path for short controls.",suffix="unchanged",
        trace="block 31, head (7*chunk)%40, 184 FP32 per lane/slab + 66 FP32 per lane",
        staged={k:digest(v) for k,v in files.items()}))
    return files
