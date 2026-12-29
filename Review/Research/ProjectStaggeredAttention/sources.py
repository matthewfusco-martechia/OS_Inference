"""Source-only opt-in M5 attention study. Generate all MLX-dependent material privately."""
from hashlib import sha256
from pathlib import Path
import runpy
from textwrap import indent

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent/"ProjectPairedPanels"/"sources.py"
PANEL_PIN = "2e056e72741cdc6bbb156212a20a19158548767b03afe0ff6ea12dc0808e37b7"
if PANEL.is_symlink() or sha256(PANEL.read_bytes()).hexdigest() != PANEL_PIN:
    raise ValueError("Different paired harness")
panel = runpy.run_path(str(PANEL))
adj, base = panel["adj"], panel["base"]
(check, change, digest, encode, read, section, BRIDGE, HEADER, BENCH, BASE,
 FIRST, EDGE, ROUNDS, OBJECTS) = (panel[k] for k in (
     "check","change","digest","encode","read","section","BRIDGE","HEADER","BENCH","BASE",
     "FIRST","EDGE","ROUNDS","OBJECTS"))
PROBE, METHODS = "staggerqprobe", ["resident","staggered"]
RENDEZVOUS = "    threadgroup_barrier(mem_flags::mem_none);\n"
PRE = "    if ((simd_group_id & 1u) == 0u) {\n"
POST = "    if ((simd_group_id & 1u) != 0u) {\n"
SIMD = "    simdgroup_barrier(mem_flags::mem_none);"


def stagger(loop):
    """An unconditional rendezvous outside both complementary predicates."""
    soft = section(loop,"    // Scale S",SIMD)
    mid = section(loop,"        if constexpr (BV == 128)", "        STEEL_PRAGMA_UNROLL")
    check(mid.count("threadgroup_barrier(")==1 and "if (id == 4)" in mid
          and all(soft.count(term)==1 for term in ("row_reduce<MaxOp>","row_reduce<SumOp>",
                   "row_bin_op<ExpSubOp>","row_bin_op<MulOp>","fast::exp2("))
          and soft.count("row_reduce<")==2 and soft.count("row_bin_op<")==2
          and all(s not in soft for s in ("return","barrier(","threadgroup ","::mma(","device ")),
          "Unexpected local phase")
    one = indent(soft,"  ")
    bracket = PRE + one + "    }\n" + RENDEZVOUS + POST + one + "    }\n"
    result = change(change(loop,mid,""),soft,bracket)
    check(result.count("threadgroup_barrier(")==1 and result.count("simdgroup_barrier(")==1
          and result.count("::mma(")==2 and "return" not in result and result.startswith(FIRST)
          and result.index(RENDEZVOUS)<result.index(SIMD), "Nonuniform fence")
    # Each lane's selected dataflow must recover the pinned loop exactly,
    # with only the former synchronization point removed.
    for branch in (PRE, POST):
        start = bracket.index(branch)+len(branch)
        body = bracket[start:start+len(one)]
        check(body==one and change(result,bracket,soft)==change(loop,mid,""),"Branch order drift")
    return result


def instrument(text, alt):
    """A separate 128-thread invocation per shape writes exact word witnesses."""
    text = change(text,"void oscilla_q_resident(", "void osc_q_capture(")
    text = change(text,"uint3 tid, uint simd_group_id) {",
                  "uint3 tid, uint simd_group_id, uint auditLane, device uint* auditWords) {")
    text = change(text,"resultRows + (tid.x * BQ * 40 + tid.y) * BV;", "resultRows;")
    check(text.count("int(5120)")==3, "Unexpected output pitches")
    text = text.replace("int(5120)", "int(128)")
    mask = "0xffffffffu" if alt else "0u"

    def emit(offset,source,length):
        return ("\n    STEEL_PRAGMA_UNROLL\n"
                f"    for (short auditJ = 0; auditJ < {length}; ++auditJ) {{\n"
                f"      auditPtr[{offset} + auditJ] = as_type<uint>({source}) ^ {mask};\n"
                "    }\n")
    def code(loop, tail):
        # The trace index is independent of the data and unique per lane, step and word.
        init = """
    const uint auditSlot = uint(kb) * 128u + simd_group_id * 32u + auditLane;
    device uint* auditPtr = auditWords + auditSlot * 361u;
"""
        loop = change(loop,"    Stile.clear();", "    Stile.clear();"+init)
        marks = [
            ("              metal::true_type{});", "16*id", "Stile.elems()[auditJ]", 16),
            ("      Stile.elems()[ii] *= float(scale2);\n    }",128,"Stile.elems()[auditJ]",16),
            ("    Stile.template row_reduce<MaxOp>(new_max);",144,"new_max[auditJ]",2),
            ("    Stile.template row_bin_op<ExpSubOp>(new_max);",146,"Stile.elems()[auditJ]",16),
            ("      max_score[i] = new_max[i];\n    }",162,"factor[auditJ]",2),
            ("      sum_score[i] = sum_score[i] * factor[i];\n    }",164,"sum_score[auditJ]",2),
            ("    Stile.template row_reduce<SumOp>(sum_score);",166,"sum_score[auditJ]",2),
            ("    Otile.template row_bin_op<MulOp>(factor);",168,"Otile.elems()[auditJ]",64),
            ("              Vtile.frag_at(0, 1),\n              metal::false_type{});",
             "232 + (id + ik)*16","Otile.elems()[8*id + auditJ]",16)]
        for anchor,off,expr,size in marks:
            loop = change(loop,anchor,anchor+emit(off,expr,size))
        # The phase marker is in the branch that actually updates the accumulators.
        anchor = "    // Do softmax"
        loop = change(loop, anchor, anchor+"\n    auditPtr[360] = auditSlot * 4u + @PHASE@;")
        if alt and not tail:
            loop = stagger(loop).replace("@PHASE@","1u",1).replace("@PHASE@","2u",1)
        else:
            loop = change(loop,"@PHASE@", "3u" if tail else "0u")
        return loop

    first = section(text,FIRST,EDGE)
    edge = section(text,EDGE,"  // Normalize output")
    text = change(change(text,first,code(first,False)),edge,code(edge,True))
    anchor = "  Otile.template row_bin_op<MulOp>(rcp);"
    extra = """
  device uint* auditPtr = auditWords + uint(kb_lim) * 128u * 361u
      + (simd_group_id * 32u + auditLane) * 66u;
"""
    return change(text,anchor,anchor+extra+emit(0,"rcp[auditJ]",2)+emit(2,"Otile.elems()[auditJ]",64))


def headers(original):
    start = '    static let resident = ###"""\n'
    end = '\n"""###\n}\n'
    check(original.count(start)==1 and original.endswith(end),"Header drift")
    text = original.split(start)[1][:-len(end)]
    loop = section(text,FIRST,EDGE)
    live = change(text,loop,stagger(loop))
    check(text[text.index(EDGE):]==live[live.index(EDGE):]
          and live.count("threadgroup_barrier(")==3
          and "auditWords" not in live and "threadgroup " not in loop,
          "Changed tail or added scratch")
    live = change(live, "void oscilla_q_resident(", "void oscilla_q_staggered(")
    parts = ["enum M5StaggerSource {"]
    for name,data in (("resident",live),("auditA",instrument(text,False)),
                      ("auditB",instrument(text,True))):
        body = change(data,'#line 1 "M5AttentionNext.metal"',f'#line 1 "Stagger_{name}.metal"')
        check('"""###' not in body and "\\###" not in body and "@PHASE@" not in body,"Swift marker")
        parts.append(f'    static let {name} = ###"""\n'+body+'\n"""###')
    return "\n".join(parts+["}",""])


def bench(text,identity):
    text = panel["bench"](text,identity).replace("M5Paired","M5Stagger").replace("paired","staggered")
    text = change(text,"    static func measure(",'''    static func emit(_ event: [String:Any]) throws {
        var line = try JSONSerialization.data(withJSONObject: event, options: [.sortedKeys])
        line.append(10)
        FileHandle.standardOutput.write(line)
    }

    static func measure(''')
    key = "        let seed = 27 + start + n"
    text = change(text,key,key+'''
        Memory.peakMemory = 0
        try emit(["event":"start", "source":"@PIN@", "phase":phase, "device":device,
                  "ram_bytes":ProcessInfo.processInfo.physicalMemory, "methods":methods,
                  "n":n, "start":start, "m":m, "capacity":capacity, "seed":seed,
                  "values":5120*m])
'''.replace("@PIN@",identity))
    # Include an independent conversion-only observation in the untimed
    # oracle pass. Never subtract it from the fused host interval.
    key = "            for name in [\"resident\"] {"
    text = change(text,key,key+"""
                MLX.Stream.gpu.synchronize()
                let begin = DispatchTime.now().uptimeNanoseconds""")
    text = change(text,"                eval(result)\n                for i in 0..<2 {","""
                eval(result)
                MLX.Stream.gpu.synchronize()
                let conversionNS = DispatchTime.now().uptimeNanoseconds - begin
                var different = 0
                for i in 0..<2 {""")
    old = section(text,"                    if diff != 0 {","            }\n        }\n        guard M5AttentionNext.run(\"unknown\"")
    text = change(text,old,'''                    different += diff
                }
                try emit(["event":"dense", "words":2048*end, "ns":conversionNS, "diff":different])
                guard different == 0 else { throw AttentionFailure("Converter mismatch") }
''')
    start = text.index("        var warmDiff")
    stop = text.index("        for order in rounds {",start)
    text = text[:start]+'''        try emit(["event":"guards", "unsupported":18, "short":fallbackWords])
        try autoreleasepool {
            let trace = try StaggerAudit.observe(q, state, k, v, start, scale, ref, differences)
            try emit(trace)
            for name in ["resident_diff","staggered_diff","bad32","nonfinite","bad_route"] {
                guard trace[name] as? Int == 0 else { throw AttentionFailure("Witness mismatch") }
            }
            guard Memory.peakMemory < 12 << 30 else { throw AttentionFailure("Audit memory limit") }
        }
        for name in methods {
            let counts = try autoreleasepool { try check(output(name)) }
            try emit(["event":"warm","method":name,"bad":counts.bad,"diff":counts.diff,
                      "peak":Memory.peakMemory])
            guard counts.diff == 0, counts.bad == 0, Memory.peakMemory < 12 << 30
            else { throw AttentionFailure("Warmup mismatch or memory limit") }
        }
        var trial = 0
'''+text[stop:]
    start = text.index("                    beforeBytes.append")
    stop = text.index("    static func run() throws",start)
    text = text[:start]+'''                    try emit(["event":"sample", "trial":trial, "method":method,
                              "ns":ns, "bad":counts.bad, "diff":counts.diff,
                              "before":before, "peak":peak])
                    guard counts.diff == 0, counts.bad == 0, peak < 12 << 30
                    else { throw AttentionFailure("Sample mismatch or memory limit") }
                    trial += 1
                }
            }
        }
    }

'''+text[stop:]
    return change(text,"    }\n\n    static func main()",'''        try emit(["event":"done"])
    }

    static func main()''')


def generate(parent):
    previous = adj["generated"](parent)
    files = {k:previous[k] for k in BASE}
    files["M5StaggerSource.swift"] = headers(files[HEADER].decode()).encode()
    bridge = panel["bridge"](files[BRIDGE].decode(),previous["M5Adjacent.swift"].decode())
    bridge = bridge.replace("M5Paired","M5Stagger").replace("_q_paired","_q_staggered")
    bridge = change(bridge,"* 32, 80, 1), threadGroup: (32, 2, 1)","* 32, 160, 1), threadGroup: (32, 4, 1)")
    trace = read(HERE/"Trace.swift.in").decode()
    files["M5Stagger.swift"] = ("import Foundation\n"+bridge+"\n"+
        change(trace, "import Foundation\nimport MLX\n","")).encode()
    identity = digest(encode({k:digest(v) for k,v in files.items()}))
    files[BENCH] = bench(read(base["SRC"]/BENCH).decode(),identity).encode()
    build = change(previous["build.sh"].decode(),"bin=adjacentprobe","bin="+PROBE)
    build = build.replace("bin/M5Adjacent","bin/M5Stagger")
    i = build.index("\n",build.index("<<'CHECK'"))+1
    j = build.index("\nCHECK\n",i)
    hashes = {PROBE+"/"+k:digest(v) for k,v in files.items()}
    hashes.update({"lib/"+k:v for k,v in OBJECTS.items()})
    files["build.sh"] = (build[:i]+"\n".join(v+"  "+k for k,v in sorted(hashes.items()))+build[j:]).encode()
    files["manifest.json"] = encode(dict(
        schema=1,parent="m5attnl",parent_inputs=BASE,scripts=base["SCRIPTS"],frozen_harness=panel["PINS"],
        harness_adapter=PANEL_PIN,generator=digest(read(HERE/"sources.py")),source=identity,
        capture=digest(read(HERE/"Trace.swift.in")),methods=METHODS,rounds=ROUNDS,
        object_set=digest(encode(OBJECTS)),group=[32,4,1],panel_rows=16,shared_bytes=0,
        selector="32704 only",suffix="unchanged",branch="SG 0/2 early, 1/3 late",
        trace="block 31, head (7*chunk)%40. 360 FP32 per lane/slab + 66 FP32 per lane.",
        staged={k:digest(v) for k,v in files.items()}))
    return files
