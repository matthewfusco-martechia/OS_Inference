"""Source-only FP32 handoff for the pinned resident attention operator.

compose(header_bytes, bridge_bytes) returns two Swift buffers, never writes,
compiles, selects an engine, or starts a test. See README for prerequisites.
"""
from hashlib import sha256
from pathlib import Path
from textwrap import indent


ROOT = Path(__file__).resolve().parents[2] / "Review"
HEADER = "7f15d58f1b7c5bd3102eec0241b3c75833956e56d8e2787415ee6851f2a2e040"
BRIDGE = "448110f13d96adc574afba2fd96dda55f20c9c44b70b91c17af007d4b78f29dd"
TRACE = "e543b3f97f95ec6fa8cb8769e9ce20e25571feb28b9df0c88d849270dcd653f6"
FIRST = "  for (int kb = kb_start; kb < visible; ++kb) {"
EDGE = "  for (int kb = visible; kb < kb_lim; ++kb) {"
FINISH = "  // Normalize output"
MASK = "    const int is_last_k = (kb == (NK_aligned));"
K = "    const device T* K = denseK + kb * BK * 1024 + head * BD;"
V = "    const device T* V = denseV + kb * BK * 1024 + head * BV;"
MID = "        if constexpr (BV == 128)"
MAX = "      max_score[i] = new_max[i];\n    }"
SIG = "uint3 tid, uint simd_group_id) {"
ORDER = "    Stile.template row_reduce<SumOp>(sum_score);"
RENDEZVOUS = "threadgroup_barrier(mem_flags::mem_threadgroup);"
NORM = "threadgroup_barrier(mem_flags::mem_none);"


def require(test, label):
    if not test:
        raise ValueError(label)


def one(text,old,new):
    require(text.count(old)==1, "anchor "+old[:38])
    return text.replace(old,new)


def span(text,a,b):
    i=text.index(a)
    return text[i:text.index(b,i+len(a))]


def unpack(raw,pin):
    require(type(raw) is bytes and sha256(raw).hexdigest()==pin, "digest")
    return raw.decode()


def stamp(offset,expr,n,invert):
    mask="0xffffffffu" if invert else "0u"
    return f"""
    STEEL_PRAGMA_UNROLL
    for (short a = 0; a < {n}; ++a) {{
      witness[{offset} + a] = as_type<uint>(({expr})[a]) ^ {mask};
    }}
"""


def mark(text,marks,invert):
    for anchor,offset,expr,n in marks:
        text=one(text,anchor,anchor+stamp(offset,expr,n,invert))
    return text


def witness(phase,receive):
    # Two disjoint ranges in the same record. Tags are never complemented.
    t=379 if receive else 378
    return f"""
    const uint slot = uint(kb)*128u + simd_group_id*32u + relayLane;
    device uint* witness = relayAudit + 380u*slot;
    witness[{t}] = slot*4u+{phase}u;
"""


def transport(write):
    # Bank stride 2 pairs x 32 lanes x (16 P words + 2 factors).
    out="""
    threadgroup uint* packet = relay + 1152u*(uint(kb)&1u)
                                  + 32u*(relayGroup&1u) + relayLane;
"""
    for name,n,offset in (("Stile.elems()",16,0),("factor",2,16)):
        ref=f"packet[64u*({offset}u+j)]"
        stmt=(f"{ref} = as_type<uint>({name}[j]);" if write else
              f"{name}[j] = as_type<float>({ref});")
        out+=f"    STEEL_PRAGMA_UNROLL\n    for (uint j=0; j<{n}u; ++j) {{ {stmt} }}\n"
    return out


def split(body,edge,audit,relay):
    """Return the score and output recurrences, or instrumented stock body."""
    require(body.startswith((EDGE if edge else FIRST)+"\n") and body.endswith("  }\n"),
            "loop extent")
    old=body[body.index("\n")+1:-4]
    require(old.count(K)==old.count(V)==old.count(MAX)==old.count(ORDER)==1
            and old.count(MASK)==edge and old.count("threadgroup_barrier(")==1
            and old.count("simdgroup_barrier(")==1 and old.count("::mma(")==2
            and not any(w in old for w in ("return;", "break;", "continue;", "threadgroup ")),
            "loop shape")
    cut=old.index(MAX)+len(MAX)
    a,b=old[:cut],old[cut:]
    require("sum_score" not in a and "Otile" not in a and "max_score" not in b
            and "new_max" not in b and "qPanel" not in b and "stile_t Stile;" in a
            and "stile_t::NAXFrag_t::mma(" in a and "otile_t::NAXFrag_t::mma(" in b
            and "Stile.template row_bin_op<ExpSubOp>" in a
            and "Otile.template row_bin_op<MulOp>(factor);" in b
            and all(s.count("{")==s.count("}") for s in (a,b)), "cross-phase dependency")
    phase=2 if edge else 0
    if audit:
        a=witness(phase,False)+mark(a,(
          ("              metal::true_type{});","16*id","Stile.elems()",16),
          ("      Stile.elems()[ii] *= float(scale2);\n    }",128,"Stile.elems()",16),
          ("    Stile.template row_reduce<MaxOp>(new_max);",144,"new_max",2),
          ("    Stile.template row_bin_op<ExpSubOp>(new_max);",146,"Stile.elems()",16),
          (MAX,162,"factor",2)),relay)
        copied=stamp(360,"Stile.elems()",16,relay)+stamp(376,"factor",2,relay)
        tag=witness(phase+1,True) if relay else f"\n    witness[379] = slot*4u+{phase+1}u;\n"
        b=tag+copied+mark(b,(
          ("      sum_score[i] = sum_score[i] * factor[i];\n    }",164,"sum_score",2),
          (ORDER,166,"sum_score",2),
          ("    Otile.template row_bin_op<MulOp>(factor);",168,"Otile.elems()",64),
          ("              Vtile.frag_at(0, 1),\n              metal::false_type{});",
           "232+(id+ik)*16","Otile.elems()+8*id",16)),relay)
    if not relay:
        return (EDGE if edge else FIRST)+"\n"+a+b+"  }\n"
    mid=span(b,MID,"        STEEL_PRAGMA_UNROLL")
    require("if (id == 4)" in mid and mid.count(NORM)==1 and mid.count(";")==1,
            "midpoint")
    a=one(a,V,"")+transport(True)
    b=V+"\n"+(MASK+"\n" if edge else "")+"""
    stile_t Stile;
    metal::vec<AccumType, kRowsPT> factor;
"""+transport(False)+one(b,mid,"")
    require("threadgroup_barrier(" not in a+b and "Vtile" not in a and "Ktile" not in b,
            "divergent barrier")
    return a,b


def kernel(text,relay,audit):
    require(relay or audit,"control untouched")
    orig=span(text,FIRST,EDGE)
    edge=span(text,EDGE,FINISH)
    prefix=text[:text.index(FIRST)]
    end=text[text.index(FINISH):]
    require(end.count(NORM)==1 and end.count("threadgroup_barrier(")==1
            and text.count(SIG)==1 and "threadgroup_barrier(" not in
            prefix[prefix.index("void oscilla_q_resident("):],"scope")
    if audit:
        prefix=one(prefix,"resultRows + (tid.x * BQ * 40 + tid.y) * BV;","resultRows;")
        require(prefix.count("int(5120)")+end.count("int(5120)")==3,"output pitch")
        prefix=prefix.replace("int(5120)","int(128)")
        end=end.replace("int(5120)","int(128)")
        norm="  Otile.template row_bin_op<MulOp>(rcp);"
        end=one(end,norm,norm+"""
  device uint* witness = relayAudit + uint(kb_lim)*128u*380u
      + (simd_group_id*32u + relayLane)*66u;
"""+stamp(0,"rcp",2,relay)+stamp(2,"Otile.elems()",64,relay))
    f=split(orig,False,audit,relay)
    e=split(edge,True,audit,relay)
    if not relay:
        src=one(prefix,SIG,"uint3 tid, uint simd_group_id, uint relayLane, device uint* relayAudit) {")
        src+=f+e+end
    else:
        args="uint3 physical, uint relayGroup, uint relayLane, threadgroup uint* relay"
        prefix=one(prefix,SIG,args+(", device uint* relayAudit" if audit else "")+""") {
  const uint3 tid = uint3(physical.x>>1u, physical.y, 0u);
  const uint simd_group_id = ((physical.x&1u)<<1u) + (relayGroup&1u);
  const bool producer = relayGroup < 2u;""")
        load=span(prefix,"  NAXTile<T, 1, TD> qPanel;","  const int visible")
        decl="  NAXTile<T, 1, TD> qPanel;\n"
        require(load.startswith(decl) and load.count("qPanel.load")==2
                and "barrier(" not in load,"query")
        prefix=one(prefix,load,decl+"  if (producer) {\n"+indent(load[len(decl):],"  ")+"  }\n")
        # All four hardware SIMD groups see kb_start, kb_lim and tick identically.
        # One fence protects publication AND the subsequent same-bank reuse.
        main="""
  static_assert(BQ==64 && BK==32 && TD==8 && TV==8 && TK==2 &&
                TQ==1 && kRowsPT==2 && stile_t::kElemsPerTile==16, "relay shape");
  for (int tick=kb_start; tick<=kb_lim; ++tick) {
    if (tick>kb_start) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (producer) {
      if (tick<kb_lim) {
        const int kb=tick;
        if (kb<visible) {
@Q@
        } else {
@QE@
        }
      }
    } else if (tick>kb_start) {
      const int kb=tick-1;
      if (kb<visible) {
@V@
      } else {
@VE@
      }
    }
  }
"""
        for key,part in zip(("@Q@","@QE@","@V@","@VE@"),(f[0],e[0],f[1],e[1]),strict=True):
            main=one(main,key,indent(part,"      "))
        src=prefix+main+one(end,NORM,NORM+"\n  if (producer) return;")
        require(src.count(RENDEZVOUS)==1 and main.count("threadgroup_barrier(")==1
                and "return;" not in main and src.count("::NAXFrag_t::mma(")>=4,
                "fence")
    name="osc_q_relay_capture" if audit else "osc_q_relay"
    src=one(src,"void oscilla_q_resident(","void "+name+"(")
    require("relayAudit" in src if audit else "relayAudit" not in src,"audit mode")
    return src


def host(bridge):
    """A separate operator only. The incoming arrays belong to the stock converter."""
    original=span(bridge,"    private static let resident =","    // Use the six")
    op=one(original,"oscilla_m5_q_resident","oscilla_m5_q_relay")
    op=one(op,"oscilla_q_resident<bfloat16_t>(", "threadgroup uint relay[2304];\n"
           "            osc_q_relay<bfloat16_t>(")
    op=one(op,"simdgroup_index_in_threadgroup);",
           "simdgroup_index_in_threadgroup, thread_index_in_simdgroup, relay);")
    op=one(op,"M5AttentionNextSource.resident","M5RelaySource.resident")
    invoke=span(bridge,"        return resident([q, dense[0]", "        return MLXFast.scaledDotProductAttention(")
    invoke=one(invoke,"((m + 63) / 64) * 32, 160, 1","((m + 63) / 64) * 64, 160, 1")
    require(invoke.count("}")==1 and invoke.endswith("        }\n"),"dispatch")
    return """import Foundation
import Metal
import MLX

enum M5Relay {
    static let supported: Bool = {
        guard let d = MTLCreateSystemDefaultDevice(),
              d.name == "Apple M5 Pro",
              M5AttentionNext.modes.contains("resident"),
              d.maxThreadgroupMemoryLength >= 9216,
              d.maxThreadsPerThreadgroup.width >= 128,
              d.maxThreadsPerThreadgroup.height >= 4 else { return false }
        return true
    }()

    // Accept only an already authorized synthetic control in this isolated probe.
    // No cache append, position increment, session or engine selection here.
    static func accepts(_ q: MLXArray, _ state: [MLXArray], _ k: MLXArray, _ v: MLXArray,
                        _ start: Int, _ scale: Float) -> Bool {
        guard supported, MLX.Device.defaultDevice().deviceType == .gpu,
              start > 0 && start < 32703 && start % 2044 == 0,
              state.count == 6, q.dtype == .bfloat16, scale == pow(Float(128), -0.5)
        else { return false }
        let m = min(2044, 32703 - start)
        guard q.shape == [1,40,m,128], k.shape == [1,8,m,128], k.shape == v.shape,
              k.dtype == .bfloat16 && v.dtype == .bfloat16 else { return false }
        for i in state.indices {
            let codes = i % 3 == 0
            guard state[i].shape == [1,8,33792,codes ? 16 : 2],
                  state[i].dtype == (codes ? .uint32 : .bfloat16) else { return false }
        }
        return true
    }

"""+op+"""    static func run(_ n: Int, _ q: MLXArray, _ state: [MLXArray], _ k: MLXArray,
                    _ v: MLXArray, _ start: Int, _ scale: Float, enabled: Bool = false) -> MLXArray? {
        guard enabled, n == 32704, accepts(q,state,k,v,start,scale),
              let dense = M5AttentionNext.convert("resident", state, k, v, start)
        else { return nil }
        let m = q.dim(2)
"""+invoke[:-10]+"    }\n}\n"


def trace(text):
    # Retain the public trace comparison, add a second tag and an independent
    # comparison of the exact packet consumed in the PV recurrence.
    old=span(text,'            source: """','            header: candidate')
    src=old[old.index('"""'):].rstrip(",\n")
    src=one(src,"osc_q_capture","osc_q_relay_capture")
    alt=one(src,"osc_q_relay_capture", "threadgroup uint relay[2304];\n                osc_q_relay_capture")
    alt=one(alt,"uint3(31u,","uint3(62u + threadgroup_position_in_grid.x,")
    alt=one(alt,"thread_index_in_simdgroup, auditWords","thread_index_in_simdgroup, relay, auditWords")
    text=one(text,old,"            source: candidate ? "+alt+" : "+src+",\n")
    text=one(text,"        let m = q.dim(2)","""        guard M5Relay.accepts(q,state,k,v,start,scale),
              oracle.shape == q.shape, oracle.dtype == .bfloat16,
              Array(q.asData(access: .noCopy).strides.suffix(3)) == [128,5120,1]
        else { throw Failure() }
        let m = q.dim(2)""")
    text=one(text,"func capture(_ kernel: MLXFast.MLXFastKernel)",
             "func capture(_ kernel: MLXFast.MLXFastKernel, _ groups: Int)")
    text=one(text,"grid: (32, 4, 1)","grid: (groups * 32, 4, 1)")
    text=one(text,"capture(original)","capture(original, 1)")
    text=one(text,"capture(changed)","capture(changed, 2)")
    marks=span(text,"                        let phase:", "                        for j in base")
    text=one(text,marks,"""                        let a0 = tag + (i / 128 < full ? 0 : 2)
                        if x[base+378] != a0 || y[base+378] != a0
                           || x[base+379] != a0 + 1 || y[base+379] != a0 + 1 { tags += 1 }
""")
    text=one(text,"count - slabs * 128, \"route_words\":slabs * 128",
             "count - slabs * 256, \"route_words\":slabs * 256")
    text=one(text,'        return ["event":"trace"',"""        guard mismatch == 0 && nonfinite == 0 && tags == 0 && diffA == 0 && diffB == 0
        else { throw Failure() }
        return ["event":"trace" """.rstrip())
    text=one(text,"one tag and 360","two tags and 378")
    text=one(text,"base+360","base+378")
    text=text.replace("361","380").replace("StaggerAudit","RelayAudit").replace("M5Stagger","M5Relay")
    text=text.replace("staggered_diff","relay_diff").replace("osc_q_phase_capture","osc_relay_pair")
    return text.replace("osc_q_base_capture","osc_relay_stock")


def compose(header_bytes,bridge_bytes,root=ROOT):
    """Private source bytes in/out only. No mounting, reading or writing a kit."""
    original=unpack(header_bytes,HEADER)
    bridge=unpack(bridge_bytes,BRIDGE)
    proof=unpack((root/"Research/ProjectStaggeredAttention/Trace.swift.in").read_bytes(),TRACE)
    start='    static let resident = ###"""\n'
    end='\n"""###\n}\n'
    require(original.count(start)==1 and original.endswith(end),"resident source")
    text=original.split(start)[1][:-len(end)]
    contents=["enum M5RelaySource {"]
    for name,alt,diag in (("resident",True,False),("auditA",False,True),("auditB",True,True)):
        transformed=kernel(text,alt,diag)
        require('"""###' not in transformed and "\\###" not in transformed and
                "\0" not in transformed,"Swift literal")
        contents.append(f'    static let {name} = ###"""\n'+transformed+'\n"""###')
    return {"M5RelaySource.swift":"\n".join(contents+["}",""]).encode(),
            "M5Relay.swift":(host(bridge)+"\n"+trace(proof)).encode()}
