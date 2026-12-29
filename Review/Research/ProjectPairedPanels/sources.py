"""Generate a private two-panel reader and a synthetic probe, never an engine."""
from hashlib import sha256
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parent/"ProjectAdjacent"
PINS = {"adjacent.py":"6dd77ec03fabd2570300a0e5c0d93441fa46eab87395481a2ffa950e05d963d1",
        "sources.py":"04aca0d9fd841bc48d3947b115438dc36d9a6475137ff4491e1464083107a61b",
        "journal.json":"92a38c742dc3acc9f6f96e49044de9d0ee83110b7829be8d83ab8f8ca117d689"}
for name, pin in PINS.items():
    p = FROZEN/name
    if p.is_symlink() or sha256(p.read_bytes()).hexdigest() != pin:
        raise ValueError("Unexpected frozen harness "+name)
adj = runpy.run_path(str(FROZEN/"adjacent.py"))
base = adj["gen"]
check, change, digest, encode, read = (base[k] for k in ("check","change","digest","encode","read"))
BRIDGE, HEADER, BENCH, BASE, FIRST, EDGE = (base[k] for k in ("BRIDGE","HEADER","BENCH","BASE","FIRST","EDGE"))
ROUNDS, OBJECTS = adj["ROUNDS"], adj["OBJECTS"]
PROBE, METHODS = "pairedpanelsprobe", ["resident","paired"]


def other(text):
    """Rename only the private row state. K, V, masks, helper and types stay shared."""
    return re.sub(r"\b(Q|O|tm|lim_rows_q|qPanel|Otile|Stile|max_score|sum_score)\b",
                  lambda m: m[0]+"B", text)


def section(text, begin, end):
    i = text.index(begin)
    return text[i:text.index(end,i+len(begin))]


def issue(loop, tile, stream):
    """Clone each existing call with a different query/output and the very same RHS."""
    role = "K" if tile=="stile_t" else "V"
    call = section(loop,"          "+tile+"::NAXFrag_t::mma(",");\n")+");\n"
    check(call.count(role+"tile.frag_at(")==2 and loop.count(role+"tile.load(")==1,
          "Unexpected operand load")
    twin = other(call)
    if role=="K":
        twin = change(twin,"qPanelB.frag_at(0, id)","qStep.frag_at(0, 0)")
        twin = stream+twin
    return change(loop,call,call+twin)


def header(full):
    marker = '    static let resident = ###"""\n'
    check(full.count(marker)==1 and full.endswith('\n"""###\n}\n'),"Unexpected resident source")
    text = 'enum M5PairedSource {\n'+full[full.index(marker):]
    text = change(text,'#line 1 "M5AttentionNext.metal"', '#line 1 "M5Paired.metal"')
    text = change(text,"void oscilla_q_resident(", "void oscilla_q_paired(")
    check(text.count("const thread dtype_frag_t<BType>& Bn0,")==1
          and text.count("const thread dtype_frag_t<BType>& Bn1,")==1, "Mutable RHS")
    start = text.index(FIRST)
    prefix, loop = text[:start], section(text,FIRST,EDGE)
    edge = section(text,EDGE,"  // Normalize output")
    end = text[text.index("  // Normalize output"):]
    finish = end.rsplit('\n}\n',2)[0]
    ending = end[len(finish):]
    check(ending=='\n}\n\n"""###\n}\n' and edge.count("threadgroup_barrier(")==1,
          "Unexpected suffix")

    # Keep four logical query panels. A physical SIMD group runs panels
    # (0,1) or (2,3) with two independent unmodified FP32 recurrences.
    prefix = change(prefix, "kU * TQ * simd_group_id;", """kU * TQ * (2 * simd_group_id);
  const short tmB = tm + kU;
  const device T* QB = Q + tmB * int(qStrides[2]);
  device T* OB = O;""")
    prefix = change(prefix,"  const short lim_rows_q = qL_rem - tm;",
                    "  const short lim_rows_q = qL_rem - tm;\n  const short lim_rows_qB = qL_rem - tmB;")
    for begin,stop in (("  otile_t Otile;","  // Prepare mma tile offsets"),
                       ("  metal::vec<AccumType, kRowsPT> max_score;","  int kb_lim =")):
        block = section(prefix,begin,stop)
        prefix = change(prefix,block,block+other(block))
    load = section(prefix,"  NAXTile<T, 1, TD> qPanel;","  const int visible")
    prefix += ('  static_assert(TQ == 1 && TD == 8 && TV == 8 && TK == 2 && BQ == 64'
               ' && BK == 32 && kRowsPT == 2, "paired geometry");\n')

    # The second panel streams just one BF16 K16 fragment. Preserve the
    # parent's partial-row loader, zero fill, stride and typed arithmetic.
    stream = other(load).replace("qPanelB","qStep").replace("1, TD>","1, 1>")
    check(stream.count("(QB,")==2 and stream.count("load_rows(")==1, "Unexpected query loads")
    stream = stream.replace("(QB,","(QB + id * kU,")
    stream = "".join("        "+line for line in stream.splitlines(keepends=True))
    scores = section(loop,"    stile_t Stile;","    STEEL_PRAGMA_UNROLL")
    loop = change(loop,scores,scores+other(scores))
    loop = issue(issue(loop,"stile_t",stream),"otile_t",stream)
    soft = section(loop,"    // Scale S","    simdgroup_barrier(")
    check(soft.count("row_reduce<")==2 and soft.count("row_bin_op<")==2,"Softmax drift")
    loop = change(loop,soft,"    {\n"+soft+"    }\n    {\n"+other(soft)+"    }\n")
    check(loop.count("NAXFrag_t::mma(")==4 and loop.count("threadgroup_barrier(")==1
          and loop.count("simdgroup_barrier(")==1 and "qPanelB" not in loop, "Main loop drift")

    # Drain A before fetching the entire B panel once for its edge. Both
    # groups run BOTH suffixes. Never return across a later barrier.
    finish = change(finish,"    if (lim_rows_q <= 0)\n      return;\n\n    Otile.store_rows(",
                    "    if (lim_rows_q > 0) Otile.store_rows(")
    drain = edge+finish
    body = loop+"  {\n"+drain+"\n  }\n  {\n"+other(load+drain)+"\n  }"+ending
    check("return;" not in body and body.count("threadgroup_barrier(")==5
          and body.count("simdgroup_barrier(")==3 and body.count(EDGE)==2
          and "const int base_row = tid.x * BQ + qL_off + tmB;" in body,"Divergent drain")
    return prefix+body


def bridge(original, template):
    # Only use the frozen template for its exact guards. Rebuild the
    # invocation around the original converter, never its shared slab.
    common = section(template,"    private static func legal(","    private static let resident =")
    selected = section(template,"    // Short shapes exercise","    static func run(")
    kernel = section(original,"    private static let resident =","    // Use the six")
    kernel = change(kernel,"oscilla_m5_q_resident","oscilla_m5_q_paired")
    kernel = change(kernel,"oscilla_q_resident","oscilla_q_paired")
    kernel = change(kernel,"M5AttentionNextSource.resident","M5PairedSource.resident")
    fn = section(original,"    static func run(","        return MLXFast.scaledDotProductAttention(")
    fn = change(fn,"let dense = convert(","""mode == "resident", legal(q.dim(2), start),
              state.count == 6, state[0].ndim == 4,
              state[0].dim(2) == (q.dim(2) >= 2047 ? 9728 : 33792),
              let dense = M5AttentionNext.convert(""")
    fn = change(fn,"* 32, 160, 1), threadGroup: (32, 4, 1)",
                "* 32, 80, 1), threadGroup: (32, 2, 1)")
    return ("import MLX\n\nenum M5Paired {\n"+common+kernel+selected+fn+
            "        return nil\n    }\n}\n")


def bench(text,identity):
    text = base["bench"](text,identity).replace("M5Adjacent","M5Paired").replace("adjacent","paired")
    anchor = "        // Validate all dense elements before timing."
    text = change(text,anchor,"""        guard Array(q.asData(access: .noCopy).strides.suffix(3)) == [128, 5120, 1]
        else { throw AttentionFailure("Unexpected synthetic query layout") }
"""+anchor)
    anchor = "        guard M5Paired.selected(n, q, state, k, v, start + 1, scale) == nil"
    text = change(text,anchor,anchor+""",
              M5Paired.selected(16384, q, state, k, v, start, scale) == nil,
              M5Paired.run("resident", q, state, k, v, start + 1, scale) == nil,
              M5Paired.run("vector", q, state, k, v, start, scale) == nil,
              M5Paired.run("resident", q, state, k.asType(.float32), v, start, scale) == nil,
              M5Paired.run("resident", q, state, k, v, start, 0) == nil""")
    return change(text,'"unsupported_checks": 13,','"unsupported_checks": 18,')


def generate(parent):
    # Reuse the digest-bound build template and host protection in memory.
    previous = adj["generated"](parent)
    files = {k:previous[k] for k in BASE}
    files["M5PairedSource.swift"] = header(files[HEADER].decode()).encode()
    files["M5Paired.swift"] = bridge(files[BRIDGE].decode(), previous["M5Adjacent.swift"].decode()).encode()
    identity = digest(encode({k:digest(v) for k,v in files.items()}))
    files[BENCH] = bench(read(base["SRC"]/BENCH).decode(),identity).encode()
    build = change(previous["build.sh"].decode(),"bin=adjacentprobe","bin="+PROBE)
    build = build.replace("bin/M5Adjacent","bin/M5Paired")
    i = build.index("\n",build.index("<<'CHECK'"))+1
    j = build.index("\nCHECK\n",i)
    hashes = {PROBE+"/"+k:digest(v) for k,v in files.items()}
    hashes.update({"lib/"+k:v for k,v in OBJECTS.items()})
    build = build[:i]+"\n".join(v+"  "+k for k,v in sorted(hashes.items()))+build[j:]
    check("adjacent" not in build.lower(),"Stale build name")
    files["build.sh"] = build.encode()
    files["manifest.json"] = encode(dict(
        schema=1,parent="m5attnl",parent_inputs=BASE,scripts=base["SCRIPTS"],frozen_harness=PINS,
        generator=digest(read(HERE/"sources.py")),source=identity,methods=METHODS,rounds=ROUNDS,
        object_set=digest(encode(OBJECTS)),group=[32,2,1],logical_panel_rows=16,panels_per_simd=2,
        shared_bytes=0,selector="32704 only",suffix="two independent original masked drains",
        staged={k:digest(v) for k,v in files.items()}))
    return files
