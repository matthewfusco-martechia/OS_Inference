"""Source transforms only. The stock MLX header stays private in pbench."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parent/"ProjectAdjacent"
PINS = {"adjacent.py":"6dd77ec03fabd2570300a0e5c0d93441fa46eab87395481a2ffa950e05d963d1",
        "sources.py":"04aca0d9fd841bc48d3947b115438dc36d9a6475137ff4491e1464083107a61b",
        "journal.json":"92a38c742dc3acc9f6f96e49044de9d0ee83110b7829be8d83ab8f8ca117d689"}
for name, pin in PINS.items():
    path = FROZEN/name
    if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("Changed preregistered dependency "+name)
adj = runpy.run_path(str(FROZEN/"adjacent.py"))
gen = adj["gen"]
check, change, digest, encode, read = (gen[k] for k in ("check","change","digest","encode","read"))
BRIDGE, HEADER, BENCH, BASE = (gen[k] for k in ("BRIDGE","HEADER","BENCH","BASE"))
FIRST, EDGE = gen["FIRST"], gen["EDGE"]
PROBE = "fragmentsprobe"
METHODS = ["resident","fragments"]
ROUNDS = adj["ROUNDS"]
OBJECTS = adj["OBJECTS"]


def header(full):
    anchor = '    static let resident = ###"""\n'
    check(full.count(anchor) == 1, "resident header")
    text = 'enum M5HistoryFragmentsSource {\n' + full[full.index(anchor):]
    text = change(text, '#line 1 "M5AttentionNext.metal"', '#line 1 "M5HistoryFragments.metal"')
    text = change(text, 'void oscilla_q_resident(', 'void oscilla_q_fragments(')
    loop = text[text.index(FIRST):text.index(EDGE)]
    check(loop.count("NAXFrag_t::mma(")==2 and loop.count("threadgroup_barrier(")==1,
          "resident arithmetic")
    body = change(loop, FIRST, """  static_assert(TQ == 1 && TD == 8 && TV == 8 && TK == 2 && BK == 32, "fragment geometry");
  const uint fragLane = __metal_get_thread_index_in_simdgroup(ushort());
  const int pastEnd = min(visible, qL_off / BK);
  for (int kb = kb_start; kb < pastEnd; ++kb) {""")
    for p, dim, index, second in (("K","BD","2 * id","1, 0"),("V","BV","2 * id + 2 * ik","0, 1")):
        body = change(body, "head * "+dim+";", "head * BK * "+dim+";")
        old = (f"          const int {p}_load_off = ik * kU * 1024 + id * kU;\n\n"
               f"          {p}tile.load({p} + {p}_load_off, 1024);")
        body = change(body, old, f"""          const device vec<T, 8>* read{p} = (const device vec<T, 8>*){p};
          const uint lane{p} = uint({index}) * 32u + fragLane;
          {p}tile.frag_at(0, 0) = read{p}[lane{p}];
          {p}tile.frag_at({second}) = read{p}[lane{p} + 32u];""")
    ordinary = change(loop, "kb = kb_start", "kb = pastEnd")
    return change(text, loop, body+ordinary)


# The conversion still computes 16 BF16 values once per original thread.
# Two four-word stores replace each of its eight-word stores on full slabs.
SCATTER = """              if (row < (past & ~31u)) {
                const uint y = row & 15u, j16 = (row >> 4) & 1u;
                const uint f = isValue ? 4u * (segment >> 1) + 2u * j16 + (segment & 1u)
                                       : 2u * segment + j16;
                #pragma clang loop unroll(full)
                for (uint side = 0; side < 2; ++side) {
                  const uint u = 2u * i + side;
                  const uint fl = ((y & 3u) << 1) | ((y & 4u) << 2) | (u & 1u) | ((u & 2u) << 2);
                  const uint base4 = (row >> 5) * 8192u + head * 1024u;
                  const uint dest4 = base4 + (32u * f + fl) * 2u + (y >> 3);
                  vec<bfloat16_t, 4> piece;
                  #pragma clang loop unroll(full)
                  for (uint z = 0; z < 4; ++z) {
                    piece[z] = part[side * 4u + z];
                  }
                  ((device vec<bfloat16_t, 4>*)dense)[dest4] = piece;
                }
              } else {
                ((device vec<bfloat16_t, 8>*)dense)[dst+i] = part;
              }"""


def adapter(raw, parent):
    text = raw[raw.index("    private static let conversion ="):raw.index("        return MLXFast.scaledDotProductAttention(")]
    text = change(text,"uint x, uint row, uint past, uint capacity) {",
                  "uint x, uint row, uint past, uint capacity, bool isValue) {")
    store = "              ((device vec<bfloat16_t, 8>*)dense)[dst+i] = part;"
    check(text.count(store)==2 and text.index(store)<text.index("const int64_t pos"),"history store")
    text = text.replace(store,SCATTER,1)
    for plane, flag in (("K","false"),("V","true")):
        text = change(text, "dense"+plane+", x, row, past, capacity);",
                      "dense"+plane+", x, row, past, capacity, "+flag+");")
    text = change(text,'guard modes.contains(mode),',
                  'guard mode == "resident", M5AttentionNext.modes.contains(mode),')
    text = change(text, "capacity <= 131072 else", """capacity <= 131072, legal(m, start),
              capacity == (m >= 2047 ? 9728 : 33792) else""")
    start, end = text.index("        let kernel: MLXFast."),text.index("        let bounds =")
    text = text[:start]+"        let kernel = vector, threads = 64\n"+text[end:]
    text = change(text, "    private static let tile = makeConverter(true)\n", "")
    text = text.replace("oscilla_kv16_", "oscilla_fragments_kv16_")
    text = text.replace("oscilla_q_resident", "oscilla_q_fragments")
    text = change(text,'"oscilla_m5_q_resident"', '"oscilla_m5_q_fragments"')
    text = change(text, "header: M5AttentionNextSource.resident", "header: M5HistoryFragmentsSource.resident")
    legal = parent[parent.index("    private static func legal("):parent.index("    private static let resident =")]
    selected = parent[parent.index("    // Short shapes exercise"):parent.index("    static func run(")]
    return ("import MLX\n\nenum M5HistoryFragments {\n"+legal+selected+text+
            "        return nil\n    }\n}\n")


def bench(text, identity):
    s = gen["bench"](text,identity).replace("M5Adjacent","M5HistoryFragments").replace("adjacent","fragments")
    mark = "        // Validate all dense elements before timing."
    s = change(s, mark,"""        guard FragmentAudit.inputs(q, state, capacity),
              FragmentAudit.aligned(16), !FragmentAudit.aligned(8), !FragmentAudit.aligned(0),
              !FragmentAudit.inputs(q, state, capacity - 1)
        else { throw AttentionFailure("Synthetic input pitch or alignment guard") }
        var inverses = 0, alignedPlanes = 0
"""+mark)
    mark = '                eval(result)\n                for i in 0..<2 {'
    s = change(s,mark,"""                guard let changed = M5HistoryFragments.convert(name, state, k, v, start)
                else { throw AttentionFailure("Fragment converter unavailable") }
                eval(result, changed)
                for i in 0..<2 {
                    guard let mismatches = FragmentAudit.inverse(changed[i], result[i], start, end, i == 1),
                          mismatches == 0 else { throw AttentionFailure("Fragment ABI or inverse mismatch") }
                    alignedPlanes += 2
                    inverses += result[i].size""")
    mark = '        guard M5HistoryFragments.selected(n, q, state, k, v, start + 1, scale) == nil'
    s = change(s,mark,mark+""",
              M5HistoryFragments.selected(16384, q, state, k, v, start, scale) == nil,
              M5HistoryFragments.run("resident", q, state, k, v, start + 1, scale) == nil,
              M5HistoryFragments.run("vector", q, state, k, v, start, scale) == nil,
              M5HistoryFragments.run("resident", q, state, k.asType(.float32), v, start, scale) == nil,
              M5HistoryFragments.run("resident", q, state, k, v, start, 0) == nil""")
    s = change(s, '"unsupported_checks": 13,', '''"unsupported_checks": 18,
            "inverse_words": inverses, "aligned_planes": alignedPlanes,
            "fragment_words": (start / 32) * 65536, "seam_rows": start % 32,''')
    return s


def generate(parent):
    # Consume only digest-locked public harness routines and private inputs.
    # Generate the older probe in memory solely for its verified selector and
    # build template. No previous study is staged, compiled or linked.
    previous = adj["generated"](parent)
    data = {k:previous[k] for k in BASE}
    data["M5HistoryFragmentsSource.swift"] = header(data[HEADER].decode()).encode()
    data["M5HistoryFragments.swift"] = adapter(data[BRIDGE].decode(),previous["M5Adjacent.swift"].decode()).encode()
    data["FragmentAudit.swift"] = read(HERE/"audit.swift")
    identity = digest(encode({k:digest(v) for k,v in data.items()}))
    data[BENCH] = bench(read(gen["SRC"]/BENCH).decode(),identity).encode()

    build = change(previous["build.sh"].decode(),"bin=adjacentprobe","bin="+PROBE)
    build = build.replace('bin/M5Adjacent','bin/M5HistoryFragments')
    build = change(build,'"$bin/'+BENCH+'"','"$bin/FragmentAudit.swift" "$bin/'+BENCH+'"')
    first = build.index("\n",build.index("<<'CHECK'"))+1
    last = build.index("\nCHECK\n",first)
    hashes = {PROBE+"/"+k:digest(v) for k,v in data.items()}
    hashes.update({"lib/"+k:v for k,v in OBJECTS.items()})
    build = build[:first]+"\n".join(v+"  "+k for k,v in sorted(hashes.items()))+build[last:]
    check("adjacent" not in build.lower(), "wrong build path")
    data["build.sh"] = build.encode()
    journal = dict(schema=1, parent="m5attnl", parent_inputs=BASE, scripts=gen["SCRIPTS"],
                   frozen_harness=PINS, generator=digest(read(HERE/"sources.py")), source=identity,
                   methods=METHODS, rounds=ROUNDS, object_set=digest(encode(OBJECTS)),
                   group=[32,4,1], converter=[64,1,1], shared_bytes=0,
                   selector="32704 only", packed_slabs="floor(start/32)",
                   staged={k:digest(v) for k,v in data.items()})
    data["manifest.json"] = encode(journal)
    return data
