"""Generate an isolated M5 attention probe from the exact m5attnl source pair.

No generated MLX headers live in this checkout. Only synthetic tensors,
full prompt geometries, the existing affine converter and MLX oracle are used.
"""
from hashlib import sha256
import json
from pathlib import Path
import runpy
from textwrap import dedent, indent

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]/"scripts/first_read"
PROBE = "lookaheadprobe"
BRIDGE = "M5AttentionNext.swift"
HEADER = "M5AttentionNextSource.swift"
BENCH = "M5AttentionNextBench.swift"
BASE = {
    BRIDGE: "448110f13d96adc574afba2fd96dda55f20c9c44b70b91c17af007d4b78f29dd",
    HEADER: "7f15d58f1b7c5bd3102eec0241b3c75833956e56d8e2787415ee6851f2a2e040",
}
SCRIPTS = {
    BENCH: "8b195731cd16105ad11fe36719306ac0155d6cd270322bb90ed3f090fe2699cf",
    "m5_next_barrier.py": "872d58ed90c298047bfd6470eeb6b8310c751a3cb8beee06b8c1be1a96c2191a",
    "m5_next_verify.py": "8574f8774279ab12dc28b032f91751bdf0eff12d19d56204556de0fa9cba0331",
}
METHODS = ["resident", "lookahead"]
ROUNDS = [[0,1],[1,0],[1,0],[0,1],[1,0],[0,1],[0,1],[1,0]]
FIRST = "  for (int kb = kb_start; kb < visible; ++kb) {"
EDGE = "  for (int kb = visible; kb < kb_lim; ++kb) {"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    check(path.is_file() and not path.is_symlink(), "Expected regular file "+path.name)
    return path.read_bytes()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def change(text, old, new):
    check(text.count(old) == 1, "Unexpected anchor "+old[:42])
    return text.replace(old, new)


def source(header):
    """Interleave the next complete QK reduction with current softmax and PV.

    The first score tile primes the loop. The last one drains without any
    new K read. Every threadgroup observes the same visible-block bound.
    """
    prefix = '    static let resident = ###"""\n'
    check(header.count(prefix)==1 and header.endswith('\n"""###\n}\n'), "Unexpected header")
    text = "enum M5LookaheadSource {\n" + header[header.index(prefix):]
    begin, edge = text.index(FIRST), text.index(EDGE)
    body = text[begin:edge]
    check(body.endswith("  }\n") and body.count("NAXFrag_t::mma(")==2, "Unexpected visible loop")
    k = "    const device T* K = denseK + kb * BK * 1024 + head * BD;\n"
    v = "    const device T* V = denseV + kb * BK * 1024 + head * BV;\n"
    prime = body[body.index("    // Do S ="):body.index("    // Scale S")]
    consume = body[body.index("    // Scale S"):-4]
    check(k in body and v in body and "kb" not in prime+consume, "Unexpected addresses")
    # Specialize just the original K-load/MMA innermost body. In this
    # kernel TQ=1, TK=2. Each distinct score accumulation still receives
    # id=0,1,...,7 exactly once in that order.
    step = prime[prime.index("          NAXTile<T, 2, 1> Ktile;"):prime.index("        }\n")]
    step = change(step, "ik * kU * 1024 + id * kU", "keyPart * kU")
    step = change(step, "K + K_load_off", "nextK + K_load_off")
    step = change(step, "Stile.frag_at(iq, ik)", "nextScore.frag_at(0, 0)")
    step = change(step, "Stile.frag_at(iq, ik + 1)", "nextScore.frag_at(0, 1)")
    step = change(step, "qPanel.frag_at(0, id)", "qPanel.frag_at(0, keyPart)")

    def issue(part):
        return ("    {\n      const short keyPart = "+part+";\n"
                +indent(dedent(step), "      ")+"    }\n")
    steady = consume
    for part, anchor in enumerate(("    // Row max", "    // exp(Si - rowmax(Si))",
                                    "    // Factor exp(", "    // Row Sum")):
        steady = change(steady, anchor, issue(str(part))+anchor)
    # Issue one further QK step in each of the four PV output pairs.
    anchor = "      for (short id = 0; id < TV; id += 2) {\n"
    steady = change(steady, anchor, anchor + indent(issue("4 + id / 2"), "    "))
    loop = ("""  if (kb_start < visible) {
    static_assert(TQ == 1 && TK == 2 && TD == 8 && TV == 8, "lookahead geometry");
""" + k.replace("kb *", "kb_start *") + prime + """
    for (int kb = kb_start; kb + 1 < visible; ++kb) {
      const device T* nextK = denseK + (kb + 1) * BK * 1024 + head * BD;
      stile_t nextScore;
      nextScore.clear();
""" + indent(v + steady, "  ") + """
      STEEL_PRAGMA_UNROLL
      for (short ii = 0; ii < stile_t::kElemsPerTile; ++ii) {
        Stile.elems()[ii] = nextScore.elems()[ii];
      }
    }
    // Drain the last complete block. The original masked loop follows.
""" + v.replace("kb *", "(visible - 1) *") + consume + "  }\n")
    check(loop.count("threadgroup_barrier(")==loop.count("simdgroup_barrier(")==2
          and loop.count("nextScore.frag_at(")==10
          and "nextK" not in loop[loop.index("// Drain"):], "Changed pipeline")
    return text[:begin]+loop+text[edge:]


def bridge(text):
    # The baseline Swift adapter stays byte-for-byte intact. Use that same
    # converter object on both sides. Only the attention pipeline differs.
    kernel = text[text.index("    private static let resident ="):text.index("    // Use the six")]
    kernel = change(kernel, '"oscilla_m5_q_resident"', '"oscilla_m5_q_lookahead"')
    kernel = change(kernel, "M5AttentionNextSource.resident", "M5LookaheadSource.resident")
    run = text[text.index("    static func run("):text.index("        return MLXFast.scaledDotProductAttention(")]
    run = change(run, "let dense = convert(", 'mode == "resident", let dense = M5AttentionNext.convert(')
    return """import MLX

enum M5Lookahead {
""" + kernel + """
    // Short shapes exercise the raw kernel only in the isolated audit.
    static func selected(_ n: Int, _ q: MLXArray, _ state: [MLXArray], _ k: MLXArray,
                         _ v: MLXArray, _ start: Int, _ scale: Float) -> MLXArray? {
        guard n == 32704, start > 0, start < n - 1, start % 2044 == 0,
              q.ndim == 4, q.dim(2) == min(2044, n - 1 - start) else { return nil }
        return run("resident", q, state, k, v, start, scale)
    }

""" + run + """        return nil
    }
}
"""


def bench(text, identity):
    text = change(text, '["mlx"] + M5AttentionNext.modes', json.dumps(METHODS))
    pos = text.index("    static let rounds = ")
    text = text[:pos]+"    static let rounds = "+str(ROUNDS)+"\n\n"+text[text.index("    static func measure("):]
    anchor = "            guard let y = M5AttentionNext.run("
    text = change(text, anchor, """            if method == "lookahead" {
                let result = n == 32704
                    ? M5Lookahead.selected(n, q, state, k, v, start, scale)
                    : M5Lookahead.run("resident", q, state, k, v, start, scale)
                guard let y = result else { throw AttentionFailure("Unexpected lookahead fallback") }
                return y
            }
""" + anchor)
    text = change(text, 'for name in M5AttentionNext.modes where name != "resident" {',
                  'for name in ["resident"] {')
    guard = text[text.index('        guard M5AttentionNext.run("unknown"'):text.index("        let ref =")]
    check(guard.count('run("vector"')==5, "Unexpected fallback suite")
    baseline = guard.replace('run("vector"', 'run("resident"')
    text = change(text, guard, baseline+baseline.replace("M5AttentionNext.", "M5Lookahead."))
    text = change(text, "        var warmDiff = ", """        guard M5Lookahead.selected(n, q, state, k, v, start + 1, scale) == nil
        else { throw AttentionFailure("Off-schedule history") }
        var fallbackWords = 0
        if n == 8192 {
            guard M5Lookahead.selected(n, q, state, k, v, start, scale) == nil
            else { throw AttentionFailure("Short request armed") }
            // Exercise the synthetic MLX fallback independently of the raw audit.
            let fallback = try check(output("mlx"))
            guard fallback.diff == 0, fallback.bad == 0
            else { throw AttentionFailure("Short fallback mismatch") }
            fallbackWords = ref.size
        }
        var warmDiff = """)
    text = change(text, '            "phase": phase,', f'''            "source": "{identity}", "unsupported_checks": 13,
            "kv_words": 2 * end * 1024, "short_fallback_words": fallbackWords,
            "phase": phase,''')
    text = change(text, '["screen", "full"].contains(args[1])', 'args[1] == "full"')
    text = change(text, "methods.count == 4,", """device == "Apple M5 Pro",
              M5AttentionNext.modes.contains("resident"),
              ProcessInfo.processInfo.environment["OS_CORE_QUEUE"] == "1",
              ProcessInfo.processInfo.environment["OS_LOCAL_M5_QUEUE"] == "1",""")
    text = change(text, 'args[1] == "full" ? starts : [starts[0], starts[starts.count-1]]', "starts")
    return change(text, "Run screen|full on the M5 Pro (48 GiB) or M4 (24 GiB)",
                  "Run full on the M5 Pro (48 GiB) in the serial queue")


def generate(parent):
    for name, expected in SCRIPTS.items():
        check(digest(read(SRC/name))==expected, "Changed dependency "+name)
    data = {key:read(parent/key) for key in BASE}
    check({k:digest(v) for k,v in data.items()}==BASE, "Changed m5attnl input")
    data["M5LookaheadSource.swift"] = source(data[HEADER].decode()).encode()
    data["M5Lookahead.swift"] = bridge(data[BRIDGE].decode()).encode()
    identity = digest(encode({k:digest(v) for k,v in data.items()}))
    data[BENCH] = bench((SRC/BENCH).read_text(), identity).encode()
    build = runpy.run_path(str(SRC/"m5_next_barrier.py"))["BUILD"]
    build = change(build, "bin=barriernext", """bin=lookaheadprobe
test ! -e "$bin/bench" && test ! -L "$bin/bench" || exit 1
test "$OS_CORE_QUEUE" = 1 && test "$OS_LOCAL_M5_QUEUE" = 1 || exit 1""")
    build = change(build, '"$bin/M5AttentionNextBench.swift"',
                   '"$bin/M5LookaheadSource.swift" "$bin/M5Lookahead.swift" "$bin/M5AttentionNextBench.swift"')
    build = change(build, '    ln -sfn "../$b" "$bin/$(basename "$b")"', '''    dest="$bin/$(basename "$b")"
    test ! -e "$dest" && test ! -L "$dest" || exit 1
    ln -s "../$b" "$dest"''')
    data["build.sh"] = build.encode()
    meta = dict(schema=1, parent="m5attnl", parent_inputs=BASE, scripts=SCRIPTS,
                generator=digest(read(Path(__file__))), source=identity,
                staged={k:digest(v) for k,v in data.items()})
    data["manifest.json"] = encode(meta)
    return data
