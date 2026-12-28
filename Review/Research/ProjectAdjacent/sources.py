"""Generate an isolated M5 attention probe from the exact m5attnl source pair.

No generated MLX headers live in this checkout. Only synthetic tensors,
full prompt geometries, the existing affine converter and MLX oracle are used.
"""
from hashlib import sha256
import json
from pathlib import Path
import runpy
from textwrap import indent

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]/"scripts/first_read"
PROBE = "adjacentprobe"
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
# Same 22 linked objects as the frozen lookahead-01 control.
OBJECTS = {
    "Cmlx.o": "9cea858977cc300ed47b576cd83742a50ad0f2ca0ac55ac3a5207d2e3348e0bd",
    "ComplexModule.o": "330960ac9001d5a89ac99d034ac0666f8fda0f4f00a117aa78ff5d4630e8ec60",
    "Crypto.o": "8d42d3f0b0c35589e93a3c553455aa2564db708dc284d140e727ffc43575b560",
    "EventSource.o": "334c9b27eab4c0bab0fbc1b8e500165f9aef05e795a26a10f8bdf0ea489a309e",
    "Hub.o": "f788155460513e3474af9871f84bd3cec6597b1c4e390b810c42b5eb78ffc10e",
    "HuggingFace.o": "3d20d01d3c2b78666b582f921e54d9bb6b51cca84d6e545f3ea524897f5d3ed3",
    "InternalCollectionsUtilities.o": "92ef7c06fe96ae86adf69e20f0407f6e6e16855253a13a2f760efc9831ce2cb6",
    "Jinja.o": "74fda6c73a2d94b004d0710eee3c408b0a7ecdd866417994da3eeecaefe0dfa9",
    "MLX.o": "b4ff6db7be07e4e7714a644b43b16ed094f8b8999b999c61bcd38343ea696c2e",
    "MLXLLM.o": "660b7781266ed32d3fd20e9c510995c1a31450fd961673ca1cb5288c550b1474",
    "MLXLMCommon.o": "85ecaa0e1fcb26e5fa5263c09fca18d29560d1230b2ca23d706ec334043fd33d",
    "MLXNN.o": "00a13cbf02f6684cb1b659c388c8018c3b42f581b4b06b492b499e1bab45e823",
    "MLXOptimizers.o": "09c5c996f372d665bb227cf340609f3a42dc09286378d9599d49ea359333daee",
    "Numerics.o": "a93592e803de718bc497303224cc44635745b69e0cca30f301317d2652fb7b91",
    "OrderedCollections.o": "5209dc841bcaafb4227d24502304c4314cd2cffab4b09cc9b9a8f68af608ffa6",
    "OscillaCore.o": "8b7eb60995783a5ccab8eb1c256620840b16f05151b23e1763aaa95001ae84ae",
    "OscillaEngine.o": "c54a0966f6bc1d2076eafce9d4fd27b1312e64321cfe07cbf58df1d5b86b00bd",
    "OscillaKernels.o": "628727d61527fa5d4558d49d4b9cd0bd3584acfdfad3a7d7e4a567415eb2794a",
    "RealModule.o": "86adcdd8f7e8110fbd14e3582e184d9a3e0d09e8dbfb04356d82d42428cb6a53",
    "Tokenizers.o": "4db8e93373570227fa503d4ebe72bfd607f129fc9a9294129c9cdd967fb70935",
    "_NumericsShims.o": "8669d9c8feffea0fda1138421db4a638eff1e6ecdad80b2192caee7ebc7fea8a",
    "yyjson.o": "8445c05b65963e5af81cd7b748bebf8b4d850e1ee454b8a992ede966aab38836"
}
METHODS = ["resident", "adjacent"]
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
    """Share only complete historical slabs. Both halves retain their own causal limits."""
    prefix = '    static let resident = ###"""\n'
    check(header.count(prefix)==1 and header.endswith('\n"""###\n}\n'), "Unexpected header")
    text = "enum M5AdjacentSource {\n" + header[header.index(prefix):]
    text = change(text, '#line 1 "M5AttentionNext.metal"', '#line 1 "M5Adjacent.metal"')
    text = change(text, "void oscilla_q_resident(", "void oscilla_q_adjacent(")
    text = change(text, "uint3 tid, uint simd_group_id) {", """uint3 pairPos, uint sg, uint laneInGroup,
    threadgroup vec<T, 8>* slab) {
  const uint3 tid = uint3(2u * pairPos.x + (sg >> 2u), pairPos.y, 0u);
  const uint simd_group_id = sg & 3u;""")
    begin = text.index("  const int visible = min(kb_lim, min(kb_min_causal, NK_aligned));")
    first, edge = text.index(FIRST), text.index(EDGE)
    end = text.index("  // Normalize output", edge)
    same = text[first:edge]
    # Each of 256 lanes writes 16 BF16 K and 16 BF16 V elements. Source
    # row pitch is 1024. The shared slabs are [32,128] each. No tail reads.
    copy = """  static_assert(BQ == 64 && BK == 32 && TD == 8 && TV == 8 && TK == 2, "adjacent geometry");
  const int sharedEnd = qL_off / BK;
  const uint lane = sg * 32u + laneInGroup;
  const uint rowInSlab = lane / 8u, segment = lane % 8u;
  const threadgroup T* sharedK = (const threadgroup T*)slab;
  const threadgroup T* sharedV = sharedK + 4096;
  for (int kb = kb_start; kb < sharedEnd; ++kb) {
    const device T* K = denseK + kb * BK * 1024 + head * BD;
    const device T* V = denseV + kb * BK * 1024 + head * BV;
    STEEL_PRAGMA_UNROLL
    for (uint j = 0; j < 2; ++j) {
      const uint src = rowInSlab * 128u + segment * 2u + j;
      const uint dst = rowInSlab * 16u + segment * 2u + j;
      slab[dst] = ((const device vec<T, 8>*)K)[src];
      slab[512u + dst] = ((const device vec<T, 8>*)V)[src];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
    check(same.endswith("\n  }\n"), "Unexpected complete loop")
    same = same[same.index("    // Do S ="):-4]
    for role in "KV":
        same = change(same, f"{role}_load_off = ik * kU * 1024", f"{role}_load_off = ik * kU * 128")
        same = change(same, f"{role}tile.load({role} + {role}_load_off, 1024);",
                      f"{role}tile.template load<T, 128, 1>(shared{role} + {role}_load_off);")
    shared = copy + same + "    threadgroup_barrier(mem_flags::mem_threadgroup);\n  }\n"

    # In the suffix the causal/length checks evaluate false on complete
    # visible slabs. Later slabs use the same dense loads and per-half mask.
    # Everyone visits the original midpoint rendezvous on every iteration.
    tail = change(text[edge:end], EDGE, """  const int pairLimit = min(NK, (qL_off + (int(pairPos.x) + 1) * 2 * BQ + BK - 1) / BK);
  for (int kb = sharedEnd; kb < pairLimit; ++kb) {
    const bool liveTile = kb < kb_lim;""")
    cutoff = tail.index("    // Do O = P @ V")
    rendezvous = tail.index("            threadgroup_barrier(")
    qk = tail[tail.index("    Stile.clear();"):cutoff]
    pv = tail[tail.index("        STEEL_PRAGMA_UNROLL", rendezvous):tail.rindex("      }\n    }\n\n  }\n")]
    check("threadgroup_barrier" not in qk+pv and qk.count("NAXFrag_t::mma(")==1
          and pv.count("NAXFrag_t::mma(")==1 and pv.endswith("        }\n"), "Unsafe barrier split")
    for body, spaces in [(qk,"    "), (pv,"        ")]:
        tail = change(tail, body, spaces+"if (liveTile) {\n"+indent(body,"  ")+spaces+"}\n")
    check(shared.count("threadgroup_barrier(mem_flags::mem_threadgroup)")==2
          and tail.count("threadgroup_barrier(")==shared.count("threadgroup_barrier(mem_flags::mem_none)")==1
          and "visible" not in shared+tail, "Unexpected barriers")
    return text[:begin]+shared+tail+text[end:]


def bridge(text):
    # The control remains untouched. Use exactly its named converter.
    kernel = text[text.index("    private static let resident ="):text.index("    // Use the six")]
    kernel = change(kernel, '"oscilla_m5_q_resident"', '"oscilla_m5_q_adjacent"')
    kernel = change(kernel, "M5AttentionNextSource.resident", "M5AdjacentSource.resident")
    kernel = change(kernel, "oscilla_q_resident<bfloat16_t>(", """threadgroup vec<bfloat16_t, 8> slab[1024];
            oscilla_q_adjacent<bfloat16_t>(""")
    kernel = change(kernel, "simdgroup_index_in_threadgroup);",
                    "simdgroup_index_in_threadgroup, thread_index_in_simdgroup, slab);")
    run = text[text.index("    static func run("):text.index("        return MLXFast.scaledDotProductAttention(")]
    run = change(run, "let dense = convert(", """supported, mode == "resident", legal(q.dim(2), start),
              let dense = M5AttentionNext.convert(""")
    run = change(run, "grid: (((m + 63) / 64) * 32, 160, 1), threadGroup: (32, 4, 1)",
                 "grid: (16 * 32, 40 * 8, 1), threadGroup: (32, 8, 1)")
    return """import Metal
import MLX

enum M5Adjacent {
    private static let supported: Bool = {
        guard M5AttentionNext.modes.contains("resident"),
              let device = MTLCreateSystemDefaultDevice(),
              device.maxThreadgroupMemoryLength >= 16 * 1024,
              device.maxThreadsPerThreadgroup.width >= 256,
              device.maxThreadsPerThreadgroup.height >= 8 else { return false }
        return true
    }()

    private static func legal(_ m: Int, _ start: Int) -> Bool {
        let n = m == 2048 || m == 2047 ? 8192 : 32704
        let width = n == 8192 ? 2048 : 2044
        return start > 0 && start < n - 1 && start % width == 0 && m == min(width, n - 1 - start)
    }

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
    text = change(text, anchor, """            if method == "adjacent" {
                let result = n == 32704
                    ? M5Adjacent.selected(n, q, state, k, v, start, scale)
                    : M5Adjacent.run("resident", q, state, k, v, start, scale)
                guard let y = result else { throw AttentionFailure("Unexpected adjacent fallback") }
                return y
            }
""" + anchor)
    text = change(text, 'for name in M5AttentionNext.modes where name != "resident" {',
                  'for name in ["resident"] {')
    guard = text[text.index('        guard M5AttentionNext.run("unknown"'):text.index("        let ref =")]
    check(guard.count('run("vector"')==5, "Unexpected fallback suite")
    baseline = guard.replace('run("vector"', 'run("resident"')
    text = change(text, guard, baseline+baseline.replace("M5AttentionNext.", "M5Adjacent."))
    text = change(text, "        var warmDiff = ", """        guard M5Adjacent.selected(n, q, state, k, v, start + 1, scale) == nil
        else { throw AttentionFailure("Off-schedule history") }
        var fallbackWords = 0
        if n == 8192 {
            guard M5Adjacent.selected(n, q, state, k, v, start, scale) == nil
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
    data["M5AdjacentSource.swift"] = source(data[HEADER].decode()).encode()
    data["M5Adjacent.swift"] = bridge(data[BRIDGE].decode()).encode()
    identity = digest(encode({k:digest(v) for k,v in data.items()}))
    data[BENCH] = bench((SRC/BENCH).read_text(), identity).encode()
    build = runpy.run_path(str(SRC/"m5_next_barrier.py"))["BUILD"]
    build = change(build, "bin=barriernext", """bin=adjacentprobe
test ! -L "$bin" || exit 1
test ! -e "$bin/bench" && test ! -L "$bin/bench" || exit 1
test "$OS_CORE_QUEUE" = 1 && test "$OS_LOCAL_M5_QUEUE" = 1 || exit 1""")
    build = change(build, '"$bin/M5AttentionNextBench.swift"',
                   '"$bin/M5AdjacentSource.swift" "$bin/M5Adjacent.swift" "$bin/M5AttentionNextBench.swift"')
    build = change(build, '    ln -sfn "../$b" "$bin/$(basename "$b")"', '''    dest="$bin/$(basename "$b")"
    test ! -e "$dest" && test ! -L "$dest" || exit 1
    ln -s "../$b" "$dest"''')
    # Keep temporary and module outputs under the unique probe directory.
    hashes = {PROBE+"/"+k:digest(v) for k,v in data.items()}
    hashes.update({"lib/"+k:v for k,v in OBJECTS.items()})
    verify = "\n".join(v+"  "+k for k,v in sorted(hashes.items()))
    build = change(build, "for b in ../qwen/", """test "$(printf '%s\\n' lib/*.o | wc -l)" -eq 22
/usr/bin/shasum -a 256 -c <<'CHECK'
""" + verify + """
CHECK
mkdir "$bin/tmp" "$bin/modules"
export TMPDIR="$PWD/$bin/tmp"
export CLANG_MODULE_CACHE_PATH="$PWD/$bin/modules"
for b in ../qwen/""")
    build = change(build, "swiftc -O", 'swiftc -module-cache-path "$PWD/$bin/modules" -O')
    data["build.sh"] = build.encode()
    meta = dict(schema=1, parent="m5attnl", parent_inputs=BASE, scripts=SCRIPTS,
                generator=digest(read(Path(__file__))), source=identity,
                methods=METHODS, rounds=ROUNDS, object_set=digest(encode(OBJECTS)),
                group=[32,8,1], tiles=2, shared_bytes=16384,
                shared_blocks="floor(start/32)", suffix="uniform pair limit and per-tile mask",
                staged={k:digest(v) for k,v in data.items()})
    data["manifest.json"] = encode(meta)
    return data
