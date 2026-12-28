"""Generate 32K-only M5 resident attention with contiguous dense K/V panels.

    python3 -I -B -S "$SRC/project_panel_stage.py"
    bash panelprobe/build.sh

Run the isolated full 18-shape audit before comparing engines. The panel
layout replaces the destination of the existing conversion, with no new
intermediate, changed cache row, padding or extra conversion dispatch.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
PINS = {
    "schedule_stage.py": "e5214960c3af109a000e9d1613897236b5ca6e253779b705ce17c9a2bf535bf4",
    "M5AttentionNextBench.swift": "8b195731cd16105ad11fe36719306ac0155d6cd270322bb90ed3f090fe2699cf",
    "m5_next_barrier.py": "872d58ed90c298047bfd6470eeb6b8310c751a3cb8beee06b8c1be1a96c2191a",
    "m5_next_verify.py": "8574f8774279ab12dc28b032f91751bdf0eff12d19d56204556de0fa9cba0331",
}
for key,pin in PINS.items():
    if sha256((HERE/key).read_bytes()).hexdigest() != pin:
        raise ValueError("Changed panel input "+key)
base = runpy.run_path(str(HERE/"schedule_stage.py"))
check, digest, encode = (base[k] for k in ("check","digest","encode"))
BRIDGE = "M5AttentionNext.swift"
HEADER = "M5AttentionNextSource.swift"
BENCH = "M5AttentionNextBench.swift"
PANEL = "M5PanelAttention.swift"
KERNEL = "M5PanelAttentionSource.swift"
BUILD = "m5panels"
MARK = BUILD+"-stage.json"
PROBE = "panelprobe"
INPUTS = {
    BRIDGE:"448110f13d96adc574afba2fd96dda55f20c9c44b70b91c17af007d4b78f29dd",
    HEADER:"7f15d58f1b7c5bd3102eec0241b3c75833956e56d8e2787415ee6851f2a2e040",
}
ROUNDS = [[0,1],[1,0],[1,0],[0,1],[1,0],[0,1],[0,1],[1,0]]


def change(text, old, new):
    check(text.count(old)==1, "Unexpected panel anchor "+old[:48])
    return text.replace(old,new)


def bridge(text):
    text = text.replace("M5AttentionNext", "M5PanelAttention")
    lo = text.index("            return [\"token\", \"vector\", \"resident\"]")
    hi = text.index("    // Decode two adjacent words",lo)
    text = text[:lo] + """            return ["resident"]
        }
        return []
    }()

""" + text[hi:]
    text = change(text, "uint past, uint capacity) {",
                  "uint past, uint capacity, uint limit, uint panelSegments) {")
    text = change(text, "          const uint dst = (row * 64u + x) * 2u;", """          // Index units here are 16 BF16 values. Each 32-token slab
          // occupies 2048 segments, with 256 per KV head. Use the
          // original token-major format for any short final slab.
          const uint base = (row & ~31u) * 64u + head * 256u;
          const uint withinPanel = panelSegments == 1u
              ? segment * 32u + (row & 31u)
              : (segment >> 1) * 64u + (row & 31u) * 2u + (segment & 1u);
          const uint dst = 2u * ((row >> 5) == (limit >> 5) ? row * 64u + x : base + withinPanel);""")
    for tensor,segments in (("K",1),("V",2)):
        text = change(text,"dense"+tensor+", x, row, past, capacity);",
                      "dense"+tensor+", x, row, past, capacity, uint(bounds[1]), "+str(segments)+"u);")
    text = change(text,'name: split ? "oscilla_kv16_split" : "oscilla_kv16_joint",',
                  'name: "oscilla_m5_kv_panels",')
    text = change(text, 'name: "oscilla_m5_q_resident"', 'name: "oscilla_m5_panel_resident"')
    text = change(text,"    private static let tile = makeConverter(true)\n","")
    a = text.index("        let kernel: MLXFast.MLXFastKernel")
    b = text.index("        let bounds = ",a)
    text = text[:a]+"        let kernel = vector, threads = 64\n"+text[b:]
    # Never route the internal physical view to ordinary SDPA.
    text = text[:text.index("        return MLXFast.scaledDotProductAttention(")] + "        return nil\n    }\n}\n"
    return text


def panel_loop(text, masked):
    # Workgroup and tile iteration remain unchanged. Only complete key
    # slabs use the new layout. The leading dimension of K is 16 and
    # that of V is 32. K's fragment pair advances along rows and V's
    # along columns. id advances by one for K and by two for V.
    for tensor,dim,pitch in (("K","BD",16),("V","BV",32)):
        orig = "head * "+dim+";"
        updated = "head * "+("(kb < NK_aligned ? BK : 1)" if masked else "BK")+" * "+dim+";"
        text = change(text,orig,updated)
        before = "ik * kU * 1024 + id * kU"
        offset = "ik * kU * "+str(pitch)+" + id * BK * kU"
        if masked:
            offset = "is_last_k ? "+before+" : "+offset
        key = "const int "+tensor+"_load_off = "
        text = change(text,key+before+";",key+offset+";")
        ptr = tensor+"tile.load("+tensor+" + "+tensor+"_load_off, "
        text = change(text,ptr+"1024);",ptr+str(pitch)+");")
    return text


def header(text):
    text = change(text,"enum M5AttentionNextSource","enum M5PanelAttentionSource")
    start = text.index("  for (int kb = kb_start; kb < visible; ++kb) {")
    edge = text.index("  for (int kb = visible; kb < kb_lim; ++kb) {",start)
    stop = text.index("  // Normalize output",edge)
    return (text[:start] + panel_loop(text[start:edge],False)
            + panel_loop(text[edge:stop],True) + text[stop:])


def route(text):
    # Only a fresh 32K resident-fused request can arm this path. A nil
    # history result follows the pinned single-append fallback.
    text = change(text, 'case "vector", "resident":\n            return M5AttentionNext.run(',
                  'case "resident":\n            return M5PanelAttention.run(')
    text = change(text, "guard paths.count == 2,", 'guard Self.request == "resident-fused", paths.count == 2,')
    text = change(text, "limit == 64, n == 8192 || n == 32704,", "limit == 64, n == 32704,")
    return change(text, r'\(historyTails) \(counts.fused)\n"', r'\(historyTails) \(counts.fused) panels\n"')


def bench(identity):
    text = (HERE/BENCH).read_text()
    text = change(text, '["mlx"] + M5AttentionNext.modes', '["resident", "panels"]')
    start = text.index("    static let rounds = ")
    text = (text[:start]+"    static let rounds = "+str(ROUNDS)+"\n\n"
            + text[text.index("    static func measure(",start):])
    text = change(text, "            guard let y = M5AttentionNext.run(", """            if method == "panels" {
                guard let y = M5PanelAttention.run("resident", q, state, k, v, start, scale)
                else { throw AttentionFailure("Panel fallback") }
                return y
            }
            guard let y = M5AttentionNext.run(""")
    start = text.index("        // Validate all dense")
    text = (text[:start]+(HERE/"project_panel_audit.swift").read_text()
            +text[text.index('        guard M5AttentionNext.run("unknown"',start):])
    text = change(text,'            "phase": phase,', f'''            "inverse_bf16_diff_count": inverseDiff, "inverse_values_each": end * 1024,
            "panel_sources": "{identity}", "fallback_checks": 12,
            "phase": phase,''')
    text = change(text,"methods.count == 4,",'''device == "Apple M5 Pro",
              M5AttentionNext.modes.contains("resident"), M5PanelAttention.modes == ["resident"],
              ProcessInfo.processInfo.environment["OS_LOCAL_M5_QUEUE"] == "1",
              ProcessInfo.processInfo.environment["OS_CORE_QUEUE"] == "1",''')
    return change(text, "(48 GiB) or M4 (24 GiB)", "(48 GiB) under the serial queue")


def generate(root):
    raw, probe = {}, None
    for suffix in ("","diag"):
        parent, script, files, _ = base["parents"](root,32704,suffix)
        pin = base["AUDIT"][32704] if suffix else base["controls"]()["32704"]["reference"]["binary"]
        check(parent=="m5attnl"+suffix and digest(root/parent/"oscilla")==pin, "Changed resident parent")
        check(all(sha256(files[k].encode()).hexdigest()==v for k,v in INPUTS.items()), "Changed attention")
        files[PANEL] = bridge(files[BRIDGE])
        files[KERNEL] = header(files[HEADER])
        files["M5Unified.swift"] = route(files["M5Unified.swift"])
        shared = {k:files[k] for k in (BRIDGE,HEADER,PANEL,KERNEL)}
        check(probe is None or probe==shared, "Audit and timing layers differ")
        probe = shared
        name = BUILD+suffix
        script = change(script, 'test "$bin" = "'+parent+'"', 'test "$bin" = "'+name+'"')
        script = change(script, "source"+parent+"/*.swift", "source"+name+"/*.swift")
        script = change(script, 'mkdir -p "$bin"', 'test ! -e "$bin" && test ! -L "$bin"\nmkdir "$bin"')
        raw["build"+name+".sh"] = script
        raw.update({"source"+name+"/"+k:v for k,v in files.items()})
    identity = sha256(encode({k:sha256(v.encode()).hexdigest() for k,v in probe.items()})).hexdigest()
    builder = runpy.run_path(str(HERE/"m5_next_barrier.py"))["BUILD"]
    builder = change(builder,"bin=barriernext",'bin=panelprobe\ntest ! -e "$bin/bench" && test ! -L "$bin/bench"')
    builder = change(builder,'"$bin/M5AttentionNextBench.swift"',
                     '"$bin/M5PanelAttention.swift" "$bin/M5PanelAttentionSource.swift" "$bin/M5AttentionNextBench.swift"')
    probe.update({BENCH:bench(identity),"build.sh":builder})
    raw.update({PROBE+"/"+k:v for k,v in probe.items()})
    data = {k:v.encode() for k,v in raw.items()}
    meta = dict(panel_sources=identity, sources={k:digest(HERE/k)
                for k in [*PINS, "project_panel_stage.py", "project_panel_audit.swift"]},
                staged={k:sha256(v).hexdigest() for k,v in data.items()})
    data[MARK] = encode(meta)
    return data


def stage(root, out):
    data = generate(root)
    for name in [BUILD, BUILD+"diag", *{k.split("/")[0] for k in data}]:
        check(not (out/name).exists() and not (out/name).is_symlink(), "Existing output "+name)
    for k,blob in data.items():
        path = out/k
        path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        with path.open("xb") as fp:
            fp.write(blob)
    return digest(out/MARK)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path.cwd())
    ap.add_argument("--output",type=Path,help="Separate scratch output for offline source review")
    args = ap.parse_args()
    print(stage(args.root.resolve(), (args.output or args.root).resolve()))
