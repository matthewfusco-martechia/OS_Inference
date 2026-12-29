"""Generate a disposable correctness-only MLXFast experiment from reviewed source."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
REVIEW = HERE.parents[1] / "Review"
REG = "Research/RegisteredSources/"
OLD = "Research/ProjectStaggeredAttention/"
SCHEDULE = "Research/ProjectRequestSchedule/schedule.py"
BENCH = "scripts/first_read/M5AttentionNextBench.swift"
BRIDGE, SOURCE = "M5AttentionNext.swift", "M5AttentionNextSource.swift"
PINS = {
    REG+BRIDGE: "448110f13d96adc574afba2fd96dda55f20c9c44b70b91c17af007d4b78f29dd",
    REG+SOURCE: "7f15d58f1b7c5bd3102eec0241b3c75833956e56d8e2787415ee6851f2a2e040",
    SCHEDULE: "3611879e59aa7dd5d807ebfabac809aa49a27714d2d7ad88be98450585f2ad8a",
    BENCH: "8b195731cd16105ad11fe36719306ac0155d6cd270322bb90ed3f090fe2699cf",
    OLD+"sources.py": "4fabca92186c4dfa3f85a61ddc235a3ab1eb5d9ccc931058e58b7e46a12aea0d",
    OLD+"Trace.swift.in": "e543b3f97f95ec6fa8cb8769e9ce20e25571feb28b9df0c88d849270dcd653f6",
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(data):
    return sha256(data).hexdigest()


def read(name):
    path = REVIEW/name
    require(path.resolve() == path and path.is_file(), "source path")
    data = path.read_bytes()
    require(digest(data) == PINS[name], "source drift")
    return data


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def replace(text, old, new, count=1):
    require(text.count(old)==count, "anchor count")
    return text.replace(old, new)


def swap_layout(text):
    """Replace only the two layouts' pitch expressions. Reconstruct to prove scope."""
    split = '#line 1 "M5AttentionNext.metal"'
    require(text.count(split)==1, "header")
    prefix, body = text.split(split)
    suffix = body
    translations = []
    for role, width in (("K","BD"),("V","BV")):
        old = f"dense{role} + kb * BK * 1024 + head * {width}"
        new = f"dense{role} + (head * kL + kb * BK) * {width}"
        translations.append((old,new,2))
        translations.append((f"{role}_load_off = ik * kU * 1024",
                             f"{role}_load_off = ik * kU * {width}",2))
        translations.append((f"{role}tile.load({role} + {role}_load_off, 1024);",
                             f"{role}tile.load({role} + {role}_load_off, {width});",2))
        translations.append((f"{role} + {role}_load_off,\n                1024,",
                             f"{role} + {role}_load_off,\n                {width},",1))
    for a,b,n in translations:
        suffix = replace(suffix,a,b,n)
    require("1024" not in suffix and suffix.count("::mma(")==4 and
            suffix.count("threadgroup_barrier(")==3, "pitch or arithmetic")
    recovered = suffix
    for a,b,n in reversed(translations):
        recovered = replace(recovered,b,a,n)
    require(recovered==body, "changed non-address code")
    return prefix+split+suffix


def headers(original, instrument):
    start, end = '    static let resident = ###"""\n', '\n"""###\n}\n'
    require(original.count(start)==1 and original.endswith(end), "source boundary")
    full = original.split(start)[1][:-len(end)]
    head_major = swap_layout(full)
    live = replace(head_major, "void oscilla_q_resident(", "void osc_short_band(")
    live = replace(live, "uint3 tid, uint simd_group_id) {",
                   "uint3 tid, uint simd_group_id, uint baseTile) {")
    live = replace(live, "resultRows + (tid.x * BQ * 40 + tid.y) * BV;",
                   "resultRows + ((tid.x - baseTile) * BQ * 40 + tid.y) * BV;")
    require(live.count("baseTile")==2 and live.split("void osc_short_band(")[1].count("tid.x")==6,
            "offset scope")
    # Both audits use the original, unstaggered instrumentation. Preserve
    # phase tags, but invert the changed path's payload before readback.
    trace_a = instrument(full, False)
    trace_b = replace(instrument(head_major, False), " ^ 0u;", " ^ 0xffffffffu;", 20)
    require(trace_b.replace(" ^ 0xffffffffu;", " ^ 0u;")==swap_layout(trace_a), "audit scope")
    result = ["enum ShortSources {"]
    for name,body in (("band",live),("auditA",trace_a),("auditB",trace_b)):
        body = replace(body, '#line 1 "M5AttentionNext.metal"', f'#line 1 "Short_{name}.metal"')
        require('"""###' not in body and '\\###' not in body and '\0' not in body, "swift literal")
        result.append(f'    static let {name} = ###"""\n'+body+'\n"""###')
    return "\n".join(result+["}",""])


def audit(text):
    text = text[text.index("import Foundation"):]
    text = replace(text,"StaggerAudit","ShortAudit")
    text = replace(text,"M5StaggerSource","ShortSources",2)
    text = replace(text,"osc_q_phase_capture","osc_short_head_capture")
    text = replace(text,"osc_q_base_capture","osc_short_token_capture")
    text = replace(text,"        MLXFast.metalKernel(",'''        let length = candidate ? "tokenK_shape[2]" : "tokenK_shape[1]"
        let block = candidate ? "uint(headIn[2]) + uint(headIn[3])" : "uint(headIn[1])"
        return MLXFast.metalKernel(''')
    text = replace(text, "q_shape[2], tokenK_shape[1], scaleIn[0]", r"q_shape[2], \(length), scaleIn[0]")
    text = replace(text, "uint3(31u,", r"uint3(\(block),")
    text = replace(text, "_ state: [MLXArray], _ k: MLXArray,\n                        _ v: MLXArray, _ start: Int,",
                   "_ token: [MLXArray], _ dense: [MLXArray],\n                        _ start: Int, _ band: Int,")
    i, j = text.index("        let rows ="), text.index("            let out = kernel(")
    text = text[:i]+'''        let tile = band*8+7
        let rows = min(64,m-tile*64)
        let slabs = (start + tile*64 + rows + 31) / 32
        let full = (start + tile*64) / 32
        let head = [0,4,5,39][band]
        let count = (361 * slabs + 66) * 128
        guard (63...64).contains(rows), slabs == full+2, slabs <= 256 else { throw Failure() }
        let coord = MLXArray([Int32(head),Int32(tile),Int32(band*8),Int32(7)])
        func capture(_ kernel: MLXFast.MLXFastKernel, _ kv: [MLXArray]) -> [MLXArray] {
            let inputs = [q, kv[0], kv[1], MLXArray([scale]), coord]
'''+text[j:]
    text = replace(text, "capture(original)", "capture(original, token)")
    text = replace(text, "capture(changed)", "capture(changed, dense)")
    text = replace(text, "1984...", "(tile*64)..<(tile*64+rows)")
    text = replace(text, "let phase: UInt32 = (i / 32) % 2 == 0 ? 1 : 2","let phase: UInt32 = 0")
    text = replace(text, '"event":"trace",', '"event":"trace", "start":start, "band":band,')
    return replace(text, '"staggered_diff"', '"band_diff"')


def probe(template, reference):
    # Same seed, physical pitch, randomized affine4 planes, BF16 overwrite and word test.
    inputs = reference[reference.index("        let end ="):reference.index("        func output(")]
    diff = reference[reference.index("        func differences("):reference.index("        // Validate all dense")]
    require("start..<end" in inputs and "groupSize: 64, bits: 4" in inputs and
            ".uint16" in diff, "synthetic oracle")
    text = replace(template,"        // @SYNTHETIC",inputs.rstrip())
    return replace(text,"        // @DIFFERENCES",diff.rstrip())


def build(objects, staged):
    template = (HERE/"build.sh.in").read_text()
    require(len(objects)==22, "historical operator set")
    for key, files in (("@OBJECTS@", objects),("@SOURCES@",staged)):
        template = replace(template,key,"\n".join(h+"  "+k for k,h in sorted(files.items())))
    return template.encode()


def render():
    parents = {name:read(name) for name in PINS}
    old = runpy.run_path(str(REVIEW/OLD/"sources.py"))
    require(old["BASE"]=={k:PINS[REG+k] for k in (BRIDGE,SOURCE)}, "registered header identity")
    objects = old["OBJECTS"]
    data = {k:parents[REG+k] for k in (BRIDGE,SOURCE)}
    data["ShortSources.swift"] = headers(data[SOURCE].decode(),old["instrument"]).encode()
    data["ShortAudit.swift"] = audit(parents[OLD+"Trace.swift.in"].decode()).encode()
    body = probe((HERE/"Probe.swift.in").read_text(),parents[BENCH].decode())
    names = {k:digest(v) for k,v in data.items()}
    identity = digest(canonical({**names, "probe_template":digest(body.encode()), "parents":PINS}))
    data["Probe.swift"] = replace(body, "@IDENTITY@", identity).encode()
    names["Probe.swift"] = digest(data["Probe.swift"])
    data["build.sh"] = build(objects, names)
    names["build.sh"] = digest(data["build.sh"])
    meta = dict(schema=1, source=identity, sources=names, parents=PINS,
                generator=digest((HERE/"stage.py").read_bytes()), objects=digest(canonical(objects)),
                starts=[6144,2048,4096], bands=[3,0,1,2], head_by_band=[0,4,5,39],
                capacity=9728, q_tile=64, k_tile=32, group=[32,4,1], timing=False,
                control="MLX causal BF16 full shape", candidate="head-major 512-row bands")
    data["manifest.json"] = canonical(meta)
    return data


def stage(path):
    data = render()
    require(path.is_absolute() and path.resolve()==path and HERE.parents[1] not in path.parents,
            "fresh absolute disposable directory outside the checkout required")
    path.mkdir(mode=0o700)
    for name,raw in data.items():
        with (path/name).open("xb") as handle:
            handle.write(raw)
    return digest(data["manifest.json"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    print(stage(a.out) if a.out else digest(render()["manifest.json"]))
