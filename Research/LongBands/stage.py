"""Build no files. Compose only after trusted upstream replays and source identities."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
PREV = HERE.parent/"SerialBands"
BAND = "8d4ab0970682f0fa751aeb975e2df9ef51758e76ee65c86cdac08606d89f2382"
FROZEN = {
    "stage.py":"26d5f41e0e8cb756e20fa7c692b6fe967ad597e0b5d1b60dd166f1714bc57af1",
    "Chain.swift.in":"ef1cf0020a4e63e71adb8ffaa8c1022451bd16e38c8798079e9e4ea72e04091c",
    "check.py":"580f4f54131995616f4e1e904d55e40776f8e0daf0878ff33291052c3482a492",
}
for name,h in FROZEN.items():
    path = PREV/name
    if not path.is_file() or path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=h:
        raise ValueError("8K dependency changed")
S = runpy.run_path(str(PREV/"stage.py"))
digest,encode,need,read,swap,is_pin = (S[n] for n in ("digest","encode","need","read","swap","is_pin"))
REVIEW = S["REVIEW"]
PLAN = "docs/prefill/metal-core/holdout/plan.json"
PALETTE = "Research/ProjectPalette/probe.py"
HELPER = "scripts/first_read/m5_unified_fusion_source.py"
PINS = {
    PLAN:"0c31c576c31e2136f26ed516258a10a08a49a8d3bf1666d71d8f348e61187b82",
    PALETTE:"8ebb83a5e3e328beffa9fa475c4cf86c0ce6a38087aa29e1e4668e411a70acc4",
    HELPER:"113f546aac742acd5fad7705e7412cc144dff7d9124a24c7ee62f6c042de173f",
}
FUSED = "M5UnifiedFusionSource.swift"
EXT = {S["SOURCE"]:S["HEADER"],FUSED:"8f8e2ef7837d9520a2540598f55def929783859cdfe077a687c4c1ea9dfc5c29"}
CASES = [(c*2044,2043 if c==15 else 2044) for c in (15,*range(1,15))]


def change(text, edits):
    """Only named, singleton substitutions. Prove inverse before accepting."""
    saved = text
    for a,b in edits:
        text = swap(text,a,b)
    inverse = text
    for a,b in reversed(edits):
        inverse = swap(inverse,b,a)
    need(inverse==saved,"inverse")
    return text


def matrix(text, totals):
    widths = "m == 511 || m == 512"+(" || m == 2047 || m == 2048" if totals else "")
    target = "m == 507 || m == 508 || m == 512"+(" || m == 2043 || m == 2044" if totals else "")
    # Square O has *plain* nax64 order and uses the original loader.
    edits = [('mode == "naxlocal64" && ('+widths+')',
              'mode == (k == 5120 && n == 5120 ? "nax64" : "naxlocal64") && ('+target+')'),
             ('"osc_band_', '"osc_long_')]
    return change(text,edits)


ARG = "    device U* y,"
ACTIVE = "  NAXTile<bfloat16_t, 1, 2> active;"


def edits():
    policy, = [ast.literal_eval(n.value) for n in ast.parse(read(REVIEW/PALETTE,PINS[PALETTE])).body
               if isinstance(n,ast.Assign) and getattr(n.targets[0],"id","")=="AUDIT"]
    need("gateAudit.store_rows" in policy and "upAudit.store_rows" in policy,"FP32 observer")
    return [(ARG,ARG+"\n    device float* gateCheck, device float* upCheck,"),
            (ACTIVE,policy+ACTIVE)]


def fusion(full, capture):
    name = "LongCapture" if capture else "LongFusion"
    ms = "[512, 508, 507, 2044, 2043]" if capture else "[512, 508, 507]"
    text = change(full,[
        ("enum M5UnifiedFusion {","enum "+name+" {"),
        ("oscilla_m5_fused_gate_up_swiglu_64x32","osc_fused_"+name.lower()),
        ("[2048, 2047, 2044, 2043].contains",ms+".contains")])
    if not capture:
        return text
    # The private helper is deliberately absent in dry mode. Instantiate the
    # same two substitutions on preflight bytes and again on the Swift string.
    body = '    private static let capture: String = {\n        var h = M5UnifiedFusionSource.helper\n'
    for a,b in edits():
        need(a.isascii() and b.isascii() and "\\" not in b, "observer literal")
        body += ('        guard h.components(separatedBy: '+json.dumps(a)+').count == 2 else { return "" }\n'
                 '        h = h.replacingOccurrences(of: '+json.dumps(a)+', with: '+json.dumps(b)+')\n')
    body += '        return h\n    }()\n'
    return "import Foundation\n"+change(text,[
        ("    private static let kernel =",body+"\n    private static let kernel ="),
        ("guard supported,", "guard !capture.isEmpty, supported,"),
        ("M5PackedSource.vector + M5UnifiedFusionSource.helper", "M5PackedSource.vector + capture"),
        ('outputNames: ["activeRows"]','outputNames: ["activeRows","gateCheck","upCheck"]'),
        ("activations, activeRows, rhsTiles,", "activations, activeRows, gateCheck, upCheck, rhsTiles,"),
        (") -> MLXArray? {",") -> [MLXArray]? {"),
        ("outputShapes: [[1, m, n]], outputDTypes: [.bfloat16])[0]",
         "outputShapes: Array(repeating: [1,m,n], count: 3),\n"
         "                      outputDTypes: [.bfloat16,.float32,.float32])")])


def attention(src, instrument):
    begin, end = '    static let resident = ###"""\n','\n"""###\n}\n'
    need(src.count(begin)==1 and src.endswith(end),"resident boundary")
    orig = src.split(begin)[1][:-len(end)]
    # Preserve token-major K/V loads and absolute Q/K tile addressing. Only
    # the destination sees the band origin. No short head-major helper.
    band = change(orig,[
        ("void oscilla_q_resident(","void osc_long_band("),
        ("uint3 tid, uint simd_group_id) {","uint3 tid, uint simd_group_id, uint baseTile) {"),
        ("resultRows + (tid.x * BQ * 40 + tid.y) * BV;",
         "resultRows + ((tid.x - baseTile) * BQ * 40 + tid.y) * BV;")])
    body = band[band.index("METAL_FUNC void osc_long_band("):]
    need(band.count("baseTile")==body.count("baseTile")==2 and body.count("::mma(")==4
         and body.count("threadgroup_barrier(")==3 and
         all(body.count(f"dense{role} + kb * BK * 1024")==2 for role in "KV"),"resident scope")
    audit = instrument(orig,False)
    need(audit.count(" ^ 0u;")==20, "phase encoding")
    parts = ["enum LongSources {"]
    for label,body in (("band",band),("auditA",audit),("auditB",audit.replace(" ^ 0u;"," ^ 0xffffffffu;"))):
        body = swap(body,'#line 1 "M5AttentionNext.metal"',f'#line 1 "Long_{label}.metal"')
        need('"""###' not in body and "\\###" not in body and "\0" not in body,"literal")
        parts.append('    static let '+label+' = ###"""\n'+body+'\n"""###')
    return "\n".join(parts+["}",""]).encode()


def trace(text):
    text = text.replace("ShortSources.","LongSources.")
    for pad in (" "*28," "*24):
        pair = "\n"+pad+"let left = x[j], right = ~y[j]"
        text = swap(text,pair,pair+"\n"+pad+"if (left & 0xffff) != 0 { extraA += 1 }\n"
                    +pad+"if (right & 0xffff) != 0 { extraB += 1 }")
    return change(text,[
        ("enum ShortAudit","enum LongTrace"),
        ("var mismatch = 0,", "var extraA = 0, extraB = 0\n        var mismatch = 0,"),
        ('"event":"trace",','"event":"coordinate_trace", "extra":[extraA,extraB],'),
        ('candidate ? "tokenK_shape[2]" : "tokenK_shape[1]"','"tokenK_shape[1]"'),
        ("osc_short_head_capture","osc_long_offset_capture"),
        ("osc_short_token_capture","osc_long_direct_capture"),
        ("[0,4,5,39][band]","(7 * (start / 2044)) % 40"),
        ("(63...64).contains(rows), slabs == full+2, slabs <= 256",
         "band == 3, (59...60).contains(rows), (2...3).contains(slabs-full), slabs <= 1022")]).encode()


def section(t,a,b,body):
    need(t.count(a)==t.count(b)==1 and t.index(a)<t.index(b),"block anchor")
    return t[:t.index(a)]+body+t[t.index(b):]


def host(text,prior_id):
    first,rest = (HERE/"Long.swift.in").read_text().split("    // @TOTALS\n")
    totals,cache = rest.split("    // @CACHE\n")
    text = section(text,"        let gate = project(1,post)","        let values = [context",first)
    text = section(text,"    // Distinct diagnostic evaluations.","    private static func measure",totals)
    text = section(text,"        let expanded = [dense","        let hidden = random",cache)
    text = text.replace("ShortBand","LongBand").replace("ShortProbe","LongProbe")
    for a,b in [
        ("osc_exact_short_band_v1","osc_exact_long_band_v1"),
        ("osc_short_band<","osc_long_band<"),
        ("ShortSources.band","LongSources.band"),
        ("keyDense_shape[2]","keyDense_shape[1]"),
        ("// Tails are 511 rows.", "// Tails are 507 or 508 rows."),
        ("[2048, 4096, 6144].contains(start)", "start % 2044 == 0, (1...15).contains(start / 2044)"),
        ("min(2048, 8191 - start)","min(2044, 32703 - start)"),
        ("[1,8,start+m,128]","[1,start+m,8,128]"),
        ("[(start+m)*128,128,1]","[1024,128,1]"),
        ("let n = 8192, m = min(2048, 8191-start)","let n = 32704, m = min(2044, 32703-start)"),
        ("(split ? [511,512] : [2047,2048])", "(split ? [507,508,512] : [2043,2044])"),
        ("            let p = w[role]",'            let p = w[role]\n            let mode = role == 0 ? "nax64" : "naxlocal64"'),
        ('BandPacked.run("naxlocal64",', 'BandPacked.run(mode,'),
        ('M5Packed.run("naxlocal64",','M5Packed.run(mode,'),
        ("LongBand.run(q, expanded,", "LongBand.run(q, token,"),
        ("across the three shapes.","across the fifteen shapes."),
        ("static let sources = [0,3,3,6], products", "static let products"),
        ("OS_SERIAL_BAND_GATE","OS_LONG_BAND_GATE"),
        ("[6144,2048,4096]",str([start for start,m in CASES])),
        (prior_id,"@SOURCE@")]:
        text = swap(text,a,b)
    need("Short" not in text and "511 rows" not in text and text.count("M5AttentionNext.convert(")==1,
         "crossed short/long")
    return text


def render():
    old = S["render"]()
    need(digest(old["manifest.json"])==BAND,"serial 8K drift")
    previous = json.loads(old["manifest.json"])
    base = runpy.run_path(str(S["SHORT"]/"stage.py"))
    first = base["render"]()
    need(digest(first["manifest.json"])==S["PARENT"],"attention drift")
    inputs = {k:read(REVIEW/k,v) for k,v in PINS.items()}
    registry = json.loads(inputs[PLAN])
    need(registry["settings"]=={"32704":"resident-fused"},"route")
    selected = {k.split("/")[1]:v for k,v in registry["hashes"].items() if k.startswith("sourcem5attnl/")}
    need(len(selected)==15 and all(selected[k]==v for k,v in EXT.items()),"unverified private inputs")
    unified = read(REVIEW/S["SCRIPT"]/"M5Unified.swift",S["PINS"][S["SCRIPT"]+"M5Unified.swift"])
    need(b'let long = "naxlocal64,naxlocal64,naxlocal64,naxlocal64,nax64,naxlocal64,naxlocal64"'
         in unified,"projection order")
    files = {k:old[k] for k in ("M5Packed.swift","M5AttentionNext.swift","M5AttentionNextSource.swift")}
    for name in ("M5UnifiedPair.swift","M5UnifiedFusion.swift"):
        files[name] = read(REVIEW/S["SCRIPT"]/name,selected[name])
    need(all(selected[k]==digest(v) for k,v in files.items()),"full-width controls")
    for k in ("BandPacked.swift","BandTotals.swift"):
        files[k] = matrix(old[k].decode(),k=="BandTotals.swift").encode()
    for k in ("LongFusion.swift","LongCapture.swift"):
        files[k] = fusion(files["M5UnifiedFusion.swift"].decode(),k=="LongCapture.swift").encode()
    trace_src = read(REVIEW/base["OLD"]/"sources.py",base["PINS"][base["OLD"]+"sources.py"])
    need(trace_src and b"def instrument(" in trace_src,"audit generator")
    tool = runpy.run_path(str(REVIEW/base["OLD"]/"sources.py"))
    files["LongSources.swift"] = attention(files["M5AttentionNextSource.swift"].decode(),tool["instrument"])
    files["LongTrace.swift"] = trace(first["ShortAudit.swift"].decode())
    probe = host(old["Probe.swift"].decode(),previous["source"])
    hashes = {**EXT,**{k:digest(v) for k,v in files.items()}}
    identity = digest(encode(dict(control=selected,headers=hashes,host=digest(probe.encode()))))
    files["Probe.swift"] = swap(probe,"@SOURCE@",identity).encode()
    hashes["Probe.swift"] = digest(files["Probe.swift"])
    # Reuse the validated entries of the existing build template verbatim.
    build = base["build"](tool["OBJECTS"],hashes).decode()
    files["build.sh"] = swap(build,
        "M5AttentionNextSource.swift M5AttentionNext.swift ShortSources.swift ShortAudit.swift Probe.swift",
        " ".join(sorted(hashes))).encode()
    hashes["build.sh"] = digest(files["build.sh"])
    files["manifest.json"] = encode(dict(
        schema=1,parent=BAND,short=S["PARENT"],source=identity,sources=hashes,pins=PINS,
        origin="original-pbench",external={S["ORIGIN"]+k:v for k,v in EXT.items()},
        local={name:digest((HERE/name).read_bytes()) for name in ("stage.py","Long.swift.in","check.py")},
        objects=previous["objects"],kit=S["KIT"],cases=CASES,capacity=33792,bands=[0,1,2,3],
        modes=["nax64","fused","naxlocal64"],control="m5attnl",kv="affine4-g64-liveBF16",
        bf16_boundary_indices=[0,1,2,3,6,7,8],bf16_auxiliary_indices=[4,5],
        timing=False,reader_allowed=False))
    return files


def headers(raw):
    """Check both externally supplied files and the actual capture anchors before handing off."""
    need(type(raw) is dict and raw.keys()==EXT.keys() and all(
        type(raw[k]) is bytes and digest(raw[k])==h for k,h in EXT.items()),"private headers")
    read(REVIEW/HELPER,PINS[HELPER])
    template = runpy.run_path(str(REVIEW/HELPER))
    need(template["PIN"]==EXT[S["SOURCE"]],"packed pin")
    extra = template["helper"](raw[S["SOURCE"]].decode())
    original = raw[FUSED].decode()
    need(original.count(extra)==1 and original.count("static let helper =")==1
         and extra.count(template["EPILOGUE"])==1, "different generated fusion")
    changed = change(extra,edits())
    need(changed.index("if (rows <= 0)") < changed.index("gateAudit.store_rows")
         < changed.index(ACTIVE) and changed.count("BaseNAXFrag::mma(")==1, "capture scope")
    return dict(raw)


def approve_band(pin,terminal,rc,verify_band,short_pin,short_terminal):
    need(is_pin(pin) and is_pin(terminal) and len({pin,terminal,short_pin,short_terminal})==4
         and type(rc) is int and rc==0 and callable(verify_band),"8K prerequisite")
    r = verify_band(pin,terminal,rc)
    fixed = dict(plan=pin,terminal=terminal,outer_code=0,short_plan=short_pin,
                 short_terminal=short_terminal,verified=True,spent=True,phase="checked",
                 exit_code=0,status=0,interrupt=False,reason=None,timing=False,reader_allowed=False)
    need(type(r) is dict and not r.get("failures")
         and all(k in r and encode(r[k])==encode(v) for k,v in fixed.items())
         and type(r.get("sampled_peak")) is int and 0<r["sampled_peak"]<12<<30
         and type(r.get("samples")) is int and r["samples"]>0 and is_pin(r.get("events_sha256")),
         "unverified 8K slot")
    need(type(r.get("numerical")) is dict,"8K replay")
    extra = r["numerical"].get("fp32_extra")
    need(type(extra) is list and len(extra)==4 and all(type(x) is int and 12<=x<=6143*n
          for x,n in zip(extra,S["FP"])),"8K FP32 tripwire")
    n = dict(decision="synthetic_chain_match",stage=BAND,sha256=r["events_sha256"],failures=[],
             checked_events=39,expected_events=39,bf16=509524992,fp32=276779008,fp32_extra=extra,
             child=0,outer=0,timing=False,reader_allowed=False)
    need(encode(r.get("numerical"))==encode(n),"8K result")


def compose(stage_pin,short,band,verify_short,verify_band,read_pbench):
    """Trusted owner passes (plan, terminal, outer exit) and offline replay for each slot."""
    files = render()
    need(stage_pin==digest(files["manifest.json"]),"long registration")
    need(type(short) is tuple and type(band) is tuple and len(short)==len(band)==3,"upstream")
    S["approved"](*short,verify_short)
    approve_band(*band,verify_band,*short[:2])
    files.update(headers({k:read_pbench(S["ORIGIN"]+k) for k in EXT}))
    need({k:digest(v) for k,v in files.items() if k!="manifest.json"}==
         json.loads(files["manifest.json"])["sources"],"long composition")
    return files


if __name__=="__main__":
    print(digest(render()["manifest.json"]))
