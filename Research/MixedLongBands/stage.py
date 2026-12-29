"""One 32K synthetic fused grid and its compact numerical witness. Source only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SERIAL = "Research/LongBands"
MIXED = "Research/MixedBands"
PUBLIC = "12f13817aec6471836cc9a5ebbc8986b90684e4f633239bff7bca9a2b0179e59"
PRIVATE = "d8dbe542ee351d9c565b510bffb6061111796e2abd5a7dd36b181fac96df957d"
PARENT = "8fe81663fdcbe118800d0c83ed5810706bbc1ec9ce76efb29ea1eabf68b418a0"
PINS = {
    "stage.py":"44634caa9d0e065dfe76b79fc905a36b5b35f2357819d0c4dbb7f5b23dd38d28",
    "check.py":"9767122b1f6a330d15c21facedb94cbbc39ebb47b0f944185514f1e08a7411ff",
    "Exchange.swift.in":"ebc7070fcffede1f93894d4c948d0638cecc4a616e75dccfa75a97133bf26506",
    "Body.metal.in":"2449b7a0cc7a7a513fe19c5d6ffba7d4d6459bdc1bd844ad459b71ba5854e60d",
    "Schedule.swift.in":"8ccede79a35466eb0381fe40f295034a549b5e24fb628a5fff8898f2ebdce3cf",
}
LOCAL = ("stage.py","check.py","Exchange.swift.in","Poison.metal.in")


def need(ok,label):
    if not ok:
        raise ValueError(label)


def digest(data):
    return sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def swap(text,old,new):
    need(text.count(old)==1,"anchor "+old[:32])
    return text.replace(old,new)


def section(text,a,b):
    i = text.index(a)
    return text[i:text.index(b,i)]


def reviewed(root):
    for name,pin in PINS.items():
        f=root/MIXED/name
        need(f.is_file() and f.resolve()==f and digest(f.read_bytes())==pin,"mixed predecessor")
    m = runpy.run_path(str(root/MIXED/"stage.py"))
    small = m["render"](root)
    need(digest(small["manifest.json"])==PARENT,"mixed stage")
    # The verified GridContract generator also checks the public LongBands dependencies.
    g = runpy.run_path(str(root/m["GRID"]))
    old = g["source"](root)
    t = runpy.run_path(str(root/SERIAL/"stage.py"))
    long = t["render"]()
    meta = json.loads(long["manifest.json"])
    need(digest(long["manifest.json"])==PUBLIC==g["STAGES"][32704] and
         meta["parent"]==m["PUBLIC"] and meta["capacity"]==33792 and
         meta["modes"]==["nax64","fused","naxlocal64"],"long serial")
    hashes = {}
    for w in g["waves"](32704):
        b=w.baseTile
        seq=old["jobs"](32704,w.past//2044,b-8,b,b+8)
        code,counts=g["prove"](w,g["owners"](w),seq)
        need(counts[2:]==[0,0,512*17408],"paired extent")
        hashes.setdefault(w.past,[]).append(code)
    need(list(hashes)==[c[0] for c in t["CASES"]] and all(len(v)==3 for v in hashes.values()),
         "wave order")
    owner=g["read"](root/"Research/GridContract/GridOwner.h",g["HEADER"]).decode()
    return m,t,long,meta,hashes,owner


def attention(m,old):
    # Reuse the scoped NAX preamble transformation only. Preserve the entire
    # token-major long body, absolute Q coordinates and its rebased store.
    marker = '#line 1 "Long_band.metal"'
    other = '#line 1 "Short_band.metal"'
    source = old["LongSources.swift"].decode()
    scoped = m["attention"](swap(source,marker,other))
    scoped = swap(scoped,other,marker).replace("osc_adj8","osc_adj32")
    helper = marker+source.split(marker)[1].split('\n"""###')[0]
    need(scoped.count(helper)==1 and "osc_short_band" not in scoped and
         all(helper.count("dense"+x+" + kb * BK * 1024")==2 for x in "KV"),"resident helper")
    return scoped


def call(text):
    start = text.index("m5_gate_up_swiglu<bfloat16_t,")
    return text[start:text.index(");",start)+2]


def body(m,old,observe):
    # Both grids take the same group-uniform branch and consume the same
    # rebased row and swizzled N coordinates. Only the observer writes extras.
    src = (m["HERE"]/"Body.metal.in").read_text()
    start = src[:src.index("    // Poison")]
    before = section(src,"    // Poison","    osc_adj8::")
    attn = section(src,"    osc_adj8::","} else if")
    tags = src[src.rindex("threadgroup_barrier("):]
    pre = start.replace("keyDense_shape[2]","keyDense_shape[1]")
    pre = swap(pre,"8192u","32704u")
    attn = swap(attn,"osc_adj8::osc_short_band","osc_adj32::osc_long_band")
    attn = swap(attn,"keyDense_shape[2]","keyDense_shape[1]")
    original = call(old["LongFusion.swift"].decode())
    captured = call(old["LongCapture.swift"].decode())
    need(swap(captured,"activeRows, gateCheck, upCheck, rhsTiles","activeRows, rhsTiles")==original
         and "gateCodes_shape[0]" in original and "activations_shape[2], block," in original,
         "fused signature")
    branch = "} else if (job.role == 4u) {\n"
    if observe:
        code = pre+before+attn+branch+(HERE/"Poison.metal.in").read_text()+"\n    "+captured+"\n}\n"
        code += swap(tags,"@MASK@","0x32000000u")
        need(code.count("threadgroup_barrier(")==3 and code.count("tag[")==7,"observer")
    else:
        pre = swap(pre,"const float sentinel = as_type<float>(0x7f800000u);\n","")
        code = pre+attn+branch+"    "+original+"\n}\n"
        need(all(k not in code for k in ("Check","sentinel","owners","threadgroup_barrier",
                                         "mem_device","-13.0f")),"compact scope")
    need(code.count("threadgroup bfloat16_t rhsTiles[2 * 64 * 72];")==1 and
         code.count("keyDense_shape[1]")==3 and code.count("threadgroup_position_in_grid")==1
         and "uint3(job.tileX, job.tileY, 0u)" in code and code.count("osc_grid_owner(")==1
         and "return;" not in code and "@" not in code,"mixed body")
    return code


def shader(m,old,owner,hashes):
    table = ",\n".join("        "+str(k)+":"+json.dumps(v) for k,v in hashes.items())
    lines = ["enum AdjacentSource {","    static let hashes: [Int:[String]] = [",table,"    ]"]
    for name,text in (("header",attention(m,old)+"\n"+owner),
                      ("observed",body(m,old,True)),("plain",body(m,old,False))):
        need('"""###' not in text and "\\###" not in text and "\0" not in text,"Swift literal")
        lines.append('    static let '+name+' = ###"""\n'+text+'\n"""###')
    return "\n".join(lines+["}",""]).encode()


def exchange(m,old):
    a = (m["HERE"]/"Exchange.swift.in").read_text()
    common = section(a,"    // Only synthetic,","    private static func dispatch")
    capture = section(old["LongCapture.swift"].decode(),"    private static let capture:",
                      "    private static let kernel")
    need("gateAudit.store_rows" in capture and "upAudit.store_rows" in capture,"observer")
    return capture+swap((HERE/"Exchange.swift.in").read_text(),"    // @COMMON",
                        swap(common,"ShortBand.eligible","LongBand.eligible"))


def advance(text):
    # Preserve the original chain for both controls. The M grid returns
    # the true paired activation directly to the down projection.
    chain = section(text,"    private static func chain(","    private static func product(")
    mixed = swap(chain,"func chain(","func advance(")
    mixed = swap(mixed,"_ split: Bool) throws -> [MLXArray] {",
                 "_ issue: (MLXArray) throws -> MLXArray) throws -> [MLXArray] {\n        let split = true")
    mixed = swap(mixed,section(mixed,"        let g = product","        let down = project"),
                 "        let active = try issue(post)\n"
                 "        guard active.shape == [1,m,17408], active.dtype == .bfloat16\n"
                 '        else { throw AttentionFailure("fusion") }\n')
    need(mixed.index("try issue(post)") < mixed.index("project(3,active)") <
         mixed.index("eval(out)") < mixed.index("project(1,post)") and
         "LongFusion.run(" not in mixed and "M5UnifiedFusion.run(" not in mixed,"live activation")
    before = section(text,"    private static func beforeCast(","    // Only this fixture")
    tail = before[before.index("        let o = BandTotals.run"):]
    direct = ("    private static func liveTotals(_ values: [MLXArray], _ w: [Pack],\n"
              "                                   _ pair: [MLXArray]) throws -> [MLXArray] {\n"+
              swap(tail,"[o,audit[1],audit[2],d]","[o,pair[0],pair[1],d]"))
    need("LongCapture" not in direct and "BandTotals.run(\"nax64\"" in direct and
         "BandTotals.run(\"naxlocal64\"" in direct,"total origin")
    return chain,mixed+direct


def schedule(m):
    text = (m["HERE"]/"Schedule.swift.in").read_text()
    text = swap(text,"exchange(q,expanded,post","exchange(q,token,post")
    text = swap(text,"return (live[1],live[2])","return live[1]")
    text = swap(text,"final 511/512-row band","final 507/508-row band")
    text = text[:text.index("                var fp = try beforeCast")]+'''                let fp: [MLXArray]
                if band < 3 {
                    guard pairFP.count == 2 else { throw AttentionFailure("absent totals") }
                    fp = try liveTotals(part,weights,pairFP)
                } else {
                    fp = try beforeCast(part,weights)
                }
'''
    return text


def host(m,old,parent):
    text = old["Probe.swift"].decode()
    chain,more = advance(text)
    for a,b in [
        ("import Foundation\n","import Foundation\nimport CryptoKit\n"),
        (chain,chain+more+exchange(m,old)+"\n"),
        ("        var pieces: [MLXArray] = []",
         "        var pending: (start: Int, band: Int, value: MLXArray)? = nil\n"
         "        var serialPieces: [MLXArray] = []\n        var pieces: [MLXArray] = []"),
        ("                let part = try chain(y,hidden[0...,span,0...],norm,weights,true)\n"
         "                let fp = try beforeCast(part,weights)\n",schedule(m)),
        ('"diff16":diff16,"diff32":diff32,"casts":store,',
         '"diff16":diff16,"diff32":diff32,"casts":store,\n'
         '                          "serial16":serial16,"serial32":serial32,"serial_casts":serialCasts,'),
        ("        let joined = concatenated(pieces,axis:1)",
         '        guard pending == nil, pieces.count == 4, serialPieces.count == 4\n'
         '        else { throw AttentionFailure("pending") }\n'
         '        let serialErrors = try differences(concatenated(serialPieces,axis:1),full[8])\n'
         '        let joined = concatenated(pieces,axis:1)'),
        ('"diff":errors,"peak":Memory.peakMemory','"diff":errors,"serial_diff":serialErrors,"peak":Memory.peakMemory'),
        ("guard errors == 0, Memory.peakMemory","guard errors == 0, serialErrors == 0, Memory.peakMemory"),
        ('env["OS_LONG_BAND_GATE"] == "1",',
         'env["OS_MIXED_LONG_GATE"] == "1", env["OS_MIXED_BAND_GATE"] == nil,\n'
         '                  env["OS_LONG_BAND_GATE"] == nil, env["OS_SERIAL_BAND_GATE"] == nil,\n'
         '                  env["OS_SHORT_ATTENTION_GATE"] == nil,\n'
         '                  let gpu = MTLCreateSystemDefaultDevice(), gpu.name == "Apple M5 Pro",\n'
         '                  gpu.maxThreadsPerThreadgroup.width >= 128, gpu.maxThreadsPerThreadgroup.height >= 4,\n'
         '                  gpu.maxThreadgroupMemoryLength >= 18432,'),
        (parent,"@SOURCE@")]:
        text = swap(text,a,b)
    need("ShortBand" not in text and "exchange(q,expanded" not in text and
         text.count("M5AttentionNext.convert(")==1 and "cap == 33792" in text and
         "guard physical(state,capacity)," in text and "let token = M5AttentionNext.convert" in text,
         "long inputs")
    return text


def render(root=ROOT):
    m,t,old,meta,hashes,owner = reviewed(root)
    files = {k:v for k,v in old.items() if k not in ("manifest.json","build.sh","Probe.swift")}
    files["AdjacentSource.swift"] = shader(m,old,owner,hashes)
    body = host(m,old,meta["source"])
    outputs = {**t["EXT"],**{k:digest(v) for k,v in files.items()}}
    source = digest(encode(dict(serial=PUBLIC,mixed=PARENT,template=digest(body.encode()),inputs=outputs)))
    files["Probe.swift"] = swap(body,"@SOURCE@",source).encode()
    outputs["Probe.swift"] = digest(files["Probe.swift"])
    inputs = dict(meta["sources"])
    inputs.pop("build.sh")
    checks = lambda d: "\n".join(h+"  "+k for k,h in sorted(d.items()))
    build = swap(old["build.sh"].decode(),checks(inputs),checks(outputs))
    files["build.sh"] = swap(build," ".join(sorted(inputs))," ".join(sorted(outputs))).encode()
    outputs["build.sh"] = digest(files["build.sh"])
    files["manifest.json"] = encode(dict(schema=1,source=source,serial=PUBLIC,operator_stage=PRIVATE,
        mixed=PARENT,short=meta["short"],serial8=m["PUBLIC"],supervisor=t["S"]["SUPERVISOR"],
        kit=meta["kit"],external=meta["external"],
        origin=meta["origin"],objects=meta["objects"],sources=outputs,inputs=PINS,
        local={n:digest((HERE/n).read_bytes()) for n in LOCAL},owner=digest(owner.encode()),
        host_stream=m["STREAM"],waves=hashes,starts=t["CASES"],groups=4672,threads=[32,4,1],
        scratch_bytes=18432,pitch=33792,live_capture=True,compact_witness=True,
        timing=False,reader_allowed=False,launch_allowed=False))
    return files


def packed_check(raw,root=ROOT):
    """Run in memory on verified original pbench headers, keyed by basename."""
    m,t,*_ = reviewed(root)
    checked = t["headers"](raw)
    m["packed_check"](checked["M5PackedSource.swift"])
    src = checked[t["FUSED"]].decode()
    body = section(src,"METAL_FUNC void m5_gate_up_swiglu(","\n}")
    sig,fn = body.split("{",1)
    barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);"
    need(sig.count("uint3 tid [[threadgroup_position_in_grid]],")==1 and
         "threadgroup_position_in_grid" not in fn and len(re.findall(r"\btid\b",fn))==2 and
         "const int y_row = tid.y * BM;" in fn and "const int y_col = tid.x * 32;" in fn and
         "const int panel_offset = upper ? 32 * BK_padded : 0;" in fn and
         "simd_gid & 1u," in fn and fn.count("threadgroup_barrier(")==fn.count(barrier)==2 and
         fn.count("return;")==1 and fn.rindex(barrier)<fn.index("return;"),"fusion mapping")
    changed = t["change"](body,t["edits"]())
    need(changed.index("return;")<changed.index("gateAudit.store_rows")<
         changed.index("upAudit.store_rows")<changed.index(t["ACTIVE"])<
         changed.index("static_cast<bfloat16_t>(Dtile.frag_at(0, f)[c])")<
         changed.index("metal::precise::exp(") and "Dtile.frag_at(0,z+2)" in changed,
         "before-cast evidence")
    return dict(t["EXT"])


def verify_result(r,n,slot,short,serial8,stream):
    mixed = n==8192
    stage = PARENT if mixed else PRIVATE
    fixed = dict(n=n,plan=slot[0],terminal=slot[1],outer_code=0,build_outer=0,
                 short_plan=short[0],short_terminal=short[1],
                 serial_plan=serial8[0],serial_terminal=serial8[1],
                 verified=True,spent=True,phase="checked",exit_code=0,status=0,interrupt=False,
                 reason=None,stage=stage,public_stage=PARENT if mixed else PUBLIC,
                 timing=False,reader_allowed=False)
    if mixed:
        fixed.update(grid_sha=stream,grid_rc=0)
    need(type(r) is dict and ("failures" not in r or r["failures"]==[]) and
         r.get("launch_allowed",False) is False and type(r.get("numerical")) is dict and
         all(k in r and encode(r[k])==encode(v) for k,v in fixed.items()) and
         type(r.get("samples")) is int and r["samples"]>0 and
         type(r.get("sampled_peak")) is int and 0<r["sampled_peak"]<12<<30 and
         type(r.get("events_sha256")) is str and r["events_sha256"]!="0"*64 and
         re.fullmatch("[0-9a-f]{64}",r["events_sha256"]),"predecessor binding")
    details = r["numerical"]
    extra = details.get("fp32_extra")
    low,rows,count = (12,6143,48) if mixed else (60,30659,213)
    need(type(extra) is list and len(extra)==4 and
         all(type(x) is int and low<=x<=rows*y for x,y in zip(extra,(5120,17408,17408,5120))),
         "FP32-only counts")
    expected = dict(stage=stage,sha256=r["events_sha256"],checked_events=count,expected_events=count,
                    failures=[],fp32_extra=extra,child=0,outer=0,timing=False,reader_allowed=False)
    if mixed:
        expected.update(decision="synthetic_adjacent_match",checked_waves=9,
                        groups_per_grid_variant=42048,next_attention_bf16=23587840,
                        gate_up_words_per_grid_variant=160432128,bf16_per_arm_vs_full=509524992,
                        fp32_per_arm_vs_full=276779008,launch_allowed=False)
    else:
        coord = details.get("coordinate_trace_extra")
        need(type(coord) is int and 15<=coord<=397797120,"coordinate diagnostic")
        expected.update(decision="synthetic_fused_match",rows=rows,coordinate_trace_extra=coord,
                        live_bf16=1475556352,auxiliary_bf16=1067423744,
                        projection_diagnostic_fp32=1381371904,dense_bf16=565123072,
                        coordinate_trace_fp32=397797120,route_tags=1104640,
                        joined_bf16=156974080,stock_bf16=156974080)
    need(encode(details)==encode(expected),"prior numerical replay")


def ancestors(root,short,serial8,serial32,mixed8,grid,verify_short,verify_serial,verify_mixed):
    """The supervisor supplies trusted replay functions and independently acquired pins."""
    m,t,*_ = reviewed(root)
    slots = (short,serial8,serial32,mixed8)
    need(all(type(x) is tuple and len(x)==3 and all(t["is_pin"](h) for h in x[:2])
             and type(x[2]) is int and x[2]==0 for x in slots)
         and len({h for x in slots for h in x[:2]})==8 and callable(verify_mixed),"parent pins")
    m["ancestors"](root,short,serial8,grid,verify_short,verify_serial)
    verify_result(verify_serial(32704,*serial32),32704,serial32,short,serial8,m["STREAM"])
    verify_result(verify_mixed(8192,*mixed8),8192,mixed8,short,serial8,m["STREAM"])


def compose(pin,short,serial8,serial32,mixed8,grid,verify_short,verify_serial,
            verify_mixed,read_pbench,root=ROOT):
    """Never touch external inputs before the entire predecessor chain is verified."""
    files = render(root)
    need(digest(files["manifest.json"])==pin,"registration")
    ancestors(root,short,serial8,serial32,mixed8,grid,verify_short,verify_serial,verify_mixed)
    meta = json.loads(files["manifest.json"])
    raw = {Path(rel).name:read_pbench(rel) for rel in sorted(meta["external"])}
    packed_check(raw,root)
    files.update(raw)
    need({k:digest(v) for k,v in files.items() if k!="manifest.json"}==meta["sources"],
         "composition")
    return files


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=ROOT)
    print(digest(render(p.parse_args().repo.resolve(strict=True))["manifest.json"]))
