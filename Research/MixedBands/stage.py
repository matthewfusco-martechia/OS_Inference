"""Source-only 8K mixed numerical screen. No tools, launches or timing."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GRID = "Research/GridContract/contract.py"
SERIAL = "Research/SerialBands/"
PAIR = "Review/scripts/first_read/M5UnifiedPair.swift"
PINS = {
    GRID:"4228e46714ddf20e64d746dd059263053ed99aad682c1d3d87e8d654253a1e0f",
    PAIR:"ab1da695761c200df518a209a77cb827380d7ce0104c44953dce062310d04a6e",
    "Review/scripts/first_read/m5_packed_source.py":
        "3381f0f7e463b82d38720dd39361f0c1b005edfd62d9d017cbc2efb2ab9da04d",
}
STREAM = "50450784a26191e88fe13487dbc3bd5f40c1571f4212176fa67ac9286792e343"
PUBLIC = "8d4ab0970682f0fa751aeb975e2df9ef51758e76ee65c86cdac08606d89f2382"
PRIVATE = "7243fa0f9807aaa88d54fafb5261d379e9a78f04e7d6fa881fd6cf0a46727b84"
PACKED = "af309b2600f33522a3c5b86a11dd6c46f2f1b622192dad2221e9f1fb0d6b8a9b"
LOCAL = ("stage.py","check.py","Exchange.swift.in","Schedule.swift.in","Body.metal.in")


def need(ok,label):
    if not ok:
        raise ValueError(label)


def digest(data):
    return sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def swap(text,old,new):
    need(text.count(old)==1,"anchor "+old[:40])
    return text.replace(old,new)


def reviewed(root):
    for name,pin in PINS.items():
        p = root/name
        need(p.is_file() and p.resolve()==p and digest(p.read_bytes())==pin,"source drift")
    g = runpy.run_path(str(root/GRID))
    old = g["source"](root)
    s = runpy.run_path(str(root/SERIAL/"stage.py"))
    files = s["render"]()
    meta = json.loads(files["manifest.json"])
    need(digest(files["manifest.json"])==PUBLIC==g["STAGES"][8192] and
         meta["external"]=={"sourcem5fused/M5PackedSource.swift":PACKED},"serial pin")
    owner = g["read"](root/"Research/GridContract/GridOwner.h",g["HEADER"]).decode()
    hashes = {}
    for w in g["waves"](8192):
        b=w.baseTile
        order=old["jobs"](8192,w.past//2048,b-8,b,b+8)
        code,_=g["prove"](w,g["owners"](w),order)
        hashes.setdefault(w.past,[]).append(code)
    need(list(hashes)==[6144,2048,4096] and all(len(h)==3 for h in hashes.values()),"wave order")
    return s,files,meta,owner,hashes


def attention(short):
    """Keep the exact SDPA helper body. Scope its own NAX types privately."""
    code = short.split('    static let band = ###"""\n')[1].split('\n"""###')[0]
    marker = '#line 1 "mlx/backend/metal/kernels/steel/utils/integral_constant.h"'
    prefix,body = code.split(marker)
    # Do not redeclare the public namespace metal traits supplied by the GEMM
    # preamble. Only pointer_element_t is used by the private attention types.
    traits = prefix[prefix.index("template <typename T>\nstruct pointer_element {}"):
                    prefix.index("} // namespace metal")]
    need(traits.count("struct pointer_element")==5 and body.count("pointer_element_t<")==4 and
         not any(x in body for x in ("is_empty", "make_void", "void_t", "is_static",
                                       "namespace metal {","::mlx::","osc_adj8")),"trait drift")
    macros = [s for s in prefix.splitlines() if s.startswith("#define STEEL_")]
    inc = [s for s in body.splitlines() if s.startswith("#include ")]
    need(len(macros)==3 and len(inc)==6 and len(set(inc))==4,"attention includes")
    # Hoist system headers outside the namespace. Preserve exact macro definitions.
    clean = "\n".join(s for s in body.split("\n") if not s.startswith("#include "))
    helper = code[code.index('#line 1 "Short_band.metal"'):]
    need(clean.endswith(helper) and helper.count("threadgroup_barrier(")==3 and
         helper.count("::mma(")==4 and "threadgroup " not in helper and
         helper.count("tid.x - baseTile")==1 and "simd_group_id" in helper,
         "attention scratch, address or barriers")
    return ("\n".join(dict.fromkeys(inc))+"\n"+
            "".join("#undef "+s.split()[1]+"\n"+s+"\n" for s in macros)+
            "namespace osc_adj8 {\nnamespace mlx { namespace steel {\n"+
            "using metal::remove_cv_t;\n"+traits+"} }\n"+
            marker+clean+"\n} // namespace osc_adj8\n")


def grid_source(root,old,owner,hashes):
    body = (HERE/"Body.metal.in").read_text()
    # The control's two-output pointer selection, constants and argument
    # order are shared. The local job index comes only from GridOwner.h.
    pair = (root/PAIR).read_text()
    call = pair[pair.index("qmm_t_nax_staged_impl<"):pair.index(';\n                """',pair.index("qmm_t_nax_staged_impl<"))+1]
    norm = lambda x: " ".join(x.split())
    need(norm(call) in norm(body.replace("@OUT@","bfloat16_t")) and
         body.count("@OUT@")==4 and body.count("@MASK@")==1 and
         body.count("threadgroup bfloat16_t rhsTiles[2 * 64 * 72];")==1 and
         body.count("threadgroup_barrier(mem_flags::mem_device)")==3 and
         body.count("osc_grid_owner(")==1 and body.count("osc_short_band<")==1 and
         "return;" not in body and "if (job.role == 1u)" in body and
         "else if (job.role == 2u || job.role == 3u)" in body,"kernel structure")
    header = attention(old["ShortSources.swift"].decode())+"\n"+owner
    texts = dict(header=header,live=body.replace("@OUT@","bfloat16_t").replace("@MASK@","0u"),
                 totals=body.replace("@OUT@","float").replace("@MASK@","0xffffffffu"))
    table = ",\n".join("        "+str(k)+":"+json.dumps(v) for k,v in hashes.items())
    lines = ["enum AdjacentSource {","    static let hashes: [Int:[String]] = [",table,"    ]"]
    for name,text in texts.items():
        need('"""###' not in text and "\\###" not in text and "\0" not in text,"Swift literal")
        lines.append('    static let '+name+' = ###"""\n'+text+'\n"""###')
    return "\n".join(lines+["}",""]).encode()


def host(text,source):
    methods = (HERE/"Exchange.swift.in").read_text()
    body = (HERE/"Schedule.swift.in").read_text()
    # Clone only the ordinary band chain. U and S still call the original helper.
    ordinary = text[text.index("    private static func chain("):text.index("    // Distinct diagnostic")]
    mixed = swap(ordinary,"func chain(","func advance(")
    mixed = swap(mixed,"_ split: Bool) throws -> [MLXArray] {",
                 "_ issue: (MLXArray) throws -> (MLXArray,MLXArray)) throws -> [MLXArray] {\n"
                 "        let split = true")
    mixed = swap(mixed,"let gate = project(1,post), up = project(2,post)","let (gate,up) = try issue(post)")
    need(mixed.count("try issue(post)")==1 and "project(1," not in mixed and
         "project(2," not in mixed and "project(3,active)" in mixed,"chain")
    for a,b in [
        ("import Foundation\n","import Foundation\nimport CryptoKit\n"),
        (ordinary,ordinary+mixed+methods+"\n"),
        ("        var pieces: [MLXArray] = []",
         "        var pending: (start: Int, band: Int, value: MLXArray)? = nil\n"
         "        var serialPieces: [MLXArray] = []\n        var pieces: [MLXArray] = []"),
        ("                let part = try chain(y,hidden[0...,span,0...],norm,weights,true)\n"
         "                let fp = try beforeCast(part,weights)\n",body+"\n"),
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
        ('env["OS_SERIAL_BAND_GATE"] == "1",',
         'env["OS_MIXED_BAND_GATE"] == "1", env["OS_SERIAL_BAND_GATE"] == nil,\n'
         '                  env["OS_SHORT_ATTENTION_GATE"] == nil, env["OS_LONG_BAND_GATE"] == nil,\n'
         '                  let gpu = MTLCreateSystemDefaultDevice(), gpu.name == "Apple M5 Pro",\n'
         '                  gpu.maxThreadsPerThreadgroup.width >= 128, gpu.maxThreadsPerThreadgroup.height >= 4,\n'
         '                  gpu.maxThreadgroupMemoryLength >= 18432,'),
        (source,"@SOURCE@")]:
        text = swap(text,a,b)
    return text


def render(root=ROOT):
    s,old,meta,owner,hashes = reviewed(root)
    files = {k:v for k,v in old.items() if k not in ("manifest.json","build.sh","Probe.swift")}
    files["AdjacentSource.swift"] = grid_source(root,old,owner,hashes)
    body = host(old["Probe.swift"].decode(),meta["source"])
    inputs = dict(meta["sources"])
    inputs.pop("build.sh")
    outputs = {k:digest(v) for k,v in files.items()}
    outputs[s["SOURCE"]] = PACKED
    source = digest(encode(dict(parent=PUBLIC,template=digest(body.encode()),inputs=outputs)))
    files["Probe.swift"] = swap(body,"@SOURCE@",source).encode()
    outputs["Probe.swift"] = digest(files["Probe.swift"])
    checks = lambda items: "\n".join(h+"  "+k for k,h in sorted(items.items()))
    build = swap(old["build.sh"].decode(),checks(inputs),checks(outputs))
    build = swap(build,"BandTotals.swift Probe.swift","BandTotals.swift AdjacentSource.swift Probe.swift")
    files["build.sh"] = build.encode()
    outputs["build.sh"] = digest(files["build.sh"])
    files["manifest.json"] = encode(dict(
        schema=1,source=source,serial=PUBLIC,operator_stage=PRIVATE,short=meta["parent"],
        supervisor=s["SUPERVISOR"],origin=meta["origin"],external=meta["external"],
        kit=meta["kit"],objects=meta["objects"],sources=outputs,inputs=PINS,
        local={n:digest((HERE/n).read_bytes()) for n in LOCAL},owner=digest(owner.encode()),
        host_stream=STREAM,waves=hashes,starts=s["CASES"],groups=4672,threads=[32,4,1],
        scratch_bytes=18432,timing=False,reader_allowed=False,launch_allowed=False))
    return files


def packed_shape(vector):
    start = "METAL_FUNC void qmm_t_nax_staged_impl("
    need(vector.count(start)==1 and "osc_adj8" not in vector and "osc_grid_owner" not in vector,
         "helper collision")
    declaration,body = vector[vector.index(start):vector.index("\n}",vector.index(start))].split("{",1)
    # The original ordinary function annotates its formal argument. Its callers
    # (including the pinned non-identity swizzle) supply a uint3 explicitly.
    need(declaration.count("uint3 tid [[threadgroup_position_in_grid]],")==1 and
         declaration.count("threadgroup_position_in_grid")==1 and
         "threadgroup_position_in_grid" not in body and len(re.findall(r"\btid\b",body))==2,
         "implicit group coordinate")
    barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);"
    need(body.count("threadgroup_barrier(")==body.count(barrier)==2
         and body.count("return;")==1 and body.rindex(barrier)<body.index("if (rows <= 0)")<body.index("return;")
         and body.count("BaseNAXFrag::mma(")==1 and "const int y_row = tid.y * BM;" in body
         and "const int y_col = tid.x * BN;" in body and "BK_padded" in body,"packed barriers or mapping")


def packed_check(raw):
    """Owner-side check in memory only. Never search for alternative headers."""
    need(type(raw) is bytes and digest(raw)==PACKED,"packed source")
    text = raw.decode()
    mark = '    static let vector = ###"""\n'
    need(text.count(mark)==1,"vector")
    packed_shape(text.split(mark)[1].split('\n"""###')[0])
    return PACKED


def ancestors(root,short,serial,grid,verify_short,verify_serial):
    s,_,_,_,_ = reviewed(root)
    need(type(grid) is tuple and len(grid)==2 and grid[0]==STREAM and
         type(grid[1]) is int and grid[1]==0,"C++ owner check")
    need(type(short) is tuple and type(serial) is tuple and len(short)==len(serial)==3
         and callable(verify_short) and callable(verify_serial),"prior format")
    s["approved"](*short,verify_short)
    pin,terminal,rc = serial
    need(s["is_pin"](pin) and s["is_pin"](terminal) and len(set(short[:2]+serial[:2]))==4
         and type(rc) is int and rc==0,"serial exit")
    r = verify_serial(8192,*serial)
    fixed = dict(n=8192,plan=pin,terminal=terminal,outer_code=0,build_outer=0,short_plan=short[0],
                 short_terminal=short[1],verified=True,spent=True,phase="checked",exit_code=0,
                 status=0,interrupt=False,reason=None,stage=PRIVATE,public_stage=PUBLIC,
                 timing=False,reader_allowed=False)
    need(type(r) is dict and not r.get("failures") and type(r.get("numerical")) is dict
         and all(k in r and encode(r[k])==encode(v) for k,v in fixed.items())
         and type(r.get("samples")) is int and r["samples"]>0 and s["is_pin"](r.get("events_sha256"))
         and type(r.get("sampled_peak")) is int and 0<r["sampled_peak"]<12<<30,"serial binding")
    extra = r["numerical"].get("fp32_extra")
    need(type(extra) is list and len(extra)==4 and
         all(type(x) is int and 12<=x<=6143*y for x,y in zip(extra,s["FP"])),"prior totals")
    expected = dict(decision="synthetic_chain_match",stage=PRIVATE,sha256=r["events_sha256"],
                    failures=[],checked_events=39,expected_events=39,bf16=509524992,
                    fp32=276779008,fp32_extra=extra,child=0,outer=0,timing=False,reader_allowed=False)
    need(encode(r["numerical"])==encode(expected),"prior stream")


def compose(pin,short,serial,grid,verify_short,verify_serial,read_pbench,root=ROOT):
    """External supervisor only. No writes or execution. Preserve the original kit and sets."""
    files = render(root)
    need(pin==digest(files["manifest.json"]),"unknown source")
    ancestors(root,short,serial,grid,verify_short,verify_serial)
    raw = read_pbench("sourcem5fused/M5PackedSource.swift")
    packed_check(raw)
    files["M5PackedSource.swift"] = raw
    need({k:digest(v) for k,v in files.items() if k!="manifest.json"}==
         json.loads(files["manifest.json"])["sources"],"composition")
    return files


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=ROOT)
    print(digest(render(p.parse_args().repo.resolve(strict=True))["manifest.json"]))
