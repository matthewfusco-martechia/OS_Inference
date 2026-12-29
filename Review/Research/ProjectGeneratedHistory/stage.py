"""Render only the three seen K32 prompts. No model, build or host is invoked."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
EARLY = "c9611710a5727bd58ab3ceb00160acb5d26d60572623f33abbb335393f8be250"
old = HERE.parent/"ProjectEarlyRetrieval/stage.py"
if old.resolve()!=old or sha256(old.read_bytes()).hexdigest()!=EARLY:
    raise ValueError("changed base overlay")
base = runpy.run_path(str(old))
digest,once,require,KIT,BASE = (base[k] for k in ("digest","once","require","KIT","BASE"))
TEMPLATES = ("History.swift.in","History.metal.in")
for file in TEMPLATES:
    require((HERE/file).resolve()==HERE/file,"unsafe template")


def inherit(name,**kwargs):
    fn = base[name]
    return FunctionType(fn.__code__,dict(fn.__globals__,**kwargs),name,fn.__defaults__)


def shader(s):
    # Keep the stock kernel and reduction. Change only the operands between
    # the original unpack and the very same first-pass dot product.
    capture,witness = (HERE/TEMPLATES[1]).read_text().split("@ATTENTION@")
    close = ')metal";'
    old = s[s.index("kernel void osc_cache_attention4_gqa5("):s.index(close)]
    alt = once(old,"osc_cache_attention4_gqa5","osc_history_attention")
    a = "    uint3 grid [[threadgroups_per_grid]]"
    alt = once(alt,a,"""    device const ushort *saved [[buffer(13)]],
    device uint2 *visits [[buffer(14)]], constant uint& applyHistory [[buffer(15)]],
"""+a)
    a = "        float4 val = osc_unpack4(vc, vs, vb, index, lane);"
    return once(s,close,capture+once(alt,a,a+witness)+close)


def metal(s):
    s = base["metal"](s)
    for source,target in (("5242880","10321920"),("5160960","10485760"),
                          ("131072u","258048u"),("129024u","262144u"),
                          ("Pipeline tailAttention;","Pipeline tailAttention, captureHistory;"),
                          ('@"osc_cache_attention4_tail");','@"osc_history_attention");\n'
                           '        captureHistory = pipeline(relaxed, @"osc_history_capture");')):
        s = once(s,source,target)
    a = "                if (exactKeys) {"
    return once(s,a,a+"""
                    dispatch(captureHistory, {keys,values,input,PARAM(position),
                        Ref(exactKeys, i * 258048u), Ref(keyVisits, i * 262144u)},size(8),size(32));""")


def reader(s,active,helper):
    a = "final class PromptReader {"
    s = once(s,a,a+active["HEADER"]+"    private(set) var earlyProof: [String: Any]?\n")
    # Public station fixtures are compact JSON without a trailing LF.
    before = once(active["BEFORE"],"        encoded.append(10)\n","").replace("@PROFILE@","k32")
    a = "        // Cache arrays own the borrowed pointers."
    s = once(s,a,"""        guard prompt.count == 32704, width == 2044 else { throw ActiveKV.Failure.layout }
        let generated = try GeneratedHistory()
"""+once(before,"var encoded","let encoded")+a)
    s = once(s,"withExtendedLifetime((tensors, sink))","withExtendedLifetime((tensors, sink, generated))")
    a = "                         first, UInt32(limit),"
    s = once(s,a,'                         generated.saved, generated.visits, generated.mode == "bf16",\n'+a)
    a = "        guard ok else { throw EngineError() }\n"
    s = once(s,a+"        priorChunks = nil",a+active["AFTER"]+"""        earlyProof = try withExtendedLifetime(tensors) {
            try generated.proof(audit, read: plane)
        }
        priorChunks = nil""")
    return "import CryptoKit\nimport Darwin\n"+s+"\n"+helper


def command(s):
    s = once(s,'guard let mode = env["OS_EARLY_KEYS"]','''guard env["OS_EARLY_KEYS"] == nil, env["OS_TAIL_VALUES"] == nil,
              env["OS_QUESTION_PRECISION"] == nil, env["OS_REQUIRE_POWER"] == "1",
              let mode = env["OS_GENERATED_HISTORY"]''')
    s = once(s,"Explicit key mode required","Explicit history mode required")
    s = once(s,'output["early_keys"]','output["generated_history"]')
    a = "            let result = try session.generate("
    s = once(s,a,"            var callbacks = [UInt64]()\n"+a)
    s = once(s,"                last = elapsed()","""                let tick = DispatchTime.now().uptimeNanoseconds - start
                callbacks.append(tick)
                last = Double(tick) / 1e9""")
    a = '                "ttft_s": first as Any,'
    return once(s,a,'                "callback_ns": callbacks,\n'+a)


def render(parent):
    for name,pin in base["PINS"].items():
        path = HERE.parent/name
        require(path.resolve()==path and digest(path.read_bytes())==pin,"helper source")
    order = runpy.run_path(str(HERE.parent/"ProjectListOrder/stage.py"))
    active = runpy.run_path(str(HERE.parent/"ProjectActiveKV/stage.py"))
    files,prior = order["render"]("k32",Path(parent))
    require(digest(prior)==base["ORDER"],"order source")
    original = json.loads(prior)
    cli = order["COMMAND"]
    helper = (HERE.parent/"ProjectActiveKV/ActiveKV.swift").read_text()+"\n"+(HERE/TEMPLATES[0]).read_text()
    inherit("overlay",shader=shader,metal=metal,reader=reader)(files,cli,active,helper)
    files[cli] = command(files[cli].decode()).encode()
    changed = {BASE+n for n in ("include/OscillaEngine.h","Engine.cpp","Backend.hpp",
                                "Metal/MetalBackend.mm","Metal/LongContext.hpp")}
    changed.update((KIT+"Oscilla.swift",KIT+"PromptReader.swift",cli))
    for name in changed:
        for old,new in (("earlyKeys","generatedHistory"),("earlyProof","historyProof"),
                        ("applyKeys","applyHistory"),("exactKeys","historyRows"),("keyVisits","historyVisits"),
                        ("selectKeys","selectHistory"),("Early key","History")):
            files[name] = files[name].replace(old.encode(),new.encode())
    hashes = {name:digest(raw) for name,raw in files.items()}
    require({n for n,h in hashes.items() if h!=original["output"][n]}==changed,"source extent")
    generator = {**original["generator"],**base["PINS"],"ProjectEarlyRetrieval/stage.py":EARLY,
                 **{"ProjectGeneratedHistory/"+f:digest((HERE/f).read_bytes()) for f in (*TEMPLATES,"stage.py")}}
    receipt = dict(original,profile="generated-k32",order_stage=base["ORDER"],output=hashes,
                   generator=generator,modes=["reference","shadow","bf16"],audit_format="oscilla-kv-v1",
                   decode_interval=[32704,32767],previous_only=True,sidecar_bytes=10321920,witness_bytes=10485760)
    return files,(json.dumps(receipt,sort_keys=True,separators=(",",":"))+"\n").encode()


stage,check = inherit("stage",render=render),inherit("check",render=render)

if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--parent",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--check",action="store_true")
    a = p.parse_args()
    os.umask(0o077)
    if a.check:
        require(a.out is not None,"--check needs --out")
        check(a.parent,a.out)
        print(digest((a.out/"stage.json").read_bytes()))
    else:
        print(stage(a.parent,a.out))
