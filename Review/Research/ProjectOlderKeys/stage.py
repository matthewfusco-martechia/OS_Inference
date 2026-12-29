"""One question, one K32 profile. Dry composition reads only pinned sources."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PINS = {"ProjectLayerHistory/stage.py":"aa5d658768c2809e3659be129d6898aec27bde21f95206381cf83b1658e18a8c",
        "ProjectEarlyRetrieval/stage.py":"c9611710a5727bd58ab3ceb00160acb5d26d60572623f33abbb335393f8be250"}
for name,pin in PINS.items():
    path = HERE.parent/name
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed source helper")
P,E = [runpy.run_path(str(HERE.parent/name)) for name in PINS]
once,read,digest,check,bind = (P[k] for k in ("once","read","digest","check","bind"))
LAYERS = [(2*j+1)*40//12 for j in range(6)]
PROMPT = "12e989659d4f8da91b0b97d3625a492036c0928dca5872118bbdf24bc30ee5af"
MODES = ["reference","shadow","bf16"]
M = """        float4 key;
        const uint off = (group.x * 32640u + t) * 128u + lane * 4u;
        if (t < 32640u && applyKeys) {
            for (uint j = 0; j < 4; ++j)
                key[j] = as_type<float>(uint(tailKeys[off+j]) << 16u);
        } else {
            key = osc_unpack_narrow(kc, ks, kb, index, lane);
        }
        const uint step = length - 32705u;
        const uint stripe = t / 255u;
        if (t < 32640u && t % 255u == 4u * step + 2u && lane == (stripe + step) % 32u) {
            const uint j = (stripe + step / 32u) % 4u;
            float4 packedKey = osc_unpack_narrow(kc, ks, kb, index, lane);
            visits[step * 1024u + group.x * 128u + stripe] =
                uint4((applyKeys ? 0xd4000000u : 0xd2000000u) | (off+j),
                      uint(tailKeys[off+j]) << 16u, as_type<uint>(packedKey[j]), as_type<uint>(key[j]));
        }
"""


def shader(s):
    s = E["shader"](s)
    i = s.index("        float4 key = osc_unpack_narrow",s.index("kernel void osc_cache_attention4_tail("))
    j = s.index("        float4 val = osc_unpack4",i)
    return once(s[:i]+M+s[j:],"device uint *visits [[buffer(14)]]","device uint4 *visits [[buffer(14)]]")


def metal(s):
    s = E["metal"](s)
    for old,new in (("5242880","401080320"),("5160960","6193152"),
                    ("i * 131072u","(i * 6u / 40u) * 66846720u"),("i * 129024u","(i * 6u / 40u) * 1032192u"),
                    ("if (exactKeys) {","if (exactKeys && ("+" || ".join(f"i == {i}u" for i in LAYERS)+")) {")):
        s = once(s,old,new)
    return s


def reader(s,active,helper):
    s = E["reader"](s,active,helper)
    return once(s,"earlyProof = try early.proof(prompt: audit.promptSHA)",
                "earlyProof = try withExtendedLifetime(tensors) { try early.proof(audit, read: plane) }")


def command(s):
    s = once(s,'let mode = env["OS_EARLY_KEYS"],','''env["OS_REQUIRE_POWER"] == "1",
              env["OS_EARLY_KEYS"] == nil, env["OS_TAIL_VALUES"] == nil,
              env["OS_LAYER_HISTORY"] == nil, env["OS_QUESTION_PRECISION"] == nil,
              let mode = env["OS_OLDER_KEYS"],''')
    s = once(s,'output["early_keys"]','output["older_keys"]')
    a = "            let result = try session.generate("
    s = once(s,a,"            var callbacks = [UInt64]()\n"+a)
    s = once(s,"                last = elapsed()","""                let tick = DispatchTime.now().uptimeNanoseconds - start
                callbacks.append(tick)
                last = Double(tick) / 1e9""")
    a = '                "ttft_s": first as Any,'
    return once(s,a,'                "callback_ns": callbacks,\n'+a)


def render(source):
    files,base = P["original"](Path(source).resolve(strict=True))
    order = P["order"]
    cli,table = order["COMMAND"],order["table"]
    check(order["INPUTS"]["sham"]==PROMPT,"question")
    prompts = {"32704/sham":PROMPT}
    files[cli] = once(files[cli].decode(),table(base["prompts"]).decode(),table(prompts).decode()).encode()
    template = read(HERE/"Older.swift.in")
    audit = read(HERE.parent/"ProjectActiveKV/ActiveKV.swift",P["PINS"]["ProjectActiveKV/ActiveKV.swift"]).decode()
    audit = once(audit,"rows == n || rows == n + 63","rows == n || rows == n + 63 || (n == 32704 && rows == 32746)")
    bind(E["overlay"],shader=shader,metal=metal,reader=reader)(files,cli,P["active"],audit+"\n"+once(template.decode(),"@LAYERS@",str(LAYERS)))
    files[cli] = command(files[cli].decode()).encode()
    hashes = {k:digest(v) for k,v in files.items()}
    expected = {E["BASE"]+k for k in ("include/OscillaEngine.h","Engine.cpp","Backend.hpp",
                                      "Metal/MetalBackend.mm","Metal/LongContext.hpp")}
    expected.update([E["KIT"]+"PromptReader.swift",E["KIT"]+"Oscilla.swift",cli])
    check({k for k in hashes if hashes[k]!=base["output"][k]}==expected,"changed unrelated sources")
    receipt = dict(base,profile="older-k32",k32_parent=P["BASE"],modes=MODES,prompts=prompts,
                   key_interval=[0,32640],layers=LAYERS,decode_interval=[32704,32767],cut=32746,
                   audit_format="oscilla-kv-v1",output=hashes,generator={
                   **base["generator"],**P["PINS"],**PINS,
                   "ProjectOlderKeys/stage.py":digest(read(HERE/"stage.py")),
                   "ProjectOlderKeys/Older.swift.in":digest(template)})
    return files,(json.dumps(receipt,sort_keys=True,separators=(",",":"))+"\n").encode()


stage = bind(P["stage"],render=render)
if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--check",action="store_true")
    a = p.parse_args()
    os.umask(0o077)
    print(stage(a.source,a.out,a.check))
