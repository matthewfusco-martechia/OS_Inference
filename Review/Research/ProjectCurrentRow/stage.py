"""Observer build overlay for one 32K prompt and one native current-row read."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
PARENT = "19592036f9375a5c729a0bc6e7ea58594d1458891edea1bf52c939c7ffb54c18"
STAGER = "c8de4c6fc35abaaa27704085272405cd087a8f353236ae1b38a1ab0388405d36"
MODES = ["off","shadow","bf16"]
BYTES = 4259840
native = "Sources/OscillaEngine/Metal/"
base = "Apps/BaselineBench/Sources/"
READER = base+"OscillaSessionKit/PromptReader.swift"
COMMAND = base+"oscilla/Command.swift"
METAL,HEADER = native+"MetalBackend.mm", native+"LongContext.hpp"


def check(ok,why):
    if not ok:
        raise ValueError(why)


def blob(path):
    check(path.resolve()==path and path.is_file(),"template path")
    return path.read_bytes()


def digest(raw):
    return sha256(raw).hexdigest()


def once(s,a,b):
    check(s.count(a)==1,"unexpected source")
    return s.replace(a,b)


def shader(s):
    # Stock and the common shadow/live implementation share the exact
    # original unpack calls, online reduction and partition stores.
    extra,proof = blob(HERE/"Current.metal.in").decode().split("@AUDIT@")
    close = ')metal";'
    old = s[s.index("kernel void osc_cache_attention4_gqa5("):s.index(close)]
    check("osc_unpack_narrow(kc, ks, kb, index, lane)" in old,"K32")
    alt = once(old,"osc_cache_attention4_gqa5","osc_current_attention")
    tail = "    uint3 grid [[threadgroups_per_grid]]"
    alt = once(alt,tail,"""    device const ushort4 *liveK [[buffer(13)]], device const ushort4 *liveV [[buffer(14)]],
    constant uint& useLive [[buffer(15)]], device uint4 *observed [[buffer(16)]],
"""+tail)
    a = "        float4 val = osc_unpack4(vc, vs, vb, index, lane);\n"
    alt = once(alt,a,a+extra)
    return once(s,close,alt+proof+close)


def backend(s):
    s = once(s,"    float gain;\n};","    float gain;\n    uint32_t currentMode = 0;\n};")
    s = once(s,"    Buffer snapshots = nil;","    Buffer snapshots = nil;\n    Pipeline rowRead, rowProof;")
    a = '        append4 = pipeline(relaxed, @"osc_cache_append4");'
    s = once(s,a,a+"""
        rowRead = pipeline(relaxed, @"osc_current_attention");
        rowProof = pipeline(relaxed, @"osc_current_proof");""")
    s = once(s,"(choices.data ? choices.bytes == 311296 : choices.bytes == 0)",
             "choices.data && choices.bytes == 4259840 && c.layers == 40 && c.heads == 40 && c.kv_heads == 8")
    s = once(s,"        if (choices.data) snapshots = wrap(choices.data, choices.bytes);","""        snapshots = wrap(choices.data, choices.bytes);
        memcpy(&defaults.currentMode, static_cast<const char *>(choices.data) + 4243456, sizeof(uint32_t));
        require(defaults.currentMode <= 2 && frequencies != nil, "Current selector");""")
    s = once(s,"snapshots && step == 42","snapshots && step == 47")
    start = s.index("                dispatch(share ? attention4GQA5 : attention4,")
    end = s.index("\n            } else if (!p->blocks)",start)
    ordinary = s[start:end]
    # 40 x <=256 contiguous slots per bank, 40 x 1024 available.
    branch = """                if (step == 47)
                    require(share && p->count == 32752 && p->blocks > 0 && p->blocks <= 256,
                            "Current geometry");
                if (step == 47 && p->currentMode) {
                    const unsigned span = 10240u;
                    const unsigned log = 311296u + i * 98304u;
                    dispatch(attention4GQA5,
                        {qr,cache[j],cache[j+1],cache[j+2],cache[j+3],cache[j+4],cache[j+5],
                         Ref(partials,span*256),Ref(sums,span*4),Ref(maxima,span*4),
                         PARAM(count),PARAM(capacity),PARAM(scale)},
                        size(c.kv_heads,1,p->blocks),size(32));
                    auto copy = [&](unsigned offset, bool live) {
                        dispatch(rowRead,
                            {qr,cache[j],cache[j+1],cache[j+2],cache[j+3],cache[j+4],cache[j+5],
                             Ref(partials,offset*256),Ref(sums,offset*4),Ref(maxima,offset*4),
                             PARAM(count),PARAM(capacity),PARAM(scale),keys,values,
                             live ? PARAM(one) : PARAM(zero),Ref(snapshots,log+(live ? 8256u : 6208u)*4u)},
                             size(c.kv_heads,1,p->blocks),size(32));
                    };
                    copy(p->currentMode == 2 ? 2*span : 0, false);
                    if (p->currentMode == 2) copy(0, true);
                } else {
""" + "\n".join("    "+line for line in ordinary.splitlines()) + "\n                }"
    s = once(s,ordinary,branch)
    a = "            proj(l.out,att,r1,PARAM(qWidth),d);"
    return once(s,a,"""            if (step == 47) {
                dispatch(rowProof, {input,keys,values,qr,att,partials,sums,maxima,
                         PARAM(count),PARAM(capacity),PARAM(blocks),PARAM(currentMode),
                         Ref(snapshots,311296u + i * 98304u)}, size(40*p->blocks),size(32));
            }
""" + a)


def reader(s):
    s = once(s,"rows == n || rows == n + 63","rows == n || rows == n + 47 || rows == n + 63")
    s = once(s,"        choiceProof = try choice.proof(audit.promptSHA)", """        choiceProof = try withExtendedLifetime(tensors) {
            var record = try choice.proof(audit.promptSHA)
            record["current"] = try choice.current(audit, read: plane)
            return record
        }""")
    a = s.index('        guard let requested = ProcessInfo.processInfo.environment["OS_CHOICE_MARGIN"]')
    b = s.index("    deinit { pages.data?.deallocate()",a)
    s = s[:a]+"""        guard let requested = ProcessInfo.processInfo.environment["OS_CURRENT_ROW"],
              let index = ["off","shadow","bf16"].firstIndex(of: requested)
        else { throw ActiveKV.Failure.history }
        mode = requested
        let p = UnsafeMutableRawPointer.allocate(byteCount: 4259840, alignment: 16384)
        memset(p, 255, 4259840)
        p.storeBytes(of: UInt32(index), toByteOffset: 4243456, as: UInt32.self)
        pages = OscBuffer(data:p, bytes:4259840)
    }

"""+s[b:]
    s = once(s,"[43].enumerated()","[48].enumerated()")
    return once(s,'["schema": 1, "mode": mode','["schema": 2, "mode": mode')+"\n"+blob(HERE/"Current.swift.in").decode()


def cli(s):
    return once(s,'let mode = env["OS_CHOICE_MARGIN"], ["off","on"].contains(mode)',
                'env["OS_CHOICE_MARGIN"] == nil, let mode = env["OS_CURRENT_ROW"], '
                '["off","shadow","bf16"].contains(mode)')


def source():
    path = HERE.parent/"ProjectDigitChoice/stage.py"
    check(digest(blob(path))==STAGER,"parent stager")
    return runpy.run_path(str(path))


def render():
    files,prior = source()["render"]("k32")
    check(digest(prior)==PARENT,"parent source")
    base = json.loads(prior)
    modify = {READER:reader,COMMAND:cli,METAL:backend,HEADER:shader}
    for name,fn in modify.items():
        files[name] = fn(files[name].decode()).encode()
    output = {k:digest(v) for k,v in files.items()}
    check({k for k,h in output.items() if h!=base["output"][k]}==set(modify),"source scope")
    pins = {"ProjectCurrentRow/"+f:digest(blob(HERE/f)) for f in ("stage.py","Current.metal.in","Current.swift.in")}
    receipt = dict(base,profile="current-k32",digit_stage=PARENT,output=output,
                   generator={**base["generator"],**pins},modes=MODES,prediction_index=48,step=47,
                   position=32751,scratch_bytes=BYTES,shadow_bank_slots=10240)
    return files,(json.dumps(receipt,sort_keys=True,separators=(",",":"))+"\n").encode()


def stage(out=None):
    old = source()["stage"]
    return FunctionType(old.__code__,dict(old.__globals__,render=lambda _:render()))("k32",out)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    os.umask(0o077)
    print(stage(p.parse_args().out))
