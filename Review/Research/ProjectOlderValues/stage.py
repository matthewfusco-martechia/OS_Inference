"""Dry CPU source composition, with a measured-parent gate on every --out."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
GATE = "2bdc4f4d25b99ea1b9596d0da201f3aec1b1adb967076e05b1eb2e81f23897ba"
src = HERE / "gate.py"
if src.resolve() != src or sha256(src.read_bytes()).hexdigest() != GATE:
    raise ValueError("changed older-value gate")
G = runpy.run_path(str(src))
K = G["K"]
B = K["O"]["trusted"](HERE.parent/"ProjectOlderKeys/stage.py", K["STAGER"])
P, E, once, check, digest = (B[k] for k in ("P","E","once","check","digest"))
CORE = E["BASE"]
SHADER = CORE+"Metal/LongContext.hpp"
READER = E["KIT"]+"PromptReader.swift"
COMMAND = P["order"]["COMMAND"]
TAGS = {"reference":0, "shadow":0xe2, "bf16":0xe4}


def shader(text):
    # The first (ordinary) kernel stays byte-identical. The probe branch replaces V only.
    prefix, marker, body = text.partition("kernel void osc_cache_attention4_tail(")
    key = "osc_unpack_narrow(kc, ks, kb, index, lane)"
    value = "osc_unpack4(vc, vs, vb, index, lane)"
    vload = f"        float4 val = {value};\n"
    base = B["M"]
    alt = base.replace(key,value).replace("packedKey","packedValue").replace("key","val")
    alt = once(alt,"0xd4000000u : 0xd2000000u","0xe4000000u : 0xe2000000u")
    body = once(body,base+vload,f"        float4 key = {key};\n"+alt)
    check(marker and body.count(key)==1 and body.count(value)==2 and
          "float score = simd_sum(dot(q[i], key));" in body and
          "acc[i] = acc[i] * prev + val * weight;" in body and
          "as_type<uint>(val[j])" in body and "key[j]" not in body,"decode operands")
    return prefix + marker + body.replace("tailKeys","tailValues")


def reader(text):
    text = once(text,"tail.capture(layer: layer, start: start, input: keys)",
                     "tail.capture(layer: layer, start: start, input: values)")
    text = once(text,"early.keys, early.witness","early.values, early.witness")
    prefix, marker, body = text.partition("private final class EarlyKeys {")
    check(marker and "write(keys, 0, 32)\n        write(values, 3, 64)" in prefix
          and "attentionInput(k, keys, 32), attentionInput(v, values, 64)" in prefix, "writer drift")
    # V64 metadata has two BF16 parameters of each kind per row. Its three planes follow K.
    for old,new in (("let i = layers[g] * 6", "let i = layers[g] * 6 + 3"),
                    ("row * 4 + channel / 32", "row * 2 + channel / 64"),
                    ("0xd4000000 : 0xd2000000", "0xe4000000 : 0xe2000000"),
                    ('["schema": 1, "mode": mode,',
                     '["schema": 2, "plane": "value", "group_size": 64, "mode": mode,\n'
                     '                "tag": mode == "reference" ? 0 : (mode == "bf16" ? 0xe4 : 0xe2),')):
        body = once(body,old,new)
    return (prefix+marker+body.replace("keys","values")).replace("EarlyKeys","OlderValues")


def render(source):
    files, raw = B["render"](source)
    check(digest(raw)==K["STAGE"],"wrong older-key source")
    receipt = json.loads(raw)
    changed = {CORE+p for p in ("include/OscillaEngine.h","Engine.cpp","Backend.hpp","Metal/MetalBackend.mm")}
    changed.update({READER,COMMAND,SHADER})
    for name in changed:
        text = files[name].decode()
        if name==SHADER:
            text = shader(text)
        elif name==READER:
            text = once(reader(text),"OS_OLDER_KEYS","OS_OLDER_VALUES")
        elif name==COMMAND:
            text = once(text,'let mode = env["OS_OLDER_KEYS"],',
                             'env["OS_OLDER_KEYS"] == nil, let mode = env["OS_OLDER_VALUES"],')
            text = once(text,'output["older_keys"]','output["older_values"]')
            text = once(text,"Explicit key mode","Explicit value mode")
        for old,new in (("earlyKeys","earlyValues"),("applyKeys","applyValues"),("exactKeys","exactValues"),
                        ("keyVisits","valueVisits"),("selectKeys","selectValues"),("Early key","Older value")):
            text = text.replace(old,new)
        files[name] = text.encode()
    hashes = {k:digest(v) for k,v in files.items()}
    check({k for k,v in hashes.items() if v!=receipt["output"][k]}==changed,"source extent")
    receipt.update(profile="older-values-k32",plane="value",tags=TAGS,older_key_stage=K["STAGE"],
                   value_interval=receipt.pop("key_interval"),output=hashes)
    receipt["generator"].update({"ProjectOlderValues/stage.py":digest(P["read"](HERE/"stage.py")),
                                 "ProjectOlderValues/gate.py":GATE})
    return files,G["encode"](receipt)


def stage(source,out=None,verify=False,*,tokenizer=None,keys=None,values=None,older=None):
    if out is not None:
        check(all((tokenizer,keys,values,older)),"stage requires all external parents")
        G["admit"](tokenizer,keys,values,older)
    return P["bind"](P["stage"],render=render)(source,out,verify)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--check",action="store_true")
    G["parents"](p,False)
    args = p.parse_args()
    os.umask(0o077)
    try:
        print(stage(args.source,args.out,args.check,tokenizer=args.tokenizer,
                    keys=args.keys,values=args.values,older=args.older))
    except Exception:
        raise SystemExit("Older-value stage refused. Verify sources and all three negative seals.") from None
