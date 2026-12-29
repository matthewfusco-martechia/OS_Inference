"""One opt-in alteration to the frozen prompt-tail study. No native code runs here."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
KEYS = "f0dc7a74a5337d84e3f7e0d35dec5c1df710975c4b6dd23ce7bb8bbcdd1f1524"
SOURCE = "c9611710a5727bd58ab3ceb00160acb5d26d60572623f33abbb335393f8be250"
TAIL = "b6604f58a4191cf218a5a92de0b380afc8385ac4312f5e8494860c40e3d9b690"
K = HERE.parent/"ProjectEarlyRetrieval"
for name,pin in (("stage.py",SOURCE),("Tail.swift.in",TAIL)):
    path = K/name
    if path.resolve() != path or sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("changed parent source")
base = runpy.run_path(str(K/"stage.py"))
require,once,digest = (base[k] for k in ("require","once","digest"))
CORE, KIT = base["BASE"],base["KIT"]
METAL = CORE+"Metal/LongContext.hpp"
READER = KIT+"PromptReader.swift"
COMMAND = "Apps/BaselineBench/Sources/oscilla/Command.swift"


def shader(text):
    # Only the instrumented duplicate is edited. Move its patch after the value load.
    prefix,anchor,body = text.partition("kernel void osc_cache_attention4_tail(")
    value = "        float4 val = osc_unpack4(vc, vs, vb, index, lane);\n"
    body = once(body,value,"")
    spot = "        if (t >= 32640u && t < 32704u) {"
    body = once(body,spot,value+spot)
    for old,new in (("key[j] = as_type<float>","val[j] = as_type<float>"),
                    ("as_type<uint>(key[j])","as_type<uint>(val[j])"),
                    ("0xa5110000u : 0xa5100000u","0xb6110000u : 0xb6100000u")):
        body = once(body,old,new)
    require("key[j]" not in body and "dot(q[i], key)" in body and "val * weight" in body,
            "attention drift")
    return prefix+anchor+body.replace("tailKeys","tailValues")


def reader(text):
    text = once(text,"tail.capture(layer: layer, start: start, input: keys)",
                     "tail.capture(layer: layer, start: start, input: values)")
    text = once(text,"early.keys, early.witness","early.values, early.witness")
    prefix,anchor,body = text.partition("private final class EarlyKeys {")
    require(anchor and "write(keys, 0, 32)\n        write(values, 3, 64)" in prefix,"cache writes")
    body = once(body,"0xa5110000 : 0xa5100000","0xb6110000 : 0xb6100000")
    body = once(body,'["schema": 1, "mode": mode,',
                '["schema": 2, "plane": "value", "mode": mode,\n'
                '                "tag": mode == "reference" ? 0 : (mode == "bf16" ? 0xb611 : 0xb610),')
    body = body.replace("keys","values").replace("prompt key","prompt value").replace(
        "Prompt key","Prompt value").replace("sampled key","sampled value").replace("early-key","tail-value")
    return (prefix+anchor+body).replace("EarlyKeys","TailValues").replace("fastest in keys","fastest in values")


def render(parent):
    files,raw = base["render"](parent)
    require(digest(raw)==KEYS,"key-only stage identity")
    manifest = json.loads(raw)
    changes = {CORE+p for p in ("include/OscillaEngine.h","Backend.hpp","Engine.cpp","Metal/MetalBackend.mm")}
    changes |= {METAL,READER,COMMAND}
    for name in changes:
        text = files[name].decode()
        if name == METAL:
            text = shader(text)
        if name == READER:
            text = reader(text)
        if name == COMMAND:
            text = once(text,'guard let mode = env["OS_EARLY_KEYS"]',
                             'guard env["OS_EARLY_KEYS"] == nil, let mode = env["OS_TAIL_VALUES"]')
            text = once(text,'output["early_keys"] = marker','output["tail_values"] = marker')
            text = once(text,'Explicit key mode','Explicit value mode')
        else:
            text = text.replace("OS_EARLY_KEYS","OS_TAIL_VALUES")
        for old,new in (("earlyKeys","earlyValues"),("exactKeys","exactValues"),("applyKeys","applyValues"),
                        ("selectKeys","selectValues"),("keyVisits","valueVisits"),("Early key","Tail value")):
            text = text.replace(old,new)
        files[name] = text.encode()
    output = {name:digest(blob) for name,blob in files.items()}
    require({name for name,h in output.items() if h!=manifest["output"][name]}==changes,"change extent")
    manifest["generator"]["ProjectTailValues/stage.py"] = digest(Path(__file__).read_bytes())
    manifest.update(output=output,profile="tail-values-k32",key_control=KEYS,plane="value",
                    value_interval=manifest.pop("key_interval"),tags=[0xb610,0xb611])
    return files,(json.dumps(manifest,sort_keys=True,separators=(",",":"))+"\n").encode()


def inherited(name):
    fn = base[name]
    return FunctionType(fn.__code__,dict(fn.__globals__,render=render),name,fn.__defaults__)


stage,check = inherited("stage"),inherited("check")
if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--parent",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    if args.check:
        require(args.out is not None,"--check needs --out")
        check(args.parent,args.out)
        print(digest((args.out/"stage.json").read_bytes()))
    else:
        print(stage(args.parent,args.out))
