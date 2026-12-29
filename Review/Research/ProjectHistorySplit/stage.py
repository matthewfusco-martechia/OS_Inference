"""Recreate one dictionary-only diagnostic from the pinned LayerHistory source."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"ProjectLayerHistory"
PARENT = "96f0d07efe72b659a9cf701a8d787b5f809e600032b4c003e06d3f65c84c0c6b"
SOURCE = "aa5d658768c2809e3659be129d6898aec27bde21f95206381cf83b1658e18a8c"
TEMPLATE = "9bc4bf6715932781286ab54c1ffc6507732327976cbae4fbbf8477fa12b6bc32"
DICT = "32704/held_out_dictionary"
PROMPT = "e966a29d56aca4218969d73f18f3ec1a5ab9b9998355c6e97b47bea2a33d906c"
MODES = ["reference","rounded","key","value"]


def verified(name,pin):
    path = BASE/name
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("layer source drift")
    return path


def selector(text,once):
    # All four modes use the exact same executable. Keep the original layout,
    # current rows, layer-39 writes, singleton and decode unchanged.
    for old,new in (
        ('["rounded","bf16"].contains(mode)', '["rounded","key","value"].contains(mode)'),
        ('local.prepare(input,promptCache,mode == "bf16")','local.prepare(input,promptCache,mode)'),
        ('_ full: Bool) throws {','_ operand: String) throws {'),
        ('_ full: Bool) throws -> LMInput.Text {','_ operand: String) throws -> LMInput.Text {'),
        ('try pass(i,&hidden,layers[i],full)','try pass(i,&hidden,layers[i],operand)'),
        ('let sk = full ? rawK : rk, sv = full ? rawV : rv',
         'let sk = operand == "key" ? rawK : rk, sv = operand == "value" ? rawV : rv'),
    ):
        text = once(text,old,new)
    return text


def render(source):
    verified("Layer.swift.in",TEMPLATE)
    parent = runpy.run_path(str(verified("stage.py",SOURCE)))
    files,raw = parent["render"](source)
    check,digest,once = (parent[k] for k in ("check","digest","once"))
    check(digest(raw)==PARENT,"layer parent identity")
    base = json.loads(raw)
    check(base["prompts"][DICT]==PROMPT,"dictionary identity")
    cmd,table = (parent["order"][k] for k in ("COMMAND","table"))
    prompt, = [name for name in files if name.endswith("/PromptReader.swift")]
    files[prompt] = selector(files[prompt].decode(),once).encode()
    s = once(files[cmd].decode(),table(base["prompts"]).decode(),table({DICT:PROMPT}).decode())
    files[cmd] = once(s,'["reference","rounded","bf16"].contains(mode)',
                     '["reference","rounded","key","value"].contains(mode)').encode()
    output = {name:digest(data) for name,data in files.items()}
    check({name for name,h in output.items() if h!=base["output"][name]}=={cmd,prompt},"scope")
    receipt = dict(base,profile="history-split",layer_parent=PARENT,modes=MODES,prompts={DICT:PROMPT},
                   output=output,generator={**base["generator"],"ProjectHistorySplit/stage.py":
                                            digest(parent["read"](HERE/"stage.py"))})
    return files,(json.dumps(receipt,sort_keys=True,separators=(",",":"))+"\n").encode()


def stage(source,out=None,verify=False):
    parent = runpy.run_path(str(verified("stage.py",SOURCE)))
    return parent["bind"](parent["stage"],render=render)(source,out,verify)


if __name__=="__main__":
    args = ArgumentParser(description=__doc__)
    args.add_argument("--source",type=Path,required=True)
    args.add_argument("--out",type=Path)
    args.add_argument("--check",action="store_true")
    a = args.parse_args()
    os.umask(0o077)
    print(stage(a.source,a.out,a.check))
