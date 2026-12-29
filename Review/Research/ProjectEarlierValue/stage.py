"""Dry reconstruction only. Use study.py stage for a parent-authorized private copy."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
SPLIT = "bf491b5b06f858fac4635b3d5876304b9939817d9e170b61b1fe6ea51a443919"
SOURCE = "80e50fab2e88bcd95451a552d3bf59b4c6039c5aed04f190d02ad6e5e5146181"
MODES = ["reference","rounded","value"]
PROMPTS = {"32704/sham":"12e989659d4f8da91b0b97d3625a492036c0928dca5872118bbdf24bc30ee5af"}
path = HERE.parent/"ProjectHistorySplit/stage.py"
if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=SOURCE:
    raise ValueError("history split source")
base = runpy.run_path(str(path))
layer = runpy.run_path(str(base["verified"]("stage.py",base["SOURCE"])))
digest,once,check = (layer[k] for k in ("digest","once","check"))


def render(source):
    files,raw = base["render"](source)
    check(digest(raw)==SPLIT,"split stage")
    old = json.loads(raw)
    check(old["prompts"]=={base["DICT"]:base["PROMPT"]} and old["modes"]==base["MODES"],
          "unexpected parent authorization")
    command,table = (layer["order"][k] for k in ("COMMAND","table"))
    text = once(files[command].decode(),table(old["prompts"]).decode(),table(PROMPTS).decode())
    files[command] = once(text,'["reference","rounded","key","value"].contains(mode)',
                          '["reference","rounded","value"].contains(mode)').encode()
    output = {k:digest(v) for k,v in files.items()}
    check(set(output)==set(old["output"]) and
          {k for k,v in output.items() if v!=old["output"][k]}=={command},"command scope")
    doc = dict(old,profile="earlier-value",split_parent=SPLIT,prompts=PROMPTS,modes=MODES,output=output,
               generator={**old["generator"],"ProjectEarlierValue/stage.py":digest(layer["read"](HERE/"stage.py"))})
    return files,(json.dumps(doc,sort_keys=True,separators=(",",":"))+"\n").encode()


def stage(source,out=None,verify=False):
    return layer["bind"](layer["stage"],render=render)(source,out,verify)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    print(stage(p.parse_args().source))
