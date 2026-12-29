"""Narrow the registered K32 warm host to one 23-ID sender trigger per depth."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from types import FunctionType

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"ProjectWarmKeys/stage.py"
GENERATOR="017ce119813befd7c6cbe2859c9596279d80f8a2b14b645ea1999851ab19f0bc"
PARENT="4f40e8779408ffa2787b10d296ef86727c58dae80c91f18bc9316bb09183be27"
if BASE.resolve()!=BASE or sha256(BASE.read_bytes()).hexdigest()!=GENERATOR:
    raise ValueError("changed warm overlay")
G=runpy.run_path(str(BASE))
ROOT,require,digest,encode,read=(G[k] for k in ("ROOT","require","digest","encode","read"))
ARMS=["two","one"]
COMMANDS=[["interactive",f"warm-late-32704-{i:02}","decode","23"] for i in range(2)]


def compose(base,combined):
    files,parent=G["compose"](base,combined)
    entry=G["G"]["ENTRY"]
    require(digest(encode(parent))==PARENT and G["G"]["hashes"](files)==parent["files"],
            "unrecognized K32 source")
    allowed=",\n            ".join(json.dumps(c+[arm]) for c,arm in zip(COMMANDS,ARMS,strict=True))
    files[entry]=G["once"](files[entry].decode(),G["allowlist"](),allowed).encode()
    hashes=G["G"]["hashes"](files)
    require([f for f,h in hashes.items() if h!=parent["files"][f]]==[entry],"unexpected overlay")
    receipt=dict(schema=1,parent_stage=PARENT,parent_generator=GENERATOR,generator=digest(read(HERE/"stage.py")),
                 execution=parent["execution"],cache=parent["cache"],controls_sha256=parent["controls_sha256"],
                 commands=COMMANDS,arms=ARMS,files=hashes)
    return files,receipt


def bind(fn,**edits):
    return FunctionType(fn.__code__,dict(fn.__globals__,**edits),fn.__name__,fn.__defaults__)


check=bind(G["check"],compose=compose)
stage=bind(G["stage"],compose=compose,check=check)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--base",type=Path,default=ROOT.parent/"project-warm-interactive")
    cli.add_argument("--combined",type=Path,default=ROOT.parent/"project-combined")
    cli.add_argument("--out",type=Path)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    os.umask(0o077)
    require(args.out or not args.check,"--check requires --out")
    result=(check if args.check else stage)(args.base,args.combined,args.out) if args.out else compose(args.base,args.combined)[1]
    print(digest(encode(result)))
