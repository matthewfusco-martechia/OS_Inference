"""Construct the approved V64 diagonal entirely from source, without loading any answer files."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType, SimpleNamespace

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
R=ROOT/"Research"
OLD=ROOT/"Review/Research"
V=R/"ValueDiagonals"
A=R/"MixedStateAudit"
BASE="0d9cf7e3d0b9694d883a826346a3cbcb112a036ffe4cf128876154cc470fc0f8"
CONTROL="k32-v64-prompt-vfix1"
PINS={
    R/"ValueBacking/overlay.py":"6478eb5d8463cd67469a12649a79f83de6c9a94ba7d7526d528675274b05d6ef",
    R/"ValueBacking/Backing.swift.in":"990e577a5eda3190e0c070fe49ddae7774c16f348c8b8cc29a6cbc8a0f6b113f",
    R/"ValueBacking/review.py":"76884533a896ff84442f0bf62106f077df0fa0d6985198161e6c52a7b81de16b",
    R/"RecoveryFrontier/repair.py":"b1a38bce0a616f33f8175aeb30fa2f075a91e2ae27688b9e1e425fe3ef1ad2a5",
    R/"RecoveryFrontier/frontier.py":"b798d90c807378d17be4822157218310fad04a751a56c22f0dca2f3810f586f4",
    R/"MixedTailOwnership/stage.py":"088bd323657fa2354b9186c211fa2a6c682e05cf3890bc39e13315764c94fe0c",
    R/"MixedProbeHost/Command.swift.in":"ce14e8efc425cfac7872e3283b70a4cb814c4ce4e4f635b1a8f2f5b60ba75477",
    R/"MixedWriteProof/stage.py":"546f0f996a4862fe595d4f4cf06556c152587d2d476f85c4ba6144362d082503",
    A/"bind.py":"2b27fcdb67514fe6128d696b447eb295a60d7423d6a9cd0f25ceb27e3f4938d1",
    OLD/"ProjectG32Host/stage.py":"ea4d797dab2956c86fe779934454d9c66c41a3c52d3172ae1ea60a77b92dfc4f",
    OLD/"ProjectCrossHistory/stage.py":"55ce1d4b3d616b2a221a659089e609ff8f1f4073733b3a56d9446bf3959be95e",
}


def need(ok,why):
    if not ok:
        raise ValueError(why)


def sha(x):
    return sha256(x).hexdigest()


def encode(x):
    return (json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def pin(x):
    return sha(encode(x))


def checked(p,h):
    need(p.resolve(strict=True)==p and p.is_file(),"source path")
    raw=p.read_bytes()
    need(sha(raw)==h,"source drift "+p.name)
    return raw


def module(p):
    checked(p,PINS[p])
    return runpy.run_path(str(p))


def bind(fn,**g):
    return FunctionType(fn.__code__,dict(fn.__globals__,**g),fn.__name__,fn.__defaults__,fn.__closure__)


def redirect(path,replacement,others):
    def loader(f):
        path_in=Path(f)
        if path_in==path:
            return replacement
        need(path_in in others,"unregistered source")
        return runpy.run_path(str(path_in))
    return SimpleNamespace(run_path=loader)


O=module(R/"ValueBacking/overlay.py")
PINS.update({V/k:v for k,v in O["OLD_PINS"].items()})
for path,h in PINS.items():
    checked(path,h)
D=module(V/"stage.py")
for k in D["INPUTS"]:
    D["read"](k)
W=module(R/"MixedWriteProof/stage.py")
T=module(R/"MixedTailOwnership/stage.py")
B=module(A/"bind.py")
BACK=module(OLD/"ProjectG32Host/stage.py")
L=module(OLD/"ProjectCrossHistory/stage.py")
PROMPTS={k:BACK["PROMPTS"]["32704/"+k] for k in ("baseline","held_out_dictionary")}
PROMPTS.update(L["PROMPTS"])
need(tuple(PROMPTS)==("baseline","held_out_dictionary","original","sham","exchange") and
     PROMPTS["original"]==D["PROMPT"] and len(set(PROMPTS.values()))==5,"controls")
COMMAND=BACK["COMMAND"]
PACKED=BACK["PROMPT"]
CORE=BACK["CORE"]


def table(items):
    return "\n".join('        "'+k+'": "'+v+'",' for k,v in sorted(items.items()))


def support():
    # The frozen bind generator consumes ONLY the five prompt digests from anchors().
    # Reconstruct them from two reviewed source tables, requiring the original output pin.
    B["checked"](A/"check.py")
    a=runpy.run_path(str(A/"check.py"))
    need(tuple(a["CONTROLS"])==tuple(PROMPTS),"layout order")
    anchors={k:{"score":{"prompt":v}} for k,v in PROMPTS.items()}
    loader=redirect(A/"check.py",dict(a,anchors=lambda:anchors),[R/"LongContextRecovery/components.py"])
    get=bind(B["sources"],runpy=loader)
    b=dict(B,sources=get,receipt=bind(B["receipt"],sources=get))
    src=bind(T["sources"],runpy=redirect(A/"bind.py",b,[R/"MixedTailOwnership/native.py"]))
    receipt=bind(T["receipt"],sources=src)()
    need(sha(W["encode"](receipt))==W["BASE"],"different generated tail")
    body=src()
    need(receipt["outputs"]=={k:sha(v) for k,v in body.items()},"tail drift")
    for k,h in W["SUPPORT"].items():
        body[CORE+k]=checked(ROOT/"Review"/CORE/k,h)
    template=checked(R/"MixedProbeHost/Command.swift.in",PINS[R/"MixedProbeHost/Command.swift.in"]).decode()
    for key,value in (("@PROMPTS@",table(PROMPTS)),("@MODEL@",table(BACK["MODEL"])),
                      ("@CHECKPOINT@",D["CHECKPOINT"])):
        template=O["once"](template,key,value)
    body[COMMAND]=template.encode()
    return body


def parent():
    files=support()
    # The original host supplies five static support files and the same CLI template.
    # The diagonal stage replaces the other seven translation units with Tail sources.
    def fetch(k):
        if k==D["TAIL"]:
            return dict(T,sources=lambda:{})
        return D["module"](k)
    original=bind(D["sources"],parent=lambda:{"sources":lambda:dict(files)},module=fetch)()
    need(len(original)==13 and len(files)==13,"inventory")
    for k,fn in ((PACKED,O["swift"]),(CORE+"Metal/MetalBackend.mm",O["native"])):
        original[k]=fn(original[k].decode()).encode()
    return original
