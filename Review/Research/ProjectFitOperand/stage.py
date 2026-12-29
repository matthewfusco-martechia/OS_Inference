"""Pure K32 source composition. No compilation or launch."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIT = "86f1d2f983e3c769165f4c9cc3fa4dd0457fcfd29b5edc7e65d982e5d80facfa"
G32 = "8c249f43a33f157e0138fcfec505309873f591947d86e5f0355267a3d9f5fe64"
SELECT = "43ea27c8a71e2edf73c74a49b2d10134117f1a8cf31752bfea274c3fcdcf9883"
PLAN = "da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10"
BASE = "82da699b311446c61e414d65218d9aff48cb74c454df8350c0c539bda2427637"
KERNEL = "Sources/OscillaEngine/Metal/LongContext.hpp"
READER = "Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift"
STOCK = {KERNEL:"7a001f5cb98c58af5a7bfb7d172794cf451b231507006e8a9cfe1a4ce196937c",
         READER:"0e0a5cf4e77fcb405eca146089f5b6b51ebab88dd4f8d120d717aa44a3978e0c"}
K32 = {KERNEL:"4435d7d6ad0c4e540e502d295e4173dcaa62f9e7bed2ef7f162791aafe54f4be",
       READER:"b43c015a302d217a4e1da2a7669aa6c8c5f2b262dcb47684574cb88c59f9ca17"}
OBJECTS = [s+".o" for s in ("Cmlx ComplexModule Crypto EventSource Hub HuggingFace InternalCollectionsUtilities "
    "Jinja MLX MLXLLM MLXLMCommon MLXNN MLXOptimizers Numerics OrderedCollections OscillaKernels "
    "RealModule Tokenizers _NumericsShims yyjson").split()]
# Avoid the two additional vectors with a half-integer code decision.
INDICES = [i for i in range(66) if i not in (35,55)]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(v):
    return (json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def read(p, pin=None):
    check(p.resolve()==p and p.is_file(), "missing or redirected "+p.name)
    data = p.read_bytes()
    check(pin is None or digest(data)==pin,"changed "+p.name)
    return data


def save(p, raw):
    with p.open("xb") as f:
        os.fchmod(f.fileno(),0o600)
        f.write(raw)


fit_file = HERE.parent/"ProjectRecoveryCriteria/fit.py"
read(fit_file,FIT)
F = runpy.run_path(str(fit_file))
H = F["pinned"]("ProjectG32Metal/probe.py", F["PACKER"])


def releases():
    p = json.loads(read(ROOT/"docs/prefill/project-cycle2/evidence/k32-02/data/plan.json",PLAN))
    objects = dict(zip(OBJECTS,p["objects"],strict=True))
    check(p["stage"]["k32"]==BASE and p["build_inputs"]["k32"] ==
          digest(encode(dict(objects=objects,stage=BASE))),"K32 objects")
    return objects


def corpus():
    words = list(F["synthetic"]())
    return [words[i] for i in INDICES]


def tap(header):
    # One writer per KV channel. In generic, five query lanes use the same key.
    m = header.split('R"metal(\n')[1].split(')metal";')[0]
    bound = "constant float& scale [[buffer(12)]],"
    load = "float4 key = osc_unpack_narrow(kc, ks, kb, index, lane);"
    check(m.count(bound)==m.count(load)==2,"reader anchors")
    m = m.replace(bound,bound+" device float4 *witness [[buffer(13)]],")
    store = "witness[(group.x * length + t)*32 + lane] = key;"
    first,second,third = m.split(load)
    return ("#include <metal_stdlib>\n#include <metal_simdgroup>\nusing namespace metal;\n"
            + first+load+"\n        if (tid.y == 0) "+store+second+load+"\n        "+store+third)


def generate(root=ROOT):
    root = Path(root).resolve()
    svc = F["pinned"]("ProjectSelective/stage.py",SELECT)
    g = F["pinned"]("ProjectG32Metal/stage.py",G32)
    raw = {k:read(root/k,v).decode() for k,v in STOCK.items()}
    kernel = svc["kernel"](raw[KERNEL],g["_metal"](raw[KERNEL]),32)
    prompt = svc["prefill"](raw[READER],32,64)
    check({KERNEL:digest(kernel.encode()),READER:digest(prompt.encode())}==K32,"staged K32 drift")
    begin = prompt.index("func attentionInput(")
    attention = prompt[begin:prompt.index("\n        return (attentionInput(k",begin)]
    line, = [s.strip() for s in prompt.splitlines() if "let part = quantized(x," in s]
    probe = read(HERE/"Probe.swift.in").decode()
    for key,value in [("@ATTENTION_INPUT@",attention),("@QUANTIZED@",line)]:
        check(probe.count(key)==1,"probe anchors")
        probe=probe.replace(key,value)
    words = ",".join(str(x) for group in corpus() for x in group)
    source = ('let sampleWords:[UInt16]=['+words+']\nlet decoderMSL = #"""\n'+tap(kernel)+
              '\n"""#\nlet fitMSL = #"""\n'+read(HERE/"Fit.metal").decode()+'\n"""#\n')
    files={"Probe.swift":probe.encode(),"Sources.swift":source.encode()}
    receipt=dict(schema=1,study="fit-operand",source=STOCK,transformed=K32,k32=BASE,plan=PLAN,
        selector=SELECT,g32=G32,pack=F["PACKER"],cpu=FIT,groups=INDICES,release=releases(),
        mlx_quantized=H["QUANTIZED"],generator={name:digest(read(HERE/name))
        for name in ("Probe.swift.in","Fit.metal","stage.py")},output={k:digest(v) for k,v in files.items()})
    files["stage.json"]=encode(receipt)
    pin=digest(files["stage.json"])
    files["Identity.swift"]=('let stagePin = "'+pin+'"\n').encode()
    return files,pin


def slot(path):
    path=Path(path).absolute()
    check(path.resolve()==path and ".build" in path.parent.parts,"private .build path required")
    return path


def stage(out=None,root=ROOT):
    files,pin=generate(root)
    if out is not None:
        path=slot(out)
        path.mkdir(parents=True,mode=0o700)
        for name,raw in files.items():
            save(path/name,raw)
    return pin


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    print(stage(a.out,a.root))
