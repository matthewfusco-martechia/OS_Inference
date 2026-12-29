"""One K32 binary, two query scales. Dry composition reads only pinned local sources."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PINS = {"ProjectLayerHistory/stage.py":"aa5d658768c2809e3659be129d6898aec27bde21f95206381cf83b1658e18a8c",
        "ProjectChoiceMargin/stage.py":"617d15e40b55919be5a9020afb260f394c2a2e3dd8b5648ced3f23c3938cc84e"}
for name,pin in PINS.items():
    path = HERE.parent/name
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("Changed source generator")
L,M = (runpy.run_path(str(HERE.parent/name)) for name in PINS)
once,check,digest,read,order,active = (L[k] for k in ("once","check","digest","read","order","active"))
BASE,KIT = M["BASE"],M["KIT"]
MODES = ("stock","scaled")
SCALES = (0x3db504f3,0x3d8b22ca)
KEY = "OS_ORDER_SCALE"


def backend(s):
    # Keep every pipeline and the actual GQA5 shader unchanged. Witness the
    # same Params storage used by all 40 dispatches in each ring slot.
    s = once(s,"    bool packedCache = false;","""    Buffer scaleProof = nil;
    uint32_t scaled = 0;
    bool packedCache = false;""")
    s = once(s,"bool packed) override {","bool packed, OscBuffer choices) override {")
    a = "        packedCache = packed;"
    s = once(s,a,"""        require(packed && capacity == 33792 && c.vocab == 151936 && c.layers == 40 &&
                c.heads == 40 && c.kv_heads == 8 && c.yarn_factor == 4 && frequencies != nil &&
                cache.empty() && choices.bytes == 16384 && choices.data, "Scale profile");
        scaled = *static_cast<const uint32_t *>(choices.data);
        require(scaled < 2 && defaults.scale == 0x1.6a09e6p-4f, "Scale selector");
        scaleProof = wrap(choices.data, choices.bytes);
"""+a)
    s = once(s,"        cache.clear();","        scaleProof = nil;\n        cache.clear();")
    a = "        if (packedCache && !p->blocks) p->blocks = 32;"
    s = once(s,a,a+"""
        require(scaleProof && packedCache && p->forced == -1 && step < 63 &&
                position == 32704 + step && p->gqa == 5 && p->blocks > 0, "Free feedback");
        if (scaled) p->scale = 0x1.164594p-4f;""")
    a = "        [enc endEncoding];"
    return once(s,a,a+"""
        auto b = [cb blitCommandEncoder];
        require(b != nil, "Scale witness");
        const NSUInteger slot = 64 * (step + 1);
        [b copyFromBuffer:parameters sourceOffset:256*s toBuffer:scaleProof destinationOffset:slot size:16];
        [b copyFromBuffer:parameters sourceOffset:256*s+offsetof(Params,scale)
                 toBuffer:scaleProof destinationOffset:slot+16 size:4];
        [b copyFromBuffer:parameters sourceOffset:256*s+offsetof(Params,gain)
                 toBuffer:scaleProof destinationOffset:slot+20 size:4];
        [b copyFromBuffer:parameters sourceOffset:256*s+offsetof(Params,blocks)
                 toBuffer:scaleProof destinationOffset:slot+24 size:4];
        [b copyFromBuffer:tokens sourceOffset:4*s toBuffer:scaleProof destinationOffset:slot+28 size:4];
        [b copyFromBuffer:results sourceOffset:4*s toBuffer:scaleProof destinationOffset:slot+32 size:4];
        [b copyFromBuffer:tokens sourceOffset:4*p->next toBuffer:scaleProof destinationOffset:slot+36 size:4];
        [b endEncoding];""")


def render(source):
    files,base = L["original"](Path(source).resolve(strict=True))
    template = read(HERE/"Scale.swift.in")
    helper = read(HERE.parent/"ProjectActiveKV/ActiveKV.swift")+b"\n"+template
    cli = order["COMMAND"]
    key = "32704/"+L["DICT"]
    prompts = {key:base["prompts"][key],**{"32704/"+k:v for k,v in order["INPUTS"].items()}}
    def edit(path,fn):
        files[path] = fn(files[path].decode()).encode()
    for k in ("Engine.cpp","include/OscillaEngine.h"):
        a = "uint32_t first, uint32_t limit, OscEmit"
        edit(BASE+k,lambda s:once(s,a,"OscBuffer choices, "+a))
    edit(BASE+"Backend.hpp",lambda s:once(s,"bool packed) = 0;","bool packed, OscBuffer choices) = 0;"))
    edit(BASE+"Engine.cpp",lambda s:once(s,"gpu.begin(kv, capacity, first, packed);",
        """require(count == 32704 && limit == 64 && packed, "Fresh scale study");
        gpu.begin(kv, capacity, first, packed, choices);"""))
    edit(BASE+"Metal/MetalBackend.mm",backend)
    edit(KIT+"PromptReader.swift",lambda s:once(M["reader"](s,active,helper.decode()),
                                               "try ChoiceMargin()","try ScaleProof()"))
    edit(KIT+"Oscilla.swift",M["session"])
    table = order["table"]
    s = once(files[cli].decode(),table(base["prompts"]).decode(),table(prompts).decode())
    s = once(M["cli"](s,active),'let mode = env["OS_CHOICE_MARGIN"], ["off","on"].contains(mode)',
             'let mode = env["OS_ORDER_SCALE"], ["stock","scaled"].contains(mode)')
    files[cli] = once(s,'output["choice"]','output["scale_probe"]').encode()
    hashes = {k:digest(v) for k,v in files.items()}
    changed = {k for k in hashes if hashes[k]!=base["output"][k]}
    check(changed=={cli,KIT+"PromptReader.swift",KIT+"Oscilla.swift",BASE+"Engine.cpp",
                    BASE+"include/OscillaEngine.h",BASE+"Backend.hpp",BASE+"Metal/MetalBackend.mm"},
          "Changed source set")
    gen = {**base["generator"],**L["PINS"],**PINS,"ProjectEarlyRetrieval/stage.py":M["EARLY"],
           "ProjectOrderRobustness/Scale.swift.in":digest(template),
           "ProjectOrderRobustness/stage.py":digest(read(HERE/"stage.py"))}
    m = dict(base,profile="order-scale",k32_parent=L["BASE"],generator=gen,output=hashes,
             modes=MODES,scale_bits=SCALES,prompts=prompts,witness_bytes=16384,audit_format="oscilla-kv-v1")
    return files,(json.dumps(m,sort_keys=True,separators=(",",":"))+"\n").encode()


stage = L["bind"](L["stage"],render=render)
if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    print(stage(args.source,args.out,args.check))
