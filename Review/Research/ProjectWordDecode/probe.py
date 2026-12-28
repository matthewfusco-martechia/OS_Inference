"""Compare only the packed-word extraction in the M5 gate, up and down routines."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
BASIS = HERE.parent/"ProjectProducers/probe.py"
PIN = "23ea6543010c94e50c908f66c02493fbfee836568a389e10ac94894c9e17e8f8"
if BASIS.is_symlink() or sha256(BASIS.read_bytes()).hexdigest()!=PIN:
    raise ValueError("unregistered timing and verification contract")
prior = runpy.run_path(str(BASIS))
base, palette = prior["base"], prior["palette"]
check, read, digest, encode, literal, once = (prior[k] for k in
    ("check","read","digest","encode","literal","once"))
PROBE = "worddecode"
BUILD = once(base["BUILD"].decode(), "bin=devicematrix", "bin="+PROBE).encode()
HEADER = "d956d71e922ab382e1c6c1fc94a50075bfc9ba3e072df8fbace4ac73083834fa"


def replacement(vector):
    opening = 'static_assert(bits == 4 && group_size == 64 && BCOLS == 64, "affine4 only");'
    anchor = "    const float sk = float(scale);\n"
    check(vector.count(opening)==1, "unexpected affine loader")
    a = vector.index(anchor,vector.index(opening))+len(anchor)
    b = vector.index("\n  }\n};",a)
    original = vector[a:b]
    check(original.count("uint4(raw[u]) >> lane")==1 and
          original.count("s * float4(")==2 and original.count("out4[")==2 and
          "0.0625f" in original, "unexpected packed vector store")
    body = read(HERE/"unpack.metal").decode().rstrip()
    check('"""###' not in body and "\\###" not in body and "\0" not in body, "invalid literal")
    return once(vector,original,body)


def header(packed, fusion):
    # Same weight sources, activation expression, tile indices, barriers and accumulation order.
    vector = replacement(literal(packed,"vector"))
    audit = literal(fusion,"helper")
    audit = once(audit, "    device U* y,", "    device U* y,\n    device float* gateCheck, device float* upCheck,")
    active = "  NAXTile<bfloat16_t, 1, 2> active;"
    audit = once(audit,active,palette["AUDIT"]+active)
    return ('enum WordSource {\n    static let vector = ###"""\n'+vector+
            '\n"""###\n    static let audit = ###"""\n'+audit+'\n"""###\n}\n').encode()


def swift():
    adapter = read(prior["PALETTE"]/"Palette.swift",prior["PINS"]["Palette.swift"]).decode()
    check(adapter.count('"palette_')==3 and adapter.count("PaletteSource.")==4, "changed bindings")
    return adapter.replace('"palette_', '"worddecode_').replace("PaletteSource.","WordSource.").encode()


def manifest():
    original = base["manifest"]()
    staged = dict(base["CONTROL"])
    staged.update({"Bench.swift":original["staged"]["Bench.swift"],"build.sh":digest(BUILD),
                   "Word.swift":digest(swift()),"WordSource.swift":HEADER})
    return dict(original, staged=staged, producer_contract=PIN, frozen_driver=palette["PINS"],
                adapter=prior["PINS"], local={p:digest(read(HERE/p)) for p in ("probe.py","unpack.metal")})


def generated(root):
    parent = base["generated"](root)
    files = {k:parent[k] for k in [*base["CONTROL"],"Bench.swift"]}
    files.update({"build.sh":BUILD,"Word.swift":swift(),
                  "WordSource.swift":header(files["M5PackedSource.swift"],files["M5UnifiedFusionSource.swift"])})
    meta = manifest()
    check(meta["staged"]=={k:digest(v) for k,v in files.items()}, "unexpected generated source")
    files["manifest.json"]=encode(meta)
    return files


def layout(executable):
    plan = prior["layout"](executable)
    return dict(plan, stage=manifest(), study="Mask both sets of four codes at word width",
                threads={"control":128,"candidate":128,"coefficient_audit":128},
                clock="Host completion ns including word masks, affine4, NAX, SwiGLU and sync")


def summarize(raw, clock, pin):
    # Apply the exact same gates as the producer comparison. Ignore its stage descriptor.
    return dict(prior["summarize"](raw,clock,pin),
                scope="Whole-word masks, actual weights and synthetic activations. Per-call MLX "
                      "allocation only. A passing block needs a fresh first-token trial.")


def bind(name, **settings):
    source=base[name]
    return FunctionType(source.__code__,dict(source.__globals__,PROBE=PROBE,**settings),
                        source.__name__,source.__defaults__)


inputs=bind("inputs",generated=generated,layout=layout)
stage=bind("stage",generated=generated)
register=bind("register",inputs=inputs)
run=bind("run",inputs=inputs)
replay=bind("replay",layout=layout,summarize=summarize)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="action",required=True)
    for name in ("stage","register","run","replay"):
        command=commands.add_parser(name)
        if name!="replay":
            command.add_argument("root",type=Path)
        if name!="stage":
            command.add_argument("out",type=Path)
        if name in ("run","replay"):
            command.add_argument("--pin",required=True)
        if name=="replay":
            command.add_argument("--evidence")
    args=parser.parse_args()
    if args.action=="stage":
        print(stage(args.root.resolve()))
    elif args.action=="register":
        print(register(args.root.resolve(),args.out))
    else:
        if args.action=="run":
            run(args.root.resolve(),args.out,args.pin)
        print(json.dumps(replay(args.out,args.pin,getattr(args,"evidence",None)),indent=2,allow_nan=False))
