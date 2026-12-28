"""Packed NAX with 16 affine levels shared across half of a SIMD group."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"ProjectDeviceMatrix"
PROBE = "paletteprobe"
PINS = {
    "probe.py":"8d3bb437b03b56b943034ffeefc602645aedf76e47449dc7bc95c90500cc0176",
    "Bench.swift":"a626e6d190455ab1dc087302be932bef9c018292b29c8d81f49c8f10843be321",
    "DeviceMatrix.swift":"a42b374c9c2784d95f8715ce710e0fcb2ca5e8265d96d0091387b055d207e661",
    "device.metal":"0b7951ca1675bb41bc767d380bcdc448c3eb1b00e0d76256d944e96970437f89",
    "evidence/mtx-02/records/samples.jsonl":"30e04af176712977ab7e7341ccd07682cf813927f34c9ac9fc21835e7b11ca9c",
}
HEADER = "b73d46aa88532711f3c1ae7f28e938d7e411c7ccfd9f82dd75969a32964843e3"
for name,pin in PINS.items():
    path = BASE/name
    if path.is_symlink() or not path.is_file() or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("Changed control "+name)
base = runpy.run_path(str(BASE/"probe.py"))
check,read,encode,digest,parse = [base[k] for k in ("check","read","encode","digest","parse")]
BUILD = base["BUILD"].replace(b"bin=devicematrix",b"bin=paletteprobe")
PROOFS = [parse(line) for line in read(BASE/"evidence/mtx-02/records/samples.jsonl").splitlines()]
check(len(PROOFS)==12 and BUILD.count(b"bin=paletteprobe")==1,"Probe ABI")

# The actual timed fused operation uses the original SwiGLU helper unchanged.
# The separate audit build additionally writes its two FP32 accumulators.
AUDIT = """
  NAXTile<float,1,2> gateAudit;
  NAXTile<float,1,2> upAudit;
  STEEL_PRAGMA_UNROLL
  for (short z = 0; z < 2; ++z) {
    gateAudit.frag_at(0,z) = Dtile.frag_at(0,z);
    upAudit.frag_at(0,z) = Dtile.frag_at(0,z+2);
  }
  const int offsetAudit = (y_row + sm) * N + y_col;
  gateAudit.store_rows(gateCheck + offsetAudit, N, short(rows));
  upAudit.store_rows(upCheck + offsetAudit, N, short(rows));
"""


def literal(blob,key):
    marker = '    static let '+key+' = ###"""\n'
    text = blob.decode()
    check(text.count(marker)==1,"Missing Metal literal "+key)
    return text.split(marker,1)[1].split('\n"""###',1)[0]


def once(text,old,new):
    check(text.count(old)==1,"Unexpected anchor "+old[:35])
    return text.replace(old,new)


def make_header(packed,fusion):
    before = literal(packed,"vector")
    start = before.index("struct QuantizedBlockLoaderStaged {")
    end = before.index("\n};",start)+3
    original = before[start:end]
    check("uint32_t raw[n_words]" in original and "sk * 0.0625f" in original,
          "Expected staged affine vector loader")
    # The replacement starts after the same argument list. No change to
    # the producer or consumer schedule, geometry, tile or matrix arithmetic.
    header = once(before,original,read(HERE/"loader.metal").decode().rstrip())
    audit = literal(fusion,"helper")
    audit = once(audit,"    device U* y,","    device U* y,\n    device float* gateCheck, device float* upCheck,")
    anchor = "  NAXTile<bfloat16_t, 1, 2> active;"
    audit = once(audit,anchor,AUDIT+anchor)
    for text in (header,audit):
        check('"""###' not in text and "\\###" not in text and "\0" not in text,"Unsafe Metal literal")
    return ('enum PaletteSource {\n    static let vector = ###"""\n'+header+
            '\n"""###\n    static let audit = ###"""\n'+audit+'\n"""###\n}\n').encode()


def manifest():
    original = base["manifest"]()
    files = dict(base["CONTROL"])
    files["Bench.swift"] = original["staged"]["Bench.swift"]
    files["Palette.swift"] = digest(read(HERE/"Palette.swift"))
    files["PaletteSource.swift"] = HEADER
    files["build.sh"] = digest(BUILD)
    return dict(original,staged=files,frozen_driver=PINS,
                local={k:digest(read(HERE/k)) for k in ("Palette.swift","loader.metal","probe.py")})


def generated(root):
    parent = base["generated"](root)
    files = {k:parent[k] for k in [*base["CONTROL"],"Bench.swift"]}
    files.update({"build.sh":BUILD,"Palette.swift":read(HERE/"Palette.swift"),
                  "PaletteSource.swift":make_header(files["M5PackedSource.swift"],
                                                   files["M5UnifiedFusionSource.swift"])})
    meta = manifest()
    check(meta["staged"]=={k:digest(v) for k,v in files.items()},"Unexpected stage digest")
    files["manifest.json"] = encode(meta)
    return files


def layout(executable):
    plan = base["layout"](executable)
    return dict(plan,stage=manifest(),study="affine4 SIMD palette",
                primary="all",exploratory="block",
                clock="Host completion ns including packed weights, register palette, staging and all synchronization",
                oracle="MLX dequantized BF16, packed FP32, fused accumulator audit, all prior mtx-02 MLX hashes",
                advance="Both lengths, all branches exact, all-three palette projections, >=3% exclusive "
                        "wait proxy, >=4/6 shape wins including >=2/3 full. No exploratory promotion.")


def summarize(raw,clock,pin):
    # Use every previous field, arithmetic and clock check. The added
    # constraints bind the formerly unarchived intermediate and down words.
    result = base["summarize"](raw,clock,pin)
    actual = [parse(line) for line in raw.splitlines()]
    fields = ("device","ram_bytes","layer","m","input","seed","weights","refs","guards")
    for row,previous in zip(actual,PROOFS):
        check(all(row[k]==previous[k] for k in fields),"Changed checkpoint, geometry or MLX outputs")
    for name,(full,_) in [(str(n),v) for n,v in base["SPECS"].items()]:
        length = result["lengths"][name]
        rows = [r for r in actual if r["m"] in (full,full-1)]
        for role,stats in length["stats"].items():
            if stats["eligible"]:
                pairs = [r["times"][role][j:j+2] for r in rows for j in range(2,10,2)]
                check(len(pairs)==24,"Unbalanced timing pairs")
                stats["pairs_won"] = sum(sorted(p)[1][1]<sorted(p)[0][1] for p in pairs)
                stats["measured_growth_max_bytes"] = [max(b for p in pairs for arm,_,b in p if arm==i)
                                                       for i in (0,1)]
        length["passed"] = length["stats"]["all"].get("clears_threshold",False)
    return dict(result,primary="all",primary_exact=result["all_exact"],exploratory="block",
                advance_primary=result["all_exact"] and all(r["passed"] for r in result["lengths"].values()),
                scope="Packed NAX, staged decoder only. Synchronized host ns. MLX growth excludes process "
                      "footprint. Prior AC profile provides an extrapolation, not whole-request timing.")


# Reuse the pinned host safeguards without modifying the parent module.
# Bind a fresh namespace for each runner. Every input and replay invokes
# this study's own layout, source generator and summary.
def bind(name,**bindings):
    f = base[name]
    return FunctionType(f.__code__,dict(f.__globals__,PROBE=PROBE,**bindings),f.__name__,f.__defaults__)


inputs = bind("inputs",generated=generated,layout=layout)
stage = bind("stage",generated=generated)
register = bind("register",inputs=inputs)
run = bind("run",inputs=inputs)
replay = bind("replay",layout=layout,summarize=summarize)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode",required=True)
    for name in ("stage","register","run","replay"):
        sub = modes.add_parser(name)
        if name!="replay":
            sub.add_argument("root",type=Path)
        if name!="stage":
            sub.add_argument("out",type=Path)
        if name in ("run","replay"):
            sub.add_argument("--pin",required=True)
        if name=="replay":
            sub.add_argument("--evidence")
    args = parser.parse_args()
    if args.mode=="stage":
        print(stage(args.root.resolve()))
    elif args.mode=="register":
        print(register(args.root.resolve(),args.out))
    else:
        if args.mode=="run":
            run(args.root.resolve(),args.out,args.pin)
        print(json.dumps(replay(args.out,args.pin,getattr(args,"evidence",None)),indent=2,allow_nan=False))
