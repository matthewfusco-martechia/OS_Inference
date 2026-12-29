"""One isolated 16×64×16 mixed-operand MPP projection screen."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"ProjectPromptOverlap"
PRIOR = {
    "probe.py":"dc440e4a33b1df0ffbf63dbb62d565989a66b2b00ab13619b4d4aac1f1b9d158",
    "Audit.inc":"2123373c0f1a736375229dcf32471a2358c7fc8a571dbe32ff805a2ac9b10f4f",
    "budget.py":"00ea1a5b2642d4e8a7e10cb208b829d5e77a0f89126b4c127cf494fcad283127",
}
for name, pin in PRIOR.items():
    p = PARENT/name
    if p.resolve()!=p or sha256(p.read_bytes()).hexdigest()!=pin:
        raise ValueError("Frozen comparator changed")
previous = runpy.run_path(str(PARENT/"probe.py"))
base, check, read, digest, encode, parse, literal, once, span = (previous[k] for k in
    ("base","check","read","digest","encode","parse","literal","once","span"))
PREVIOUS_STAGE = "3ce653a5d3b49fbc865f5f8b8f8232a658243dcde8166ae20decce43fbea245a"
check(digest(encode(previous["manifest"]()))==PREVIOUS_STAGE,"Comparator inventory")
PROBE = "mixedoperands"
TIMEOUT = 360
SOURCE = "470ce7bb6192856aef6bd8ed6e8a960e0474a5087e91881977e9b25433ce8533"
ABI = "a95851b3e58f598bf183d9734b8bbd03f45804efd89b803dd32865b6113f1f96"
G = runpy.run_path(str(HERE/"geometry.py"))
check(G["abi"]()==ABI and [G["verify"](k) for k in (5120,17408)]==[320,1088],"CPU basis")


def rebind(fn,**overrides):
    return FunctionType(fn.__code__,dict(fn.__globals__,**overrides),fn.__name__,fn.__defaults__,fn.__closure__)


def sections():
    block = read(HERE/"mixed.metal").decode().split("// @BEGIN\n")[1]
    start, body = block.split("// @STEP\n")
    step, finish = body.split("// @FINISH\n")
    check(start.count("16, 64, 16, false, true, true")==1 and step.count("mixedOp.run(")==1 and
          "metal::array<int,2>{1,72}" in step and "mixedC[f * 8 + p]" in finish,"Mixed descriptor")
    return start,step,finish


def mixed(header, fused=False):
    """The only change is the K16 call and how a complete N64 goes in and out."""
    name = "m5_gate_up_swiglu" if fused else "qmm_t_nax_staged_impl"
    old = span(header, "METAL_FUNC void "+name+"(", "\n}")
    anchor = "      const threadgroup T* ws ="
    end = "      STEEL_PRAGMA_UNROLL\n      for (short s = 0; s < BK / 16; s++) {"
    calls = old[old.index(anchor):old.index(end,old.index("BaseNAXFrag::mma("))]
    check(old.count("BaseNAXFrag::mma(")==calls.count("BaseNAXFrag::mma(")==1 and
          "for (short j = 0; j < BN / 16; j += 2)" in calls and
          "a_cur[s][m][1][c]" in calls and "a_next[" not in calls and
          "metal::bool_constant<true>{}" in calls,"Unexpected consumer")
    init,step,finish = sections()
    code = once(old,calls,step)
    code = once(code,"  Dtile.clear();\n","""  static_assert(BM == 64 && SM == 16 && BK == 64 && BN == 64
                && group_size == 64 && bits == 4 && BK_padded == 72,
                "One BF16 16x64x16 update per SIMD group");
"""+init)
    code = once(code,"  if (rows <= 0) {",finish+"  if (rows <= 0) {")
    check("BaseNAXFrag::mma(" not in code and code.count("threadgroup_barrier(")==2 and
          code.count("loader_w.fetch(")==code.count("loader_w.store(")==2 and
          code.index("mixedOp.run(")<code.index("= a_next[s]")<code.rindex("loader_w.store(")
          <code.rindex("threadgroup_barrier(")<code.index("Dtile.frag_at(0, f)[p]"),
          "Guard or consumer boundary")
    return once(header,old,code)


def metal(files):
    # Use the unmodified parent serialization and the diagnostic FP32 stores.
    # Replace the transform function itself. No rolling edits run.
    content = rebind(previous["metal"],rolling=mixed)(files).decode()
    content = once(content,"enum OverlapSource {","enum MixedSource {")
    witness = once(read(HERE/"witness.metal").decode(),"  // @BEGIN\n",sections()[0])
    check('"""###' not in witness and "\\###" not in witness,"Witness literal")
    return (content+'\nenum MixedBasis {\n    static let source = ###"""\n'+witness+'\n"""###\n}\n').encode()


def derived(files):
    raw = rebind(previous["derived"],metal=metal)(files)
    result = {}
    for path,content in raw.items():
        if path=="OverlapSource.swift":
            check(digest(content)==SOURCE,"Mixed header identity")
        elif path.startswith("Overlap"):
            content = content.replace(b"Overlap",b"Mixed")
            if path.endswith("Packed.swift"):
                text = once(content.decode(),"        let tile: Tile",
                            '        precondition(mode == "nax64" || mode == "naxlocal64")\n        let tile: Tile')
                content = text.encode()
        result[path.replace("Overlap","Mixed")] = content
    return result


# This runs before opening any model shards. A wrong layout, orientation,
# page stride, K ordering or prefix witness stops the attempt.
PREFLIGHT = '''
        let probeKernel = MLXFast.metalKernel(
            name: "oscilla_mixed_operand_basis",
            inputNames: ["witnessSeed"], outputNames: ["witnessRows"],
            source: MixedBasis.source, header: MixedSource.vector,
            ensureRowContiguous: true)
        let witness = probeKernel([MLXArray([UInt32(1)])], grid: (128,1,1),
            threadGroup: (128,1,1), outputShapes: [[16384]], outputDTypes: [.float32])[0]
        eval(witness)
        MLX.Stream.gpu.synchronize()
        let witnessHash = hash(witness)
        try emit(["device":gpu.name,"ram_bytes":ProcessInfo.processInfo.physicalMemory,
                  "mixed_basis_sha256":witnessHash])
        guard witnessHash == "@ABI" else { throw Failure("Mixed operand basis mismatch") }
'''.replace("@ABI",ABI)


def local_files():
    files = {k:v.replace(b"Overlap",b"Mixed") for k,v in previous["local_files"]().items()}
    files["build.sh"] = once(files["build.sh"].decode(),"bin=promptoverlap","bin="+PROBE).encode()
    bench = once(files["Bench.swift"].decode(),
                 '        try emit(["device":gpu.name,"ram_bytes":ProcessInfo.processInfo.physicalMemory])\n',"")
    files["Bench.swift"] = once(bench,"        let checkpoint = try Checkpoint(path)",
                               PREFLIGHT+"        let checkpoint = try Checkpoint(path)").encode()
    return files


# Timed and diagnostic adapters are the frozen parent adapters with symbol
# changes and a guard on the two supported modes. No vendor code is exported.
WRAPPERS = {
    "MixedPacked.swift":"f0066b49d1ea9b58580ad458b601c02eb91b261832dcb56f5766b94cc3bfafcf",
    "MixedFusion.swift":"f387930b2bbb0d012e8a9133300c625223455e798f752c083889b8ba9ff2b3f6",
    "Original32Packed.swift":"b7f2d87ea39549e066085101509fa5c718d2e5ca0e6cb4b018fb933cff8342e5",
    "Mixed32Packed.swift":"29f1abe699f62501aedaf44f678100b91865821df59390ce2b275bd473199bae",
    "Mixed32Fusion.swift":"1761b51d4187c213f7113583251c7ac485bcfe478a1d155889865cb9a2aabfaa",
}


def manifest():
    files = dict(base["CONTROL"],**WRAPPERS,**{k:digest(v) for k,v in local_files().items()})
    files["MixedSource.swift"] = SOURCE
    sources = {k:digest(read(HERE/k)) for k in ("probe.py","mixed.metal","witness.metal","geometry.py")}
    return dict(previous["manifest"](),staged=files,local=sources,
                prior_source=PRIOR,prior_stage=PREVIOUS_STAGE)


def layout(executable):
    plan = rebind(previous["layout"],manifest=manifest)(executable)
    return dict(plan,study="One cooperative BF16 input and a stride-72 threadgroup RHS v1",
                basis_sha256=ABI,basis_fp32_words=16384,mnk=[16,64,16],
                register_inputs=1,threads=128,shared_bytes=18432,
                scratch_reorder_bytes=0,release_authority=False)


def checked_line(line):
    # Verify the additional host field, then retain the original strict
    # replay and the SHA of the *unmodified* whole byte stream.
    obj = parse(line)
    if type(obj) is dict and "device" in obj:
        check(obj.pop("mixed_basis_sha256",None)==ABI,"ABI witness missing or wrong")
    return obj


def summarize(raw,clock,pin):
    result = rebind(previous["summarize"],parse=checked_line)(raw,clock,pin)
    return dict(result,mixed_basis_sha256=ABI,basis_fp32_words=16384,study="mixed-operands")


def bind(name,**settings):
    return rebind(base[name],PROBE=PROBE,TIMEOUT=TIMEOUT,**settings)


generated = rebind(previous["generated"],derived=derived,local_files=local_files,manifest=manifest)
stage = bind("stage",generated=generated)
inputs = bind("inputs",generated=generated,layout=layout)
register = bind("register",inputs=inputs)
replay = bind("replay",layout=layout,summarize=summarize)
run = rebind(previous["run"],bind=bind,inputs=inputs)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action",required=True)
    for name in ("stage","register","run","replay"):
        command = commands.add_parser(name)
        if name!="replay":
            command.add_argument("root",type=Path)
        if name!="stage":
            command.add_argument("out",type=Path)
        if name in ("run","replay"):
            command.add_argument("--pin",required=True)
        if name=="replay":
            command.add_argument("--evidence")
    args = parser.parse_args()
    if args.action=="stage":
        print(stage(args.root.resolve()))
    elif args.action=="register":
        print(register(args.root.resolve(),args.out))
    else:
        if args.action=="run":
            run(args.root.resolve(),args.out,args.pin)
        print(json.dumps(replay(args.out,args.pin,getattr(args,"evidence",None)),indent=2,allow_nan=False))
