"""One isolated affine4 panel collective. No production or model-path edits."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"ProjectMixedOperands"
PINS = {
    "probe.py":"f03918fc7e09aedf1efb4e81cf9afa7dc6dda5d907241f9e05c4dd9d832fe55d",
    "mixed.metal":"51da9b3362cb00593ef2d10c65d2be7444a8da1fc20793ac8f1bda01db0daf2b",
    "witness.metal":"f098ae0079dbbc2b74f953ed55edb919d57afc8ed1f7726b2d20bac64c688570",
    "geometry.py":"183f7ee0954da42aa84abea3c16513e09fb8e984c96cabda7dc9704b41e5185e",
}
for path,pin in PINS.items():
    f = PARENT/path
    if f.resolve()!=f or sha256(f.read_bytes()).hexdigest()!=pin:
        raise ValueError("Frozen comparator changed")
old = runpy.run_path(str(PARENT/"probe.py"))
base, rolling, check, read, digest, encode, parse, literal, once, span, rebind = (
    old[k] for k in ("base","previous","check","read","digest","encode","parse",
                     "literal","once","span","rebind"))
PARENT_STAGE = "81b9d35ca66d1b2f2ca9221006e980009e28d7d2c9504b25d6abe882ba8dcba7"
check(digest(encode(old["manifest"]()))==PARENT_STAGE,"Wrong comparison stage")
G = runpy.run_path(str(HERE/"proof.py"))
BASIS = "e909c94dbaa954ebf441b1e6746a32ad3ac0a2e007eb562299b68eb6edd8bbfe"
check(G["basis"]()==BASIS,"dyadic oracle")
PROBE = "matrixplan"
TIMEOUT = 360
DERIVED = {
    "PlannedPacked.swift":"7ef8527c1373f52f386d9f91f719d3b7418d0e250caa02b699a75d61a0987ff5",
    "PlannedFusion.swift":"7c1ad76881d97803a6a562d63252a3997ca1665d0e1528a3052152d68db06c36",
    "Original32Packed.swift":"b7f2d87ea39549e066085101509fa5c718d2e5ca0e6cb4b018fb933cff8342e5",
    "Planned32Packed.swift":"f23e6221943ae8f3eed0359af2e183185e095ec28aa2a84841fba21f1397ace3",
    "Planned32Fusion.swift":"91cbe39a7f3d17e721c7615f4fa59c7c974831caacb9aa98bf681254bcd761a7",
    "PlannedSource.swift":"2ca08c0d08075e463da0b21090a84f0051460cfeba7da9fc908bf011edc8b122",
}


def sections():
    left,rest = read(HERE/"panel.metal").decode().split("// @BEGIN\n")[1].split("// @STEP\n")
    step,rest = rest.split("// @PLAIN\n")
    store,rest = rest.split("// @PAIR\n")
    pair,audit = rest.split("// @AUDIT_CODE\n")
    check("64, 64, 64, false, true, true" in left and
          "metal::execution_simdgroups<4>" in left and
          step.count("panelOp.run(")==1 and "metal::array<int,2>{1,72}" in step and
          "metal::array<int,2>{1,K}" in step and "if (" not in step,"Collective")
    return left,step,store,pair,audit


def collective(header,fused=False,audit=False):
    # Keep the pinned source prefix, tile swizzle, incoming pointers and
    # actual affine4 loader. The two-bank pipeline remains group uniform.
    check(fused or not audit,"Audit expects fused helper")
    fn = "m5_gate_up_swiglu" if fused else "qmm_t_nax_staged_impl"
    body = span(header,"METAL_FUNC void "+fn+"(","\n}")
    start = body[:body.index("  // This simdgroup's rows")]
    pre = span(body,"  loader_w.fetch(0);","  if (rows > 0)")
    loop = span(body,"  threadgroup_barrier(","    if (rows > 0)")
    swap = span(body[body.index("BaseNAXFrag::mma("):],"    if (more) {","\n\n  if (rows <= 0)")
    decl,step,store,pair,insert = sections()
    check(body.count("BaseNAXFrag::mma(")==1 and "const int y_row = tid.y * BM;" in start
          and "loader_w.fetch(k + BK);" in loop and "k += BK, it++" in loop
          and "loader_w.store(Ws + ((it + 1) & 1) * tile_size" in swap,
          "Original loader/bank boundaries")
    if audit:
        start = once(start,"    device U* y,",
                     "    device U* y,\n    device float* gateCheck, device float* upCheck,")
    if fused:
        store = once(pair,"        // @AUDIT\n",insert if audit else "")
        check(span(body,"      const auto e =","      active.frag_at") in store,
              "SwiGLU arithmetic drift")
    code = start+"""  static_assert(BM == 64 && SM == 16 && BK == 64 && BN == 64 &&
                BK_padded == 72 && bits == 4 && group_size == 64, "Panel geometry");
  const int base = min(y_row, M - 64);
"""+decl+pre+loop+step+swap+"\n"+store.rstrip()
    check(code.count("threadgroup_barrier(")==2+int(fused) and
          code.count("loader_w.store(")==code.count("loader_w.fetch(")==2 and
          code.index("loader_w.fetch(k + BK)")<code.index("panelOp.run(")
          <code.rindex("loader_w.store(")<code.index("carry.get_multidimensional_index")
          and all(s not in code for s in ("Dtile","a_next","BaseNAXFrag::mma","return;","// @")),
          "Nonuniform or missing collective")
    return once(header,body,code)


def witness():
    decl,step,*_ = sections()
    src,parts = read(HERE/"witness.metal").decode().split("// @OLD_DECL\n")
    ref,parts = parts.split("// @OLD_RUN\n")
    mac,out = parts.split("// @NEW_WRITE\n")
    def make(init,run):
        return once(once(src,"  // @DECL\n",init),"    // @RUN\n",run)
    return dict(k16=make(ref,mac),k64=make(decl,step+out))


def metal(files):
    for name in ("M5PackedSource.swift","M5UnifiedFusionSource.swift"):
        check(digest(files[name])==base["CONTROL"][name],"Wrong helper "+name)
    text = files["M5PackedSource.swift"]
    helper = literal(files["M5UnifiedFusionSource.swift"],"helper")
    source = {key:collective(literal(text,key)) for key in ("header","vector")}
    source.update(helper=collective(helper,True),audit=collective(helper,True,True))
    result = ""
    for symbol,data in (("PlannedSource",source),("PlannedWitness",witness())):
        result += "enum "+symbol+" {\n"
        for key,body in data.items():
            check('"""###' not in body and "\\###" not in body and "\0" not in body,"Unsafe source")
            result += '    static let '+key+' = ###"""\n'+body+'\n"""###\n'
        result += "}\n"
    return result.encode()


def derived(files):
    # Use exactly the tested wrappers. Only the source and JIT identities change.
    current = old["derived"](files)
    current.pop("MixedSource.swift")
    check({k:digest(v) for k,v in current.items()}==old["WRAPPERS"],"Wrapper identity")
    out = {k.replace("Mixed","Planned"):v.replace(b"Mixed",b"Planned") for k,v in current.items()}
    out["PlannedSource.swift"] = metal(files)
    return out


def local_files():
    files = old["local_files"]()
    checkHost = read(HERE/"Witness.inc").replace(b"@BASIS",BASIS.encode())
    check(files["Bench.swift"].count(old["PREFLIGHT"].encode())==1,"Preflight anchor")
    files["Bench.swift"] = files["Bench.swift"].replace(old["PREFLIGHT"].encode(),checkHost)
    files["build.sh"] = once(files["build.sh"].decode(),"bin=mixedoperands","bin="+PROBE).encode()
    return {k:v.replace(b"Mixed",b"Planned") for k,v in files.items()}


def manifest():
    staged = dict(base["CONTROL"],**DERIVED,**{k:digest(v) for k,v in local_files().items()})
    source = {k:digest(read(HERE/k)) for k in ("proof.py","probe.py","panel.metal","witness.metal","Witness.inc")}
    return dict(old["manifest"](),staged=staged,local=source,prior_source=PINS,prior_stage=PARENT_STAGE)


def layout(executable):
    plan = rebind(rolling["layout"],manifest=manifest)(executable)
    return dict(plan,study="Group-wide packed K64 device X by shared BF16 W v1",
                dyadic=BASIS,prefix_count=3,fixture_count=2,threads=128,mnk=[64,64,64],
                shared_bytes=18432,format="affine4g64",zero_reuse=True,reader_test_authority=False,
                advance="All prefixes, all anchors, both projection thresholds and order checks. "
                        "Passing permits a review only. No deployment or timing claim.")


def prefix_check(host):
    check(type(host) is dict and set(host)=={"device","ram_bytes","prefixes"} and
          host["device"]==base["DEVICE"] and type(host["ram_bytes"]) is int and
          host["ram_bytes"]==48<<30,"Unexpected hardware")
    fixtures = host["prefixes"]
    check(type(fixtures) is list and len(fixtures)==2,"Missing prefix check")
    for row in fixtures:
        check(type(row) is dict and set(row)=={"k16","k64","fp32","bf16","finite"}
              and base["is_hash"](row["k16"]) and base["is_hash"](row["k64"])
              and type(row["finite"]) is bool and all(type(row[k]) is int and 0<=row[k]<=12288
              for k in ("fp32","bf16")),"Invalid witness fields")
        check((row["k16"]==row["k64"])==(row["fp32"]==0) and row["bf16"]<=row["fp32"],
              "Inconsistent comparison")
    return all(((r["k16"]==BASIS)==(i==0)) and r["finite"] and r["fp32"]==0
               for i,r in enumerate(fixtures))


def read_host(line):
    obj = parse(line)
    if type(obj) is dict and "device" in obj:
        check(prefix_check(obj),"K64 prefix mismatch")
        obj.pop("prefixes")
    return obj


def summarize(raw,clock,pin):
    result = rebind(rolling["summarize"],parse=read_host)(raw,clock,pin)
    both = all(r["screen_pass"] for r in result["lengths"].values())
    return dict(result,study="matrix-plan",prefixes=parse(raw.splitlines()[0])["prefixes"],
                prefix_fp32_words=24576,prefix_bf16_words=24576,review_only_if_both_pass=both,
                projected_work={str(n):G["volume"](n) for n in base["SPECS"]})


def bind(name,**settings):
    return rebind(base[name],PROBE=PROBE,TIMEOUT=TIMEOUT,**settings)


generated = rebind(rolling["generated"],derived=derived,local_files=local_files,manifest=manifest)
stage = bind("stage",generated=generated)
inputs = bind("inputs",generated=generated,layout=layout)
register = bind("register",inputs=inputs)
run = rebind(rolling["run"],bind=bind,inputs=inputs)
replay = bind("replay",layout=layout,summarize=summarize)


def stopped(out,pin,evidence=None):
    # Any partial prefix or crash, even after all samples, is adverse.
    records = Path(out)/"records"
    check(records.is_dir() and not records.is_symlink() and
          {p.name for p in records.iterdir()}=={"plan.json","samples.jsonl"}
          and all(p.is_file() and not p.is_symlink() and p.stat().st_size<=2**20
                  for p in records.iterdir()),"Not a stopped attempt")
    data = {p.name:read(p) for p in records.iterdir()}
    plan = data["plan.json"]
    check(digest(plan)==pin and base["is_hash"](pin),"Registration")
    metadata = parse(plan)
    check(type(metadata) is dict and "executable" in metadata and
          encode(layout(metadata["executable"]))==plan,"Changed registration")
    receipt = digest(encode({k:digest(v) for k,v in data.items()}))
    check(evidence is None or evidence==receipt,"Stopped evidence drift")
    lines = data["samples.jsonl"].splitlines()
    prefix = "missing"
    if lines:
        try:
            prefix = "matched" if prefix_check(parse(lines[0])) else "mismatch"
        except (ValueError,UnicodeError,RecursionError):
            prefix = "unverified"
    return dict(complete=False,registration=pin,evidence_sha256=receipt,physical_lines=len(lines),
                prefix=prefix,timings_eligible=False,reader_test_authorized=False,eligible_for_release=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode",required=True)
    for name in ("stage","register","run","replay","stopped"):
        sub = modes.add_parser(name)
        if name not in ("replay","stopped"):
            sub.add_argument("root",type=Path)
        if name!="stage":
            sub.add_argument("out",type=Path)
        if name not in ("stage","register"):
            sub.add_argument("--pin",required=True)
        if name in ("replay","stopped"):
            sub.add_argument("--evidence")
    args = parser.parse_args()
    if args.mode=="stage":
        print(stage(args.root.resolve()))
    elif args.mode=="register":
        print(register(args.root.resolve(),args.out))
    else:
        if args.mode=="run":
            run(args.root.resolve(),args.out,args.pin)
        result = (stopped if args.mode=="stopped" else replay)(
            args.out,args.pin,getattr(args,"evidence",None))
        print(json.dumps(result,indent=2,allow_nan=False))
