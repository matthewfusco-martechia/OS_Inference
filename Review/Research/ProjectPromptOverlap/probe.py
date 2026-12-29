"""One activation-prefetch schedule on the two frozen M5 projection routes."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/"ProjectPanelLocality"
PRIOR = {
    "probe.py":"b5a305ad9287709af0c4afe5dd34e2ee9d16fc06f75e2917afe9b776914f07d9",
    "Panel.swift":"8a021a72fd74c9f0d98d24024ce36d8ec03a9ec4b35dd54fc248110def16318d",
    "Bench.swift":"3adbc4d87d3a66c9971949783f6a9f5cfa412112413abd9aee15b09ede181ec2",
}
for filename, pin in PRIOR.items():
    path = SOURCE/filename
    if not path.is_file() or path.is_symlink() or sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("Prior comparator changed")
prior = runpy.run_path(str(SOURCE/"probe.py"))
check, read, digest, parse, encode, once, literal, base = (prior[name] for name in
    ("check","read","digest","parse","encode","once","literal","base"))
PROBE = "promptoverlap"
BUILD = once(base["BUILD"].decode(), "bin=devicematrix", "bin="+PROBE).encode()
TIMEOUT = 360
DERIVED = {
    "OverlapSource.swift":"56ebe52b3a0ff9912271ea5f81077c0a2bfd62b3b7ec4e43816d3caf1fb7c044",
    "OverlapPacked.swift":"9faa38685a44bf72c6bffc92b0f7cadfb29dc84f5f0eb803229f036bbf9402e7",
    "OverlapFusion.swift":"04152b7459f156a08ec4e9ae04c49a85e1b8f2b96339f7501f0de03d6cb85629",
    "Original32Packed.swift":"b7f2d87ea39549e066085101509fa5c718d2e5ca0e6cb4b018fb933cff8342e5",
    "Overlap32Packed.swift":"40ffa2468e97c1b66b22d8ee1b061990d676a10bd1f365eb7d52265ecc382a5c",
    "Overlap32Fusion.swift":"a919e9cb74b87c1cb13c85f4ee9e90c4e50efb455b1b247e1b017cf7beac4646",
}


def span(text, start, stop):
    i = text.index(start)
    return text[i:text.index(stop,i+len(start))]


def rolling(header, fused=False):
    """Refill each K16 subsection after both of its NAX updates."""
    fn = "m5_gate_up_swiglu" if fused else "qmm_t_nax_staged_impl"
    old = span(header, "METAL_FUNC void "+fn+"(", "\n}")
    check(old.count("threadgroup_barrier(")==2 and old.count("BaseNAXFrag::mma(")==1
          and old.count("loader_w.fetch(")==old.count("loader_w.store(")==2
          and "for (short j = 0; j < BN / 16; j += 2)" in old, "Wrong helper")
    tmp = span(old, "  vec<T, 4> a_next[", "\n")
    fetch = span(old, "      const int kn = more ?", "      const threadgroup T* ws =")
    move = span(old, "      }\n      STEEL_PRAGMA_UNROLL\n      for (short s =", "\n    }\n    if (more)")
    check(move.count("= a_next[s]")==2 and fetch.count("a_next[s]")==2
          and old.index(fetch)<old.index("BaseNAXFrag::mma(")<old.index(move)
          and old[:old.index(move)].endswith("          }\n        }\n"), "Consumer boundary")
    # Reuse the two original aligned vector load statements, with the same s and m.
    reads = [x for x in fetch.splitlines() if "a_next[s]" in x]
    check(len(reads)==2 and all(f"x{j}[m] + kn + s * 16" in x for j,x in enumerate(reads)),
          "Changed vector reads")
    refresh = ("        if (more) {\n          STEEL_PRAGMA_UNROLL\n"
               "          for (short m = 0; m < TM; m++) {\n"
               + "".join("  "+x.replace("a_next[","a_cur[").replace("+ kn +","+ k + BK +")+"\n"
                         for x in reads) + "          }\n        }\n      }")
    new = once(once(once(old,tmp+"\n",""),fetch,""),move,refresh)
    check("a_next" not in new and " kn " not in new and new.count("a_cur[")==7
          and new.index("BaseNAXFrag::mma(")<new.index(refresh)<new.rindex("loader_w.store("),
          "Incomplete rolling schedule")
    return once(header,old,new)


def metal(files):
    data = {key:rolling(literal(files["M5PackedSource.swift"],key)) for key in ("header","vector")}
    data["helper"] = rolling(literal(files["M5UnifiedFusionSource.swift"],"helper"),True)
    audit = once(data["helper"], "    device U* y,",
                 "    device U* y,\n    device float* gateCheck, device float* upCheck,")
    activation = "  NAXTile<bfloat16_t, 1, 2> active;"
    data["audit"] = once(audit,activation,prior["palette"]["AUDIT"]+activation)
    result = "enum OverlapSource {\n"
    for name,body in data.items():
        check('"""###' not in body and "\\###" not in body and "\0" not in body,"Unsafe Metal literal")
        result += '    static let '+name+' = ###"""\n'+body+'\n"""###\n'
    return (result+"}\n").encode()


def derived(files):
    """The timed wrappers differ only in symbols, JIT names and header selection."""
    result = {"OverlapSource.swift":metal(files)}
    for candidate,diagnostic in ((True,False),(False,True),(True,True)):
        name = ("Overlap" if candidate else "Original") + ("32" if diagnostic else "")
        single = files["M5Packed.swift"].decode()
        single = once(single, "enum M5Packed {", "enum "+name+"Packed {")
        single = once(single, '"oscilla_m5_gate_', '"oscilla_'+name+'_gate_')
        if candidate:
            single = single.replace("M5PackedSource.","OverlapSource.")
        if diagnostic:
            single = once(single,"64, 4, bfloat16_t,", "64, 4, float,")
            single = once(single,"outputDTypes: [.bfloat16]", "outputDTypes: [.float32]")
        result[name+"Packed.swift"] = single.encode()
        if not candidate:
            continue
        pair = files["M5UnifiedFusion.swift"].decode()
        pair = once(pair, "enum M5UnifiedFusion {", "enum "+name+"Fusion {")
        pair = once(pair, '"oscilla_m5_fused_', '"oscilla_'+name+'_fused_')
        pair = once(pair,"M5PackedSource.vector + M5UnifiedFusionSource.helper",
                    "OverlapSource.vector + OverlapSource."+("audit" if diagnostic else "helper"))
        if diagnostic:
            for a,b in (
                ('["activeRows"]','["activeRows","gateCheck","upCheck"]'),
                ("activeRows, rhsTiles,","activeRows, gateCheck, upCheck, rhsTiles,"),
                ("-> MLXArray?", "-> [MLXArray]?"),
                ("[[1, m, n]]", "Array(repeating:[1, m, n], count:3)"),
                ("[.bfloat16])[0]", "[.bfloat16,.float32,.float32])"),
            ):
                pair = once(pair,a,b)
        result[name+"Fusion.swift"] = pair.encode()
    return result


def local_files():
    # Keep the frozen seven-role clock, order, array retention and byte oracle.
    # Remove every layout conversion, its costs and its comparison arm.
    panel = read(SOURCE/"Panel.swift",PRIOR["Panel.swift"]).decode()
    roles = span(panel, "    typealias W", "    private static func writer")
    valid = span(panel, "    static func valid(", "    static func encode(")
    local = span(panel, "    static func local(", "    // Build and cache")
    panel = "import MLX\n\nenum Panel {\n"+roles+valid+local+read(HERE/"Audit.inc").decode()+"}\n"
    bench = prior["local_files"]()["Bench.swift"].decode()
    bench = once(bench, "    static let layerBytes = 185794560\n","")
    bench = once(bench,span(bench,"    // Walk every original", "    static func measure("),"")
    bench = once(bench, "measure(_ w: [Product], _ p: [MLXArray],", "measure(_ w: [Product],")
    guards = span(bench,"        guard !Panel.valid(","        else { throw Failure(\"Invalid guard accepted")
    bench = once(bench,guards,"""        guard Panel.valid(w),
              !Panel.valid(Array(w.dropLast())), !Panel.valid(Array(w.reversed())),
              !Panel.accepts(x,w,0,!fused), !Panel.accepts(x,w,7,fused),
              !Panel.accepts(x.asType(.float32),w,0,fused),
              !Panel.accepts(x.reshaped(m,5120),w,0,fused),
              !Panel.accepts(x[0..., ..<1, 0...],w,0,fused),
              !Panel.accepts(x,w,2,fused)
""")
    bench = once(bench, "let y = Panel.run(a,p,i,fused,audit:true)",
                 'guard let y = Panel.audit(a,w,i,fused) else { throw Failure("Missing audited path") }')
    bench = once(bench,"                if tile { return Panel.run(a,p,i,fused)[0] }\n","")
    call = "M5Packed.run(mode,a,e.weight,e.scales,e.biases)"
    bench = once(bench,"return "+call,"return tile ? "+call.replace("M5Packed","OverlapPacked")+" : "+call)
    bench = once(bench,span(bench,"                if tile {\n                    active =", "            } else {\n                let gate"),
                 """                let value = tile ? OverlapFusion.run(x,w[0],w[1]) : M5UnifiedFusion.run(x,w[0],w[1])
                guard let val = value else { throw Failure("Missing fused path") }
                active = val
""")
    bench = once(bench,span(bench,"        for layer in 0..<39 {","        for layer in [0,19,38]"),"")
    bench = once(bench,"                    let (p,_) = try encode(w,fused)\n","")
    bench = once(bench,"try measure(w,p,hashes,layer,m)","try measure(w,hashes,layer,m)")
    check(not any(s in bench+panel for s in ("layerBytes","Panel.run(","Panel.encode(","PanelSource.",
          "inverse(","let (p,_)")) and bench.count("try timed(")==2,"Probe drift")
    return {"Bench.swift":bench.encode(),"Panel.swift":panel.encode(),"build.sh":BUILD}


def manifest():
    staged = dict(base["CONTROL"],**DERIVED,**{k:digest(v) for k,v in local_files().items()})
    sources = {p:digest(read(HERE/p)) for p in ("probe.py","Audit.inc","budget.py")}
    return dict(prior["manifest"](),staged=staged,comparator=PRIOR,local=sources)


def generated(root):
    originals = base["generated"](root)
    files = {k:originals[k] for k in base["CONTROL"]}
    files.update(local_files())
    files.update(derived(files))
    meta = manifest()
    check(meta["staged"]=={k:digest(v) for k,v in files.items()},"Source identity")
    files["manifest.json"] = encode(meta)
    return files


def layout(executable):
    return dict(base["layout"](executable), stage=manifest(), study="Rolling A after second K16 consumer v1",
                roles=prior["ROLES"],primary="all",exploratory="ffn",model=prior["MODEL"],timeout_s=TIMEOUT,
                minimum_saved_basis_points=prior["BPS"],packed_reorder_bytes=0,
                clock="Host graph through synchronization, unchanged affine4 and activation included",
                oracle="84 ordered FP32 and 1200 BF16 product/activation checks plus archived hashes",
                advance="Per length >=3% transferred proxy, both orders, >=4/6 wins incl 2 full, "
                        "no extra peak growth, no below-nominal readings. No deployment.")


def analyze(n, rows, estimates):
    width,full = base["SPECS"][n]
    data = [r for r in rows if r["m"] in (width,width-1)]
    all_roles = prior["score"](data,"all",width,full)
    a,b = all_roles["twice_median_sum_ns"]
    minimum = prior["BPS"][str(n)]
    volume = estimates["all_projections"]
    exclusive = volume["cases"]["exclusive"]["transferred_s"]
    check(minimum-1 < 300*estimates["current_s"]/exclusive <= minimum,"Threshold drift")
    proxy = 100*(a-b)/a*exclusive/estimates["current_s"]
    advance = (all_roles["wins"]>=4 and all_roles["full_wins"]>=2 and all_roles["no_extra_growth"]
               and min(all_roles["ab_saved_pct"],all_roles["ba_saved_pct"])>0
               and (a-b)*10000>=minimum*a and proxy>=3)
    return dict(all_roles=all_roles,ffn_only=prior["score"](data,"ffn",width,full),minimum_bps=minimum,
                exclusive_projection_proxy_s=exclusive,proxy_saved_pct=proxy,screen_pass=advance)


def summarize(raw,clock,pin):
    number = prior["number"]
    check(type(clock) is dict and set(clock)=={"samples_sha256","registration","elapsed_ns","wall_ns",
          "start_power","end_power","swapouts"} and clock["samples_sha256"]==digest(raw)
          and clock["registration"]==pin and clock["start_power"]==clock["end_power"]=="AC Power"
          and type(clock["swapouts"]) is int and clock["swapouts"]==0
          and all(number(clock[k],TIMEOUT*10**9) for k in ("elapsed_ns","wall_ns"))
          and abs(clock["elapsed_ns"]-clock["wall_ns"])<500_000_000,"Clock, power or swap")
    lines = raw.splitlines()
    check(len(lines)==13 and raw.endswith(b"\n"),"Incomplete attempt")
    host,*rows = [parse(line) for line in lines]
    check(encode(host)==encode(dict(device=base["DEVICE"],ram_bytes=48<<30)),"Device")
    reference = prior["anchors"]()
    ns = 0
    for r,(layer,m) in zip(rows,base["CASES"]):
        check(type(r) is dict and encode({k:v for k,v in r.items() if k!="times"})==encode(reference[layer,m])
              and type(r.get("times")) is dict and set(r["times"])=={"all","ffn"},"Anchor, guard or exactness")
        for role,series in r["times"].items():
            columns = 17408*(3 if m>=2047 else 1)+5120+(12288 if role=="all" else 0)
            check(type(series) is list and len(series)==10,"Missing pair")
            for sample,arm in zip(series,base["ORDER"]):
                check(type(sample) is list and len(sample)==3 and type(sample[0]) is int and sample[0]==arm
                      and number(sample[1],TIMEOUT*10**9) and number(sample[2],48<<30,2*m*columns),
                      "Timing, order or retained allocation")
                ns += sample[1]
    check(ns<clock["elapsed_ns"],"Inconsistent process duration")
    profile = prior["budget"]["report"]()["lengths"]
    return dict(real_checkpoint=True,synthetic_activations=True,all_exact=True,fp32_products=84,
                checked_bf16_outputs=sum(r["checked_bf16"] for r in rows),eligible_for_release=False,
                reader_test_authorized=False,power=clock["start_power"],swapouts=0,elapsed_ns=clock["elapsed_ns"],
                lengths={str(n):analyze(n,rows,profile[str(n)]) for n in base["SPECS"]},
                scope="Warm synchronized projection bundles only. No process memory, actual prefill, "
                      "KV or application measurements.")


def bind(name,**settings):
    f = base[name]
    return FunctionType(f.__code__,dict(f.__globals__,PROBE=PROBE,TIMEOUT=TIMEOUT,**settings),
                        f.__name__,f.__defaults__)


stage = bind("stage",generated=generated)
inputs = bind("inputs",generated=generated,layout=layout)
register = bind("register",inputs=inputs)
replay = bind("replay",layout=layout,summarize=summarize)
# Retain the checkpoint hash check on both sides of the native clock.
run = FunctionType(prior["run"].__code__,dict(prior["run"].__globals__,bind=bind,inputs=inputs))


if __name__ == "__main__":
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
