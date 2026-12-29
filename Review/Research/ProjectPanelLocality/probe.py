"""Single-use M5 comparison of the original and contiguous compressed RHS layouts."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
PIN = "23ea6543010c94e50c908f66c02493fbfee836568a389e10ac94894c9e17e8f8"
BASIS = RESEARCH/"ProjectProducers/probe.py"
if BASIS.is_symlink() or sha256(BASIS.read_bytes()).hexdigest() != PIN:
    raise ValueError("Changed prior probe")
prior = runpy.run_path(str(BASIS))
base, palette = prior["base"], prior["palette"]
check, read, digest, parse, encode, literal, once = (prior[k] for k in
    ("check","read","digest","parse","encode","literal","once"))
PROBE = "panellocality"
BUILD = once(base["BUILD"].decode(), "bin=devicematrix", "bin="+PROBE).encode()
HEADER = "56dcae76bb5d058967acedc274329a0ec1ba66a28c6c86df2ee0fae6f89a169d"
PLAN = "4807d7a5e5fdde634b44b98bc7e18cfc9f606ad1c7fdbfad8fe4fc6ac31ec440"
MODEL = parse(read(RESEARCH.parent/"docs/prefill/project-cycle2/evidence/ac-02/data/records/plan.json",
                   PLAN))["checkpoint"]["inputs_sha256"]
BUDGET = "ac50c254858cb3977606c283499f0cf800a282ba0274822f2426bd4260454d0f"
caps = RESEARCH/"ProjectFreshArchitecture/panels.py"
read(caps, BUDGET)
budget = runpy.run_path(str(caps))
ROLES = ["gate","up","down","q","o","k","v"]
BPS = {"8192":372, "32704":499}
LAYER_BYTES = 185794560
TIMEOUT = 600

# Only the compressed addresses change. Keep both original dequantizers verbatim.
FETCH = """  const device uint32_t* src;
  const short channel;
  uint32_t raw[n_words];
  T scale;
  T bias;

  PanelLoader(const device uint32_t* p, ushort gid, ushort lane, short offset) thread
      : thread_idx(gid * 32 + lane),
        bi(n_reads * thread_idx / BCOLS_PACKED),
        bj((n_reads * thread_idx) % BCOLS_PACKED),
        src(p), channel(bi + offset) {}

  void fetch(const int k) thread {
    static_assert(bits == 4 && group_size == 64 && BCOLS == 64 && BROWS == 64 &&
                  n_words == 4 && bytes_per_pack == 1 && pack_factor == 2,
                  "Two 16-byte loads per row, 64 rows per tile");
    const device uint32_t* tile = src + (k / 64) * 576;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_words; i++) {
      raw[i] = tile[channel * 8 + bj / 4 + i];
    }
    const vec<T, 2> pair = as_type<vec<T, 2>>(tile[512 + channel]);
    scale = pair[0];
    bias = pair[1];
  }

"""


def loader(original):
    i = original.index("struct QuantizedBlockLoaderStaged {")
    block = original[original.rindex("template <",0,i):original.index("\n};",i)+3]
    start = block.index("  const device uint8_t* src;")
    end = block.index("  void store(threadgroup T* dst)",start)
    check("const short bj;" in block[:start] and "bias = biases[g];" in block[start:end],
          "Wrong loader contract")
    return "\n"+once(block[:start],"QuantizedBlockLoaderStaged","PanelLoader")+FETCH+block[end:]+"\n"


def helper(text, fused=False):
    before = "m5_gate_up_swiglu" if fused else "qmm_t_nax_staged_impl"
    i = text.index("METAL_FUNC void "+before+"(")
    block = text[text.rindex("template <",0,i):text.index("\n}",i)+2]
    block = once(block,before,"panel_fused" if fused else "panel_single")
    block = once(block,"QuantizedBlockLoaderStaged<","PanelLoader<")
    start = block.index("    const device uint32_t*")
    block = block[:start]+"    const device uint32_t* arranged,\n"+block[block.index("    const device T* x,",start):]
    for line in ("  const int K_w = K * bytes_per_pack / pack_factor;\n", "  const int K_g = K / group_size;\n"):
        block = once(block,line,"")
    i = block.index("  const device uint32_t* w = upper" if fused else "  loader_w_t loader_w(")
    j = block.index("      simd_lid);",i)+len("      simd_lid);")
    ids = "simd_gid & 1u, simd_lid, upper ? 32 : 0" if fused else "simd_gid, simd_lid, 0"
    block = (block[:i]+"  loader_w_t loader_w(arranged + tid.x * (K / 64) * 576u,\n"+
             "                      "+ids+");"+block[j:])
    check(block.count("BaseNAXFrag::mma(")==1 and block.count("threadgroup_barrier(")==2
          and block.count("loader_w.fetch(")==2 and block.count("loader_w.store(")==2
          and "K_w" not in block and "K_g" not in block, "Changed reduction or schedule")
    return "\n"+block+"\n"


def header(files):
    packed = files["M5PackedSource.swift"]
    plain,vector = (literal(packed,key) for key in ("header","vector"))
    single = helper(vector)
    check(single==helper(plain),"Plain and vector reductions diverged")
    fused = helper(literal(files["M5UnifiedFusionSource.swift"],"helper"),True)
    audit = once(fused,"    device U* y,", "    device U* y,\n    device float* gateCheck, device float* upCheck,")
    active = "  NAXTile<bfloat16_t, 1, 2> active;"
    audit = once(audit,active,palette["AUDIT"]+active)
    result = "enum PanelSource {\n"
    for name,body in (("plain",loader(plain)),("vector",loader(vector)),
                      ("single",single),("fused",fused),("audit",audit)):
        check('"""###' not in body and "\\###" not in body and "\0" not in body, "Literal guard")
        result += '    static let '+name+' = ###"""\n'+body+'\n"""###\n'
    return (result+"}\n").encode()


def local_files():
    old = base["local_files"]()["Bench.swift"]
    prefix = old[:old.index(b"    static func packed(")]
    return {"Bench.swift":prefix+read(HERE/"Bench.swift"),"Panel.swift":read(HERE/"Panel.swift"),
            "build.sh":BUILD}


def manifest():
    staged = dict(base["CONTROL"], **{k:digest(v) for k,v in local_files().items()})
    staged["PanelSource.swift"] = HEADER
    return dict(base["manifest"](),staged=staged,producer_contract=PIN,driver=palette["PINS"],
                adapter=prior["PINS"],ac_plan=PLAN,budget=BUDGET,
                local={p:digest(read(HERE/p)) for p in ("probe.py","Panel.swift","Bench.swift")})


def generated(root):
    parent = base["generated"](root)
    files = {k:parent[k] for k in base["CONTROL"]}
    files.update(local_files())
    files["PanelSource.swift"] = header(files)
    meta = manifest()
    check(meta["staged"]=={k:digest(v) for k,v in files.items()}, "Unexpected source fingerprint")
    files["manifest.json"] = encode(meta)
    return files


def layout(executable):
    return dict(base["layout"](executable),stage=manifest(),timeout_s=TIMEOUT,roles=ROLES,
                primary="all",exploratory="ffn",study="Panel-major compressed affine4 v1",
                minimum_saved_basis_points=BPS,layer_bytes=LAYER_BYTES,reorder_layers=list(range(39)),
                model=MODEL,clock="Host to synchronized completion. Reorders separately timed.",
                oracle="Every code/metadata word, packed FP32, MLX BF16 and archived references",
                advance="Global exactness. Independently per length require resident all threshold, "
                        "both orders faster, 4/6 wins including 2 full and no extra measured MLX "
                        "growth. Report exposed conversion separately. Never promote.")


def anchors():
    """The prior standalone down projection used a different input, so bind
    that role to the complete FFN records instead of the isolated output."""
    archive = base["deps"]()[2]
    result = {}
    for (l,m), proof in zip(base["CASES"],palette["PROOFS"]):
        fixed,refs = base["expected"](archive,l,m)
        check(all(proof[key]==fixed[key] for key in ("layer","m","input","seed","weights"))
              and all(y is None or y==x for x,y in zip(proof["refs"],refs)), "Wrong FFN oracle")
        row = {key:proof[key] for key in ("layer","m","input","seed")}
        weights,outputs = proof["weights"][:],proof["refs"][:]
        for i in range(3,7):
            r, = [x for x in archive if (x["layer"],x["m"],x["role"])==(l,m,ROLES[i]+"_proj")]
            check(r["input_sha256"]==row["input"] and len(r["weights_sha256"])==1
                  and r["mode"]==("nax64" if i==(3 if m>2044 else 4) else "naxlocal64"),
                  "Wrong attention projection")
            weights += r["weights_sha256"]
            outputs.append(r["reference_sha256"])
        result[l,m] = dict(row,refs=outputs,weights=weights,fp32_products=7,
                           guards=8,errors=0,checked_bf16=120 if m>2044 else 80)
    return result


def median(row,role,arm):
    return sum(sorted(t for a,t,_ in row["times"][role][2:] if a==arm)[1:3])


def score(rows,role,width,full):
    ab, ba, wins, full_wins = [0,0],[0,0],0,0
    total, peak, safe = [0,0],[0,0],True
    for row in rows:
        w = full if row["m"]==width else 1
        pair = [median(row,role,i) for i in (0,1)]
        wins += pair[0] > pair[1]
        full_wins += pair[0] > pair[1] and row["m"]==width
        series = row["times"][role]
        growth = [max(b for a,t,b in series if a==i) for i in (0,1)]
        safe &= growth[1] <= growth[0]
        for i in (0,1):
            total[i] += w*pair[i]
            peak[i] = max(peak[i],growth[i])
        for j in range(2,10,2):
            order = ab if series[j][0]==0 else ba
            for a,t,_ in series[j:j+2]:
                order[a] += w*t
    a,b = total
    return dict(control_ns=a/6,candidate_ns=b/6,saved_pct=100*(a-b)/a,
                twice_median_sum_ns=total,wins=wins,full_wins=full_wins,
                ab_saved_pct=100*(ab[0]-ab[1])/ab[0],ba_saved_pct=100*(ba[0]-ba[1])/ba[0],
                max_growth_bytes=peak,no_extra_growth=safe)


def analyze(n,records,conversion,warm,estimate):
    width,full = base["SPECS"][n]
    rows = [r for r in records if r["m"] in (width,width-1)]
    primary = score(rows,"all",width,full)
    a,b = primary["twice_median_sum_ns"]
    cost = sum(r[1] for r in conversion)
    audit = sum(r[4] for r in conversion)
    volume = estimate["all_projections"]
    seconds = volume["cases"]["exclusive"]["transferred_s"]
    bps = BPS[str(n)]
    check(volume["layer_bytes"]==LAYER_BYTES and
          bps-1 < 300*estimate["current_s"]/seconds <= bps,"Budget drift")
    quality = (primary["wins"]>=4 and primary["full_wins"]>=2 and primary["no_extra_growth"]
               and min(primary["ab_saved_pct"],primary["ba_saved_pct"])>0)
    scenarios = {}
    for name,count,verify in (("resident",0,False),("one_pass",1,False),
                              ("one_verified_pass",1,True),("chunk_major",1+full,False)):
        charged = count*(cost + (audit if verify else 0))
        saving = seconds*(a-b)/a - charged/1e9
        scenarios[name] = dict(passes=count,charged_ns=charged,
                               logical_reorder_bytes=2*count*39*LAYER_BYTES,
                               estimated_ttft_saved_pct=100*saving/estimate["current_s"],
                               clears_3pct=quality and 10000*(a-b)>=bps*a
                                           and saving>=0.03*estimate["current_s"])
    return dict(all_roles=primary,ffn_only=score(rows,"ffn",width,full),minimum_bps=bps,
                resident_screen_pass=scenarios["resident"]["clears_3pct"],
                ac_current_s=estimate["current_s"],exclusive_projection_proxy_s=seconds,
                scenarios=scenarios,one_pass_ns=cost,cpu_inverse_ns=audit,first_layer_warmup_ns=warm[1],
                reorder_peak_growth_bytes=max(r[2] for r in conversion+[warm]),
                reorder_max_active_growth_bytes=max(r[3] for r in conversion+[warm]),
                second_copy_bytes=39*LAYER_BYTES,sampled_headroom_bytes=volume["headroom_bytes"],
                duplicate_fits=volume["fits_second_copy"])


def number(x,top,low=1):
    return type(x) is int and low <= x <= top


def summarize(raw,clock,pin):
    check(type(clock) is dict and set(clock)=={"samples_sha256","registration","elapsed_ns","wall_ns",
          "start_power","end_power","swapouts"} and clock["samples_sha256"]==digest(raw)
          and clock["registration"]==pin and clock["start_power"]==clock["end_power"]=="AC Power"
          and type(clock["swapouts"]) is int and clock["swapouts"]==0
          and all(number(clock[k],TIMEOUT*10**9) for k in ("elapsed_ns","wall_ns"))
          and abs(clock["elapsed_ns"]-clock["wall_ns"])<500_000_000, "Interrupted run or host drift")
    lines = raw.splitlines()
    check(len(lines)==52 and raw.endswith(b"\n"),"Incomplete trial")
    host,*observations = [parse(line) for line in lines]
    check(encode(host)==encode(dict(device=base["DEVICE"],ram_bytes=48<<30)), "Device")
    layers,rows = observations[:39],observations[39:]
    reference = anchors()
    ns,conversion = 0,{8192:[],32704:[]}
    for i,r in enumerate(layers):
        check(type(r) is dict and set(r)=={"layer","bytes","weights","inverse_errors","reorders","warm"}
              and type(r["layer"]) is int and r["layer"]==i and type(r["bytes"]) is int
              and r["bytes"]==LAYER_BYTES and type(r["inverse_errors"]) is int and r["inverse_errors"]==0
              and type(r["weights"]) is list and len(r["weights"])==7 and all(map(base["is_hash"],r["weights"]))
              and type(r["reorders"]) is list and len(r["reorders"])==2
              and type(r["warm"]) is list and len(r["warm"])==(0 if i else 2), "Layer or inverse audit")
        order = (32704,8192) if i%2 else (8192,32704)
        for j,sample in enumerate(r["reorders"]+r["warm"]):
            length = order[j%2]
            check(type(sample) is list and len(sample)==5 and type(sample[0]) is int
                  and sample[0]==length and number(sample[1],TIMEOUT*10**9)
                  and number(sample[2],48<<30,LAYER_BYTES) and number(sample[3],sample[2],LAYER_BYTES)
                  and number(sample[4],TIMEOUT*10**9),
                  "Conversion time, order or allocation")
            if j<2:
                conversion[length].append(sample)
            ns += sample[1]+sample[4]
    check(len({x for layer in layers for x in layer["weights"]})==39*7,"Repeated role digest")
    for row,(l,m) in zip(rows,base["CASES"]):
        check(type(row) is dict and encode({k:v for k,v in row.items() if k!="times"})==encode(reference[l,m])
              and row["weights"]==layers[l]["weights"] and type(row.get("times")) is dict
              and set(row["times"])=={"all","ffn"}, "Anchor, guard or exactness")
        for series in row["times"].values():
            check(type(series) is list and len(series)==10, "Missing pair")
            for sample,arm in zip(series,base["ORDER"]):
                check(type(sample) is list and len(sample)==3 and type(sample[0]) is int and sample[0]==arm
                      and number(sample[1],TIMEOUT*10**9) and number(sample[2],48<<30), "Timing, order or growth")
                ns += sample[1]
    check(ns < clock["elapsed_ns"],"Process duration")
    profile = budget["report"]()["lengths"]
    return dict(eligible_for_release=False,reader_test_authorized=False,
                lengths={str(n):analyze(n,rows,v,layers[0]["warm"][int(n==32704)],profile[str(n)]) for n,v in conversion.items()},
                real_checkpoint=True,synthetic_activations=True,fp32_products=84,
                checked_bf16_outputs=sum(r["checked_bf16"] for r in rows),
                all_exact=True,logical_inverse_bytes=2*39*LAYER_BYTES,
                elapsed_ns=clock["elapsed_ns"],power=clock["start_power"],swapouts=0,
                scope="Matched synthetic projection bundles. Estimates use transferred exclusive "
                      "shares. Reordering measured once per layout, one layer at a time. "
                      "No process footprint, startup, cache, decode, fallback or TTFT measurement.")


def bind(name,**settings):
    f = base[name]
    return FunctionType(f.__code__,dict(f.__globals__,PROBE=PROBE,TIMEOUT=TIMEOUT,**settings),
                        f.__name__,f.__defaults__)


inputs = bind("inputs",generated=generated,layout=layout)
stage = bind("stage",generated=generated)
register = bind("register",inputs=inputs)
replay = bind("replay",layout=layout,summarize=summarize)


def run(root,out,pin):
    # The frozen driver calls status only after the queue, stage, plan,
    # one-shot directory and model path checks, and again after execution.
    def status():
        power,swap = base["status"]()
        check(power=="AC Power","AC required")
        for name,expected in MODEL.items():
            h = sha256()
            with (root/"../qwen/profile"/name).open("rb") as f:
                for block in iter(lambda:f.read(8<<20), b""):
                    h.update(block)
            check(h.hexdigest()==expected,"Unexpected frozen model input "+name)
        return power,swap
    bind("run",inputs=inputs,status=status)(root,out,pin)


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
