"""Whole gate/up output columns. Source proposal and offline costing only."""
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[2]
R = "Research/"
HERE = R+"ProjectColumnSplit/"
FRT = R+"ProjectSpeedFrontier/frontier.py"
CPU = R+"ProjectSMEParity/sme.cpp"
CASES = R+"ProjectK16Cases/summary.json"
HOLD = "docs/prefill/metal-core/holdout/plan.json"
PINS = {
    CPU:"b2f99ffc1c862fa6d34d6055e6410b07c3a35a1712e760f077cf711fa377633a",
    CASES:"62ea2af76d4ed817ad19fb5964f63e53d39c79407cee9f623c347a0b7f615ab4",
    HOLD:"0c31c576c31e2136f26ed516258a10a08a49a8d3bf1666d71d8f348e61187b82",
    FRT:"dd1f61c99c833121f969244d42b307c785c0814a15384badce41a51520b66bc6",
    R+"ProjectMatrixParity/capture.metal":"241f26e9f6cbaf90539edd76a43a8b9780073429faed02ef3bc0549757dcf4a3",
    R+"ProjectMatrixParity/trial.py":"cf0339cb0de3c8c64e94c5b29d7ae076249e57ea2692c158274e681a5be88d51",
    "scripts/first_read/m5_packed_source.py":"3381f0f7e463b82d38720dd39361f0c1b005edfd62d9d017cbc2efb2ab9da04d",
    "scripts/first_read/m5_unified_fusion_source.py":"113f546aac742acd5fad7705e7412cc144dff7d9124a24c7ee62f6c042de173f",
    "scripts/first_read/M5UnifiedFFN.swift":"df6a0d6ea03922e6e4c0d502afd1227db7da6f1d55a2678d6e1e49dd9ccd04bf",
    "scripts/first_read/M5UnifiedFusion.swift":"6b6a2b71847372e1de26ead9663ea51384586cc916ec928307e0a5d46de56b5b",
    HERE+"Suffix.inc":"2eac6e6bf614c177c56366724df2d24931342231f92dc70506ddb11d6074e4a6",
    HERE+"Prefix.metal":"231601837212fb5ec02d0762cd1dd8c9e2f3094008aebfffb2dd836731ad1a97",
}
SWIFT = {"M5PackedSource.swift":"af309b2600f33522a3c5b86a11dd6c46f2f1b622192dad2221e9f1fb0d6b8a9b",
         "M5UnifiedFusionSource.swift":"8f8e2ef7837d9520a2540598f55def929783859cdfe077a687c4c1ea9dfc5c29"}
K, N, D, PAD = 5120, 17408, 2176, 2048
LOW = N-D
WIDTH = {8192:2048,32704:2044}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(data).hexdigest()


def read(name):
    path = ROOT/name
    check(path.resolve() == path, "alias")
    data = path.read_bytes()
    check(digest(data) == PINS[name], "source drift: "+name)
    return data


def parts():
    """Return a synthetic-test CPU unit and an MSL suffix, never a driver."""
    src = {k:read(k) for k in PINS}
    base = src[CPU]
    cpp = (base[:base.index(b"namespace {")] + b"namespace {\n" +
           base[base.index(b"static_assert"):base.index(b"static_assert(sizeof(Record)")] +
           base[base.index(b"bool capability("):base.index(b"bool pack(")] +
           b"}\n"+src[HERE+"Suffix.inc"])
    metal = src[HERE+"Prefix.metal"]
    hold = json.loads(src[HOLD])["hashes"]
    check(all(hold["sourcem5attnl/"+k]==v for k,v in SWIFT.items()), "Metal source pins")
    check(cpp.count(b"svmopa_za32_bf16_m(")==4 and b"int main(" not in cpp and
          cpp.count(b"svzero_za();")==1 and b"64 || svcntsw() != 16" in cpp, "SME operation")
    check(metal.count(b"kernel void split_")==4 and b"17408" in metal, "prefix kernels")
    return cpp,metal


def append_to_mlx(files):
    """Pure bytes adapter. Caller must provide the registered MLX context."""
    check(set(files)==set(SWIFT) and all(type(files[k]) is bytes and digest(files[k])==v
          for k,v in SWIFT.items()), "wrong MLX helper")
    def literal(name,key):
        mark = b'    static let '+key+b' = ###"""\n'
        check(files[name].count(mark)==1, "helper literal")
        return files[name].split(mark,1)[1].split(b'\n"""###',1)[0]
    return b"\n".join((literal("M5PackedSource.swift",b"vector"),
                       literal("M5UnifiedFusionSource.swift",b"helper"),parts()[1]))


def predecessor(replayed):
    """Interpret ONLY the authenticated parent replay, without granting execution."""
    if replayed is None:
        return "blocked_missing_parity"
    if replayed.get("disposition") in ("arithmetic_mismatch", "oracle_failure"):
        return "retire_this_arithmetic"
    wanted = [("mapping",3,True)] + [(r["name"],r["panels"],r["oracle_sha256"] is not None)
                                      for r in json.loads(read(CASES))["rows"]]
    checks = [dict(name=name,panels=panels,exact_control=oracle,passed=True,
                   failed_panels=0,first=None) for name,panels,oracle in wanted]
    required = dict(disposition="identical_fixture_words",checked=checks,pending=[],failure=None,
                    words_per_arm=1433*512,compared=10,all_cases=True,model_loaded=False,
                    reader_eligible=False,timing_eligible=False,dispatch=False,release=False,
                    observed_on_ac=True)
    if any(k not in replayed or json.dumps(replayed[k],sort_keys=True)!=json.dumps(x,sort_keys=True)
           for k,x in required.items()):
        return "blocked_incomplete_parity"
    return "packed_word_diagnostic_only"


def geometry(n, chunk, layer):
    check(type(n) is type(chunk) is type(layer) is int and n in WIDTH and
          0<=layer<39 and 0<=chunk<n//WIDTH[n],"unsupported role")
    m = min(n-1-chunk*WIDTH[n], WIDTH[n])
    short = n == 8192
    return dict(rows=m, lower_groups=[LOW//(64 if short else 32),32,1],
                lower_calls=2 if short else 1, threads=128, stride=LOW if short else N,
                join_items=m*(N if short else D), cpu_panels=D//32,
                cpu_groups=PAD//16, k16=K//16, coeff_offset=LOW*(K//64),
                code_offset=LOW*(K//8))


def traffic(m):
    check(type(m) is int and m in (2048,2047,2044,2043),"row shape")
    short = m>=2047
    ap,bp = 2*PAD*K, 4*D*K
    cpu = dict(x_read=2*m*K,a_write=ap,packed_weights_read=2*D*K*9//16,
               expanded_b_write=bp,za_a_read=ap*(D//32),za_b_read=bp*(PAD//16),
               tile_write=8*PAD*D,tile_read=8*m*D,pair_write=4*m*D)
    # Count boundary arrays once per dispatch; no estimate of cache-line traffic.
    metal = dict(lower_packed_min=2*LOW*K*9//16,x_min=(2 if short else 1)*2*m*K,
                 low_pair_write=4*m*LOW if short else 0,
                 join_pair_read=4*m*(N if short else D),full_active_write=2*m*N)
    work = ap + 4*K*32 + 8*PAD*32
    return dict(cpu=cpu,metal=metal,workspace=work,compact_suffix=4*m*D,
                additional_named_vs_unfused_or_fused=work+(0 if short else 4*m*D),
                bf16_concat_copy=0,avoided_concat_round_trip=4*m*N,
                za_updates=4*(K//2)*(PAD//16)*(D//32))


def minimum_rate(work, gpu, limit, overlap=F(1)):
    """Seconds = G+H-overlap*min(G,H). Work is useful tera-operations."""
    check(0<=overlap<=1 and gpu>0 and work>0, "cost")
    if limit<gpu or (limit==gpu and overlap<1):
        return None
    helper = (limit - (1-overlap)*gpu if limit >= gpu*(2-overlap)
              else (limit-gpu)/(1-overlap))
    return round(float(work/helper),6)


def boundaries(clocks):
    """Host fences only. CPU and GPU include their respective issue and wait."""
    keys = ("enter", "x_ready", "cpu_begin", "cpu_done", "gpu_begin", "gpu_done",
            "join_begin", "active_done", "down_begin", "down_done")
    check(set(clocks)==set(keys) and all(type(x) is int and x>=0 for x in clocks.values()), "extent")
    a,x,cb,ce,gb,ge,j,y,db,de = (clocks[k] for k in keys)
    check(a<=x<=cb<ce<=j<y<=db<de and x<=gb<ge<=j, "incomplete dependency")
    overlap = max(0,min(ce,ge)-max(cb,gb))
    return dict(owner_overlap_ns=overlap,stage_ns=y-a,through_down_ns=de-a,
                outside_owners_ns=y-a-(ce-cb)-(ge-gb)+overlap)


def price(n,fr):
    ac = fr["read"](fr["AC"])["lengths"][str(n)]
    p = fr["read"](fr["PROFILE"].format(n))
    hist,ops,_ = fr["profile"](n,fr["read"](fr["TRACE"].format(n)),p)
    check(ops[7]==4*K*N*39*(n-1), "arithmetic count")
    current = F(str(ac["mean_s"]["current"]))
    cost = fr["assign"](hist,(7,),True)[7]*current/F(str(p["profile_s"]))/10**9
    stages = 39*(n//WIDTH[n])
    useful = F(ops[7],8*10**12)
    gpu = cost*7/8
    fixed = F(stages*50,10**6)
    allowance = cost - fixed - current*3/100
    counts = [traffic(geometry(n,c,0)["rows"]) for c in range(n//WIDTH[n])]
    cpu = 39*sum(sum(t["cpu"].values()) for t in counts)
    metal = 39*sum(sum(t["metal"].values()) for t in counts)
    za = 39*sum(t["cpu"]["za_a_read"]+t["cpu"]["za_b_read"] for t in counts)
    def r(x):
        return round(float(x),6)
    return dict(stages=stages,charged_gate_up_s=r(cost),helper_useful_teraops=r(useful),
                cpu_logical_bytes=cpu,metal_minimum_bytes=metal,
                za_operand_bytes=za,minimum_za_logical_gbs=r(za/allowance/10**9),
                service_limit_ms=r(1000*allowance/stages),
                remaining_serial_ms=r(1000*(allowance-gpu)/stages),
                ideal_coverage_pct=r(100*(cost/8)/current),
                scenario_max_saved_pct=r(100*(cost/8-fixed)/current),
                required_tops=minimum_rate(useful,gpu,allowance),
                overlap75_tops=minimum_rate(useful,gpu,allowance,F(3,4)),
                overlap75_gpu2_tops=minimum_rate(useful,gpu*F(102,100),allowance,F(3,4)),
                required_overlap_pct_at_5_tops=r(100*(gpu+useful/5-allowance)/min(gpu,useful/5)))


def report():
    cpp,metal = parts()
    fr = runpy.run_path(str(ROOT/FRT))
    return dict(cpu_sha256=digest(cpp),metal_suffix_sha256=digest(metal),
                parity=predecessor(None),decision="keep_current",dispatch=False,
                shapes={m:traffic(m) for m in (2048,2047,2044,2043)},
                estimates={n:price(n,fr) for n in WIDTH})


if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True,indent=2))
