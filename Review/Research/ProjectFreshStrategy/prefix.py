"""Audit exact row sharing and test a partial-prefix projection fork. No model or SDK."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
from struct import pack, unpack

ROOT = Path(__file__).resolve().parents[2]
AC = "docs/prefill/project-cycle2/evidence/ac-02/verified.json"
COUNT = "docs/prefill/project-cycle2/evidence/count-01/"
PROFILE = "docs/prefill/project-cycle/evidence/tail-{0}/"
GPU = PROFILE+"records/dictionary-gpu-{0}.metal.json"
PAIR = PROFILE+"verified.json"
SRC = "scripts/first_read/"
SAMPLE = "Research/ProjectActivationCounts/ActivationCounts.swift.in"
PINS = {
    AC:"5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246",
    COUNT+"verified.json":"d756be6b2fe7f4826600493ff980e820e6a487339e9d2deaf4d83f550cb1d25b",
    COUNT+"data/00.json":"ee191573a650bcee8405b089f794f1408021cfc48ee313ebefdf7bd64e3c336b",
    COUNT+"data/01.json":"47aebf49acf5c77cc13d7e4ae855e7cb4065da372492b6932d700d445ad7d518",
    PAIR.format(8192):"94a1f7d35768ddee08c83377cba90f766b0349f494111dc455ad75db50e9e1bd",
    PAIR.format(32704):"5e629ce1654be93910fb3d83c765219b0c37794183d2f038941eaa6eb0e2da22",
    GPU.format(8192):"cbe71362e78b5027d2900c8fb8f16ce2ac741eb7fce25b5cbacbfb11f78bbfcf",
    GPU.format(32704):"bf67af6f0b51126d654165b5af3e5135bde618fa340bb93788d71370941fadd0",
    SAMPLE:"dcc2bddf708829c3624748010b2cb64f3c968deef96faaca2fae61ec38a659aa",
    SRC+"project_gpu.swift":"fba916f3bd081b74fee7632c85a6ee077afed57257908f3df9cba89c36d716ff",
    SRC+"M5Packed.swift":"85d0dc3e2ede6df2421239e7fcfe6a344d18f8343366c844a121eb4d265c8367",
    SRC+"M5UnifiedFusion.swift":"6b6a2b71847372e1de26ead9663ea51384586cc916ec928307e0a5d46de56b5b",
    SRC+"M5Unified.swift":"db61d7237935a8e00a9d7c1d24553ec88ea94ebda7e5186f9d71410d897fc0e0",
    SRC+"m5_more.py":"c882bd6e73be4984492e20762e4737605f93b33517a793317e43a086f3a2d04a",
    SRC+"m5_packed_source.py":"3381f0f7e463b82d38720dd39361f0c1b005edfd62d9d017cbc2efb2ab9da04d",
    SRC+"m5_unified_fusion_source.py":"113f546aac742acd5fad7705e7412cc144dff7d9124a24c7ee62f6c042de173f",
}
# BalanceMeter site -> ordered K extent, physical output columns
ROLES = {1:(5120,7168), 5:(5120,5120), 7:(5120,34816), 9:(17408,5120)}
SHARE = Fraction(3,4)*Fraction(7,8)


def check(ok,why):
    if not ok:
        raise ValueError(why)


def inputs():
    data = {}
    for key,pin in PINS.items():
        p = ROOT/key
        check(p.is_file() and not p.is_symlink(),"Missing input")
        b = p.read_bytes()
        check(sha256(b).hexdigest()==pin,"Changed "+key)
        data[key] = json.loads(b) if key.endswith(".json") else b.decode()
    check("1 + $0 * (channels / 8)" in data[SAMPLE]
          and "rows: 64, rowsPerGroup: 16" in data[SRC+"M5Packed.swift"]
          and "64, 64, 64, 16>" in data[SRC+"M5UnifiedFusion.swift"]
          and "post, gateUp, activation, down" in data[SRC+"project_gpu.swift"]
          and "bits == 4 && group_size == 64" in data[SRC+"m5_packed_source.py"]
          and "activated * u" in data[SRC+"m5_unified_fusion_source.py"],"Source geometry")
    return data


def cut(k):
    check(k in (5120,17408),"Unsupported K")
    p = 7*k//8
    check(p%64==0 and p<=1+7*(k//8)<p+16,"Last sample")
    return p


def packs(labels):
    # Arbitrary in-chunk packing, 16 independent quartets per full tile.
    return sum(freq//4 for freq in Counter(labels).values())//16


def indistinguishable(k,m):
    """Sparse construction. All unspecified channels are +0 in both worlds."""
    p = cut(k)
    check(0<m<=2048,"Width")
    tags,common,split,early_a,early_b = [],[],[],[],[]
    for i in range(m):
        # Keep all eight sampled words and the multiset of row values.
        # Swap just two unsampled channels across the fork boundary.
        a = {2:0x3f80,p+1:0x3800+i,p+2:0x3000+i}
        b = dict(a)
        b[2],b[p+2] = b[p+2],b[2]
        def sample(x,stride=k//8):
            return tuple(x.get(1+j*stride,0) for j in range(8))
        check(sample(a)==sample(b) and sorted(a.values())==sorted(b.values()),"Witness drift")
        tags.append(sample(a))
        common.append(active_prefix(a,p))
        split.append(active_prefix(b,p))
        early_a.append(sample(a,1))
        early_b.append(sample(b,1))
    check(len(set(tags))==m and packs(common)==m//64 and packs(split)==0,"Prefix ambiguity")
    return dict(distinct_tags=m,distinct_prefixes=[len(set(common)),len(set(split))],
                possible_blocks=[packs(common),packs(split)],early_upper=[packs(early_a),packs(early_b)])


def f32(x):
    return unpack(">f",pack(">f",x))[0]


def bf16(x):
    bits = int.from_bytes(pack(">f",x),"big")
    return (bits+32767+((bits>>16)&1))>>16


def value(word):
    return unpack(">f",pack(">I",word<<16))[0]


def active_prefix(row,p):
    # Canonical sparse encoding with implicit +0. Explicit -0 remains.
    check(all(type(i) is int and i>=0 and type(w) is int and 0<=w<=65535
              and (w&0x7f80)!=0x7f80 for i,w in row.items()),"Nonfinite or invalid word")
    return tuple(sorted((i,w) for i,w in row.items() if i<p and w!=0))


def fork(rows,k):
    """One sparse output column, 64 rows. K16 contains at most one nonzero term."""
    p = cut(k)
    check(len(rows)==64 and all(max(r,default=0)<k for r in rows),"Invalid tile")
    keys = [active_prefix(r,p) for r in rows]
    check(all(key==keys[i%16] for i,key in enumerate(keys)),"Unequal prefix, take stock")
    # Use affine4 scale -1, bias 15. Code 14 at channel 1 of each group,
    # code 0 at channel 0 (unused), code 15 elsewhere. FP32 adds are exact
    # in this fixture. No assumption about the order inside a general MMA.
    check(all(all(i%64!=0 for i in r) for r in rows),"Endpoint used")
    def steps(row,lo,hi,acc):
        for t in range(lo,hi,16):
            x = value(row.get(t+1,0)) if t%64==0 else 0.0
            acc = f32(acc+x)
        return acc
    reference = [steps(r,0,k,0.0) for r in rows]
    leader = [steps(r,0,p,0.0) for r in rows[:16]]
    actual = [steps(r,p,k,leader[i%16]) for i,r in enumerate(rows)]
    check(all(pack(">f",a)==pack(">f",b) for a,b in zip(actual,reference)),"FP32 mismatch")
    wrong = steps(rows[0],p,k,value(bf16(leader[0])))
    return dict(k=k,cut=p,fp32_agree=len(actual),k16_steps_per_output_column=[64*k//16,
                (16*p+64*(k-p))//16],leader_fp32=pack(">f",leader[0]).hex(),
                correct_bf16=f"{bf16(actual[0]):04x}",early_store_bf16=f"{bf16(wrong):04x}")


def fixture(k):
    return [{1:bf16(1.0),65:bf16((1+i%16)*2**-9),cut(k)+1:bf16(i//16-1.0)}
            for i in range(64)]


def union(rows):
    ns = hi = 0
    for a,b in sorted((r[7],r[8]) for r in rows):
        check(type(a) is type(b) is int and 0<=a<b,"Bad interval")
        ns += max(0,b-max(a,hi))
        hi = max(hi,b)
    return ns


def census(n,data):
    idx = {8192:0,32704:1}[n]
    w = [2048,2044][idx]
    expected = [(c,l,s,w-int(c==n//w-1)) for c in range(n//w) for l in range(39) for s in ROLES]
    record = data[COUNT+f"data/{idx:02}.json"]
    counts = record["counts"]
    raw = record["row"]
    verified = data[COUNT+"verified.json"]
    prior = verified["rows"][idx]
    check(verified["complete"] and verified["retire_both"] and not verified["reuse_authorized"]
          and prior["n"]==raw["n"]==n and raw["reused_tokens"]==0 and raw["completed"]
          and raw["document"]=="dictionary" and raw["cache_bits"]==4
          and raw["active_bytes"]==prior["active_bytes"]==n*46080
          and len(raw["token_ids"])==prior["predictions"]==64
          and raw["correct_positions"]==prior["correct_positions"]==[8,0][idx],"Wrong reference")
    check(len(counts)==len(expected)==prior["rows"],"Wrong count")
    for x,key in zip(counts,expected):
        check(len(x)==5 and all(type(v) is int for v in x) and tuple(x[:4])==key
              and 1<=x[4]<=x[3],"Incomplete census")
        check((x[1:3]==[0,1])==(x[4]<x[3]),"Changed distinct sites")
    profile = data[PAIR.format(n)]
    rows = data[GPU.format(n)]["rows"]
    check(profile["matched_predictions"]==64 and profile["power"]=="AC Power"
          and round(profile["gpu"]["covered_s"]*1e9)==union(rows),"Wrong trace")
    check([tuple(r[:4]) for r in rows if r[2] in ROLES]==expected,"Misaligned sites")
    credit = 0
    for x,r in zip(counts,(r for r in rows if r[2] in ROLES)):
        # No stage 7 repeats, hence no separate activation credit.
        credit += (32-(x[4]+63)//64)*(r[8]-r[7])
    profile_ns = round(profile["profile_s"]*1e9)
    pct = 100*credit/(32*profile_ns)
    check(abs(pct-prior["upper_pct"]["64"])<1e-10,"Full row replay drift")
    selected = [r for r in rows if r[2] in ROLES and r[1:3]!=[0,1]]
    check(sum(r[8]-r[7] for r in selected)==union(selected),"Projection overlap")
    return pct,profile_ns,selected


def minimum(costs,required):
    """Most favorable allocation first. A unit is one 64-row block at one site."""
    needed = Fraction(required)*32/SHARE
    count = 0
    for duration,available in sorted(costs,reverse=True):
        take = min(available,math.ceil(needed/duration))
        count += take
        needed -= take*duration
        if needed<=0:
            return count
    return None


def upper(rows,observed):
    """Optional summary per site (chunk, layer, stage, m, disjoint sets of four).
    A hit on sampled leading words is only an upper bound on a full prefix hit.
    """
    check(len(rows)==len(observed),"Missing prefix counts")
    total = 0
    for r,item in zip(rows,observed):
        check(len(item)==5 and all(type(v) is int for v in item) and list(item[:4])==r[:4]
              and 0<=item[4]<=r[3]//4,"Invalid prefix count")
        total += (r[8]-r[7])*(item[4]//16)
    return total*SHARE/32


def analyze(n,data):
    pct,profile,rows = census(n,data)
    ac = data[AC]["lengths"][str(n)]
    current = Fraction(str(ac["mean_s"]["current"]))
    original = Fraction(str(ac["mean_s"]["original"]))
    scale = current/profile
    selected = union(rows)
    costs = [(r[8]-r[7],r[3]//64) for r in rows]
    blocks = sum(b for _,b in costs)
    maximum = upper(rows,[r[:4]+[r[3]//4] for r in rows])
    check(maximum==sum(d*b for d,b in costs)*SHARE/32,"Packing bound")
    goals = {}
    for label,gap in (("3pct_current",current*3/100),("30pct_original",current-original*7/10),
                      ("60pct_original",current-original*4/10)):
        target = gap/scale
        required = minimum(costs,target)
        goals[label] = dict(gap_s=float(gap),minimum_blocks=required,
            fraction_of_max_credit=float(target/maximum),
            prefix_fraction_if_every_block_eligible=float(target*Fraction(7,8)/maximum),
            overhead_5pct_count=minimum(costs,target+Fraction(selected,20)))
    # Input scan volumes count one logical pass. A leader writes 16 x N FP32
    # words shared by three followers within each full site tile.
    full_scan = tags = relay = logical_cut = 0
    for _,_,site,m,*_ in rows:
        k,columns = ROLES[site]
        full_scan += 2*m*cut(k)
        tags += 2*m*8
        relay += (m//64)*16*columns*4*4
        logical_cut += (m//64)*48*columns*cut(k)*2
    return dict(current_s=float(current),original_s=float(original),full_row_upper_pct=pct,
                dictionary_correct_of_8=8 if n==8192 else 0,sites_excluding_first_qkv=len(rows),
                complete_blocks=blocks,selected_s=float(selected*scale),
                all_complete_blocks_saving_s=float(maximum*scale),
                all_complete_blocks_ops_removed=logical_cut,goals=goals,
                logical_bytes=dict(one_tag_pass=tags,one_prefix_pass=full_scan,all_blocks_local_relay=relay))


def report():
    data = inputs()
    return dict(decision="No device job. Prefix multiplicities were not observed.",
                eligible=False,actual_eligible_blocks=None,share_per_supported_block=float(SHARE),
                fork=[fork(fixture(k),k) for k in (5120,17408)],
                ambiguity={m:indistinguishable(5120,m) for m in (2048,2047,2044,2043)},
                lengths={n:analyze(n,data) for n in (8192,32704)},
                scope="Single synthetic dictionary per length. Arithmetic and transferred-time model only.")


if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True,indent=2,allow_nan=False))
