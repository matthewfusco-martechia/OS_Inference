"""Can seven BF16 block products replace eight? Offline source-arithmetic test only."""
from hashlib import sha256
import json
from pathlib import Path
from struct import pack, unpack

ROOT = Path(__file__).resolve().parents[2]
AC = "docs/prefill/project-cycle2/evidence/ac-02/verified.json"
TRACE = "docs/prefill/project-cycle/evidence/tail-{}/records/dictionary-gpu-{}.metal.json"
PAIR = "docs/prefill/project-cycle/evidence/tail-{}/verified.json"
HOT = "scripts/first_read/project_hot.mm"
PACK = "scripts/first_read/m5_packed_source.py"
FUSE = "scripts/first_read/m5_unified_fusion_source.py"
PINS = {
    AC: "5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246",
    PAIR.format(8192): "94a1f7d35768ddee08c83377cba90f766b0349f494111dc455ad75db50e9e1bd",
    PAIR.format(32704): "5e629ce1654be93910fb3d83c765219b0c37794183d2f038941eaa6eb0e2da22",
    TRACE.format(8192,8192): "cbe71362e78b5027d2900c8fb8f16ce2ac741eb7fce25b5cbacbfb11f78bbfcf",
    TRACE.format(32704,32704): "bf67af6f0b51126d654165b5af3e5135bde618fa340bb93788d71370941fadd0",
    HOT: "10c1d41ab727d7875b47de08a75ca91c9252b78711414ebffa64641e0dfb0b16",
    PACK: "3381f0f7e463b82d38720dd39361f0c1b005edfd62d9d017cbc2efb2ab9da04d",
    FUSE: "113f546aac742acd5fad7705e7412cc144dff7d9124a24c7ee62f6c042de173f",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(root):
    data = {}
    for rel, expected in PINS.items():
        path = root / rel
        require(path.is_file() and not path.is_symlink(), "missing dependency")
        raw = path.read_bytes()
        require(sha256(raw).hexdigest() == expected, "changed input " + rel)
        data[rel] = json.loads(raw) if rel.endswith(".json") else raw.decode()
    require("vec<T,4>(s * float4" in data[PACK] and
            "static_cast<bfloat16_t>(Dtile" in data[FUSE] and
            "bits &= 0xffff0000u" in data[HOT], "operand types")
    return data


def fp(x):
    return unpack(">f", pack(">f", x))[0]


def bf(x):
    # Nearest-even. Inputs in this study are finite, with ample exponent range.
    bits = int.from_bytes(pack(">f", x), "big")
    return unpack(">f", pack(">I", (bits + 32767 + ((bits >> 16) & 1)) & 0xffff0000))[0]


def weight(sign):
    # Values in a column for one 64-channel group. At channels 0 and 16
    # return sign. Channel 31 sets the remote endpoint. Zero activation there.
    require(sign in (-1, 0, 1), "invalid coefficient")
    scale = 1 if sign == -1 else -1
    codes = [15] * 64
    codes[31] = 0
    if sign:
        codes[0] = codes[16] = 14
    w = [bf(fp(scale*c - 15*scale)) for c in codes]
    require(w[0] == w[16] == sign and w[31] == -15*scale, "affine4 witness")
    return w


def collision(delta):
    # One output coordinate per quadrant, with two active K16 steps per
    # half. Other activation coordinates in both dimensions can all be zero.
    require(delta == bf(delta), "BF16 activation")
    zero = [0.] * 64
    a, b, c, d = zero.copy(), zero.copy(), zero, zero
    a[0], b[16] = 1., delta
    e, f, g, h = map(weight, (0, 0, -1, 1))

    def mix(x, y, sign=1):
        z = [i+sign*j for i,j in zip(x,y,strict=True)]
        require(list(map(bf,z)) == z, "inexact input transform")
        return z

    def dot(x,y):
        acc = 0.
        for i in range(0,len(x),16):
            # Never two nonzero products within any hardware step.
            products = [p*q for p,q in zip(x[i:i+16], y[i:i+16],strict=True) if p*q]
            require(len(products) <= 1, "ambiguous within-step reduction")
            acc = fp(acc + sum(products))
        return acc

    normal = [dot(a+b,e+g), dot(a+b,f+h), dot(c+d,e+g), dot(c+d,f+h)]
    m = [dot(mix(a,d),mix(e,h)), dot(mix(c,d),e), dot(a,mix(f,h,-1)),
         dot(d,mix(g,e,-1)), dot(mix(a,b),h), dot(mix(c,a,-1),mix(e,f)),
         dot(mix(b,d,-1),mix(g,h))]
    m1,m2,m3,m4,m5,m6,m7 = m
    fast = [fp(fp(fp(m1+m4)-m5)+m7), fp(m3+m5), fp(m2+m4), fp(fp(fp(m1-m2)+m3)+m6)]

    def words(xs, bits=32):
        return [pack(">f", bf(x) if bits==16 else x).hex()[:bits//4] for x in xs]
    return dict(seven_fp32=words(m), normal_fp32=words(normal),
                normal_bf16=words(normal,16), candidate_bf16=words(fast,16))


def fixture(mixed):
    # Replicate project_hot.mm's 8 x 16 x 32 left operand generation.
    # For either projection K, the 32-column panels repeat in both K halves.
    def left(i):
        x = ((i+1)*747796405 + 13) & 0xffffffff
        x = ((x ^ (x >> 16))*2246822519) & 0xffffffff
        v = x ^ (x >> 13)
        if not mixed:
            return (v%15 - 7) * .125
        return unpack(">f",pack(">I",(v & 0x807f0000) | ((116+v%15)<<23)))[0]

    failures = []
    for block in range(8):
        bad = 0
        for i in range(block*512,block*512+256):
            a = b = left(i)
            c = d = left(i+256)
            bad += sum(x != bf(x) for x in (a+d,c+d,a+b,c-a,b-d))
        failures.append(bad)
    return dict(failed_preadds=failures, checks_per_block=1280, exact_blocks=failures.count(0))


def union_ns(rows):
    end = cost = 0
    for start, stop in sorted((r[7],r[8]) for r in rows):
        require(0 <= start < stop, "invalid interval")
        cost += max(0,stop-max(start,end))
        end = max(stop,end)
    return cost


def budget(data,n,width):
    pair, trace = data[PAIR.format(n)], data[TRACE.format(n,n)]
    jobs = data[AC]["lengths"][str(n)]
    current, goal = jobs["mean_s"]["current"], jobs["target30_s"]
    require(goal == .7*jobs["mean_s"]["original"] and pair["matched_predictions"] == 64
            and pair["power"] == "AC Power" and trace["n"] == n, "different profile")
    rows = trace["rows"]
    ids = (1,5,7,9)
    selected = [r for r in rows if r[2] in ids]
    expected = [(j,l,s,min(width,n-1-j*width))
                for j in range(n//width) for l in range(39) for s in ids]
    require(sorted(tuple(r[:4]) for r in selected) == expected, "missing projection")
    whole = union_ns(rows)
    require(whole == round(pair["gpu"]["covered_s"]*1e9), "changed trace")
    paid = [union_ns(selected), whole-union_ns(r for r in rows if r[2] not in ids)]
    seconds = [t/1e9/pair["profile_s"]*current for t in paid]
    required = [(current-goal)/s for s in seconds]
    k_n = [(5120,k) for k in (5120,1024,1024,5120,17408,17408)] + [(17408,5120)]
    variants = {}
    calls = n//width * 39
    for depth in (1,2,3):
        require(all(dim % (64<<depth)==0 for shape in k_n for dim in shape), "leaf alignment")
        ratio = (7/8)**depth
        # Straight recursion materializing transforms once per operand and split.
        nodes = sum(7**j/4**(j+1) for j in range(depth))
        adds = sum(5*(2048*k+k*out)+8*2048*out for k,out in k_n)
        variants[str(depth)] = dict(work_fraction=ratio, ideal_s=[current-(1-ratio)*s for s in seconds],
              prechecked_coverage_pct=[100*r/(1-ratio) for r in required],
              after_attempt_coverage_pct=[100*(r+ratio) for r in required],
              transform_adds=int(calls*nodes*adds), padded_within_k16_ratio=(7/4)**depth,
              dense_gate_up_leaves_mib=2*5120*17408*2*(7/4)**depth/(1<<20))
    return dict(original_s=jobs["mean_s"]["original"], current_s=current, goal30_s=goal,
                projection_ops=2*(n-1)*39*sum(k*out for k,out in k_n), transferred_s=seconds,
                projection_cut_pct=[100*r for r in required], levels=variants)


def report():
    data = load(ROOT)
    first, second = collision(0.), collision(2.**-25)
    require(first["seven_fp32"] == second["seven_fp32"] and
            first["normal_bf16"] != second["normal_bf16"], "lost collision")
    return dict(advance=False, reason="same seven FP32 words, different BF16 outputs",
                order=["inclusive","exclusive"], zero=first, tiny=second,
                left_only=dict(dyadic=fixture(False),mixed=fixture(True)),
                lengths={str(n):budget(data,n,w) for n,w in ((8192,2048),(32704,2044))})


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
