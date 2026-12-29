"""Model-free falsifier. Fit K coefficient words, never the original packed codes."""
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import runpy
import struct

HERE = Path(__file__).resolve().parent
PACKER = "2d74c2676d800763b7386618d8570bc71a753e1eb8b6cb1fba36ca9150e92fed"
META = dict(role="K", bits=4, group=32, mode="affine", input="bfloat16",
            codes="uint32", scales="bfloat16", biases="bfloat16")
PATHS = ("native_fp32", "prefill_one_round", "prefill_split_round")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(name, digest):
    path = HERE.parent / name
    require(path.resolve() == path and sha256(path.read_bytes()).hexdigest() == digest,
            "changed helper " + name)
    return runpy.run_path(str(path))


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def read(word):
    require(type(word) is int and 0 <= word < 65536 and word & 0x7f80 != 0x7f80,
            "invalid BF16")
    return struct.unpack("<f", struct.pack("<I", word << 16))[0]


def bf(x):
    """FP32 to BF16, nearest-even, reject nonfinite operands and overflow."""
    require(math.isfinite(x), "nonfinite source")
    b = bits(x)
    out = (b + 0x7fff + ((b >> 16) & 1)) >> 16
    if out & 0x7f80 == 0x7f80:
        raise OverflowError("BF16 overflow")
    return out


def unpack(packed):
    require(len(packed) == 4 and all(type(w) is int and 0 <= w < 2**32 for w in packed),
            "invalid UInt32 codes")
    return [(word >> (4*i)) & 15 for word in packed for i in range(8)]


def reconstruct(levels, scale, bias):
    """FP32 native operands plus both plausible BF16 prefill evaluation orders."""
    a, b = read(scale), read(bias)
    # BF16 × a nibble needs at most 12 significant bits before range checks.
    products = [f32(a*q) for q in levels]
    native = [f32(t+b) for t in products]
    return (native, [read(bf(v)) for v in native],
            [read(bf(f32(read(bf(t))+b))) for t in products])


def tree(terms):
    # Freeze the pair order, rather than assuming any device reduction order.
    lanes = list(terms)
    require(len(lanes) == 32, "lane count")
    for offset in (16,8,4,2,1):
        lanes = [f32(lanes[i] + lanes[i+offset]) for i in range(offset)]
    return lanes[0]


def error(src, got):
    diff = [x-y for x,y in zip(src,got,strict=True)]
    return (tree(f32(f32(d)*f32(d)) for d in diff), math.fsum(d*d for d in diff))


def fit(words, packed, scale, bias, meta, mode):
    """Accept the writer's actual fields. Off and shadow must return original bits."""
    require(type(meta) is dict and meta == META and type(meta["group"]) is type(meta["bits"]) is int,
            "wrong route or dtype")
    require(len(words) == 32 and mode in ("off","shadow","fit"), "invalid mode or width")
    src = [read(w) for w in words]
    q = unpack(packed)
    a = read(scale)
    read(bias)
    old = tuple(packed), scale, bias
    unchanged = lambda reason: (old, reason)
    if mode == "off":
        return unchanged("off")
    if not a or any(0 < (w & 0x7fff) < 128 for w in [*words,scale,bias]):
        return unchanged("range")
    u = sum(q)
    det = 32*sum(v*v for v in q)-u*u
    if not det or min(src) == max(src):
        return unchanged("degenerate")
    try:
        sx = tree(src)
        sxy = tree(f32(x*v) for x,v in zip(src,q))
        slope = f32(f32(f32(32*sxy) - f32(u*sx)) / det)
        candidate = bf(slope), bf(f32(sx-f32(slope*u))/32)
        if not read(candidate[0]) or ((candidate[0]^scale) & 0x8000):
            return unchanged("sign")
        if any(0 < (w & 0x7fff) < 128 for w in candidate):
            return unchanged("range")
        if candidate == (scale,bias):
            return unchanged("equal")
        before = reconstruct(q,scale,bias)
        after = reconstruct(q,*candidate)
        # Require strict improvement under the FP32 reduction and an independent
        # binary64 check. The latter is an offline audit, not a GPU requirement.
        for orig, prop in zip(before,after):
            old_sum, old_audit = error(src,orig)
            new_sum, new_audit = error(src,prop)
            if not (new_sum < old_sum and new_audit < old_audit):
                return unchanged("no_dominance")
    except OverflowError:
        return unchanged("range")
    return (old if mode == "shadow" else (tuple(packed),*candidate)), "accepted"


def synthetic():
    """32 established scalar cases and 128 independent, artificial vectors."""
    helper = pinned("ProjectG32Metal/probe.py",PACKER)
    for i in range(32):
        yield helper["fixture"](i)
    rng = random.Random(3804721)
    for i in range(128):
        values = [rng.randrange(-1000,1001)/256 for _ in range(32)]
        if i%4 == 1:
            values[i//4] *= 8
        elif i%4 == 2:
            values = list(map(abs,values))
        elif i%4 == 3:
            values = [-abs(x) for x in values]
        yield list(map(bf,values))


def fixture_receipt(mode, path):
    """Expected raw bit patterns for the synthetic operand witness, never model data."""
    require(path in PATHS[1:], "prefill path")
    helper = pinned("ProjectG32Metal/probe.py",PACKER)
    words = helper["fixture"](7)
    packed,s,b,_ = helper["oracle"](words)
    (packed,s,b),_ = fit(words,packed,s,b,META,mode)
    values = reconstruct(unpack(packed),s,b)
    return dict(mode=mode,fixture=7,metadata=dict(META),codes=list(packed),scale=s,bias=b,
                unpack_uint32=list(map(bits,values[0])),
                prefill_uint16=list(map(bf,values[PATHS.index(path)])))


def verify_operands(receipts):
    """Identify the MLX arithmetic on a discriminating vector. Reject mixed rounding."""
    encode=lambda x: json.dumps(x,sort_keys=True,allow_nan=False)
    possible = [p for p in PATHS[1:] if encode(receipts)==encode(
        [fixture_receipt(m,p) for m in ("off","shadow","fit")])]
    require(len(possible)==1,"unresolved or changed affine operation")
    return possible[0]


def falsify():
    helper = pinned("ProjectG32Metal/probe.py",PACKER)
    totals = {k:[0.,0.] for k in PATHS}
    reasons, witness = {}, None
    worsened = split_differences = 0
    for i, words in enumerate(synthetic()):
        packed,scale,bias,dense = helper["oracle"](words)
        require(helper["release_fields"](words) == (packed,scale,bias), "stock packing disagreement")
        old = tuple(packed),scale,bias
        inp = words,packed,scale,bias,META
        for mode in ("off","shadow"):
            require(fit(*inp,mode)[0] == old, "no-op changed bits")
        candidate,reason = fit(*inp,"fit")
        require(candidate[0] == old[0] and (candidate != old) == (reason=="accepted"), "fit provenance")
        reasons[reason] = reasons.get(reason,0) + 1
        q = unpack(packed)
        before, after = (reconstruct(q,*fields[1:]) for fields in (old,candidate))
        require(list(map(bits,before[0])) == dense, "changed native unpack")
        split_differences += before[1] != before[2]
        src = list(map(read,words))
        for path,x,y in zip(PATHS,before,after):
            a,b = error(src,x)[1],error(src,y)[1]
            require((b<a) if reason=="accepted" else (a==b), "not a strict improvement")
            totals[path][0] += a
            totals[path][1] += b
        # Dotting with a one-coordinate query isolates a component where
        # reducing total squared error makes a real attention operand worse.
        bad = [j for j in range(32) if all(abs(y[j]-src[j]) > abs(x[j]-src[j])
                                          for x,y in zip(before,after))]
        worsened += bool(bad)
        if bad and witness is None:
            j = bad[0]
            witness = dict(vector=i,coordinate=j,exact=src[j],old=before[0][j],fit=after[0][j])
    return dict(groups=sum(reasons.values()),decisions=reasons,split_rounding_differs=split_differences,
                groups_with_worse_coordinate_all_paths=worsened,one_hot_counterexample=witness,
                synthetic_sse={k:dict(before=a,after=b,ratio=b/a) for k,(a,b) in totals.items()},
                model_executed=False)


if __name__ == "__main__":
    print(json.dumps(falsify(),sort_keys=True,indent=2,allow_nan=False))
