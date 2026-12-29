"""CPU feasibility of 16-coordinate affine4 groups on the stock K32 primitive."""
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import runpy
import struct

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/"ProjectKeyCorrection/check.py"
PIN = "8faf365567877005c508f85be94d73a0f94bc60362e62a764ef3bda73cc08ff0"
if SOURCE.resolve()!=SOURCE or sha256(SOURCE.read_bytes()).hexdigest()!=PIN:
    raise ValueError("changed arithmetic")
M = runpy.run_path(str(SOURCE))
stock,F,bf,read,bits,dot,check = (M[k] for k in ("stock","F","bf","read","bits","dot","require"))
PITCH,N = 33792,32704
MODES = ("stock","shadow","split")


def prefill(words,mode):
    """One 32-coordinate logical group. No physical copies survive the write."""
    check(mode in MODES and len(words)==32,"width/mode")
    if mode!="split":
        _,(codes,s,b),_ = stock(words)
        copies = 1 if mode=="stock" else 2
        return codes,(s,)*copies,(b,)*copies
    output = []
    for i in (0,16):
        half = list(words[i:i+16])
        _,(codes,s,b),_ = stock(half*2)
        check(codes[:2]==codes[2:],"duplicated lanes")
        output.append((codes[:2],s,b))
    return tuple(sum((v[0] for v in output),())),tuple(v[1] for v in output),tuple(v[2] for v in output)


def append(words,mode):
    """Separate 32-lane gather, reduction and byte writes for a native 128-wide row."""
    check(len(words)==128 and mode in MODES,"native extent")
    degree = 2 if mode=="stock" else 4
    raw = [None]*64
    coeff = []
    for group in range(2):
        for y in range(degree):
            t = degree*group+y
            def location(lane):
                if mode=="stock":
                    return 32*t+lane
                if mode=="shadow":
                    return 32*(t//2)+(lane^(16*(t%2)))
                return 16*t+lane%16
            src = [words[location(j)] for j in range(32)]
            _,(q,s,b),_ = stock(src)
            coeff.append((s,b))
            data = F["unpack"](q)
            for lane in range(0,64//degree,2):
                pos = (32//degree)*t+lane//2
                check(raw[pos] is None,"code alias")
                raw[pos] = data[lane] | data[lane+1]<<4
    return struct.unpack("<16I",bytes(raw)),tuple(s for s,_ in coeff),tuple(b for _,b in coeff)


def operands(fields):
    codes,s,b = fields
    check(len(s)==len(b) and len(s) in (1,2),"coefficient count")
    q = F["unpack"](codes)
    size = 32//len(s)
    result = [[],[],[]]
    for i,(scale,bias) in enumerate(zip(s,b,strict=True)):
        for out,v in zip(result,F["reconstruct"](q[size*i:size*(i+1)],scale,bias),strict=True):
            out.extend(v)
    return result


def example():
    # A one-term cancellation straddles the split. The smaller group picks a
    # different scale on one side. This can swap two competing key scores.
    a = [0.625]*14+[0.,1.]+[0.625]*14+[0.,2.]
    b = [0.]*16+[1/128]+[0.]*15
    q = [1.]+[0.]*15+[-1.]+[0.]*15
    result = {}
    for i,path in enumerate(M["paths"]):
        r = dict(unpacked=[dot(q,v) for v in (a,b)])
        for mode in ("stock","split"):
            r[mode] = [dot(q,operands(prefill(list(map(bf,v)),mode))[i]) for v in (a,b)]
        for k in r:
            check((r[k][0]<r[k][1]) == (k=="split") and r[k][0]!=r[k][1],"lost reversal")
        result[path] = r
    return result


def budget():
    # Logical tensors, excluding allocator and command lifetimes.
    limits = {}
    for w in (32,16):
        strides = (64,256//w,256//w,64,4,4)
        bpr = sum(strides)*40*8
        check(all((PITCH*8*p)%16384==0 for p in strides),"plane alignment")
        limits[str(w)] = dict(row_bytes=bpr,cache_bytes=bpr*PITCH,reserve_bytes=bpr*2560,
                              total_with_reserve=bpr*(PITCH+2560),key_code_bytes=64*PITCH*40*8,
                              groups_written=(N+63)*40*8*(128//w))
    # Calls after the initial current-only chunk dequantize to the whole attended length.
    ends = [min(N-1,2044*i) for i in range(2,17)]+[N]
    rates = {"expanded_prompt_input":(2044,512),"expanded_write_codes":(2044,128),
             "expanded_history_codes":(N,128),"expanded_history_dense":(N,512),
             "compact_history_dense":(N,256)}
    return dict(layout=limits,peak_logical_one_tensor={k:n*8*size for k,(n,size) in rates.items()},
                expanded_history_code_bytes_all_reads=sum(ends)*8*128*40,
                expanded_history_dense_bytes_all_reads=sum(ends)*8*512*40,
                witness_bytes=65536,collapsed_plane_bytes=8*PITCH*8,actual_peak_bytes=None,
                actual_latency_s=None)


def analyze():
    rng = random.Random(M["QUERY_SEED"])
    digest = sha256()
    stats = {p:dict(stock_sse=0.,split_sse=0.,better=0,equal=0,worse=0,
                    dot_better=0,dot_equal=0,dot_worse=0) for p in M["paths"]}
    data = list(F["synthetic"]())
    check(len(data)==160,"unexpected fixture count")
    for i in range(0,len(data),4):
        row = data[i:i+4]
        for mode in MODES:
            scales = [prefill(v,mode) for v in row]
            pack = tuple(tuple(a for parts in scales for a in parts[j]) for j in range(3))
            check(pack==append(sum(row,[]),mode),"native indexing")
            digest.update(struct.pack("<16I",*pack[0]))
            for part in pack[1:]:
                digest.update(struct.pack("<"+"H"*len(part),*part))
        for words in row:
            src = list(map(read,words))
            x,shadow,y = (operands(prefill(words,m)) for m in MODES)
            queries = [[read(bf(rng.randrange(-256,257)/128)) for _ in range(32)] for _ in range(8)]
            for p,old,sh,new in zip(M["paths"],x,shadow,y,strict=True):
                check(list(map(bits,old))==list(map(bits,sh)),"shadow mismatch")
                d = stats[p]
                def compare(a,b,prefix):
                    d[prefix+("better" if b<a else "worse" if b>a else "equal")] += 1
                a,b = [math.fsum((t-y)**2 for t,y in zip(src,output,strict=True)) for output in (old,new)]
                d["stock_sse"] += a
                d["split_sse"] += b
                compare(a,b,"")
                for q in queries:
                    target = dot(q,src)
                    compare(abs(dot(q,old)-target),abs(dot(q,new)-target),"dot_")
    for d in stats.values():
        d["sse_reduction_pct"] = 100*(1-d["split_sse"]/d["stock_sse"])
    return dict(synthetic_groups=len(data),queries_per_group=8,query_seed=M["QUERY_SEED"],
                packed_sha256=digest.hexdigest(),paths=stats,rank_reversal=example(),storage=budget(),
                scalar_source=PIN,model_measured=False)


if __name__=="__main__":
    print(json.dumps(analyze(),sort_keys=True,indent=2,allow_nan=False))
