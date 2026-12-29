"""CPU-only bounds on within-chunk, same-layer exact BF16 row sharing."""
import json
import math
from hashlib import sha256
from pathlib import Path
from struct import pack, unpack

ROOT = Path(__file__).resolve().parents[2]
DOCS = 'docs/prefill/project-cycle'
AC = DOCS+'2/evidence/ac-02/verified.json'
LOCAL = DOCS+'2/evidence/locality-01/verified.json'
PAIR = DOCS+'/evidence/tail-{0}/verified.json'
GPU = DOCS+'/evidence/tail-{0}/records/dictionary-gpu-{0}.metal.json'
SRC = 'scripts/first_read/'
PINS = {
    AC: '5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246',
    LOCAL: 'abef82ffe66ded9fa91afc13f668ac87a68fe4594f9ff69588cd56c7d7db224a',
    PAIR.format(8192): '94a1f7d35768ddee08c83377cba90f766b0349f494111dc455ad75db50e9e1bd',
    PAIR.format(32704): '5e629ce1654be93910fb3d83c765219b0c37794183d2f038941eaa6eb0e2da22',
    GPU.format(8192): 'cbe71362e78b5027d2900c8fb8f16ce2ac741eb7fce25b5cbacbfb11f78bbfcf',
    GPU.format(32704): 'bf67af6f0b51126d654165b5af3e5135bde618fa340bb93788d71370941fadd0',
    SRC+'project_gpu.swift': 'fba916f3bd081b74fee7632c85a6ee077afed57257908f3df9cba89c36d716ff',
    SRC+'M5Unified.swift': 'db61d7237935a8e00a9d7c1d24553ec88ea94ebda7e5186f9d71410d897fc0e0',
    SRC+'M5Packed.swift': '85d0dc3e2ede6df2421239e7fcfe6a344d18f8343366c844a121eb4d265c8367',
    SRC+'M5UnifiedFusion.swift': '6b6a2b71847372e1de26ead9663ea51384586cc916ec928307e0a5d46de56b5b',
    SRC+'m5_more.py': 'c882bd6e73be4984492e20762e4737605f93b33517a793317e43a086f3a2d04a',
    SRC+'m5_unified_fused.py': 'fb636036212f91db7e1a7718e512636fc4f86bef4061844b5490aaeef57709cd',
    SRC+'m5_extended.py': '20943f91763d74136af960d4353b4395ba88c20fbf9966e62b05ea7cfd433926',
}
# Keys are the actual stage ordinals in BalanceMeter.Step.
WIDTHS = {1:5120, 5:5120, 7:5120, 9:17408}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def inputs():
    result = {}
    for name,pin in PINS.items():
        path = ROOT/name
        check(path.is_file() and not path.is_symlink(), 'missing input')
        raw = path.read_bytes()
        check(sha256(raw).hexdigest() == pin, 'source changed: '+path.name)
        if name.endswith('.json'):
            result[name] = json.loads(raw)
    return result


def tag(row):
    # A rejection witness only. Unequal tags exclude full equality.
    return tuple(row[1+i*len(row)//8] for i in range(8))


def compact(rows):
    """One projection site from one layer and chunk. Compare all unsigned words."""
    check(0 < len(rows) <= 2048 and len(rows[0]) in (5120,17408), 'shape')
    leaders, inverse, groups = [], [], {}
    for i,r in enumerate(rows):
        check(type(r) is tuple and len(r)==len(rows[0]) and all(type(w) is int and 0<=w<65536
                                          and w & 0x7f80 != 0x7f80 for w in r), 'unsupported row')
        candidates = groups.setdefault(tag(r), [])
        for j in candidates:
            if rows[leaders[j]] == r:
                inverse.append(j)
                break
        else:
            inverse.append(len(leaders))
            candidates.append(len(leaders))
            leaders.append(i)
    return leaders,inverse


def examples():
    # One finite, exactly representable nonzero product in the entire dot.
    def value(word):
        return unpack('>f', pack('>I',word<<16))[0]
    a = tuple(0 if i%64==0 else 0x3f80 for i in range(5120))
    b = a[:-1]+(0x3f81,)
    codes = tuple(0 if i%64==0 else (14 if i==5119 else 15) for i in range(5120))
    def dot(x):
        return sum(value(w)*(15-code) for w,code in zip(x,codes))
    leaders, inverse = compact([a,b,a,a,b])
    # A current value can change without changing its rounded 4-bit code.
    outputs = [dot(a),dot(b)]
    # Repeated token T, different preceding context. Identically zero QK
    # logits and exactly representable first and fourth row sums.
    v = [1,-1,-1,1]
    return dict(sample_tags_equal=tag(a)==tag(b), representatives=leaders, inverse=inverse,
                dot_bf16=[pack('>f',x).hex()[:4] for x in outputs],
                same_affine_group_codes=[round(15-x) for x in outputs],
                attention_on_repeated_T=[v[0],sum(v)/4])


def tiles(m, lower, group):
    check(type(m) is int and m in (2048,2047,2044,2043)
          and type(lower) is int and 1<=lower<=m and type(group) is int and group in (64,256), 'invalid count')
    return (2048 - ((lower+group-1)//group)*group)//64


def union(rows):
    end = total = 0
    for start,stop in sorted((r[7],r[8]) for r in rows):
        check(0<=start<stop,'GPU interval')
        total += max(0,stop-max(end,start))
        end=max(end,stop)
    return total


def shape(n):
    check(type(n) is int and n in (8192,32704), 'unregistered length')
    w = 2048 if n==8192 else 2044
    return [w]*(n//w-1)+[w-1]


def sites(n):
    return {(c,l,s):m for c,m in enumerate(shape(n)) for l in range(39) for s in WIDTHS}


def coverage(n, rows):
    expected=[(c,l,s,m) for c,m in enumerate(shape(n)) for l in range(39) for s in range(10)
              if not (s==3 and c==0 or s==8 and n==32704)]
    check([tuple(r[:4]) for r in rows]==expected,'profile coverage')


def upper(n,rows,counts,group):
    """Optional necessary test. Each supplied tuple is (chunk,layer,stage,m,distinct tags).
    Reject missing and repeated observations. Never use this bound to enable sharing.
    """
    coverage(n, rows)
    pending=sites(n)
    remove={}
    for c,l,s,m,count in counts:
        key=(c,l,s)
        check(all(type(x) is int for x in key) and pending.pop(key,None)==m,'site')
        remove[key]=tiles(m,count,group)
    check(not pending,'incomplete census')
    # Includes short standalone activation where a gate/up input repeats.
    selected = [r for r in rows if r[2] in (*WIDTHS,8)]
    # Grant credit for every potential tile. Clamp overlapping interval
    # savings at the selected union. Short activation is linked to gate/up.
    weighted=sum((r[8]-r[7])*remove[r[0],r[1],7 if r[2]==8 else r[2]] for r in selected)
    return min(union(selected),weighted/32)


def analyze(data,n):
    ac=data[AC]['lengths'][str(n)]
    past=data[LOCAL]['lengths'][str(n)]
    pair=data[PAIR.format(n)]
    trace=data[GPU.format(n)]
    current=ac['mean_s']['current']
    check(trace['n']==n and pair['matched_predictions']==64 and pair['power']=='AC Power'
          and past['ac_current_s']==current and not past['resident_screen_pass'], 'evidence')
    rows=trace['rows']
    coverage(n,rows)
    whole=union(rows)
    check(whole==round(pair['gpu']['covered_s']*1e9),'GPU window')
    scale=current/pair['profile_s']/1e9
    def paid(ids,layers=39):
        def pick(r):
            return r[1]<layers and r[2] in ids
        return [(whole-union(r for r in rows if not pick(r)))*scale,
                union(r for r in rows if pick(r))*scale]
    def required(seconds):
        # Uniform number of removed 64-row tiles in every chosen command.
        goals=(.03*current,current-ac['target30_s'],current-ac['target60_s'])
        def need(x):
            return math.ceil(x) if x<=31 else None
        return dict(selected_s=seconds,
                    required_tiles=[[need(32*d/t) for t in seconds] for d in goals])
    all_sites=sites(n)
    # All first-layer QKV inputs may collapse to a single representative.
    hypothetical=[(*k,m,1 if k[1:]==(0,1) else 1921) for k,m in all_sites.items()]
    input_s=paid((0,1),1)
    return dict(current_s=current, first_qkv_s=paid((1,),1), first_input_and_qkv_s=input_s,
                first_input_and_qkv_max_pct=100*input_s[1]/current, full_ffn=required(paid((7,8,9))),
                all_projections_and_activation=required(paid((1,5,7,8,9))),
                missing_s=[current-ac['target30_s'],current-ac['target60_s']],
                tag_read_bytes=(n-1)*39*len(WIDTHS)*8*2,
                one_full_row_scan_bytes=(n-1)*39*sum(WIDTHS.values())*2,
                if_first_qkv_one_others_1921_tags_pct={str(g):100*scale*upper(n,rows,hypothetical,g)/current
                                                     for g in (64,256)},
                live_counts=shape(n), dense_padding=2048*len(shape(n))-(n-1),
                locality_ab_ba_pct=[past['all_roles'][s+'_saved_pct'] for s in ('ab','ba')])


if __name__=='__main__':
    data=inputs()
    print(json.dumps(dict(synthetic=examples(), census_observed=False, device_trial=False,
                          lengths={n:analyze(data,n) for n in (8192,32704)}),
                     indent=2, allow_nan=False))
