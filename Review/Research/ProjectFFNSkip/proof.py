"""Conditional exact skip on the original down projection. No checkpoint or device."""
from hashlib import sha256
import json
import math
from pathlib import Path
from struct import pack, unpack

ROOT=Path(__file__).resolve().parents[2]
ARCH='docs/prefill/project-cycle/evidence/tail-{0}/'
AC='docs/prefill/project-cycle2/evidence/ac-02/verified.json'
GPU=ARCH+'records/dictionary-gpu-{0}.metal.json'
PAIR=ARCH+'verified.json'
SRC='scripts/first_read/'
PINS={
    AC:'5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246',
    PAIR.format(8192):'94a1f7d35768ddee08c83377cba90f766b0349f494111dc455ad75db50e9e1bd',
    PAIR.format(32704):'5e629ce1654be93910fb3d83c765219b0c37794183d2f038941eaa6eb0e2da22',
    GPU.format(8192):'cbe71362e78b5027d2900c8fb8f16ce2ac741eb7fce25b5cbacbfb11f78bbfcf',
    GPU.format(32704):'bf67af6f0b51126d654165b5af3e5135bde618fa340bb93788d71370941fadd0',
    SRC+'project_gpu.swift':'fba916f3bd081b74fee7632c85a6ee077afed57257908f3df9cba89c36d716ff',
    SRC+'M5Unified.swift':'db61d7237935a8e00a9d7c1d24553ec88ea94ebda7e5186f9d71410d897fc0e0',
    SRC+'M5Packed.swift':'85d0dc3e2ede6df2421239e7fcfe6a344d18f8343366c844a121eb4d265c8367',
    SRC+'m5_more.py':'c882bd6e73be4984492e20762e4737605f93b33517a793317e43a086f3a2d04a',
    SRC+'m5_packed_source.py':'3381f0f7e463b82d38720dd39361f0c1b005edfd62d9d017cbc2efb2ab9da04d',
    SRC+'m5_unified_fusion_source.py':'113f546aac742acd5fad7705e7412cc144dff7d9124a24c7ee62f6c042de173f',
}
H,F,L=5120,17408,39


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def inputs():
    data={}
    for key,pin in PINS.items():
        path=ROOT/key
        check(path.is_file() and not path.is_symlink(),'input')
        raw=path.read_bytes()
        check(sha256(raw).hexdigest()==pin,'source or evidence drift')
        data[key]=json.loads(raw) if key.endswith('.json') else raw.decode()
    check('("mlp.down_proj", 17408, 5120)' in data[SRC+'M5Unified.swift']
          and 'rows: 64, rowsPerGroup: 16' in data[SRC+'M5Packed.swift']
          and 'n == 5120' in data[SRC+'m5_more.py']
          and 'bits == 4 && group_size == 64' in data[SRC+'m5_packed_source.py']
          and 'activated * u' in data[SRC+'m5_unified_fusion_source.py']
          and 'post, gateUp, activation, down' in data[SRC+'project_gpu.swift'],'layout')
    return data


def f32(x):
    return unpack('>f',pack('>f',x))[0]


def bf(x):
    bits=int.from_bytes(pack('>f',x),'big')
    return unpack('>f',pack('>I',(bits+32767+((bits>>16)&1))&0xffff0000))[0]


def coeff(x):
    # A group of 64 codes. Activation is one at coordinate zero, zero
    # elsewhere. The next position and last position set both endpoints.
    step=-(x or 1)
    scale,bias=bf(step),bf(-15*step)
    codes=[14 if x else 15]+[15]*62+[0]
    decoded=[bf(f32(scale*c+bias)) for c in codes]
    check(decoded[0]==x and decoded[1]==0 and decoded[-1]==bias,'affine4 witness')
    return decoded[0]


def active(g,u):
    # Witnesses use a saturated positive BF16 sigmoid. No dependence on
    # last-bit exp agreement is needed to distinguish the two results.
    g,u=coeff(g),coeff(u)
    e=f32(1/f32(1+f32(math.exp(abs(g)))))
    s=bf(e if g<0 else 1-e)
    return bf(bf(g*s)*u)


def small_enough(amax,wmax,min_abs_normal):
    """IEEE binary32 tree scenario. Inputs must bound the entire update."""
    check(all(math.isfinite(x) and x>=0 for x in (amax,wmax,min_abs_normal)),'unsafe magnitude')
    if not 2**-126<=min_abs_normal<2**128:
        return False
    # Even immediately below an exact power of two the half gap is
    # >= 2**(e-25). Allow twice the absolute sum for rounding in subtrees.
    e=math.frexp(min_abs_normal)[1]-1
    return 32*amax*wmax < 2**(e-25)


def witness(up,weight):
    # Active channels 0,64,128. Each occupied K16 has exactly one
    # nonzero product and a separate group of 64 down coefficients.
    a=[active(16,x) for x in (2**-4,up,2**-4)]
    w=[coeff(x) for x in (1,weight,-1)]
    c=0.0
    trace=[]
    for x,y in zip(a,w):
        c=f32(c+x*y)
        trace.append(pack('>f',c).hex())
    skipped=f32(f32(a[0]*w[0])+a[2]*w[2])
    return dict(middle_product=a[1]*w[1],fp32=trace,
                ieee_magnitude_check=small_enough(abs(a[1]),abs(weight)*15,1.),
                last_bf16=[pack('>f',bf(x)).hex()[:4] for x in (c,skipped)])


def support(rows,width):
    """OR magnitudes of finite BF16 words across one M16 or N32 fragment."""
    check(type(width) is int and width in (16,32) and len(rows)==width,'fragment shape')
    mask=0
    for row in rows:
        check(len(row)==16,'K step')
        for k,w in enumerate(row):
            check(type(w) is int and 0<=w<=65535 and (w&0x7f80)!=0x7f80,'unsafe BF16')
            if w&0x7fff:
                mask|=1<<k
    return mask


def conditional_skip(a,w,acc):
    # Conditional on the hardware preserving normal FP32/+0 when
    # accumulating only signed zeros in round-to-nearest mode.
    mask=support(a,16)&support(w,32)
    check(len(acc)==512 and all(type(x) is int and 0<=x<2**32 for x in acc),'FP32 tile')
    return not mask and all(x==0 or 1<=((x>>23)&255)<=254 for x in acc)


def upper_zero(a,b):
    """Optimistic eligible count given fragment witnesses at a common K."""
    check(type(a) is int and type(b) is int and 0<=a<=128 and 0<=b<=160,'sentinel count')
    return 128*160-a*b


def mask_examples():
    # Broadcast a K support across rows. One case packs nonzeros in
    # whole 64-channel blocks, the other places one in every K16.
    def pattern(active_k):
        return dict(zero_fraction=1-len(active_k)/F,
                    skip_fraction={str(g):1-len({k//g for k in active_k})/(F//g) for g in (16,64)})
    return dict(clustered=pattern(range(F//16)),dispersed=pattern(range(0,F,16)))


def iid_required(widths,goal,g):
    # Illustrative independent zeros with dense weight support. Tail rows
    # are clamped duplicates, not additional independent opportunities.
    if goal>1:
        return None
    lo,hi=0.,1.
    for _ in range(56):
        p=(lo+hi)/2
        eligible=sum((m//g)*p**(g*g)+(p**((m%g)*g) if m%g else 0) for m in widths)
        if eligible/(len(widths)*(2048//g))<goal:
            lo=p
        else:
            hi=p
    return hi


def union(rows):
    t=end=0
    for start,stop in sorted((r[7],r[8]) for r in rows):
        check(0<=start<stop,'GPU span')
        t+=max(0,stop-max(start,end))
        end=max(end,stop)
    return t


def budget(data,n):
    check(n in (8192,32704),'length')
    trace=data[GPU.format(n)]
    pair=data[PAIR.format(n)]
    ac=data[AC]['lengths'][str(n)]
    current=ac['mean_s']['current']
    widths=[2048]*3+[2047] if n==8192 else [2044]*15+[2043]
    rows=trace['rows']
    check(trace['n']==n and pair['matched_predictions']==64 and pair['power']=='AC Power'
          and sum(widths)==n-1,'profile')
    expected=[(c,l,s,m) for c,m in enumerate(widths) for l in range(L)
              for s in ((7,8,9) if n==8192 else (7,9))]
    check([tuple(r[:4]) for r in rows if r[2] in (7,8,9)]==expected,'FFN schedule')
    whole=union(rows)
    check(whole==round(pair['gpu']['covered_s']*1e9),'profile union')
    factor=current/pair['profile_s']/1e9
    def paid(stages):
        return [(whole-union(r for r in rows if r[2] not in stages))*factor,
                union(r for r in rows if r[2] in stages)*factor]
    down=paid({9})
    amount=[.03*current,current-ac['target30_s'],current-ac['target60_s']]
    coverage=[[d/t for t in down] for d in amount]
    a=(2048//16)*(F//16)
    w=(H//32)*(F//16)
    updates=a*(H//32)
    blocks=L*len(widths)
    return dict(n=n,original_s=ac['mean_s']['original'],current_s=current,
                down_s=down,full_ffn_s=paid({7,8,9}),gap_s=amount,
                required_free_fraction=coverage,
                dense_rhs_iid_zero_fraction={str(g):[iid_required(widths,p[1],g)
                                                      for p in coverage] for g in (16,64)},
                max_added_time_for_30_if_down_free_s=[t-amount[1] for t in down],
                down_tiles=updates*blocks, activation_mask_bytes_per_block=2*a,
                sentinel_words_attempted=a*blocks+w*L,
                if_122_and_152_at_every_k16_pct=100*down[1]*upper_zero(122,152)/(128*160*current),
                static_mask_bytes=2*w*L, activation_full_scan_bytes=2*F*(n-1)*L,
                logical_pair_load_bytes=4*updates*blocks,
                uniform_steps_needed=[math.ceil((F//16)*p[1]) for p in coverage])


def report():
    data=inputs()
    return dict(measured_sparsity=False,admit=False,
                below_bf16=witness(2**-24,1),below_upward_half_ulp=witness(2**-30,-3),
                absorbed=witness(2**-40,1),negative_gate=active(-16,2**19),
                examples=mask_examples(),lengths=[budget(data,n) for n in (8192,32704)])


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,indent=2,allow_nan=False))
