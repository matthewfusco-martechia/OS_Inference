"""Offline two-product packing test. No engine binding or executable launcher."""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
import json
from math import gcd
from pathlib import Path
import struct


ROOT = Path(__file__).resolve().parents[2]/"Review"
AC = "docs/prefill/project-cycle2/evidence/{}/verified.json"
TAIL = "docs/prefill/project-cycle/evidence/tail-{}/verified.json"
K16 = "Research/ProjectK16Cases/cases.py"
MEM = "Research/ProjectRouteBudget/result.json"
SUITE = "62ea2af76d4ed817ad19fb5964f63e53d39c79407cee9f623c347a0b7f615ab4"
PINS = {
    K16:"f88559e84cef1ba8790e9472f51541b33539d154ebfb5f07f06dadace44a58cc",
    MEM:"92a6b8d08bc971d969a80093a96a687b039673dc107327fb82d255d019749c8d",
    AC.format("ac-02"):"5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246",
    AC.format("mtx-02"):"8f108103c1e8327a96a1d8d75f568bd07a451fde99a977ef841b86880fc41e94",
    AC.format("pal-01"):"1f45a68acbc82b7b661c3a87084b1eed006eb2bfc30bced82148ee8002783430",
    AC.format("operand-01"):"9ababd7942ff27b36cd668e6b4fb6e915fc1a232bebf02aaf067440ad49fe6ae",
    AC.format("word-01"):"f512ecc2e0ee26dc30c831092e20b343f94c8e3e912f235839dcf564b62b1eeb",
    TAIL.format(8192):"94a1f7d35768ddee08c83377cba90f766b0349f494111dc455ad75db50e9e1bd",
    TAIL.format(32704):"5e629ce1654be93910fb3d83c765219b0c37794183d2f038941eaa6eb0e2da22",
    "scripts/first_read/m5_packed_source.py":"3381f0f7e463b82d38720dd39361f0c1b005edfd62d9d017cbc2efb2ab9da04d",
    "scripts/first_read/m5_extended.py":"20943f91763d74136af960d4353b4395ba88c20fbf9966e62b05ea7cfd433926",
    "scripts/first_read/m5_unified_fused.py":"fb636036212f91db7e1a7718e512636fc4f86bef4061844b5490aaeef57709cd",
    "scripts/first_read/m5_unified_fusion_source.py":"113f546aac742acd5fad7705e7412cc144dff7d9124a24c7ee62f6c042de173f",
    "scripts/first_read/M5UnifiedFusion.swift":"6b6a2b71847372e1de26ead9663ea51384586cc916ec928307e0a5d46de56b5b",
}
K,FP=16,1<<24
PANEL=struct.Struct("<768H")


def check(value,reason):
    if not value:
        raise ValueError(reason)


def read(root,key):
    f=root/key
    check(f.resolve()==f and f.is_file(),"source path")
    data=f.read_bytes()
    check(sha256(data).hexdigest()==PINS[key],"source digest")
    return data


def fits(x):
    """Nonnegative integer exactly representable in the small BF16 test range."""
    return type(x) is int and 0<=x<=FP and (not x or x//(x&-x)<256)


def step(x,gate,up,carry=(0,0)):
    """Disabled CPU prototype on an exact nonnegative integer subset.

    Use one contraction and two original carries. None means untouched fallback.
    No attempt to emulate an unknown GPU reduction on general floats.
    """
    if any(len(t)!=K or not all(map(fits,t)) for t in (x,gate,up)):
        return None
    if len(carry)!=2 or any(type(c) is not int or not 0<=c<=FP for c in carry):
        return None
    total=sum(x)
    low=total*min(gate)
    span=total*max(gate)-low
    radix=1<<span.bit_length()
    packed=[g+radix*u for g,u in zip(gate,up)]
    if not all(map(fits,packed)) or total*max(packed)>FP:
        return None
    if any(c+total*max(w)>FP for c,w in zip(carry,(gate,up))):
        return None
    # One dot per pair, initially +0, then recover the low and high sums.
    mixed=sum(a*b for a,b in zip(x,packed))
    g=low+(mixed-low)%radix
    u=(mixed-g)//radix
    return (carry[0]+g,carry[1]+u)


def bf_word(x):
    raw=struct.pack(">f",x)
    check(raw[2:]==b"\0\0" and struct.unpack(">f",raw)[0]==x,"inexact BF16 witness")
    return raw[:2].hex()


def witness():
    """A collision even with known row multiset, sign and exponent side information."""
    pairs=[]
    for i,j in ((129,128),(128,129)):
        x=tuple(k/65536 for k in (256*i,j,256*j,i,*([1]*12)))
        words=tuple(map(bf_word,x))
        if pairs:
            check(sorted(words)==sorted(previous) and
                  all(int(a,16)>>7==int(b,16)>>7 for a,b in zip(words,previous)),"side signals")
        previous=words
        # Affine4 s=-1, b=15. Gate has code 14 in position 0, up in 1.
        # Other live coefficients are zero (code 15).
        pairs.append(dict(fp32=struct.pack(">f",x[0]+256*x[1]).hex(),bf16=words[:2]))
    check(pairs[0]["fp32"]==pairs[1]["fp32"] and
          all(a!=b for a,b in zip(*(p["bf16"] for p in pairs))),"collision")
    return pairs


def digits(d):
    """Encode two independent 21-bit sum indices. Fixed per-coordinate exponents."""
    check(len(d)==6 and all(type(k) is int and 128<=k<256 for k in d),"digits")
    v=[k << (8*(i%3)) for i,k in enumerate((*d,*(383-k for k in d)))]
    v.extend([1,FP,1,1])   # fix the global minimum, maximum, gcd and sign
    check(all(map(fits,v)) and max(sum(v[:3]),sum(v[3:6]))<FP,"digit grid")
    return tuple(v)


def capacity():
    # Coordinatewise injection and nonoverlapping base-256 place values
    # suffice. No enumeration of the Cartesian product is needed.
    baseline=digits([128]*6)
    reference=[x.bit_length() for x in baseline]
    for pos in range(6):
        seen=set()
        for k in range(128,256):
            row=digits([k if i==pos else 128 for i in range(6)])
            check([x.bit_length() for x in row]==reference and
                  sum(row)==sum(baseline) and gcd(*row)==1,"metadata")
            a,b=sum(row[:3]),sum(row[3:6])
            check(((a,b)[pos//3] >> (8*(pos%3))) & 255==k,"inverse")
            seen.add((a,b))
        check(len(seen)==128,"digit collision")
    return dict(exact_k16_pairs=128**6,necessary_bits=42,
                minimum_additional_bits_over_one_word=10,collision=witness())


def lattice(words):
    """Primitive signed integer coefficients of a BF16 row, after dividing by its gcd."""
    check(len(words)==K and all(type(w) is int and 0<=w<=65535 for w in words),"word")
    exps=[(v>>7)&255 for v in words]
    check(max(exps)<255,"nonfinite")
    ints=[(-1 if v&32768 else 1)*((v&127)+(128 if e else 0)) << max(e-1,0)
          for v,e in zip(words,exps)]
    unit=gcd(*ints) or 1
    return tuple(x//unit for x in ints)


def incompatible(g,radix,bits):
    """K positions where every nonzero high partner makes the RHS too wide."""
    check(len(g)==K and all(type(w) is int for w in g) and type(radix) is int
          and radix>0 and not radix&(radix-1) and bits in (8,11),"mask")
    limit=(1<<bits)-1
    return sum(1<<k for k,x in enumerate(map(abs,g)) if x and radix>x+limit*(x&-x))


def independent(vectors):
    """Exact integer elimination on K16 vectors. No floating-point tolerance."""
    pivots=[]
    for v in vectors:
        for j,w in pivots:
            if v[j]:
                v=tuple(a*w[j]-b*v[j] for a,b in zip(v,w,strict=True))
                scale=gcd(*v)
                if scale>1:
                    v=tuple(x//scale for x in v)
        j=next((i for i,x in enumerate(v) if x),None)
        if j is None:
            return False
        pivots.append((j,v))
    return True


def correction(rhs):
    """Can a single linear correction dot be shared by two fixed pairs?

    A nonzero 4x4 minor certifies disjointness. On a zero first minor use
    exact elimination over all 16 coordinates. A failed test is inconclusive.
    """
    check(len(rhs)==32 and all(len(w)==16 and all(type(x) is int for x in w)
                              for w in rhs),"correction extent")
    pairs=list(zip(rhs[:16],rhs[16:],strict=True))
    # Six minors of the first four coordinates and their signed complements.
    minors=[]
    for u,v in pairs:
        a,b,c,d,e,f=(u[i]*v[j]-u[j]*v[i] for i in range(3) for j in range(i+1,4))
        minors.append(((a,b,c,d,e,f),(f,-e,d,c,-b,a)))
    disjoint=0
    for i,(left,_) in enumerate(minors):
        for j in range(i):
            right=minors[j][1]
            if sum(x*y for x,y in zip(left,right)) or independent(pairs[i]+pairs[j]):
                disjoint+=1
    return disjoint


def census(raw,panels):
    """Relaxation of the width guard, with arbitrary partnering per K16."""
    check(type(raw) is bytes and type(panels) is int and panels>0 and
          len(raw)==panels*PANEL.size,"candidate panel extent")
    by_bits={b:dict(directed_edges=0,output_updates_at_most=0,
                    min_forbidden=K,possibly_complete_panels=0) for b in (8,11)}
    min_r,min_support=None,K
    disjoint=all_disjoint=rank16=0
    for row in PANEL.iter_unpack(raw):
        cols=[lattice(row[i:i+K]) for i in range(0,768,K)]
        # Deliberately give every row the easiest radix in its panel.
        # A single real staged bank would need the maximum, not the minimum.
        norm=min(sum(map(abs,v)) for v in cols[:16])
        rhs=cols[16:]
        count=correction(rhs)
        disjoint+=count
        all_disjoint+=int(count==120)
        # The first eight mixed dots plus a common correction basis must
        # span these sixteen columns. Other pairs' mixed dots are private.
        rank16+=int(independent(rhs[:8]+rhs[16:24]))
        supports=[sum(1<<k for k,x in enumerate(v) if x) for v in rhs]
        min_support=min(min_support,min(m.bit_count() for m in supports))
        radices=[1<<((max(v)-min(v))*norm).bit_length() for v in rhs]
        min_r=min(radices) if min_r is None else min(min_r,min(radices))
        for bits,stats in by_bits.items():
            can_be_low=0
            for i,(v,radix) in enumerate(zip(rhs,radices)):
                forbidden=incompatible(v,radix,bits)
                stats["min_forbidden"]=min(stats["min_forbidden"],forbidden.bit_count())
                candidates=sum(i!=j and not (forbidden & m) for j,m in enumerate(supports))
                can_be_low+=bool(candidates)
                stats["directed_edges"]+=candidates
            # Grant a distinct high partner to every possible low, even if
            # their only prospective partner is the very same output.
            bound=min(16,can_be_low)
            stats["possibly_complete_panels"]+=int(bound==16)
            stats["output_updates_at_most"]+=2*16*bound
    for stats in by_bits.values():
        stats["necessary_conflicts_per_pair"]=max(0,stats["min_forbidden"]+min_support-K)
        if stats["necessary_conflicts_per_pair"]:
            check(not stats["directed_edges"],"mask cardinality")
    return dict(panels=panels,output_updates=panels*512,minimum_radix=min_r,min_support=min_support,
                fixed_pairs=dict(tested=panels*120,disjoint=disjoint,all_disjoint_panels=all_disjoint,
                                 first_eight_rank16_panels=rank16),
                possible_directed_edges=panels*32*31,bf16=by_bits[8],fp16=by_bits[11])


def rnd(value):
    return round(float(value),6)


def price(n,records):
    width,pitch={8192:(2048,9728),32704:(2044,33792)}[n]
    length=str(n)
    ac=records[AC.format("ac-02")]
    mem=records[MEM]
    profile=records[TAIL.format(n)]
    check(mem["proof"]["ac_plan"]==ac["plan"] and
          ac["cache_audits"]==4 and ac["timed_predictions"]==1024,"control")
    wait=ac["lengths"][length]
    a,b=(wait["mean_s"][k] for k in ("original","current"))
    gate=profile["stages"]["gateUp"]
    check(profile["matched_predictions"]==64 and profile["power"]=="AC Power" and
          profile["n"]==n and gate["count"]==39*(n//width) and
          gate["logical_output_bytes"]==39*(n-1)*17408*(4 if n==8192 else 2),"profile")
    g=F(gate["gpu_ns"],10**9)*b/profile["profile_s"]
    check(0<g<b<a,"clock transfer")
    thresholds={}
    for goal,save in (("3pct_current",b*3/100),("30pct_original",b-a*7/10),
                      ("60pct_original",b-a*4/10)):
        thresholds[goal]=dict(required_s=rnd(save),
            required_paired_pct_if_prechecked=rnd(200*save/g),
            required_paired_pct_if_recompute_misses=rnd(50+100*save/g),
            required_gateup_speedup=rnd(g/(g-save)) if save<g else None,
            possible_even_with_free_gateup=save<=g)
    prior={}
    for label,key in (("mtx-02","block"),("pal-01","all"),("word-01","all"),
                      ("operand-01","all_roles")):
        study=records[AC.format(label)]
        check(study["power"]=="AC Power" and study["all_exact"] is True
              and study["real_checkpoint"] is True and
              study["reader_test_authorized" if key=="all_roles" else "advance_primary"] is False,
              "operator scope")
        d=study["lengths"][length]
        prior[label]=rnd((d if key=="all_roles" else d["stats"])[key]["saved_pct"])
    single=5120*17408
    packed=2*single*(32+4)//64
    one=2*single
    kv=40*1152*pitch
    chat=117964800
    charge=mem["mapping_charge"]
    check(mem["identical_limits"][length]["current"]["kv"]==kv+chat and
          charge==8307916800 and packed==100270080,"storage")
    cap=12<<30
    free=cap-charge-kv
    storage=dict(cap_bytes=cap,model_bytes=charge,kv_bytes=kv,chat_reserve_bytes=chat,
                 original_pair_per_layer=packed,bf16_one_mixed_per_layer=one,
                 bf16_separate_per_layer=2*one,one_layer_stream_margin=free-one,
                 duplicate_all_margin=free-39*one,
                 optimistic_replace_all_margin=free-39*(one-packed),
                 optimistic_replace_with_chat_margin=free-39*(one-packed)-chat)
    return dict(observed=dict(original_s=rnd(a),current_s=rnd(b),
            fields_per_panel=wait["correct_fields_per_panel"],
            prior_operator_saved_pct=prior,prior_profile_s=rnd(profile["profile_s"]),
            prior_gateup_command_ns=gate["gpu_ns"],prior_overlap_s=rnd(profile["gpu"]["overlap_s"])),
            modeled=dict(gateup_effective_ops=4*39*(n-1)*single,
            gateup_scaled_command_s=rnd(g),perfect_pair_saving_s=rnd(g/2),
            perfect_pair_remaining_s=rnd(b-g/2),perfect_pair_vs_original_pct=rnd(100*(a-b+g/2)/a),
            one_correction_per_16_vs_original_pct=rnd(100*(a-b+15*g/32)/a),
            one_correction_per_16_margin_to_30_s=rnd(a*7/10-b+15*g/32),
            eight_equal_price_corrections_per_16_vs_original_pct=rnd(100*(a-b+g/4)/a),
            perfect_pair_hypothetical_rate_tops=rnd(8*39*(n-1)*single/g/10**12),
            thresholds=thresholds,storage=storage))


def report(root=ROOT):
    sources={key:read(root,key) for key in PINS}
    records={k:json.loads(data,parse_float=F) for k,data in sources.items() if k.endswith(".json")}
    # Only the reviewed, byte-pinned pure Python fixture generator is evaluated.
    module={"__name__":"published_k16"}
    exec(sources[K16],module)
    check(module["PIN"]==SUITE,"fixture")
    panels=dict(module["cases"]())
    tests={key:census(panels[key],k) for key,k in (("projection",320),("down",1088))}
    check(all(x["fp16"]["necessary_conflicts_per_pair"]>=4 and
              x["bf16"]["output_updates_at_most"]==0 for x in tests.values()),"unexpected coverage")
    check(all(x["fixed_pairs"]["all_disjoint_panels"]==x["panels"]==
              x["fixed_pairs"]["first_eight_rank16_panels"] for x in tests.values()),"rank")
    return dict(decision="reject_single_radix_dot",dispatch=False,release=False,
                measured_candidate=False,scalar_word=capacity(),synthetic=tests,
                lengths={str(n):price(n,records) for n in (8192,32704)},suite=SUITE,sources=PINS)


if __name__=="__main__":
    arg=ArgumentParser(description=__doc__)
    arg.add_argument("--repo",type=Path,default=ROOT,help="published Review directory")
    print(json.dumps(report(arg.parse_args().repo.resolve()),sort_keys=True,indent=2,allow_nan=False))
