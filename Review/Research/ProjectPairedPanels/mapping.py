"""CPU geometry, operand counts and sensitivity. No SDK, hardware or model access."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUDGET = "4fc8fa1ac651faafb2c5abbcde1ee3626e71e80530241186263f2a80a2401b27"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def cases():
    for n,w in [(8192,2048),(32704,2044)]:
        for start in range(w,n-1,w):
            yield n,start,min(w,n-1-start),((n+64+1024+511)//512)*512


def fragment(lane,i):
    # Return one element's row and column in the pinned 16 by 16 operand.
    return (4*(lane//16)+(lane//2)%4+8*(i//4),
            8*((lane//8)%2)+4*(lane%2)+i%4)


def verify_fragment(coord=fragment):
    slots = set()
    for lane in range(32):
        for i in range(8):
            r,c = coord(lane,i)
            # Independent inverse specifies the register slot, not just
            # bounding a permutation that might cross lanes or transpose.
            expected = (16*((r%8)//4)+8*(c//8)+2*(r%4)+(c//4)%2, (r//8)*4+c%4)
            require(0<=r<16 and 0<=c<16 and expected==(lane,i),"NAX lane permutation")
            for step in range(8):
                require(r*5120 + (step*16+c) == step*16 + (r*5120+c),"query fragment")
                slots.add((r, step*16+c))
    require(len(slots)==16*128,"Missing query word")
    return len(slots)


def panel(sg,side):
    return 16*(2*sg+side)


def bounds(start,m,q):
    end = start+m
    last = min((start+q+95)//32,(end+31)//32)
    return min(last,(start+q)//32,end//32),last


def shape(n,start,m,cap,offset=panel,limits=bounds):
    require((n,start,m,cap) in cases(),"Unsupported history")
    end = start+m
    require(end < cap and end*1024 < 2**31 and m*5120 < 2**31,"pitch")
    seen = []
    c = Counter()
    for q in range(0,m,64):
        visible,limit = limits(start,m,q)
        require(visible*32 <= start+q < (visible+1)*32 and visible>=start//32>0,
                "Causal boundary changed")
        require(limit==(start+min(q+64,m)+31)//32 and (limit-1)*32<end,"Tail bound")
        edge = limit-visible
        require(edge in (2,3),"Suffix steps")
        # The two SIMD groups have identical slab limits and execute both
        # suffixes. No store or masked query affects barrier participation.
        c["groups"] += 1
        c["plain_group_barriers"] += limit+1
        c["paired_group_barriers"] += visible+2*(edge+1)
        c["full_slabs"] += visible
        c["edge_slabs"] += edge
        c["full_past_slabs"] += start//32
        c["plain_kv_bytes"] += min(limit*32,end)*4*2*128*2
        c["kv_bytes_removed"] += visible*32*2*2*128*2
        for sg in (0,1):
            for side in (0,1):
                lo = q+offset(sg,side)
                hi = min(m,lo+16)
                require(0<=lo<hi and 11<=hi-lo<=16,"Empty or unsupported panel")
                if side:
                    c["added_q_bytes"] += (hi-lo)*128*2*visible
                c["plain_q_bytes"] += (hi-lo)*128*2
                for row in range(lo,hi):
                    seen.append(row)
                    # Every valid query has an unmasked prefix followed by
                    # the original length + causal predicate on its suffix.
                    permitted = 32*visible
                    for slab in range(visible,limit):
                        permitted += max(0,min(32,end-32*slab,start+row+1-32*slab))
                    require(permitted==start+row+1, "Mask or seam drift")
                    c["valid_positions"] += permitted
    require(seen==list(range(m)) and c["groups"]==32,"Repeated or misplaced output")
    require(c["valid_positions"]==m*start+m*(m+1)//2,"Causal coverage")
    return c


def sensitivity(fraction):
    data = (HERE.parent/"ProjectAttentionBudget"/"report.json").read_bytes()
    require(sha256(data).hexdigest()==BUDGET and 0<=fraction<=1,"Budget changed")
    prior = json.loads(data)
    base = prior["ac_current_s"]
    share = prior["combined_with_converter_s"]["exclusive"]*base/prior["dictionary_profile_s"]
    return dict(assumed_fraction=fraction, saved_s=share*fraction, projected_s=base-share*fraction,
                observed_ttft_s=None, attributed_stage_s=share,
                needed_for_3pct=base*0.03/share,
                required={str(g):(base-(1-g/100)*prior["ac_original_s"])/share for g in (30,60)})


def proof():
    totals = Counter()
    residues = set()
    words = outputs = 0
    for n,start,m,cap in cases():
        counts = shape(n,start,m,cap)
        residues.add(start%32)
        words += (start+m)*2048
        outputs += m*5120
        if n==32704:
            totals.update({k:v*39*40 for k,v in counts.items()})
    require(residues==set(range(0,32,4)) and totals["groups"]==585*32*40,"Incomplete coverage")
    plain = totals["plain_kv_bytes"]+totals["plain_q_bytes"]
    paired = plain-totals["kv_bytes_removed"]+totals["added_q_bytes"]
    common = dict(q=32, o=64, s=16, maximum_and_sum=4, rhs=8)
    dual = dict(q=32, q_step=4, o=128, s=32, maximum_and_sum=8, rhs=8)
    return dict(fragment_queries=verify_fragment(),seams=sorted(residues),kv_words=words,
                output_words=outputs,long_counts=dict(totals),long_qkv_bytes=[plain,paired],
                logical_saving_pct=100*(plain-paired)/plain,
                exposed_fraction_to_save_10pct_if_linear=0.10*plain/(plain-paired),
                lane_word_equivalents=dict(resident=common,paired=dual),
                proxy_at_gate=sensitivity(.10))


if __name__=="__main__":
    print(json.dumps(proof(),indent=2,sort_keys=True))
