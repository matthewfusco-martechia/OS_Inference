"""Additional veto on independently authenticated, already scored records. No launch API."""
from copy import deepcopy
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
T=runpy.run_path(str(HERE/"stage.py"))
S=T["S"]
F=S["module"](S["R"]/"RecoveryFrontier/frontier.py")
R=S["module"](S["R"]/"RecoveryFrontier/repair.py")
B=S["module"](S["R"]/"ValueBacking/review.py")
P=S["O"]["prior_review"](S["D"])
V=F["V"]
need,same,valid=S["need"],F["same"],V["stamp"]
N,L,H,STEPS=32704,40,8,63
GROUPS=N*L*H*2
PHYSICAL=33792*L*H*8
PAGE=16384
need(tuple(S["PROMPTS"])==F["FIRST"] and T["ROLES"]==F["ROLES"] and
     F["PROFILE"]==T["PROFILE"] and V["CHECKPOINT"]==P["CKPT"],"scope")


def equal(a,b,why):
    need(same(a,b),why)


def keys(obj,required):
    need(type(obj) is dict and set(obj)==set(required.split()),"receipt fields")


def number(v,limit):
    return type(v) is int and 0<v<=limit


def correction(r,role):
    keys(r,"schema profile role bytes before after spans confirmed changed visited applied sampled")
    on=role in ("shadow","observed")
    active=role in ("change","observed")
    built=role!="reference"
    counts=r["changed"]
    need(role in T["ROLES"] and type(counts) is list and len(counts)==L and
         all(number(v,N*H*2) if built else type(v) is int and v==0 for v in counts),"layer denominator")
    h=r["before"]
    need(valid(h) if built else h=="","mapping hash")
    seen=r["sampled"]
    need(number(seen,sum(min(c,H*STEPS) for c in counts)) if active and on else type(seen) is int and seen==0,"operand witness")
    total=sum(counts)
    equal(r,dict(schema=1,profile=T["PROFILE"],role=role,bytes=PHYSICAL*int(built),
                 before=h,after=h,spans=680,confirmed=680*int(on),changed=counts,
                 visited=GROUPS*STEPS*int(active),applied=total*STEPS*int(active),sampled=seen),
          "side coverage or immutability")
    return dict(sha256=h,after=h,groups=GROUPS,changed=total,applied=r["applied"]) if built else None


def charge(packet,role,sizes):
    """Require all measured epochs and direct allocations as well as the conservative design floor."""
    need(role in T["ROLES"],"role")
    built=role!="reference"
    on=int(role in ("shadow","observed"))
    work=deepcopy(packet)
    a=work["layer"]["backing"]["native"]
    need(type(a) is list and len(a)==5 and type(a[3]) is int and a[3]==483+int(built),
         "side mapping coverage")
    # The pinned accountant accepts the original 483 wraps. Retain ALL extra
    # wrapped bytes when normalizing just the count in this temporary copy.
    a[3]=483
    old=B["_account"](on,work,sizes,P["M"]["budget"](64))
    addition=(PHYSICAL+2560*2560+2*PAGE)*int(built)
    floor=R["charge"](2,extra=2*PAGE+311296-262144)["modeled"]
    minimum=floor+old["direct_native"]-11567104 if built else 0
    bill=max(minimum,old["ledger_peak"]+addition)
    return dict(ledger_peak=bill,within_cap=bill<=B["CAP"],base=old["ledger_peak"],
                modeled_floor=minimum,mlx_peak=old["mlx_peak"],mapping_and_reserve=addition,
                transient_overlap_proven=False)


def signals(packet,prompt,role,elapsed):
    keys(packet,"ids callback_ns state counts layer")
    ids=packet["ids"]
    h=F["stamp"](ids)
    ticks=packet["callback_ns"]
    need(number(elapsed,1<<62) and type(ticks) is list and len(ticks)==64 and
         all(number(x,elapsed) for x in ticks) and all(a<b for a,b in zip(ticks,ticks[1:])),"callback path")
    s=packet["state"]
    on=int(role in ("shadow","observed"))
    expected=dict(schema=1,profile="64-64",checkpoint=P["CKPT"],pitch=33792,
                  prompt_sha256=prompt,predictions_sha256=h,map_sha256=S["D"]["mapping"](64),
                  descriptors=240,tensors=240,mapped_bytes=33792*48640,callbacks=64,cursor=N+63,
                  owner_passes=2,tail_heads=L*63*H,native_write_words=L*63*1024*on)
    keys(s," ".join(expected)+" prefill prefix_after_decode final"+(" observer" if on else ""))
    equal({k:s[k] for k in expected},expected,"descriptor or cursor drift")
    kv=dict(schema=1,profile="k32",key=32,value=64,checkpoint=P["CKPT"],prompt_sha256=prompt,
            pitch=33792,prefill=s["prefill"],prefix_after_decode=s["prefix_after_decode"],final=s["final"])
    V["verify"](kv,"k32",prompt,N)
    if on:
        # Prediction 43 need not be a decimal token. The bound reader adds the
        # observed winner to the old histogram only after decoding has finished.
        choices=tuple(sorted(set(P["ALLOWED"])|{ids[43]}))
        S["bind"](P["ranks"],CHOICES=choices)(s["observer"],ids,43)
    equal(packet["counts"],dict(observe=on,pitch=512,consumed=63,tail_bytes=512*48640,
          tap_bytes=(1<<20)+on*311296,decode_samples=L*H*(STEPS*3-1)*on),"native reads")
    layer=packet["layer"]
    a=P["M"]["shape"](64,64)
    fixed=dict(p=64,d=64,appends=680,first=39,earlier=585,singleton=40,
               earlier_heads=a["earlier_chunks"][2],singleton_heads=a["singleton"][2],
               samples=[585*32*on,40*32*on],writes=L*N*1024*on,tape_peak=8*33792*72,
               p_planes=s["prefill"]["planes"])
    keys(layer," ".join(fixed)+" source singleton_output mlx_peak backing repair")
    equal({k:layer[k] for k in fixed},fixed,"packed prefix or append path")
    need(valid(layer["source"]) and valid(layer["singleton_output"]) and
         layer["source"]!=layer["singleton_output"],"missing prefill witness")
    return kv,correction(layer["repair"],role)


def _assess(rows,stage,sizes,bank):
    need(type(rows) is list and len(rows)<=len(T["SCHEDULE"]) and valid(stage),"prefix extent")
    need(set(bank)==set(F["ALL"]),"prior coverage")
    for key,h in S["PROMPTS"].items():
        prior=bank[key]
        need(prior["prompt"]==h and prior["kv"] is not None,"missing measured prior")
        V["verify"](prior["kv"],"k32",h,N)
        equal(prior["grade"],F["grade"](prior["ids"],prior["target"]),"prior grade")
    projected=[]
    charges=[]
    # Reject continuation at the first bad answer, including after change
    # before the on-path witness. A technically failed process spends its slot.
    assess=S["bind"](F["assess"],controls=lambda:bank)
    verdict=assess([])
    for i,x in enumerate(rows):
        need(verdict["first_hold"] is None,"continued after hold")
        name,role=T["SCHEDULE"][i]
        header=dict(stage=stage,index=i,name=name,role=role,prompt=S["PROMPTS"][name])
        need(type(x) is dict and bank[name]["prompt"]==header["prompt"],"wrong anchor")
        equal({k:x.get(k) for k in header},header,"schedule or prompt")
        item=dict(index=i,name=name,role=role,prompt=header["prompt"],profile=T["PROFILE"])
        if "failure" in x:
            keys(x," ".join(header)+" failure")
            item["failure"]=x["failure"]
        else:
            keys(x," ".join(header)+" packet primary process_peak ledger_peak elapsed_ns")
            pkt=x["packet"]
            kv,side=signals(pkt,header["prompt"],role,x["elapsed_ns"])
            charged=charge(pkt,role,sizes)
            need(charged["within_cap"] and number(x["process_peak"],B["PROCESS"]-1) and
                 same(charged["ledger_peak"],x["ledger_peak"]),"resource or ledger")
            charges.append(charged)
            if i%4:
                original=rows[i-i%4]["packet"]["layer"]
                for k in ("source","singleton_output","p_planes"):
                    equal(pkt["layer"][k],original[k],"different prefill "+k)
            if i%4>1:
                base=rows[i-i%4+1]["packet"]["layer"]["repair"]
                for k in ("changed","before"):
                    equal(pkt["layer"]["repair"][k],base[k],"correction mismatch")
            item.update(kv=kv,ids=pkt["ids"],side=side,primary=x["primary"])
        projected.append(item)
        verdict=assess(projected)
    return dict(frontier=verdict,stage=stage,charges=charges,
                remaining_slots=list(range(len(rows),len(T["SCHEDULE"]))),
                checked_first_five=len(rows)==20 and not verdict["first_hold"],
                launch_allowed=False,release_eligible=False,timing_eligible=False)


def assess(rows,stage_pin,shard_sizes):
    """Future owner only. Load old signed score controls after authenticated authorization."""
    need(stage_pin==S["pin"](T["compose"]()[1]),"stage identity")
    return _assess(rows,stage_pin,shard_sizes,F["controls"]())
