"""Post-replay veto for a manual one-decision study. No runner or input loader."""
from pathlib import Path
import runpy

A=runpy.run_path(str(Path(__file__).with_name("parents.py")))
G=A["G"]
X,S,F,V,P,need=(G[k] for k in ("X","S","F","V","P","require"))
equal,number,keys,valid=(X[k] for k in ("equal","number","keys","valid"))
ROLES=G["ROLES"]
TECH={"start","orphan","guard","process","resource","privacy","verification","unsupported_alphabet"}


def rank(record,ids):
    choices=tuple(sorted(set(P["ALLOWED"])|{ids[42]}))
    witness=S["bind"](P["ranks"].__globals__["witness"],INDICES=(42,))
    fn=S["bind"](P["ranks"],INDICES=(42,),witness=witness,CHOICES=choices)
    return fn(record,ids,42)


def side(proof,role):
    keys(proof,"schema profile role bytes before after spans confirmed changed visited applied sampled input_query")
    built=role!="reference"
    watch=role in ("shadow","observed")
    apply=role in ("change","observed")
    counts=proof["changed"]
    need(type(counts) is list and len(counts)==40 and all(
         number(c,32704*8*2) if built else type(c) is int and c==0 for c in counts),"group counts")
    digest,sampled=proof["before"],proof["sampled"]
    need(valid(digest) if built else digest=="","owner extent")
    need(number(sampled,sum(min(c,8) for c in counts)) if watch else type(sampled) is int and
         sampled==0,"no sampled operand difference")
    q=proof["input_query"]
    need(valid(q) if watch else q=="","missing first query")
    equal(proof,dict(schema=1,input_query=q,profile=G["PROFILE"],role=role,bytes=X["PHYSICAL"]*int(built),
                     before=digest,after=digest,spans=680,confirmed=680*int(watch),changed=counts,
                     visited=X["GROUPS"]*int(built),applied=sum(counts)*int(apply),sampled=sampled),
          "one-step witness")


def signals(pkt,role,elapsed):
    # Same host layout and application-level snapshots as FreeRepair. Reuse
    # its exact immutable checks with just the post-drain index and pulse changed.
    need(role in ROLES,"unknown role")
    s=pkt["state"]
    boundary=s["probe"]
    u={k:boundary[k] for k in ("prior","layer0")}
    need(all(valid(x) for x in u.values()) and len(set([*u.values(),s["prefill"]["sha256"],
                                                        s["final"]["sha256"]]))==4,"boundary hashes")
    equal(boundary,dict(u,prompt=s["prefill"]["sha256"],step=41,index=42,input_position=32745,
                        prior_bytes=41*48640,layer0_bytes=1216),"boundary extent")
    q=dict(pkt,state={k:v for k,v in s.items() if k!="probe"})
    keys(q,"ids callback_ns state counts layer")
    ids=q["ids"]
    stamp=F["stamp"](ids)
    ticks=q["callback_ns"]
    need(number(elapsed,1<<62) and type(ticks) is list and len(ticks)==64 and
         all(number(x,elapsed) for x in ticks) and all(a<b for a,b in zip(ticks,ticks[1:])),"callback path")
    on=int(role in ("shadow","observed"))
    fixed=dict(schema=1,profile="64-64",checkpoint=P["CKPT"],pitch=33792,prompt_sha256=G["PROMPT"],
               predictions_sha256=stamp,map_sha256=S["D"]["mapping"](64),
               descriptors=240,tensors=240,mapped_bytes=33792*48640,callbacks=64,cursor=32767,
               owner_passes=2,tail_heads=20160,native_write_words=40*63*1024*on)
    keys(q["state"]," ".join(fixed)+" prefill prefix_after_decode final"+(" observer" if on else ""))
    equal({k:s[k] for k in fixed},fixed,"active cursor")
    kv=dict(schema=1,profile="k32",key=32,value=64,checkpoint=P["CKPT"],prompt_sha256=G["PROMPT"],
            pitch=33792,prefill=s["prefill"],prefix_after_decode=s["prefix_after_decode"],final=s["final"])
    V["verify"](kv,"k32",G["PROMPT"],32704)
    observed=rank(s["observer"],ids) if on else None
    equal(q["counts"],dict(observe=on,pitch=512,consumed=63,tail_bytes=512*48640,
          tap_bytes=(1<<20)+on*311296,decode_samples=40*8*(63*3-1)*on),"native coverage")
    a=P["M"]["shape"](64,64)
    layer=q["layer"]
    coverage=dict(p=64,d=64,appends=680,first=39,earlier=585,singleton=40,
                  earlier_heads=a["earlier_chunks"][2],singleton_heads=a["singleton"][2],
                  samples=[585*32*on,40*32*on],writes=40*32704*1024*on,tape_peak=8*33792*72,
                  p_planes=s["prefill"]["planes"])
    keys(layer," ".join(coverage)+" source singleton_output mlx_peak backing repair")
    equal({k:layer[k] for k in coverage},coverage,"packed prefix or history")
    need(valid(layer["source"]) and valid(layer["singleton_output"]) and
         layer["source"]!=layer["singleton_output"],"projection witness")
    side(layer["repair"],role)
    return kv,observed


def row(x,i,stage,sizes,ref,earlier):
    role=ROLES[i]
    h=dict(index=i,stage=stage,name='sham',role=role,prompt=G["PROMPT"],profile=G["PROFILE"])
    need(type(x) is dict,"slot")
    equal({k:x[k] for k in h},h,"slot or profile")
    if "failure" in x:
        keys(x," ".join(h)+" failure")
        need(x["failure"] in TECH,"failure class")
        return dict(failure=x["failure"],role=role,index=i)
    keys(x," ".join(h)+" packet primary process_peak ledger_peak elapsed_ns "+
         "supervised full_scan_clean assisted supplied_history")
    need(x["supervised"] is x["full_scan_clean"] is True and
         x["assisted"] is x["supplied_history"] is False,"missing authorization or scan")
    pkt=x["packet"]
    kv,ranks=signals(pkt,role,x["elapsed_ns"])
    bill=X["charge"](pkt,role,sizes)
    equal(bill["ledger_peak"],x["ledger_peak"],"lost backing")
    need(bill["within_cap"] and number(x["process_peak"],(12<<30)-1),"resource cap")
    ids=pkt["ids"]
    prev=ref["ids"]
    gold=F["canonical"](ref["target"])
    need(ref["prompt"]==G["PROMPT"] and ids[:42]==prev[:42]==gold[:42]
         and prev[42]!=gold[42],"different conditioning")
    grade=A["score"](ids,ref["names"],ref["target"])
    equal(x["primary"],grade,"primary scorer")
    need(kv["prefill"]["sha256"]==ref["prefill"],"different prompt cache")
    if i<2:
        need(ids==prev and kv["final"]["sha256"]==ref["final"],"stock predictions or cache")
        if i==1:
            dec=ref["decision"]
            equal(list(ranks[0].values()),dec["selected"],"registered scores")
            equal(ranks[1],dec["runner_up_bf16"],"stock runner-up")
            need(pkt["state"]["observer"]["payload_sha256"]==dec["payload_sha256"],"stock payload")
    if i:
        before=earlier[0]["packet"]
        for k in ("source","singleton_output","p_planes"):
            equal(pkt["layer"][k],before["layer"][k],"prefill drift")
        for k in ("prefill","probe"):
            equal(pkt["state"][k],before["state"][k],"prior state drift")
        stable=kv["final"]["planes"][:6]==before["state"]["final"]["planes"][:6]
        need(stable==(prev[:-1]==ids[:-1]),"layer zero input mismatch")
    if i>=2:
        base=earlier[1]["packet"]["layer"]["repair"]
        new=pkt["layer"]["repair"]
        for k in ["changed","before"]+(["sampled","input_query"] if i==3 else []):
            equal(new[k],base[k],"different sparse selection")
    if i in (1,3):
        off=earlier[i-1]["packet"]
        equal(ids,off["ids"],"observer changed trajectory")
        equal(kv["final"],off["state"]["final"],"observer changed state")
    return dict(index=i,role=role,ledger_peak=bill["ledger_peak"],process_peak=x["process_peak"],
                fields=grade["correct_positions"],strict=grade["exact"] and grade["stop"] is not None,
                first_stop=grade["visible_ids"] if grade["stop"] is not None else None,
                trigger_changed=ids[42]!=prev[42],expected_won=ids[42]==gold[42])


def contrast(ref,packet):
    ids=packet["ids"]
    ranks,_=rank(packet["state"]["observer"],ids)
    target=F["canonical"](ref["target"])
    wanted,stock,got=target[42],ref["ids"][42],ids[42]
    old=ref["decision"]
    old_scores={x["id"]:x for x in old["selected"]}
    now=ranks[wanted]
    old_gap=old_scores[wanted]["score"]-old_scores[stock]["score"]
    gap=now["score"]-ranks[stock]["score"]
    own_gap=now["score"]-ranks[got]["score"]
    wins=got==wanted
    kind=("unique_expected" if wins and now["tied"]==1 else "tied_expected" if wins else
          "unchanged_wrong" if got==stock else "different_wrong")
    grade=F["grade"](ids,ref["target"])
    j=next((n for n,(a,b) in enumerate(zip(ids,ref["ids"])) if a!=b),None)
    same_result=packet["state"]["observer"]["payload_sha256"]==old["payload_sha256"]
    if same_result:
        equal(list(ranks.values()),old["selected"],"different rank under same payload")
        need(got==stock,"different decision under same payload")
    after=max(grade["visible"],F["grade"](ref["ids"],ref["target"])["visible"])+1
    differences=[i for i,(a,b) in enumerate(zip(ids,ref["ids"],strict=True)) if a!=b]
    return dict(decision=kind,first_changed_id=j,rank=now["rank"],tie_count=now["tied"],
                target_minus_stock=gap,target_minus_winner=own_gap,delta_vs_control=gap-old_gap,
                payload_changed=not same_result,fields=sum(grade["position"]),raw=sum(grade["raw"]),
                prior_six_kept=all(grade["raw"][:6]),seventh_field=grade["raw"][6],
                seventh_plus_space=ids[:49]==target[:49],eighth_field=grade["raw"][7],
                strict_stopped=grade["strict"],stop_index=grade["visible"] if grade["stop"] else None,
                correct_whole_prefix=ids[:56]==target,
                all64_difference_count=len(differences),
                post_both_stops_difference_count=sum(i>=after for i in differences),
                directional_evidence=kind=="unique_expected",free_repair_qualified=False)


def _review(rows,stage,sizes,ref):
    need(X["valid"](stage) and type(rows) is list and len(rows)<=4,"scope")
    out=[]
    why=None
    for i,x in enumerate(rows):
        need(why is None,"continued after terminal failure")
        try:
            result=row(x,i,stage,sizes,ref,rows[:i])
        except (KeyError,TypeError,IndexError,AttributeError,OverflowError) as exc:
            raise ValueError("invalid slot") from exc
        out.append(result)
        why=result.get("failure")
    done=len(rows)==4 and not why
    return dict(scope="one prior sham question",slots=out,spent=len(rows),held=why,
                remaining=list(range(len(rows),4)),complete=done,
                observation=contrast(ref,rows[-1]["packet"]) if done else None,
                launch_allowed=False,release_eligible=False,unassisted_control_credit=False)


def review(rows,stage_pin,shard_sizes):
    """Only a supplementary check on independently authenticated owner records."""
    need(G["pin"](G["compose"]()[1])==stage_pin,"incorrect stage")
    ref,_=A["frozen"]()
    return _review(rows,stage_pin,shard_sizes,ref)
