"""Independent reconstruction of the observation sequence and physical extents."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
LEDGER="4c008603371b177cfb8a2edf1bbba84876895b9ab7d4706b01d3424fb16badcc"
ADMISSION="0aac1f9aa961491ab6c9468853499c603f65547f4af364f024bedf087ec9a8db"
# Digest over the eleven actual budget vectors independently reproduced
# by ProjectWidthAdmission. No simulated output lengths enter this digest.
VECTORS="971fddc42b7d79fd9e5f4e05dfac13eb97622355f4b02e29184a2400de086554"
INDICES=(3,4,5,8,12)
PITCH=30720
HIT=30660
N=32704
HEAD_BYTES=(64,8,8,64,4,4)
ROW=40*8*sum(HEAD_BYTES)
COUNTS=(28,28,7)


def require(condition,why="width observation differs"):
    if not condition:
        raise ValueError(why)


def encode(value):
    return (json.dumps(value,ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


def pinned(name,sha):
    p=HERE.parent/name
    require(p.resolve()==p and digest(p.read_bytes())==sha,"different helper")
    return runpy.run_path(str(p))


L=pinned("ProjectSharedKeys/ledger.py",LEDGER)


def plan(i):
    require(type(i) is int and 0<=i<len(INDICES))
    j=INDICES[i]
    return L["plan"](j,[COUNTS[i]] if i<3 else list(COUNTS))


def attempts(i):
    p=plan(i)
    turns=p["turns"]
    if i<3:
        return [(turns[0],turns[0]["admission"],"complete")]
    return [(turns[0],turns[0]["admission"],"complete"),
            (turns[2],turns[2]["admission"],"complete"),
            (turns[1],p["denied"] or turns[1]["admission"],"deny" if p["denied"] else "cancel"),
            (turns[1],turns[1]["admission"],"complete")]


def vectors():
    return [[INDICES[i],j,t["slot"],*[a[k] for k in
             ("held","candidate","chunk","tail","extra","peak","required","paused","reserve","shared_rows")]]
            for i in range(5) for j,(t,a,_) in enumerate(attempts(i))]


def decision(t,a,outcome):
    shared=a["shared_rows"]
    slot=t["slot"]
    prefix=PITCH*ROW if slot==1 and shared else 0
    q=dict(work=3 if slot==2 else int(bool(a["candidate"])),prompt=t["length"],output=64,shared=shared,
           candidate=shared if a["candidate"] else 0,page=16384,prefix=prefix,
           private=a["held"]-a["paused"]-prefix,flight=a["paused"],limit=2560<<20,reserve=2560*ROW)
    k={key:a[key] for key in ("held","candidate","chunk","tail","extra","peak","required")}
    require((k["required"]<=q["limit"])==(outcome!="deny"))
    return dict(input=q,decision=dict(k,accepted=outcome!="deny"))


def region(slot,allocation,pitch,active,shared,layers=40):
    return dict(slot=slot,allocation=allocation,pitch=pitch,active=active,shared=shared,
                widths=list(HEAD_BYTES),planes=layers*6,bytes=pitch*layers*(ROW//40))


def shape(i,layer=0):
    """Build the expected samples, with no clocks, from the prior ledger."""
    require((layer==0 if i<3 else 1<=layer<=39))
    held={}
    samples=[]
    def add(phase,j,next_=None):
        t,a,outcome=jobs[j-1]
        slot=t["slot"]
        parts=[held[key] for key in sorted(held)]
        record=dict(phase=phase,slot=slot,attempt=j,held=parts,next=next_ or [])
        physical=parts+record["next"]
        if phase=="admit":
            record.update(decision(t,a,outcome))
        if i>=3 and slot==2:
            proposal=PITCH if i==3 else 0
            ready=region(0,1,2048 if proposal else 32768,2044,0,layer+1)
            record["paused"]=dict(layer=layer,mapping_bytes=proposal*ROW,mapping_pitch=proposal,
                                  mapping_planes_observed=0,complete_rows=0,ready=ready)
            physical.append(ready)
        record["extents"]=sum(e["planes"] for e in physical)
        record["extent_bytes"]=sum(e["bytes"] for e in physical)
        samples.append(record)
    def publish(j):
        t,a,outcome=jobs[j-1]
        slot=t["slot"]
        shared=a["shared_rows"]
        if outcome=="deny":
            del held[0] # actual owner release separately checked by the parent
            return
        proposed=[]
        if a["candidate"]:
            proposed.append(region(-1,4*j,PITCH,HIT,0))
        own=region(slot,4*j+slot+1,a["tail"]//ROW,t["length"]-shared,shared)
        add("ready",j,proposed+[own])
        if outcome=="cancel":
            return
        for m in proposed:
            held[m["slot"]]=m
        held[slot]=dict(own,active=own["active"]+COUNTS[slot]-1)
        add("commit",j)
    jobs=attempts(i)
    add("admit",1)
    if i>=3:
        add("admit",2)
        publish(2)
    publish(1)
    if i>=3:
        for j in (3,4):
            add("admit",j)
            publish(j)
    return dict(schema=1,row_bytes=ROW,samples=samples)


def verify(i,events,receipt):
    """Caller also performs the full CombinedCheck and parent-response replay."""
    require(digest(encode(vectors()))==VECTORS,"different CPU admission proof")
    p=plan(i)
    require(len(events)==len(p["turns"]))
    agents={r["slot"]:r for r in events}
    require(len(agents)==len(events))
    for t in p["turns"]:
        e=agents[t["slot"]]
        require(len(e["ids"])==COUNTS[t["slot"]] and e["active_tokens"]==t["active_tokens"] and
                e["allocated_bytes"]==t["allocated_bytes"] and encode(e["admission"])==encode(t["admission"]))
    layer=len(events[0]["layer_events_ns"])
    evidence=shape(i,layer)
    jobs=attempts(i)
    require(type(receipt) is dict and type(receipt.get("samples")) is list and
            len(receipt["samples"])==len(evidence["samples"]))
    prev=0
    paused=None
    for actual,expected in zip(receipt["samples"],evidence["samples"],strict=True):
        require(type(actual) is dict)
        t,a,outcome=jobs[expected["attempt"]-1]
        phase=expected["phase"]
        job=agents[t["slot"]]
        if outcome!="complete":
            tx=events[0]["contract" if outcome=="cancel" else "deferral"]
            require(encode(tx["admission"])==encode(a))
            lo,hi=tx["start_ns"],tx["end_ns"] if outcome=="deny" else tx["token_times_ns"][0]
        elif phase=="commit":
            lo,hi=job["last_ns"],job["end_ns"]
        else:
            lo,hi=job["begin_ns"],job["first_ns"]
            if i>=3 and t["slot"]==0:
                if phase=="admit":
                    hi=job["layer_events_ns"][0]
                else:
                    lo=job["resume_ns"]
        start,end=actual["at_ns"],actual["end_ns"]
        require(type(start) is type(end) is int and max(prev,lo)<=start<end<=hi,"admission clock")
        if "paused" in expected:
            u=actual["paused"]
            begin,done=u["at_ns"],u["end_ns"]
            require(type(begin) is type(done) is int and job["start_ns"]<=begin<done<=job["begin_ns"])
            if paused is None:
                require(prev<=begin)
                paused=begin,done
            require(paused==(begin,done))
            expected["paused"].update(at_ns=begin,end_ns=done)
        expected.update(at_ns=start,end_ns=end)
        prev=end
    require(encode(receipt)==encode(evidence),"width inventory or physical charge drift")
    rows=evidence["samples"]
    last=rows[-1]
    require(last["phase"]=="commit" and last["extent_bytes"]==p["retained_bytes"] and
            sum(r["active"] for r in last["held"])==p["active_rows"])
    paused=next((r for r in rows if "paused" in r),None)
    return dict(admissions=len(jobs),samples=len(rows),deferred=bool(p["denied"]),
                denied_required_bytes=p["denied"]["required"] if p["denied"] else None,
                cancelled_prefix_ids=4 if p["revoked_after_audit"] else 0,
                max_accepted_kv_bytes=p["max_required_bytes"],retained_bytes=p["retained_bytes"],
                active_rows=p["active_rows"],stored_rows=p["retained_rows"],active_bytes=p["active_bytes"],
                max_checked_extent_bytes=max(r["extent_bytes"] for r in rows),
                paused_reservation_bytes=0 if not paused else paused["input"]["flight"],
                paused_unobserved_mapping_bytes=0 if not paused else paused["paused"]["mapping_bytes"],
                paused_observed_layers=0 if not paused else layer+1,
                whole_device_bound_bytes=None,dispatch_authorized=False)
