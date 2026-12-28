"""Verify one 8K session including a retained private slot and a nested interruption."""
from pathlib import Path
from hashlib import sha256
import runpy

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"ProjectBackgroundCheck/study.py"
BASE_PIN = "dd012e5b4fbb64535b253e18bf31abc0b86a44f652e02e6847d5e365ef99d93d"
if BASE.is_symlink() or sha256(BASE.read_bytes()).hexdigest() != BASE_PIN:
    raise ValueError("different release checker")
B = runpy.run_path(str(BASE))
C,S,D,H = (B[k] for k in ("C","S","D","H"))
check,read,digest,encode = (B[k] for k in ("check","read","digest","encode"))
CASES,CAP,ORDINARY = B["CASES"], B["CAP"], (0,1,2)
MODES = ("layer","decode","cancel-chat","cancel-agent")
NULLS = "active_tokens cache_sha256 reused prefix_used shared_tokens processed private_bytes allocated_bytes".split()
EVENT = (B["EVENT"]-{"retained_charge_bytes"}) | {"profile","interrupt","held"}
EXPECTED = dict(foreign_denied=True, stale_denied=True, owner_refused=True, replay_denied=True,
                denial_callbacks=0, approvals=1, offers=1, completions=1)
INTERRUPT = set("layer ordinal offer_ns paused_bytes resume_ns".split())


def controls(ctx):
    """Read public stop records independently of the Swift fixture and mock."""
    anchors = C["study"]["anchors"](ctx,8192)
    data = D["inputs"](ctx,8192)
    refs = {}
    for name,forced in [(s,False) for s in CASES]+[(CASES[2],True)]:
        key = ("forced-" if forced else "natural-")+name
        ref = anchors[key]
        score = S["answer"](ctx,data[name],ref["ids"],forced)
        check(score["visible"] and score["exact"] and ref["prompt_sha256"]==data[name]["sha256"] and
              ref["active_tokens"]==data[name]["length"]+len(ref["ids"])-1, "unverified control")
        refs[key] = ref
    old, new = (refs[k+CASES[2]] for k in ("forced-","natural-"))
    check(old["ids"][:len(new["ids"])]==new["ids"] and len(new["ids"])>4 and
          old["cache_sha256"]!=new["cache_sha256"] and old["active_tokens"]>new["active_tokens"],
          "old and new private histories must be distinguishable")
    return refs


def design(profile):
    check(profile in MODES,"unregistered profile")
    return dict(profile=profile, command=["retained-chat",profile], checks=EXPECTED,
                ordinal=0 if profile=="layer" else 8, layer=int(profile=="layer"),
                slots=[*ORDINARY,0,2]+([] if profile=="cancel-agent" else [1]),
                cancel={3:8} if profile=="cancel-agent" else {4:4} if profile=="cancel-chat" else {})


def positive_ns(t):
    return type(t) is int and t>0


def sequence(turn, count, ack):
    start,begin,first,visible,last,end = (turn[k] for k in B["TIMES"])
    check(all(positive_ns(turn[k]) for k in B["TIMES"]) and
          start<=begin<first<=visible<=end<=ack and first<last<=end, "turn order")
    ticks = turn["token_times_ns"]
    check(type(ticks) is list and len(ticks)==count and all(map(positive_ns,ticks)) and
          ticks[0]==first and ticks[-1]==last and
          all(a<b for a,b in zip(ticks,ticks[1:])), "delivered callbacks")
    check(type(turn["peak_mlx_bytes"]) is int and 0<turn["peak_mlx_bytes"]<=48<<30,"MLX peak")


def timeline(turns, event, spec, ack):
    """Do not allow a fifth cancelled token or an ID to bypass the paused reader."""
    a,b,old,parent,child = turns[:5]
    check(positive_ns(ack) and all(positive_ns(event[k]) and event[k]<=ack
                                   for k in EVENT if k.endswith("_ns")), "host clocks")
    check(event["clock_ns"]==a["start_ns"] and a["end_ns"]<b["start_ns"] and
          b["end_ns"]<old["start_ns"] and old["end_ns"]<event["release_ns"]<
          event["released_ns"]<parent["start_ns"], "turn or release sequence")
    q = event["interrupt"]
    offer,resume = q["offer_ns"],q["resume_ns"]
    check(positive_ns(offer) and parent["begin_ns"]<=offer==child["start_ns"] and
          child["end_ns"]<=parent["end_ns"], "child outside parent")
    if spec["ordinal"]:
        check(parent["token_times_ns"][spec["ordinal"]-1]<=offer,"offer before checkpoint")
    if spec["profile"]=="cancel-agent":
        check(resume is None and len(turns)==5 and parent["last_ns"]<=offer,
              "cancelled parent resumed")
    else:
        check(positive_ns(resume) and child["end_ns"]<=resume<parent["token_times_ns"][spec["ordinal"]]
              and parent["end_ns"]<turns[5]["start_ns"], "resume or next agent")
    check(event["end_ns"]==turns[-1 if len(turns)==6 else 3]["end_ns"]<event["audited_ns"]<=ack,
          "completion before terminal verification")


def service(ctx,registered,events,ack):
    check(len(events)==1 and type(events[0]) is dict and set(events[0])==EVENT, "one retained record")
    event = events[0]
    spec = design(registered["profile"])
    fields = ctx[0]["classic"]["fields"]
    fields(event,"retained",schema=1,mode="retained-chat",profile=spec["profile"],n=8192,
           owner_denied=True,checks=EXPECTED)
    turns,q = event["turns"],event["interrupt"]
    check(type(q) is dict and set(q)==INTERRUPT and type(turns) is list and len(turns)==len(spec["slots"]),
          "turn or interruption count")
    data,refs = D["inputs"](ctx,8192),registered["original"]
    live,tails,audits,held,plans = {},{},{},{},{}
    mapping = 0
    used = cancelled = matched = peak = 0

    def snapshot(key):
        audits[key]={str(slot):{k:r[k] for k in ("active_tokens","cache_sha256")} for slot,r in live.items()}
        held[key]=mapping+sum(tails.values())

    def admit(i,paused=0):
        nonlocal peak, matched
        slot = spec["slots"][i]
        turn = turns[i]
        check(type(turn) is dict and set(turn)==B["TURN"]|{"forced","status"}, "turn inventory")
        name, forced = CASES[slot], i==2
        ref = refs[("forced-" if forced else "natural-")+name]
        shared = 0 if slot==2 else CAP
        req = D["reservation"](data[name],shared,slot==0,mapping+sum(tails.values()),paused)
        check(req["required"]<=D["LIMIT"] and (slot==2 or slot not in live) and
              (slot!=1 or mapping==CAP*D["ROW"]) and (slot!=0 or mapping==0),"invalid admission")
        stop = spec["cancel"].get(i)
        ids = ref["ids"][:stop]
        fields(turn,"admission",slot=slot,case=name,prompt_sha256=ref["prompt_sha256"],forced=forced,
               status="cancelled" if stop else "committed",ids=ids,admission=req)
        sequence(turn,len(ids),ack)
        plans[i]=(slot,req,ref)
        matched+=len(ids)
        peak=max(peak,req["required"])
        return req["extra"]

    def finish(i):
        nonlocal mapping,used,cancelled
        slot,req,ref=plans[i]
        if i in spec["cancel"]:
            fields(turns[i],"cancelled state",**dict.fromkeys(NULLS))
            cancelled+=1
            return
        reused = CAP if slot==1 else 0
        used += reused
        mapping += req["candidate"]
        tails[slot]=req["tail"]
        live[slot]=ref
        active = sum(v["active_tokens"]-(0 if k==2 else CAP) for k,v in live.items())
        fields(turns[i],"committed state",active_tokens=ref["active_tokens"],cache_sha256=ref["cache_sha256"],
               reused=reused,prefix_used=req["shared_rows"],shared_tokens=mapping//D["ROW"],
               processed=data[CASES[slot]]["length"]-reused,private_bytes=active*D["ROW"],
               allocated_bytes=mapping+sum(tails.values()))

    for i in range(3):
        admit(i)
        finish(i)
    snapshot("before")
    mapping = 0
    for slot in (0,1):
        del tails[slot],live[slot]
    snapshot("retained")
    snapshot("after_denials")
    paused = admit(3)
    fields(q,"interrupt",layer=spec["layer"],ordinal=spec["ordinal"],paused_bytes=paused)
    admit(4,paused)
    finish(4)
    finish(3)
    snapshot("after_interrupt")
    if len(turns)==6:
        admit(5)
        finish(5)
    snapshot("final")
    timeline(turns,event,spec,ack)
    fields(event,"all slots",audits=audits,held=held)
    return dict(profile=spec["profile"],matched_ids=matched,commits=len(turns)-cancelled,
                cancelled=cancelled,slot_checks=3*len(audits),held=held,paused_bytes=paused,
                required_peak_bytes=peak,child_peak_bytes=plans[4][1]["required"],reused_tokens=used,
                child_commit=4 not in spec["cancel"],parent_commit=3 not in spec["cancel"],
                peak_mlx_bytes=max(t["peak_mlx_bytes"] for t in turns),terminal_ns=event["audited_ns"],
                timing_eligible=False,release_qualified=False)
