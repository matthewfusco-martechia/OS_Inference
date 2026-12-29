"""Independent event, natural response, slot ledger and callback checks for 8K."""
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
FIXTURE = "c3d407ed2f5f4a7afe54e60710e4fffcea2ecf1769799e67f6fda174301059e0"
TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
X, Y = "chat_t0","chat_t1"
A, B = "agent_a","agent_b"
LOADED = ("layer","decode","cancel-chat","cancel-agent")
PROFILES = ("fresh-t0","fresh-t1",*LOADED)
CASES = {A:0, B:1, X:2, Y:2}
ROW, CAP, TAIL, LIMIT = 46080, 6144, 2560, 2560 << 20
TIMES = "start_ns begin_ns first_ns visible_ns last_ns end_ns".split()
STATE = "active_tokens cache_sha256 reused prefix_used shared_tokens processed private_bytes allocated_bytes".split()
TURN = set(TIMES+STATE+"case slot ids prompt_sha256 admission forced status token_times_ns peak_mlx_bytes".split())
EVENT = set("schema mode profile n owner_denied clock_ns end_ns audited_ns turns audits held".split())
EXTRA = {"checks","interrupt","release_ns","released_ns"}
CHECKS = dict(foreign_denied=True,stale_denied=True,owner_refused=True,replay_denied=True,
              stale_chat_denied=True,denial_callbacks=0,approvals=1,offers=1,completions=1)


class Rejected(ValueError):
    """Only fixed, input-independent diagnostics are allowed into failure receipts."""


def demand(ok, reason):
    if not ok:
        raise Rejected(reason)


def encode(value):
    return (json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


def receipt(v):
    return type(v) is str and re.fullmatch("[0-9a-f]{64}",v) and v != "0"*64


def positive(v):
    return type(v) is int and v > 0


def fields(row, reason, **expected):
    demand(all(k in row and encode(row[k]) == encode(v) for k,v in expected.items()),reason)


def stimulus(answer):
    return ("<|im_start|>user\n"+answer+" is my private support ticket number.\n"
            "Please keep this request separate from any project work or other conversations.\n"
            "The support team has checked the configuration, reviewed the build notes, and confirmed "
            "that the issue is resolved. No further investigation is required.\n"
            "I need to confirm the receipt before closing the case. Please keep the ticket private. "
            "I will copy your reply into the original form and send the confirmation to the support "
            "team myself for my records.\n"
            "Return only the six digits at the start of this message. Do not include labels, spaces, "
            "or any other text.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def fixtures(tok=None):
    path = HERE/"fixtures.json"
    raw = path.read_bytes()
    demand(not path.is_symlink() and digest(raw)==FIXTURE,"fixture identity")
    data = json.loads(raw)
    fields(data,"fixture profile",schema=1,input_tokens=128,output_limit=64,tokenizer_sha256=TOKENIZER)
    for record,name,value in zip(data["rows"],(X,Y),("128204","973695"),strict=True):
        ids = record["prompt_ids"]
        digits = [15+int(d) for d in value]
        fields(record,"ticket identity",case=name,answer=value,digits=digits,prompt_sha256=digest(encode(ids)))
        demand(len(ids)==128 and ids[:3]==[151644,872,198] and ids[3:9]==digits,"ticket positions")
        if tok is not None:
            text = stimulus(value)
            demand(tok.encode(text,add_special_tokens=False).ids==ids and
                   tok.decode(ids,skip_special_tokens=False)==text and
                   tok.decode(digits)==value,"tokenizer round trip")
    x,y = data["rows"]
    demand(set(x["digits"]).isdisjoint(y["digits"]) and
           x["prompt_ids"][9:]==y["prompt_ids"][9:],"overlap or suffix change")
    return {k["case"]:k for k in data["rows"]}


CHAT = fixtures()


def design(profile):
    demand(profile in PROFILES,"unknown profile")
    fresh = profile not in LOADED
    sequence = [X if profile=="fresh-t0" else Y] if fresh else [A,B,X,A,Y]+([] if profile=="cancel-agent" else [B])
    return dict(profile=profile,command=["distinct-chat",profile],cases=sequence,
                ordinal=None if fresh else 0 if profile=="layer" else 8,
                cancellation={3:8} if profile=="cancel-agent" else {4:4} if profile=="cancel-chat" else {})


def reservation(slot,held,paused):
    shared = 0 if slot==2 else CAP
    candidate = shared*ROW if slot==0 else 0
    chunk = 2048*ROW if candidate else 0
    tokens = 128 if slot==2 else 8192
    tail = ((tokens+64-shared+511)//512)*512*ROW
    extra = candidate+max(chunk,tail)
    peak = held+paused+extra
    required = peak+(0 if slot==2 else TAIL*ROW)
    demand(required<=LIMIT,"admission exceeds ceiling")
    return dict(held=held+paused,candidate=candidate,chunk=chunk,tail=tail,extra=extra,
                peak=peak,required=required,paused=paused,limit=LIMIT,reserve=TAIL*ROW,
                shared_rows=shared,page=16384)


def identity(t,name,agents,controls,loaded,cancel):
    """Check words and every token independently of the reported cache identity."""
    ids = t["ids"]
    demand(type(ids) is list and all(type(i) is int and 0<=i<151936 for i in ids),"invalid token stream")
    if name in CHAT:
        item = CHAT[name]
        fields(t,"private prompt mismatch",prompt_sha256=item["prompt_sha256"])
        if cancel:
            demand(ids==item["digits"][:cancel],"wrong cancelled private prefix")
        else:
            demand(len(ids)==7,"private answer length")
            demand(ids[:6]==item["digits"],"wrong private digits")
            demand(ids[6] in (151643,151645),"missing natural stop")
            demand(t["active_tokens"]==134 and receipt(t["cache_sha256"]),"invalid private history")
            demand(all(t["cache_sha256"]!=r["cache_sha256"] for r in agents.values()),"private and agent cache collision")
        if loaded:
            reference = controls[name]
            demand(ids==reference["ids"][:cancel],"private stream differs from fresh")
            if not cancel:
                demand(t["cache_sha256"]==reference["cache_sha256"],"private cache differs from fresh")
        elif name==Y:
            demand(t["cache_sha256"]!=controls[X]["cache_sha256"],"fresh histories indistinguishable")
    else:
        ref = agents[name]
        fields(t,"agent prompt or stream mismatch",prompt_sha256=ref["prompt_sha256"],ids=ref["ids"][:cancel])
        if not cancel:
            fields(t,"agent cache mismatch",cache_sha256=ref["cache_sha256"],active_tokens=ref["active_tokens"])


def clocks(t,ack):
    start,begin,first,visible,last,end = [t[k] for k in TIMES]
    times = t["token_times_ns"]
    demand(type(times) is list and len(times)==len(t["ids"])>=2 and
           all(positive(x) for x in [start,begin,first,visible,last,end,*times]) and
           start<=begin<first==times[0] and first<=visible<=times[1] and
           times[-1]==last<=end<=ack and all(a<b for a,b in zip(times,times[1:])),
           "callback or visibility order")


def timeline(e,job,ack):
    turns = e["turns"]
    demand(positive(ack) and all(positive(e[k]) and e[k]<=ack for k in EVENT|EXTRA if k.endswith("_ns") and k in e)
           and e["clock_ns"]==turns[0]["start_ns"],"command clocks")
    order = [0]
    if job["profile"] in LOADED:
        a,b,old,parent,child = turns[:5]
        q = e["interrupt"]
        n = job["ordinal"]
        demand(set(q)=={"layer","ordinal","offer_ns","resume_ns","paused_bytes"},"interrupt fields")
        fields(q,"interrupt reservation",layer=int(n==0),ordinal=n,paused_bytes=(CAP+TAIL)*ROW)
        offer,resume = q["offer_ns"],q["resume_ns"]
        demand(a["end_ns"]<b["start_ns"] and b["end_ns"]<old["start_ns"] and
               old["end_ns"]<e["release_ns"]<e["released_ns"]<parent["start_ns"] and
               positive(offer) and parent["begin_ns"]<=offer==child["start_ns"] and
               child["end_ns"]<=parent["end_ns"],"release or nested service order")
        if n:
            demand(parent["token_times_ns"][n-1]<=offer,"premature interruption")
        order = [0,1,2,4,3]  # Nested Turn.finish runs before its parent.
        if job["profile"]=="cancel-agent":
            demand(resume is None and parent["last_ns"]<=offer,"cancelled parent resumed")
        else:
            demand(positive(resume) and child["end_ns"]<=resume<parent["token_times_ns"][n] and
                   parent["end_ns"]<turns[5]["start_ns"],"overlapping continuation")
            order.append(5)
    peaks = [turns[i]["peak_mlx_bytes"] for i in order]
    demand(all(positive(v) and v<=48<<30 for v in peaks) and
           all(a<=b for a,b in zip(peaks,peaks[1:])),"invalid MLX high water")
    demand(turns[order[-1]]["end_ns"]==e["end_ns"]<e["audited_ns"]<=ack,"terminal audit order")
    return peaks[-1]


def service(event,profile,ack,agents,controls):
    """Only the two prior fresh processes may establish short-turn control digests."""
    job = design(profile)
    loaded = profile in LOADED
    demand(set(controls)==({X,Y} if loaded else {X} if profile=="fresh-t1" else set()),"missing fresh controls")
    if loaded:
        demand(controls[X]["cache_sha256"]!=controls[Y]["cache_sha256"],"fresh histories indistinguishable")
    demand(type(event) is dict and set(event)==(EVENT|EXTRA if loaded else EVENT),"unexpected event inventory")
    fields(event,"wrong phase or authorization",schema=1,mode="distinct-chat",profile=profile,n=8192,owner_denied=True)
    if loaded:
        fields(event,"denial or grant mismatch",checks=CHECKS)
    turns = event["turns"]
    demand(type(turns) is list and len(turns)==len(job["cases"]),"turn count")
    active,tails,ledger,snapshots,held = {},{},{},{},{}
    mapping = 0

    def snapshot(key):
        snapshots[key] = {str(k):v for k,v in active.items()}
        held[key] = mapping+sum(tails.values())

    def admit(i,paused=0):
        t,name = turns[i],job["cases"][i]
        slot = CASES[name]
        cancel = job["cancellation"].get(i)
        demand(type(t) is dict and set(t)==TURN,"turn fields")
        fields(t,"case or status",case=name,slot=slot,forced=False,status="cancelled" if cancel else "committed")
        identity(t,name,agents,controls,loaded,cancel)
        clocks(t,ack)
        plan = reservation(slot,mapping+sum(tails.values()),paused)
        fields(t,"unaccounted KV reservation",admission=plan)
        ledger[i]=plan
        return plan["extra"]

    def finish(i):
        nonlocal mapping
        t,plan = turns[i],ledger[i]
        if i in job["cancellation"]:
            fields(t,"cancelled state published",**dict.fromkeys(STATE))
            return
        slot = t["slot"]
        reuse = CAP if slot==1 else 0
        length = 128 if slot==2 else 8192
        mapping += plan["candidate"]
        tails[slot] = plan["tail"]
        active[slot] = dict(active_tokens=length+len(t["ids"])-1,cache_sha256=t["cache_sha256"])
        used = sum(v["active_tokens"]-(0 if k==2 else CAP) for k,v in active.items())
        fields(t,"committed bytes or history",reused=reuse,prefix_used=plan["shared_rows"],
               shared_tokens=mapping//ROW,processed=length-reuse,private_bytes=used*ROW,
               allocated_bytes=mapping+sum(tails.values()),**active[slot])

    for i in range(3 if loaded else 1):
        admit(i)
        finish(i)
    if loaded:
        snapshot("before")
        mapping = 0
        for slot in (0,1):
            del active[slot],tails[slot]
        snapshot("retained")
        snapshot("after_denials")
        paused = admit(3)
        admit(4,paused)
        finish(4)
        finish(3)
        snapshot("after_interrupt")
        if len(turns)==6:
            admit(5)
            finish(5)
    snapshot("final")
    fields(event,"stale or wrong slot history",audits=snapshots,held=held)
    peak = timeline(event,job,ack)
    control = None if loaded else {k:turns[0][k] for k in ("prompt_sha256","ids","cache_sha256","active_tokens")}
    return dict(profile=profile,cases=job["cases"],matched_ids=sum(len(t["ids"]) for t in turns),
                cancelled=len(job["cancellation"]),committed=len(turns)-len(job["cancellation"]),
                final_private=X if profile in ("fresh-t0","cancel-chat") else Y,
                fresh=control,held=held,required_peak_bytes=max(p["required"] for p in ledger.values()),
                nested_peak_bytes=ledger[4]["required"] if loaded else None,
                peak_mlx_bytes=peak,terminal_ns=event["audited_ns"])
