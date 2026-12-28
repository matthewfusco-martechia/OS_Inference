"""Synthetic relative timestamps for checker tests only. No invocation of a model."""
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"ProjectBackgroundProbe/mock.py"
if sha256(BASE.read_bytes()).hexdigest() != "6427d9791903b321dd94e60c8a76503c162d02d99dc3ca0df2526c389188b6e2":
    raise ValueError("background controls changed")
M = runpy.run_path(str(BASE))
PROFILES = ("layer","decode","cancel-chat","cancel-agent")
ROW, TAIL, SMALL, CAP = 46080, 2560*46080, 512*46080, 6144
MAP = CAP * ROW


def old_chat():
    raw = (M["STOP"]/"02.json").read_bytes()
    if sha256(raw).hexdigest() != "ed27e05c79c7e9f97c4e93282f41299f34a277ae83d524758b65ea8d196740a2":
        raise ValueError("changed forced control")
    r, = json.loads(raw)["events"]
    natural = M["refs"]()[2]
    if (r["slot"]!=2 or not r["forced"] or r["case"]!="chat_short" or len(r["ids"])!=64 or
            r["active_tokens"]!=191 or r["prompt_sha256"]!=natural["prompt_sha256"] or
            r["cache_sha256"]==natural["cache_sha256"] or r["ids"][:len(natural["ids"])]!=natural["ids"]):
        raise ValueError("unexpected old private fixture")
    return {k:r[k] for k in natural}


def mock(profile="decode"):
    if profile not in PROFILES:
        raise ValueError("unknown mode")
    refs, old = M["refs"](), old_chat()
    layer, fail_a, fail_t = profile=="layer", profile=="cancel-agent", profile=="cancel-chat"
    ordinal = 0 if layer else 8
    held, audits, tails, live = {}, {}, {}, {}
    mapping = 0
    def snapshot(name):
        audits[name] = {str(s):{k:r[k] for k in ("active_tokens","cache_sha256")} for s,r in live.items()}
        held[name] = mapping + sum(tails.values())

    def turn(slot, start, *, forced=False, paused=0, stop=None, interrupt=None):
        nonlocal mapping
        r = old if forced else refs[slot]
        shared = 0 if slot==2 else CAP
        n = 128 if slot==2 else 8192
        amount = SMALL if slot==2 else TAIL
        initial = mapping + sum(tails.values()) + paused
        candidate = MAP if slot==0 else 0
        peak = initial + candidate + amount
        admission = dict(held=initial,candidate=candidate,chunk=2048*ROW if candidate else 0,
                         tail=amount,extra=candidate+amount,peak=peak,required=peak+(0 if slot==2 else TAIL),
                         paused=paused,limit=2560<<20,reserve=TAIL,shared_rows=shared,page=16384)
        first = start + [12_000,3200,190][slot]*1_000_000
        ids = r["ids"][:stop]
        stamps = [first+40_000_000*k for k in range(len(ids))]
        if interrupt:
            child,resume = interrupt
            if not layer:
                stamps[8:] = [t + child["end_ns"] - child["start_ns"] + 10_000_000 for t in stamps[8:]]
            end = max(child["end_ns"],stamps[-1])+35_000_000
        else:
            end = stamps[-1]+35_000_000
        result = dict(case=r["case"],slot=slot,prompt_sha256=r["prompt_sha256"],ids=ids,
                      forced=forced,status="cancelled" if stop else "committed",admission=admission,
                      start_ns=start,begin_ns=start+200_000,first_ns=first,visible_ns=first+10_000,
                      last_ns=stamps[-1],end_ns=end,token_times_ns=stamps,peak_mlx_bytes=1<<30)
        if stop:
            result.update(dict.fromkeys("active_tokens cache_sha256 reused prefix_used shared_tokens "
                                        "processed private_bytes allocated_bytes".split()))
        else:
            mapping += candidate
            live[slot] = r
            tails[slot] = amount
            used = sum(v["active_tokens"]-(0 if s==2 else CAP) for s,v in live.items())
            reused = CAP if slot==1 else 0
            result.update(active_tokens=r["active_tokens"],cache_sha256=r["cache_sha256"],reused=reused,
                          prefix_used=shared,shared_tokens=CAP if mapping else 0,processed=n-reused,
                          private_bytes=used*ROW,allocated_bytes=mapping+sum(tails.values()))
        return result

    clock = 3_000_000_000
    a = turn(0,clock)
    b = turn(1,a["end_ns"]+1_000_000)
    t = turn(2,b["end_ns"]+1_000_000,forced=True)
    snapshot("before")
    release = t["end_ns"]+1_000_000_000
    released = release + 10_000_000
    mapping, tails, live = 0, {2:SMALL}, {2:old}
    snapshot("retained")
    snapshot("after_denials")
    first = released + 500_000_000
    offer = first + (150_000_000 if layer else 12_290_000_000)
    child = turn(2,offer,paused=MAP+TAIL,stop=4 if fail_t else None)
    resume = None if fail_a else child["end_ns"] + 100_000
    next_a = turn(0,first,stop=8 if fail_a else None,interrupt=(child,resume))
    snapshot("after_interrupt")
    rows = [a,b,t,next_a,child]
    if not fail_a:
        rows.append(turn(1,next_a["end_ns"]+1_000_000_000))
    snapshot("final")
    end = max(r["end_ns"] for r in rows)
    return dict(schema=1,mode="retained-chat",profile=profile,n=8192,owner_denied=True,
                clock_ns=clock,release_ns=release,released_ns=released,end_ns=end,
                audited_ns=end+500_000_000,turns=rows,audits=audits,held=held,
                interrupt=dict(layer=int(layer),ordinal=ordinal,offer_ns=offer,paused_bytes=MAP+TAIL,
                               resume_ns=resume),
                checks=dict(foreign_denied=True,stale_denied=True,owner_refused=True,replay_denied=True,
                            denial_callbacks=0,approvals=1,offers=1,completions=1))
