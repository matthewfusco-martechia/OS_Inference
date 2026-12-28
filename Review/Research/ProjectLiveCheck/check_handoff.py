"""The earlier asynchronous verifier plus a narrowly scoped earlier receipt before B opens."""
from hashlib import sha256
from pathlib import Path
import runpy
from types import FunctionType

COMMON = Path(__file__).with_name("check_interactive.py")
if sha256(COMMON.read_bytes()).hexdigest()!="abd578f87e541e91cf0fad9fc5b2def22e068b735a9ed4884bfa058d9da0576b":
    raise ValueError("changed control verifier")
I = runpy.run_path(str(COMMON))
demand,keys,exact,timeline = (I[k] for k in ("demand","keys","exact","timeline"))


def check_first_pickup(job,n,cap,width,chat,proof):
    # All job payloads, admission records, final cache entries and ordinary timing checks
    # also pass through the pinned verifier. The sole different case is a receipt
    # admitted between A and B. No earlier layer or native decode can have run on B.
    demand(chat is not None and cap+width==n and job["slot"]==1,"wrong receiver")
    demand(len(job["polls"])==1,"unattended handoff")
    poll, = job["polls"]
    exact(poll,dict(at_ns=chat["begin_ns"],rows=n-1,layer=1),"missed B first layer")
    exact([job[k] for k in ("requested_ns","requested_ordinal","native_resume_ns")],[None]*3,"unexpected drain")
    exact(job["drained_ordinal"],len(job["ids"]),"missing token")
    timeline(job["begin_ns"],job["opened_ns"],chat["begin_ns"],strict=True)
    timeline(proof["start_ns"],proof["received_ns"],job["opened_ns"],proof["admitted_ns"],chat["begin_ns"])
    timeline(chat["return_ns"],job["resume_ns"],job["first_ns"])
    timeline(job["callback_times_ns"][-1],job["drained_ns"],job["native_end_ns"],job["gate_ns"])
    return "prefill"


def verify(row,refs,run):
    keys(row,I["FIELDS"]+" between")
    event = dict(row)
    proof = event.pop("between")
    if proof is None:
        return I["verify"](event,refs,run)
    keys(proof,"start_ns received_ns admitted_ns")
    demand(event["route"]=="agent_b" and event["disposition"]=="served","incorrect handoff recipient")
    a,b,c = (event[k] for k in ("agent_a","agent_b","chat"))
    demand(a["polls"][-1]["layer"]==0,"A already picked up")
    exact(proof["start_ns"],a["polls"][-1]["at_ns"],"unbound offer")
    exact(proof["received_ns"],event["received_ns"],"receipt clock")
    demand(event["received_ns"]<b["opened_ns"],"ordinary request labeled as a handoff")
    def stage(job,n,cap,width,chat):
        if job is b:
            demand(chat is c,"substituted ticket")
            return check_first_pickup(job,n,cap,width,chat,proof)
        return I["check_agent"](job,n,cap,width,chat)
    original = I["verify"]
    bound = FunctionType(original.__code__,dict(original.__globals__,check_agent=stage))
    return bound(event,refs,run)
