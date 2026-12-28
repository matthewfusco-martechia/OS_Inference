"""Three fresh-process sender diagnostics. A cancelled or failed reply never earns credit."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/"ProjectPathCheck"/"veto.py"
PIN = "1d3bc2baab79bc8a58af58a6def43f2ba41c6bced3e07d39dd0e3f9a43889848"
if SOURCE.resolve()!=SOURCE or sha256(SOURCE.read_bytes()).hexdigest()!=PIN:
    raise ValueError("different depth-one verifier")
V = runpy.run_path(str(SOURCE))
Veto, L = V["Veto"], V["L"]
Veto.files()  # Verify the warm replay pin before loading its decoder checker.
W = runpy.run_path(str(L["LIVE"]/"check_warm.py"))
I = W["I"]
check, keys, exact, timeline = (I[k] for k in ("demand","keys","exact","timeline"))
CASES = ("served","cancelled","failed")


def proof(event, status):
    sender = event.pop("sender")
    a,b,c = (event[k] for k in ("agent_a","agent_b","chat"))
    keys(sender,"status chat_served agents direct_calls producers separate same_receipt taken_ns action")
    expected = dict(status=status,chat_served=status=="served",agents=[0,1],direct_calls=0,
                    producers=1,separate=True,same_receipt=True)
    exact({k:sender[k] for k in expected},expected,"lost producer, duplicate dispatch or wrong grant")
    timeline(a["return_ns"],sender["taken_ns"],b["received_ns"])
    timeline(event["reply_ns"],sender["taken_ns"])
    action = sender["action"]
    if status=="served":
        check(action is None,"unexpected intervention")
    else:
        keys(action,"ordinal external start_ns end_ns method")
        exact([action[k] for k in ("ordinal","external","method")],
              [4,True,"cancel" if status=="cancelled" else "failConsumer"],"wrong external action")
        timeline(c["callback_times_ns"][-1],action["start_ns"],c["end_ns"],
                 action["end_ns"],c["return_ns"])


def failed_warm(event,marker,control,ack):
    """Check the actual fault observation without synthesizing a successful chat."""
    w = deepcopy(marker)
    keys(w,"arm schema run n mode value ring preload before after decoders")
    exact([w[k] for k in ("arm","schema","run","n","mode","value","ring")],
          ["recheck",1,event["run"],event["n"],"decode",8,"one"],"wrong warm policy")
    pre = w["preload"]
    keys(pre,"start_ns first_ns last_ns end_ns reset_ns prompt_sha256 ids active_tokens "
             "cache_sha256 reused allocated_bytes retained_bytes")
    expected = dict(control,reused=0,allocated_bytes=512*I["ROW"],retained_bytes=0)
    exact({k:pre[k] for k in expected},expected,"preload or reset drift")
    before,after = w["before"],w["after"]
    timeline(*(pre[k] for k in ("start_ns","first_ns","last_ns","end_ns","reset_ns")),
             before["at_ns"],event["clock_ns"],strict=True)
    timeline(event["audited_ns"],after["at_ns"],ack)
    for snapshot in (before,after):
        keys(snapshot,"at_ns peak_mlx_bytes active_mlx_bytes cache_mlx_bytes footprint_bytes "
                      "peak_footprint_bytes resident_bytes peak_resident_bytes")
        check(all(type(v) is int and v >= (0 if k=="cache_mlx_bytes" else 1)
                  for k,v in snapshot.items()),"invalid byte count")
        check(snapshot["active_mlx_bytes"]<=snapshot["peak_mlx_bytes"],"impossible measured peak")
        for metric in ("resident_bytes","footprint_bytes"):
            peak = "peak_"+metric
            check(snapshot[metric]<=snapshot[peak]<=after[peak],"invalid process watermark")
    exact(event["peak_mlx_bytes"],after["peak_mlx_bytes"],"allocator peak mismatch")
    decoders = w["decoders"]
    check(type(decoders) is list and len(decoders)==2 and all(
          type(d) is dict and "veto" in d for d in decoders),"missing decoder proof")
    logs = [d.pop("veto") for d in decoders]
    exact(decoders,[W["decoder"](event[name],"one") for name in ("agent_a","agent_b")],
          "wrong native continuation counts")
    V["timing"](event,decoders,logs,"recheck")


def unpublished(p,event,status):
    """Check a real four-ID interruption, A's exact resume and B's reused public prefix."""
    keys(event,I["FIELDS"])
    n = p["n"]
    cap,width = (6144,2048) if n==8192 else (30660,2044)
    refs = p["controls"]
    exact([event[k] for k in ("schema","n","width","owner_denied","mode","value","trigger",
                               "route","disposition","due_ns")],
          [1,n,width,True,"decode",8,"token","agent_a",status,None],"wrong failure path")
    a,b,c = (event[k] for k in ("agent_a","agent_b","chat"))
    # A and B retain exactly the same KV as an isolated A+B run with the
    # chat still outstanding. Only the interrupted chat charges paused A.
    final = {str(i):I["check_job"](job,i,refs[i],n,cap,"after_b") for i,job in enumerate((a,b))}
    exact(event["final"],final,"missing agent or unexpected private publication")
    I["check_agent"](b,n,cap,width,None)
    keys(c,I["JOB"])
    _,admission = I["ledger"](n,cap,"agent_a",2)
    times,calls = c["token_times_ns"],c["callback_times_ns"]
    check(len(times)==len(calls)==4,"unsettled delivery")
    expected = dict(slot=2,limit=64,prompt_sha256=refs[2]["prompt_sha256"],ids=refs[2]["ids"][:4],
        status=status,gate_ns=None,active_tokens=None,allocated_bytes=None,reused=None,cache_sha256=None,
        first_ns=times[0],last_ns=times[3],first_callback_ns=calls[0],enqueued_ns=event["submit_ns"],
        received_ns=event["received_ns"],end_ns=event["outcome_ns"],admission=admission)
    exact({k:c[k] for k in expected},expected,"extra callbacks, changed partial answer or publication")
    timeline(*times,strict=True)
    timeline(*calls,strict=True)
    timeline(c["enqueued_ns"],c["received_ns"],c["begin_ns"],
             *(t for pair in zip(times,calls,strict=True) for t in pair),c["end_ns"],c["return_ns"])
    timeline(calls[0],c["visible_ns"],calls[-1])
    exact(a["opened_ns"],event["opened_ns"],"changed admission")
    timeline(event["clock_ns"],a["enqueued_ns"],b["enqueued_ns"],a["received_ns"],a["opened_ns"],
             a["callback_times_ns"][7],event["signal_ns"],event["submit_ns"],event["received_ns"],
             event["reply_ns"],event["end_ns"],event["audited_ns"])
    timeline(event["signal_ns"],a["token_times_ns"][8])
    timeline(a["return_ns"],b["received_ns"],b["return_ns"],event["end_ns"])
    polls = a["polls"]
    shape = [(min(start+width,n-1),layer) for start in range(0,n-1,width) for layer in range(1,40)]
    shape.extend([(n,40),(n,0)])
    check(len(polls)==len(shape),"missing layer poll")
    for poll,pair in zip(polls,shape,strict=True):
        keys(poll,"rows layer at_ns")
        exact([poll["rows"],poll["layer"]],list(pair),"changed prefill geometry")
    timeline(a["begin_ns"],a["opened_ns"],*(poll["at_ns"] for poll in polls[:-1]),a["first_ns"],strict=True)
    k = a["requested_ordinal"]
    check(type(k) is int and 8<=k<len(a["ids"]),"missed native interruption")
    exact([a["drained_ordinal"],polls[-1]["at_ns"]],[k,c["begin_ns"]],"wrong claim")
    timeline(a["callback_times_ns"][k-2],c["received_ns"],a["requested_ns"])
    timeline(a["callback_times_ns"][k-1],a["requested_ns"],a["drained_ns"],c["begin_ns"],
             c["return_ns"],a["resume_ns"],a["native_resume_ns"],a["token_times_ns"][k],
             a["callback_times_ns"][-1],a["native_end_ns"],a["gate_ns"])


class Device:
    name = "sender-device"
    repo = "project-sender-device"
    profiles = ("contract",)
    revision = "3e5e94c5d85d592a03525638dedffca9dcb43831"
    source = "348c97fe2972419aa1ad33ed8cd2d78eee13301ddcaaf281cbf0ea26148d9dea"
    marker = Veto.marker
    purpose = ("Require both original natural agent streams and active states after a private "
               "send at ID 8. Served, cancelled and consumer failure are distinct outcomes. "
               "Four partial IDs earn no successful chat or performance credit.")

    @staticmethod
    def files():
        return dict(veto=Veto.files(),policy=L["digest"](L["read"](HERE,"device.py")))

    @staticmethod
    def schedule(n,profile):
        check(n in (8192,32704) and profile=="contract","unknown sender trial")
        return [["interactive",f"sender-{n}-{s}","decode","8"] for s in CASES],list(CASES)

    @staticmethod
    def options(arm):
        check(arm in CASES,"unknown fault")
        return dict(Veto.options("recheck"),OS_PROJECT_SENDER_DEVICE=arm)

    @staticmethod
    def verify(ctx,p,event,marker,command,arm,ack):
        e = dict(event)
        check(arm in CASES and "sender" in e and command==Device.schedule(p["n"],"contract")[0][CASES.index(arm)]
              and e["run"]==command[1],"unregistered sender result")
        proof(e,arm)
        served = arm=="served"
        if served:
            row = Veto.verify(ctx,p,e,marker,command,"recheck",ack)
            check(row["on_time_service"] and row["ticket_correct"],"control missed private interruption")
        else:
            unpublished(p,e,arm)
            failed_warm(e,marker,p["controls"][2],ack)
        a,b,c = (e[k] for k in ("agent_a","agent_b","chat"))
        return dict(command=command,mode="decode",case=arm,route=e["route"],native_resumed=True,
            intended_ns=c["visible_ns"]-e["signal_ns"],queue_ns=c["begin_ns"]-e["submit_ns"],
            agent_predictions=len(a["ids"])+len(b["ids"]),chat_deliveries=len(c["ids"]),
            chat_served=served,committed_slots=sorted(e["final"]),peak_mlx_bytes=e["peak_mlx_bytes"])

    @staticmethod
    def outcome(rows,p):
        commands,arms = Device.schedule(p["n"],p["profile"])
        check(0<len(rows)<=3 and [r["command"] for r in rows]==commands[:len(rows)] and
              [r["arm"] for r in rows]==[r["case"] for r in rows]==arms[:len(rows)],"wrong trial order")
        ready = all(not r["swapouts"] and not r["missed_polls"] and r["sampled_below_12_gib"] for r in rows)
        return dict(n=p["n"],complete=len(rows)==3,contract_verified=ready and len(rows)==3,
                    release_qualified=False,timing_eligible=False,matched_agent_states=len(rows)*2,
                    matched_agent_ids=sum(r["agent_predictions"] for r in rows),
                    known_32k_a_errors=len(rows) if p["n"]==32704 else 0,
                    served_chats=sum(r["chat_served"] for r in rows),
                    cancelled_chats=sum(r["case"]=="cancelled" for r in rows),
                    failed_chats=sum(r["case"]=="failed" for r in rows),
                    partial_chat_ids=sum(r["chat_deliveries"] for r in rows if not r["chat_served"]),
                    sampled_peak_bytes=max(r["sampled_peak_bytes"] for r in rows))


if __name__=="__main__":
    L["cli"](Device)
