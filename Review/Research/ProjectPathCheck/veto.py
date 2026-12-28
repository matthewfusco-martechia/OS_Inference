"""Same-binary depth-one precommit check. Retain the warm receipt and sender audit."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy
from statistics import mean


HERE = Path(__file__).resolve().parent
WARM = "720bd11690ce4979f7721440aec679bb0cb933f3916a2767bd413036504fb255"
DRIVER = "8faf3413f1c24b88fafc4662a537143a577f87979b912149299d0b0b29149649"
for file,pin in ((HERE/"warm.py",WARM),(HERE/"sender_study.py",DRIVER)):
    if file.resolve()!=file or sha256(file.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed warmed sender dependency")
W = runpy.run_path(str(HERE/"warm.py"))
L, Warm = W["L"], W["Warm"]
check, encode, read, digest = (L[k] for k in ("check","encode","read","digest"))
ARMS = ("old","recheck")
ORDINALS = (8,16,16,8)
PEAKS = ("sampled_peak_bytes","peak_mlx_bytes","lifetime_rss_bytes","lifetime_footprint_bytes")


def validate_steps(event, decoder, log, arm):
    """Derive the expected feedback cursor for every encode, including a speculative EOS."""
    check(type(log) is dict and set(log)=={"attempted","discarded","committed","steps"},
          "missing command proof")
    slot = decoder["slot"]
    name = ("agent_a","agent_b")[slot]
    job = event[name]
    times, callbacks = job["token_times_ns"],job["callback_times_ns"]
    k, request = job["drained_ordinal"],job["requested_ordinal"]
    recorded = log["steps"]
    lost = log["discarded"]
    commits = decoder["initial"]["submitted"]+decoder["resumed"]["submitted"]
    check(type(recorded) is list and type(lost) is int and lost in (0,1) and
          len(recorded)==commits+lost<=job["limit"] and
          encode([log["attempted"],log["committed"]])==encode([len(recorded),commits]),
          "unaccounted command")
    if lost:
        check(event["route"]==name and request==k and job["native_resume_ns"] is not None and
              arm=="recheck" and decoder["depth"]==1, "discard without an authorized resume")
    previous, index = 0,0
    discard = None
    for resumed in (False,True):
        part = decoder["resumed" if resumed else "initial"]
        depth = 2 if resumed else decoder["depth"]
        base = k if resumed else 1
        for step in range(part["submitted"]+(0 if resumed else lost)):
            entry = recorded[index]
            index += 1
            dropped = not resumed and step==part["submitted"]
            end_key = "discarded_ns" if dropped else "committed_ns"
            fields = ["ordinal","step","resumed","rechecked"]
            recheck = not resumed and depth==1 and arm=="recheck"
            check(type(entry) is dict and set(entry)==set(fields+["attempt_ns","encoded_ns",end_key])
                  and encode([entry[f] for f in fields])==encode([base+step,step,resumed,recheck]),
                  "changed command order, phase or disposition")
            start,encoded,end = (entry[f] for f in ("attempt_ns","encoded_ns",end_key))
            # Depth two submits the first two commands together. Every
            # subsequent submission follows exactly one additional delivery.
            delivered = base + max(0,step+1-depth)
            check(delivered<=len(callbacks) and all(type(t) is int and t>0 for t in (start,encoded,end))
                  and max(callbacks[delivered-1],previous)<=start<encoded<=end,
                  "impossible command timeline")
            previous = end
            if resumed:
                check(job["native_resume_ns"] is not None and start>=job["native_resume_ns"],
                      "resumed before the foreground returned")
            if dropped:
                check(recheck and delivered==k and encoded<=job["requested_ns"]<=end<=job["drained_ns"],
                      "decision outside the unique late check")
                discard = entry
            else:
                check(delivered<len(times) and end<=times[delivered], "published before submit returned")
                if recheck and event["route"]==name:
                    # A successful, unique live ticket already received at
                    # endEncoding could not have been missed by the later hint.
                    check(event["received_ns"]>=encoded, "committed across a pending receipt")
    check(index==len(recorded) and bool(discard)==bool(lost), "extra commands")
    return discard


def timing(event, decoders, logs, arm):
    discarded = []
    for decoder,log in zip(decoders,logs,strict=True):
        drop = validate_steps(event,decoder,log,arm)
        if drop:
            discarded.append(drop)
    check(len(discarded)<=1, "reused ticket")
    counts = {key:sum(log[key] for log in logs) for key in ("attempted","committed","discarded")}
    result = dict(counts,arrival_in_encoding=False,detected_ordinal=None,
                  receipt_to_detection_ns=None,detection_to_drain_ns=None,drain_to_claim_ns=None,
                  discard_cost_ns=None,private_ns=event["chat"]["visible_ns"]-event["chat"]["begin_ns"])
    if event["route"] in ("agent_a","agent_b"):
        job = event[event["route"]]
        detected = job["requested_ns"]
        if detected is not None:
            result.update(detected_ordinal=job["requested_ordinal"],
                receipt_to_detection_ns=detected-event["received_ns"],
                detection_to_drain_ns=job["drained_ns"]-detected,
                drain_to_claim_ns=event["chat"]["begin_ns"]-job["drained_ns"])
            check(min(result[f] for f in ("receipt_to_detection_ns","detection_to_drain_ns",
                                         "drain_to_claim_ns"))>=0, "invalid drain accounting")
    if discarded:
        entry, = discarded
        result.update(discard_cost_ns=entry["discarded_ns"]-entry["attempt_ns"],
            arrival_in_encoding=(event["route"]=="agent_a" and entry["ordinal"]==event["value"] and
                                 entry["attempt_ns"]<=event["received_ns"]<=entry["encoded_ns"]))
    return result


def compare(rows, eligible):
    grouped = {(arm,mode):[r for r in rows if (r["arm"],r["mode"])==(arm,mode)]
               for arm in ARMS for mode in ("alone","decode")}
    check(all(len(g)==4 for g in grouped.values()),"missing matched block")
    reports = {}
    for (arm,mode),group in grouped.items():
        fields = ("submit_ns","intended_ns","queue_ns","private_ns","finish_ns",
                  "receipt_to_detection_ns","detection_to_drain_ns","drain_to_claim_ns")
        reports.setdefault(arm,{})[mode] = dict(
            means_ms={k[:-3]:mean(r[k] for r in group)/1e6 for k in fields
                      if all(r[k] is not None for r in group)},
            peaks={k:max(r[k] for r in group) for k in PEAKS},
            attempted=sum(r["attempted"] for r in group),discarded=sum(r["discarded"] for r in group),
            committed=sum(r["committed"] for r in group))
    regressions = [[mode,key] for mode in ("alone","decode") for key in PEAKS
                   if reports["recheck"][mode]["peaks"][key] > reports["old"][mode]["peaks"][key]]
    old,new = (grouped[arm,"decode"] for arm in ARMS)
    wins, savings = [],[]
    for a,b in zip(old,new,strict=True):
        savings.append(a["intended_ns"]-b["intended_ns"])
        if (b["arrival_in_encoding"] and a["detected_ordinal"] is not None and
            a["detected_ordinal"]>b["value"] and
            all(a[k]>b[k] for k in ("queue_ns","submit_ns","intended_ns"))):
            wins.append(b["value"])
    in_stage = all(row["on_time_service"] for row in old+new)
    finish_ok = 10*sum(r["finish_ns"] for r in new)<=11*sum(r["finish_ns"] for r in old)
    passed = (eligible and in_stage and len(wins)>=3 and set(wins)=={8,16} and
              sum(savings)>=20_000_000*len(savings) and finish_ok and not regressions)
    return dict(by_arm=reports,winning_ordinals=wins,mean_scheduled_saved_ms=mean(savings)/1e6,
                scheduled_saved_ms=[s/1e6 for s in savings],memory_regressions=regressions,
                all_in_stage=in_stage,completion_guard=finish_ok,advance=passed)


class Veto:
    name = "veto"
    repo = "project-before-commit"
    profiles = ("screen",)
    revision = "a61274113d180e1e5567b6edd9ad4be4ddcefcc8"
    source = "0d5d6f2355884f63a13aa3f326a31e6dc7af2ac7ff0477a4e30b4baa3891c440"
    marker = b"PROJECT_VETO "
    purpose = ("One additional precommit hint with an empty depth-one ring. Four paired idle and "
               "loaded blocks, ordinals 8/16, at least three proven queue and visible wins covering "
               "both ordinals and 20 ms mean scheduled saving. No peak increase. No p95 inference.")

    @staticmethod
    def files():
        return dict(warm=Warm.files(),driver=DRIVER,policy=digest(read(HERE,"veto.py")))

    @staticmethod
    def options(arm):
        check(arm in ARMS,"unknown precommit arm")
        return dict(Warm.options("one"),OS_PROJECT_VETO=arm)

    @staticmethod
    def schedule(n, profile):
        check(n in (8192,32704) and profile=="screen","unknown veto study")
        jobs, arms = [], []
        for i,k in enumerate(ORDINALS):
            modes = (("alone",0),("decode",k))
            for mode,value in (modes if i in (0,2) else modes[::-1]):
                for arm in (ARMS if i in (0,1) else ARMS[::-1]):
                    jobs.append(["interactive",f"veto-{n}-{len(jobs):02}",mode,str(value)])
                    arms.append(arm)
        return jobs,arms

    @staticmethod
    def verify(ctx, p, event, marker, command, arm, ack):
        warm = deepcopy(marker)
        check(arm in ARMS and type(warm) is dict and warm.pop("arm",None)==arm and
              type(warm.get("decoders")) is list and all(type(d) is dict and "veto" in d
                                                        for d in warm["decoders"]), "bad veto receipt")
        logs = [d.pop("veto") for d in warm["decoders"]]
        row = Warm.verify(ctx,p,event,warm,command,"one",ack)
        audit = timing(event,warm["decoders"],logs,arm)
        check(row["submit_ns"]==row["queue_ns"]+audit["private_ns"], "service gap")
        if row["mode"]=="decode":
            row["on_time_service"] = (row["on_time_service"] and row["phase"]=="decode" and
                                      row["native_resumed"] and audit["detected_ordinal"] is not None)
        return dict(row,**audit)

    @staticmethod
    def outcome(rows, p):
        n, profile = p["n"],p["profile"]
        jobs, arms = Veto.schedule(n,profile)
        check(0<len(rows)<=len(jobs) and [r["command"] for r in rows]==jobs[:len(rows)] and
              [r["arm"] for r in rows]==arms[:len(rows)] and
              all(r["mode"]==r["command"][2] and r["value"]==int(r["command"][3]) for r in rows),
              "unmatched trigger or arm")
        out = L["summary_common"](rows,n,profile)
        out.update(complete=len(rows)==len(jobs),paired_p95_established=False,advance=False)
        if out["complete"]:
            out.update(compare(rows,out["eligible"]))
        return out


if __name__=="__main__":
    L["cli"](Veto)
