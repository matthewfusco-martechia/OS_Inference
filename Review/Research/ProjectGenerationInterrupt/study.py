"""Immediate independent sender. Retain the full warmed and native cursor checks."""
from copy import deepcopy
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"stage.py"))
V = S["V"]
L, Veto, Warm, check, digest, read = (V[k] for k in ("L","Veto","Warm","check","digest","read"))
ARMS = ("old","cut")
PARENT = {"old":"old","cut":"recheck"}
N = 32704


def witness(event, data, arm):
    """Consume only the new per-attempt fields, on a copy of the actual receipt."""
    check(arm in ARMS and data["arm"] == arm and type(data["decoders"]) is list,
          "unrecognized interrupt receipt")
    data["arm"] = PARENT[arm]
    count = published = 0
    drop = delay = None
    for dec in data["decoders"]:
        name = ("agent_a", "agent_b")[dec["slot"]]
        for entry in dec["veto"]["steps"]:
            cut = entry.pop("layers")
            stored = entry.pop("published")
            lost = "discarded_ns" in entry
            check(type(cut) is int and cut in (8,40) and stored is (not lost),
                  "dispatch or parameter publication")
            published += int(stored)
            eligible = arm=="cut" and dec["depth"]==1 and not entry["resumed"] and entry["step"]>0
            check(eligible == ("layer8_ns" in entry), "wrong interrupt window")
            if eligible:
                t = entry.pop("layer8_ns")
                count += 1
                check(type(t) is int and entry["attempt_ns"] < t <= entry["encoded_ns"] and
                      (t==entry["encoded_ns"]) == (cut==8), "invalid early gate clock")
                if event["route"]==name and cut==40:
                    check(event["received_ns"]>=t, "walked past an occupied inbox")
            if cut==8:
                check(eligible and lost and drop is None and event["route"]==name,
                      "invalid early return")
                drop = 8
                delay = t-entry["attempt_ns"]
            elif lost:
                check(drop is None and arm=="cut", "repeated or unauthorised return")
                drop = 40
    return dict(layer8_checks=count,discarded_after_layers=drop,
                published_slots=published,cut_encode_ns=delay)


def compare(rows, eligible):
    # Reuse every original precommit comparison, including absolute idle peaks.
    prior = V["compare"]([dict(r,arm=PARENT[r["arm"]]) for r in rows], eligible)
    prior["by_arm"]["cut"] = prior["by_arm"].pop("recheck")
    old, new = ([r for r in rows if r["arm"]==a and r["mode"]=="decode"] for a in ARMS)
    wins = [i for i,(a,b) in enumerate(zip(old,new,strict=True)) if
            b["discarded_after_layers"]==8 and b["arrival_in_encoding"] and
            b["detected_ordinal"]==b["value"] and a["detected_ordinal"] is not None and
            a["detected_ordinal"]>a["value"] and
            all(a[k]>b[k] for k in ("queue_ns","submit_ns","intended_ns"))]
    progress = all(10*b[k] <= 11*a[k] for a,b in zip(old,new,strict=True)
                   for k in ("finish_ns","background_ns"))
    worst = max(b["queue_ns"] for b in new)
    prior.update(early_win_blocks=wins,progress_guard=progress,worst_cut_queue_ms=worst/1e6,
                 advance=prior["advance"] and progress and worst<=20_000_000 and len(wins)>=3 and
                 {new[i]["value"] for i in wins}=={8,16} and {i<2 for i in wins}=={False,True})
    return prior


class Interrupt:
    name = "generation-interrupt"
    repo = "requires-explicit-interrupt-stage"
    profiles = ("screen",)
    source = S["SOURCE"]
    revision = S["REVISION"]
    marker = b"PROJECT_GENERATION_INTERRUPT "
    purpose = ("32K depth-one callback screen. Old vs layer-8 interrupt with final precommit fallback. "
               "20 ms max cut queue, 3/4 witnessed wins across both positions and orders, "
               "20 ms mean scheduled saving, 110% per-pair completion and no absolute peak rise. "
               "No ranking against precommit alone. No tail or release qualification.")

    @staticmethod
    def files():
        return dict(parent=Veto.files(),inventory=digest(S["HELPER"].read_bytes()),
                    stage=digest(read(HERE,"stage.py")),policy=digest(read(HERE,"study.py")))

    @staticmethod
    def options(arm):
        check(arm in ARMS, "wrong arm")
        return dict(Warm.options("one"), OS_PROJECT_GENERATION_INTERRUPT=arm)

    @staticmethod
    def schedule(n, profile):
        check(n==N and profile=="screen", "only the 32K screen")
        jobs, arms = Veto.schedule(n,profile)
        return ([[s,label.replace("veto-","interrupt-"),mode,k] for s,label,mode,k in jobs],
                [ARMS[V["ARMS"].index(a)] for a in arms])

    @staticmethod
    def verify(ctx, p, event, marker, command, arm, ack):
        check(p["n"]==event["n"]==N, "unsupported length")
        data = deepcopy(marker)
        extra = witness(event,data,arm)
        row = Veto.verify(ctx,p,event,data,command,PARENT[arm],ack)
        check(row["committed"]==extra["published_slots"] and
              row["discarded"]==int(extra["discarded_after_layers"] is not None),
              "inconsistent parameter or discard count")
        return dict(row,**extra)

    @staticmethod
    def outcome(rows,p):
        n,profile = p["n"],p["profile"]
        jobs,arms = Interrupt.schedule(n,profile)
        check(0<len(rows)<=len(jobs) and [r["command"] for r in rows]==jobs[:len(rows)] and
              [r["arm"] for r in rows]==arms[:len(rows)] and
              all((r["mode"],r["value"])==(r["command"][2],int(r["command"][3])) for r in rows),
              "mismatched observation")
        out = L["summary_common"](rows,n,profile)
        out.update(complete=len(rows)==len(jobs),paired_p95_established=False,
                   cancellation_exercised=False,advance=False)
        if out["complete"]:
            out.update(compare(rows,out["eligible"]))
        return out


if __name__=="__main__":
    L["cli"](Interrupt)
