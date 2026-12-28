"""Paired private whole-prompt evaluation. Keep the existing sender, warm replay and sampler."""
from hashlib import sha256
from pathlib import Path
import runpy
from statistics import mean


HERE = Path(__file__).resolve().parent
WARM = "720bd11690ce4979f7721440aec679bb0cb933f3916a2767bd413036504fb255"
SENDER = "8faf3413f1c24b88fafc4662a537143a577f87979b912149299d0b0b29149649"
for path, pin in ((HERE/"warm.py", WARM), (HERE/"sender_study.py", SENDER)):
    if path.resolve() != path or sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("changed study dependency")
W = runpy.run_path(str(HERE/"warm.py"))
L, Warm = W["L"], W["Warm"]
check, read, digest = (L[k] for k in ("check","read","digest"))
ARMS = ("conventional","coalesced")
DEADLINES = (250,1250,1250,250)
MEMORY = ("sampled_peak_bytes","peak_mlx_bytes","lifetime_rss_bytes","lifetime_footprint_bytes")
FIELDS = set(("slot forward_rows pitch eval_counts admitted_ns tail_ns prepared_ns graph_ns "
              "eval_start_ns eval_end_ns item_ns buffers_ns native_ns drained_ns "
              "mlx_before_bytes mlx_after_bytes").split())


def stages(event, s, arm):
    """Attribute time from the inbox claim to first visible output, in host clocks."""
    check(type(s) is dict and set(s)==FIELDS and arm in ARMS, "invalid private service record")
    c = event["chat"]
    expected = [1,240] if arm=="conventional" else [241]
    geometry = [s[k] for k in ("slot","forward_rows","pitch","eval_counts")]
    check(L["encode"](geometry)==L["encode"]([2,128 if event["n"]==8192 else 160,512,expected]),
          "changed input or evaluation schedule")
    starts, ends = s["eval_start_ns"], s["eval_end_ns"]
    check(type(starts) is list and type(ends) is list and len(starts)==len(ends)==len(expected),
          "missing evaluation")
    chronology = [c["begin_ns"],s["admitted_ns"],s["tail_ns"],s["prepared_ns"],s["graph_ns"],
                  starts[0],ends[0],s["item_ns"]]
    if arm=="conventional":
        chronology.extend([starts[1],ends[1]])
    chronology.extend([s["buffers_ns"],s["native_ns"],c["first_ns"],c["visible_ns"],
                       c["callback_times_ns"][-1],s["drained_ns"],c["gate_ns"]])
    check(all(type(t) is int and t>0 for t in chronology) and
          all(a<=b for a,b in zip(chronology,chronology[1:])) and
          all(a<b for a,b in zip(starts,ends)), "inconsistent service clocks")
    before, after = s["mlx_before_bytes"], s["mlx_after_bytes"]
    for snapshot in (before,after):
        check(type(snapshot) is list and len(snapshot)==3 and
              all(type(v) is int and v>=0 for v in snapshot) and
              0<snapshot[0]<=snapshot[2]<=event["peak_mlx_bytes"], "impossible service memory")
    check(before[2]<=after[2], "MLX peak decreased")
    waits = [b-a for a,b in zip(starts,ends)]
    elapsed = dict(
        admit=s["admitted_ns"]-c["begin_ns"],
        allocate=s["tail_ns"]-s["admitted_ns"],
        prepare=s["prepared_ns"]-s["tail_ns"],
        graph=s["graph_ns"]-s["prepared_ns"],
        eval=sum(waits), views_and_scalar=s["buffers_ns"]-s["graph_ns"]-sum(waits),
        checkpoint=s["native_ns"]-s["buffers_ns"],
        native_to_id=c["first_ns"]-s["native_ns"],
        id_to_visible=c["visible_ns"]-c["first_ns"])
    duration = c["visible_ns"]-c["begin_ns"]
    check(min(elapsed.values())>=0 and sum(elapsed.values())==duration, "unexplained time")
    return dict(private_ns=duration,private_stages_ns=elapsed,eval_wait_ns=waits,
                first_to_drain_ns=s["drained_ns"]-c["first_ns"],
                mlx_before_bytes=before,mlx_after_bytes=after)


def summarize_group(rows):
    return dict(count=len(rows),means_ms={k.removesuffix("_ns"):mean(r[k] for r in rows)/1e6 for k in
                ("intended_ns","submit_ns","overshoot_ns","queue_ns","private_ns","finish_ns")},
                stages_ms={k:mean(r["private_stages_ns"][k] for r in rows)/1e6
                           for k in rows[0]["private_stages_ns"]},
                max_bytes={k:max(r[k] for r in rows) for k in MEMORY})


def compare(rows, n, ready):
    """Four complete blocks. Integer differences decide each gate before rounding."""
    groups = {(arm,mode):[r for r in rows if r["arm"]==arm and r["mode"]==mode]
              for arm in ARMS for mode in ("alone","deadline")}
    check(all(len(group)==len(DEADLINES) for group in groups.values()), "incomplete block")
    def savings(mode, field):
        a, b = (groups[arm,mode] for arm in ARMS)
        return [x[field]-y[field] for x,y in zip(a,b,strict=True)]
    gains = [load-idle for load,idle in zip(savings("deadline","private_ns"),
                                              savings("alone","private_ns"),strict=True)]
    threshold = 20_000_000 if n==8192 else 0
    passed = sum(gains)>=threshold*len(gains) if threshold else sum(gains)>0
    idle_ok = all(sum(savings("alone",key))>=0 for key in ("private_ns","submit_ns"))
    loaded_ok = all(sum(savings("deadline",key))>=0 for key in ("intended_ns","submit_ns"))
    summaries = {arm:{mode:summarize_group(groups[arm,mode]) for mode in ("alone","deadline")}
                 for arm in ARMS}
    regressions = [[mode,key] for mode in ("alone","deadline") for key in MEMORY
                   if summaries["coalesced"][mode]["max_bytes"][key] >
                   summaries["conventional"][mode]["max_bytes"][key]]
    return dict(by_arm=summaries,block_service_excess_saved_ms=[x/1e6 for x in gains],
                mean_service_excess_saved_ms=mean(gains)/1e6,service_guard=passed,
                idle_guard=idle_ok,loaded_guard=loaded_ok,memory_regressions=regressions,
                advance=ready and passed and idle_ok and loaded_ok and not regressions)


class Service:
    name = "service"
    repo = "project-private-service"
    profiles = ("screen",)
    revision = "f14223154e73c4d9586515cda609b7d44890f64d"
    source = "0294c4338983308acc84a27981c862bd4e736c8511b63f848ffd9a282212a7a7"
    marker = b"PROJECT_SERVICE "
    purpose = ("Same binary and private preload, depth two. Keep the full 128/160-ID input. "
               "Compare explicit evaluations [1,240] and [241]. Require mean private loaded excess "
               "savings >=20 ms at 8192, separately >0 at 32704. No idle, loaded wait or peak regressions.")

    @staticmethod
    def files():
        return dict(warm=Warm.files(),driver=SENDER,policy=digest(read(HERE,"service.py")))

    @staticmethod
    def options(arm):
        check(arm in ARMS, "unknown private evaluation mode")
        return dict(Warm.options("two"),OS_PROJECT_SERVICE=arm)

    @staticmethod
    def schedule(n, profile):
        check(n in (8192,32704) and profile=="screen", "unknown private service study")
        jobs, arms = [], []
        for i, deadline in enumerate(DEADLINES):
            modes = (("alone",0),("deadline",deadline))
            for mode,value in (modes if i in (0,2) else modes[::-1]):
                for arm in (ARMS if i in (0,1) else ARMS[::-1]):
                    jobs.append(["interactive",f"service-{n}-{len(jobs):02}",mode,str(value)])
                    arms.append(arm)
        return jobs,arms

    @staticmethod
    def verify(ctx, p, event, marker, command, arm, ack):
        check(type(marker) is dict and marker.get("arm")==arm and "service" in marker,
              "missing service receipt")
        warm = dict(marker)
        warm.pop("arm")
        detail = warm.pop("service")
        row = Warm.verify(ctx,p,event,warm,command,"two",ack)
        timing = stages(event,detail,arm)
        check(timing["private_ns"]+row["queue_ns"]==row["submit_ns"], "claim boundary mismatch")
        if row["mode"]!="alone":
            a = event["agent_a"]
            row["on_time_service"] = bool(row["on_time_service"] and row["phase"]=="prefill" and
                                          a["resume_ns"] is not None and a["resume_ns"]<=a["first_ns"])
        return dict(row,**timing)

    @staticmethod
    def outcome(rows, p):
        n, profile = p["n"], p["profile"]
        jobs, arms = Service.schedule(n,profile)
        check(0<len(rows)<=len(jobs) and [r["command"] for r in rows]==jobs[:len(rows)]
              and [r["arm"] for r in rows]==arms[:len(rows)] and all(
              r["mode"]==r["command"][2] and r["value"]==int(r["command"][3]) for r in rows),
              "unmatched mode, order or arrival")
        out = L["summary_common"](rows,n,profile)
        ready = all(r["on_time_service"] for r in rows if r["mode"]!="alone")
        out.update(complete=len(rows)==len(jobs),advance=False,all_in_stage=ready,
                   paired_p95_established=False)
        if out["complete"]:
            out.update(compare(rows,n,ready and out["eligible"]))
        return out


if __name__=="__main__":
    L["cli"](Service)
