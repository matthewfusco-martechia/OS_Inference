"""Conservative summaries for the second cycle. All inputs must be fully replayed first."""
from collections import defaultdict
from math import exp, log
from statistics import mean, median


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def saved(original, new):
    check(original > 0 and new > 0, "nonpositive duration")
    return 100*(1-new/original)


def ac(controls):
    """Preserve all four pairs and both orders. With only two documents this is descriptive."""
    result = {}
    check(set(controls["lengths"])=={"8192","32704"} and controls["timed_predictions"]==1024 and
          controls["cache_audits"]==4 and controls["max_gpu_start_pct"]<=15, "control coverage")
    for length,row in controls["lengths"].items():
        source = row["per_document_s"]
        old,new = source["original"],source["current"]
        names = {f"{task}-{length}-{i}" for task in ("dictionary","logbook") for i in (1,2)}
        check(set(old)==set(new)==names,"document pairing")
        check(all(len(k)==len(names) for k in (old,new)), "pair count")
        labels = sorted(names)
        pairs = {k:saved(old[k],new[k]) for k in labels}
        mean_old, mean_new = mean(old.values()), mean(new.values())
        overall = saved(mean_old,mean_new)
        check(abs(row["saved_pct"]-overall) < 1e-8 and mean_old==row["mean_s"]["original"] and
              mean_new==row["mean_s"]["current"], "mean drift")
        leave_one = {k:saved(mean(old[j] for j in labels if j!=k),mean(new[j] for j in labels if j!=k))
                     for k in labels}
        targets = {}
        for p in (30,60):
            target = mean_old*(1-p/100)
            check(abs(target-row[f"target{p}_s"])<1e-8, "target mismatch")
            targets[str(p)] = dict(target_s=target, reached_on_mean=overall>=p,
                each_pair_meets=min(pairs.values())>=p, further_reduction_pct=max(0,saved(mean_new,target)),
                times_current=mean_new/target)
        result[length] = dict(mean_original_s=mean_old,mean_current_s=mean_new,ratio_of_means_saved_pct=overall,
              pair_savings_pct=pairs,median_pair_saved_pct=median(pairs.values()),
              geometric_pair_saved_pct=100*(1-exp(mean(log(new[j]/old[j]) for j in labels))),
              leave_one_pair_out_range_pct=[min(leave_one.values()),max(leave_one.values())],
              peak_gib=row["peak_gib"],correct_fields=row["correct_fields_per_panel"],
              total_fields_per_panel=16,targets=targets)
    return result


def compare_modes(rows,n):
    """Look at both direct switch effects and the joint outcome against the same queue."""
    check(set(rows)=={"00","10","01","11"}, "missing switch setting")
    base,share,chat,both = [rows[k] for k in ("00","10","01","11")]
    signatures = {(r["b"],r["chat"],r["trigger"]) for r in rows.values()}
    check(len(signatures)==1 and all(r["loaded"] and not r["contract"] and not r["forced"]
          for r in rows.values()),"different questions or policies")
    check(all(k==r["switches"] for k,r in rows.items()),"wrong cell label")
    check(all(r["count"]==3 and r["emitted"]==base["emitted"] and r["exact"]==base["exact"]
          for r in rows.values()),"unmatched tasks")
    compatible = base["b"]=="agent_b"
    shared = (6144 if n==8192 else 30660) if compatible else 0
    check(base["processed"]==chat["processed"] and share["processed"]==both["processed"] and
          base["processed"]-both["processed"]==shared,"incorrect reused count")
    for k,r in rows.items():
        check(bool(r["deferred"])==(n==32704 and not (k[0]=="1" and compatible)),"deferral drift")
    check(all(r["ticket_ok"] and r["ticket_ns"] for r in rows.values()), "private ticket failure")
    complete = all(r["sampled_below_12_gib"] and not r["missed_polls"] and
                   not r["swapouts"] and r["all_visible"] for r in rows.values())
    def metric(r):
        return dict(visible_chat_ms=r["ticket_ns"]/1e6, last_output_s=r["finish_ns"]/1e9,
                    background_done_s=r["agents_end_ns"]/1e9, all_returned_s=r["done_ns"]/1e9,
                    process_s=r["elapsed_s"], retained_cache_mib=r["retained"]/2**20,
                    peak_sampled_gib=r["sampled_peak_bytes"]/2**30,
                    accurate_requests_per_min=r["exact"]*60e9/r["finish_ns"],
                    deferred=r["deferred"])
    measures = {k:metric(r) for k,r in rows.items()}
    return dict(observations_complete=complete,mode=measures,
        exact_out_of_three=base["exact"],authorized_reuse=shared,
        same_retained_slots=base["deferred"]==both["deferred"],
        retained_cache_saving_mib=((base["retained"]-both["retained"])/2**20
                                  if base["deferred"]==both["deferred"] else None),
        shared_alone_completion_saved_pct=saved(base["finish_ns"],share["finish_ns"]),
        joint_completion_saved_pct=saved(base["finish_ns"],both["finish_ns"]),
        joint_process_saved_pct=saved(base["elapsed_s"],both["elapsed_s"]),
        joint_chat_saved_pct=saved(base["ticket_ns"],both["ticket_ns"]),
        chat_change_with_sharing_ms=(both["ticket_ns"]-chat["ticket_ns"])/1e6,
        priority_background_cost_with_sharing_s=(both["agents_end_ns"]-share["agents_end_ns"])/1e9,
        priority_background_cost_without_sharing_s=(chat["agents_end_ns"]-base["agents_end_ns"])/1e9,
        worst_background_s=max(x["background_done_s"] for x in measures.values()),
        completion_guard=both["finish_ns"]<=1.10*share["finish_ns"],
        priority_reduces_wait=both["ticket_ns"]<share["ticket_ns"] and chat["ticket_ns"]<base["ticket_ns"])


def combinations(report):
    check(report["complete"] and report["n"] in (8192,32704) and
          report["profile"] in ("smoke","screen"),"incomplete or different workload")
    cells = defaultdict(dict)
    for x in report["runs"]:
        if not x["loaded"] or x["contract"] or x["forced"]:
            continue
        key = (x["b"],x["chat"],x["trigger"])
        check(x["switches"] not in cells[key], "duplicate observation")
        cells[key][x["switches"]] = x
    if report["profile"]=="smoke":
        single = cells.pop(("agent_b","chat_short","decode-8"))
        check(len(cells)==1 and set(single)=={"11"}, "smoke inventory")
    else:
        check(len(cells)==8,"screen inventory")
    comparisons = {".".join(k):compare_modes(v,report["n"]) for k,v in cells.items()}
    return dict(length=report["n"],workload=report["profile"],p95_established=False,cells=comparisons,
                observations_complete=report["summary"]["observations_complete"],
                matches=dict(predictions=report["matched_predictions"],active_caches=report["matched_active_caches"]),
                slowest_background_s=report["summary"]["slowest_background_s"],
                eligibility_for_matched_arrivals=report["summary"]["observations_complete"] and
                    all(c["completion_guard"] and c["priority_reduces_wait"] for c in comparisons.values()))
