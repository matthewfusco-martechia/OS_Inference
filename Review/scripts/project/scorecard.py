"""Build the review tables from a fully verified cycle catalog."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, median
from hashlib import sha256
import math
import runpy

HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE/"cycle_review.py"))
root,read,check,encode = (api[k] for k in ("root","read","check","encode"))
GiB,MiB = 2**30,2**20


def fmt(value,places=3):
    if value is None:
        return "—"
    return f"{value:,.{places}f}"


def pct(value):
    return fmt(value,1)+"%" if value is not None else "—"


def reduction(before,after):
    return 100*(1-after/before) if before is not None and before>0 and after is not None else None


def table(header,rows):
    check(rows,"no rows")
    def line(row):
        check(len(row)==len(header),"table dimensions")
        return "| "+" | ".join(str(x).replace("|",r"\|") for x in row)+" |"
    return "\n".join([line(header),line(["---"]+["---:"]*(len(header)-1)),*map(line,rows)])


def basis(ref):
    out = []
    for n,d in ref["battery_schedule"].items():
        a,b = (d["routes"][k] for k in ("original","current"))
        wait = b["mean_first_id_s"]
        out.append((int(n),fmt(a["mean_first_id_s"]),fmt(wait),pct(b["saved_vs_original_pct"]),
                    fmt(d["thirty_pct_target_s"]),fmt(d["sixty_pct_target_s"]),fmt(wait-d["sixty_pct_target_s"]),
                    fmt(b["peak_gib"]),f'{d["archived_fields_correct"]}/{d["fields"]}'))
    out.sort()
    return table(["Prompt IDs","Original s","Research s","Saved","30% goal s","60% goal s",
                  "Gap to 60% s","Peak GiB","Fields"],out)


def prior_comparison(data):
    rows = []
    for arm, label in (("original","Original OS Inference"),("os","M4 plan on the M5 Pro"),
                       ("mlx","MLX-LM"),("llama","llama.cpp")):
        r = data["totals"][arm]
        rows.append((label,fmt(r["short_s"],2),fmt(r["long_s"],2),r["fastest"],r["legacy"],
                     r["positional"],r["exact"]))
    return ["## Earlier M5 Pro comparison across four configurations",
            f'Offline replay verified {data["predictions"]:,} forced predictions in {data["trial_count"]} '
            f'[archived trials](../m5-backends/backends/verified.json). The eight documents and AC power '
            'differ from the first-read target set. Each configuration ran once per document.',
            table(["Configuration","8K mean s","32K mean s","Fastest / 8","Original / 42",
                   "Positional / 42","Exact / 8"],rows),
            'The original OS Inference led all eight first-ID timings. Its field score moved from below '
            'MLX-LM to above it when [another scorer](../m5-backends/positions.json) counted malformed '
            'whitespace-separated answers in place. The strict and timing results stayed fixed. llama.cpp '
            'recovered the most fields under both rules. No single configuration led on both measures.',
            'OS Inference and MLX-LM shared affine 4-bit weights but used different prompt and cache arithmetic. '
            'llama.cpp used Q4_K_M weights and a q4_0 cache. These are configuration comparisons. '
            'None of these tests used the new project reader.']


def stages():
    rows = []
    for n in (8192,32704):
        v = read(root/f"evidence/tail-{n}/verified.json")
        s = v["command_shares_pct"]
        rows.append((n,fmt(v["clean_s"]),fmt(v["profile_s"]),pct(s["projections"]),pct(s["gateUp"]),
                     pct(s["attention"]),fmt(v["clean_peak_gib"]),v["matched_predictions"]))
    return table(["IDs","Clean s","Profiled s","All projections","Gate and up","Attention","Clean GiB","Matched IDs"],rows)


def matrices():
    rows = []
    for n in (8192,32704):
        folder = root/f"evidence/epilogue-{n}"
        if not folder.exists():
            continue
        v = read(folder/"verified.json")
        c = v["matched_control"]
        arms = v["timed"]
        scores = v["candidate_vs"][c]
        rows.append((n,c,fmt(arms[c]["mean_s"]),fmt(arms["candidate"]["mean_s"]),
                     pct(scores["mean_saved_pct"]),str(scores["wins"])+"/2",fmt(arms["candidate"]["peak_gib"]),
                     "Repeat" if v["eligible_for_repetition"] else "Retire"))
    return table(["IDs","Control","Control s","New s","Saved","Paired wins","Peak GiB","Decision"],rows)


def additional_performance():
    evidence = root/"evidence"
    out = []
    targets = read(evidence/"backend-budget.json")
    rows = []
    for n,q in sorted(targets["lengths"].items(),key=lambda item:int(item[0])):
        calls = [q["targets"][p]["by_stage"]["combined"] for p in ("30","60")]
        def span(values):
            return "–".join(fmt(v,2) for v in sorted(values))
        rows.append([n,fmt(max(q["observed_proxy_tops"].values()),2),
                     *(span(t["required_useful_tops"]) for t in calls),
                     *(span(t["required_speedup"]) for t in calls)])
    out.extend(["### [Combined projection and attention targets](../project-profile/backend-decision.md)",
                table(["IDs","Best weighted synthetic TOP/s","TOP/s for 30%","TOP/s for 60%",
                       "Stage speedup for 30%","Stage speedup for 60%"],rows),
                "The target ranges assign overlapping GPU intervals to either the selected operations "
                "or the remaining work. The model uses AC dictionary timings and earlier battery goals. "
                "TOP/s counts trillions of useful operations per second. A measured latency win needs "
                "fresh controls with the same power conditions."])
    trial = read(evidence/"collective-01/verified.json")
    rows = [(n,fmt(q["weighted_tops"]["helper"],2),fmt(q["weighted_tops"]["collective"],2),
             fmt(q["required_tops"],2),q["fewest_pair_wins"],"Advance" if q["proceed_to_operator_test"] else "Retire")
            for n,q in sorted(trial["lengths"].items(),key=lambda item:int(item[0]))]
    out.extend(["### [Four-group Metal arithmetic](../project-profile/collective.md)",
                table(["IDs","Matched helper TOP/s","Candidate TOP/s","Required TOP/s","Minimum wins of 8","Decision"],rows),
                f'All {trial["checked_words"]:,} FP32 words matched. These {trial["measurements"]} timings used a separate '
                'set of shared input tiles. Compare the two methods within this table. No complete prompt ran with this change.'])
    v = read(evidence/"square-01/verified.json")
    rows = [(n,fmt(q["weighted_tops"]["rect"],3),fmt(q["weighted_tops"]["square"],3),
             fmt(q["minimum_tops"],2),q["fewest_pair_wins"],"Advance" if q["proceed_to_operator_test"] else "Retire")
            for n,q in sorted(v["lengths"].items(),key=lambda item:int(item[0]))]
    out.extend(["### [Change the output shape for one SIMD group](evidence/square-01/verified.json)",
                table(["IDs","Strip TOP/s","Square TOP/s","Required TOP/s","Minimum wins of 8","Decision"],rows),
                f'The [isolated square tile](../../../Research/ProjectSquare/README.md) produced {v["checked_words"]:,} '
                f'correct FP32 words. In {v["measurements"]} measured commands each shape split its pairs evenly. '
                'The rate gate here assumes attention is unchanged and only the projection stage improves. '
                'The two estimates use the same hardware trials and the same relative mix of projections. '
                'These figures exclude weight unpacking. They cannot establish the full model speed.'])
    costs = read(evidence/"ffn-budget.json")
    out.extend(["### [Feed-forward estimates](../project-profile/fragment-handoff.md)",
                table(["IDs","Feed-forward share","Down s","Rate in TOP/s","Saving at hot helper rate in ms"],
                      [(n,pct(q["ffn_command_share_pct"]),fmt(q["down_union_s"]),
                        fmt(q["down_useful_tops"],2),fmt(1000*q["saved_s_if_down_reaches_hot_helper"],1))
                       for n,q in sorted(costs["lengths"].items(),key=lambda item:int(item[0]))]),
                "The estimate covers 39 feed-forward layers over all but the last prompt ID. The rate uses "
                "useful operations and the union of down-projection intervals. The last column assumes "
                "the rate of a helper that reuses a small set of operands."])
    v = read(evidence/"lookahead-01/verified.json")
    a = v["lengths"]["32704"]
    cost = a["sum_median_ms"]
    wins = a["vs_resident"]["lookahead"]
    out.extend(["### [Resident attention lookahead](evidence/lookahead-01/verified.json)",
                f'Across {a["shapes"]} long shapes the sum of median durations rose from '
                f'{fmt(cost["resident"])} to {fmt(cost["lookahead"])} ms, '
                f'a {pct(-wins["saved_pct"])} increase. The candidate won {wins["faster_rounds"]}/{a["rounds"]} '
                'long pairs. Timing includes conversion and synchronization. All 18 shapes and the three short '
                'fallbacks matched. Retire this implementation before whole-document testing.'])
    if (evidence/"panels").exists():
        v = read(evidence/"panels/verified.json")
        rows = [(k,fmt(q["mean_s"]),fmt(q["peak_gib"]),q["matched_predictions"],q["fields_correct"])
                for k,q in v["timed"].items()]
        out.extend(["### [Full 32K attention layout](evidence/panels/verified.json)",
                    table(["Route","Mean s","Peak GiB","Matched IDs","Fields"],rows),
                    "The 18-shape synthetic check preceded two fresh documents with alternating order. "
                    f'The active cache and fallback comparison {"passed" if v["active_cache_and_fallback_match"] else "failed"}. '
                    +f'The candidate reduced the mean by {pct(v["candidate_vs_current"]["saved_pct"])} '
                    f'and won {v["candidate_vs_current"]["faster_on"]}/2 paired documents. '
                    +("Repeat on unseen documents." if v["eligible_for_repetition"] else "Keep the previous route.")])
    if (evidence/"frag-02").exists():
        v = read(evidence/"frag-02/verified.json")
        rows = []
        for n in ("8192","32704"):
            q = v["lengths"][n]
            t = q["weighted_mean_ms"]
            rows.append((n,fmt(t["separate"]),fmt(t["fused"]),fmt(t["fragments"]),
                         f'{q["fused"]["saving"]*100:.3f}%',q["fused"]["shape_wins"],
                         "Repeat" if q["advance"] else "Retire"))
        out.extend(["### [Feed-forward activation layout](evidence/frag-02/verified.json)",
                    table(["IDs","Separate ms","Fused ms","New ms","Saved vs fused","Wins of 6","Screen"],rows),
                    f'{v["trials"]} timings cover a single synthetic feed-forward block. Weighted medians include '
                    'the final partial chunk in each prompt. The 1% threshold applies against fused at both lengths. '
                    'The 8K route also has to beat separate products. '
                    'Whole-request speed needs its own evidence.'])
    if (evidence/"group-01").exists():
        v = read(evidence/"group-01/verified.json")
        rows = [(r["name"],fmt(r["separate"]["median_gpu_us"],2),fmt(r["candidate"]["median_gpu_us"],2),
                 pct(100*r["median_duration_saving"]),r["paired_wins"],"Yes" if r["local_signal"] else "No")
                for r in v["rows"] if r["median_duration_saving"] is not None]
        out.extend(["### [Shared attention read](evidence/group-01/verified.json)",
                    f'{v["registered_cases"]} synthetic cases with {len(rows)} grouped comparisons. '
                    f'{v["counts"]["fallback_dispatches"]} dispatches used the fallback. '
                    'GPU time covers one attention layer. The standalone oracle checks numerical output. '
                    'A throughput test would require model execution and a scheduler.',
                    table(["Case","Separate µs","Shared µs","Saved","Paired wins","Local signal"],rows)])
    rows = []
    for n in (8192,32704):
        path = f"vectors-{n}/verified.json"
        if (evidence/path).exists():
            v = read(evidence/path)
            a, b = v["gpu"], v["host"]
            rows.append((f"[{n}](evidence/{path})",fmt(a["separate_us"],2),fmt(a["grouped_us"],2),
                         pct(100*a["median_duration_saving"]),f'{a["paired_wins"]}/{a["pairs"]}',
                         pct(100*b["median_duration_saving"]),"Yes" if v["local_signal"] else "No"))
    if rows:
        out.extend(["### Captured Qwen3 attention at layer 20",
                    table(["IDs","Separate µs","Shared µs","GPU saved","GPU wins","Host saved","Signal"], rows),
                    "Each row uses four sequential captures, including a slot replacement. At each length, "
                    "256 forced IDs, four cache digests and 20,480 BF16 values matched. The signal requires "
                    "at least 3% lower median GPU time and six paired wins. Timings exclude capture, packing, "
                    "scheduling and the other 39 layers. Only digests and measurements are retained."])
    return out


def payback(first,repeat):
    """Number of returns needed to beat a fresh read through the final first text."""
    if repeat["two_visits_saved_pct"] is None or not repeat["reused"]:
        return "—"
    check(first["same_power"] and repeat["same_power"], "different power for projected returns")
    upfront = first["elapsed_s"] - first["fresh_elapsed_s"]
    first_text = repeat["fresh_launch_visible_s"] - repeat["launch_visible_s"]
    remaining = upfront - first_text
    if remaining < 0:
        return "1"
    if repeat["fresh_elapsed_s"] is None:
        return "—"
    complete = repeat["fresh_elapsed_s"] - repeat["elapsed_s"]
    if complete <= 0:
        return "No gain"
    return str(2+math.floor(remaining / complete))


def visits(group):
    save = group[0]
    rows = []
    for v in group[1:]:
        read_s,visible_s = v["fresh_launch_visible_s"],v["launch_visible_s"]
        before = save["fresh_elapsed_s"]+read_s if read_s is not None else None
        after = save["elapsed_s"]+visible_s if visible_s is not None else None
        both = v.get("two_visits_saved_pct")
        if both is not None:
            check(save["same_power"] and v["same_power"] and math.isclose(both,reduction(before,after),abs_tol=1e-9),
                  "two visits")
        if v["saved_pct"] is not None:
            check(v["same_power"] and math.isclose(v["saved_pct"],reduction(read_s,visible_s),abs_tol=1e-9),
                  "reopen saving")
        reason = v["reason"] if v["reason"] else v["route"]
        rows.append((v["case"],reason,f'{v["reused"]:,}',fmt(v["archive_bytes"]/MiB,1)
                     if v["archive_bytes"] is not None else "—",
                     fmt(read_s),fmt(visible_s),pct(v["saved_pct"]),pct(both),payback(save,v)))
    return rows


def visit_report(groups):
    rows,writing = [],[]
    for name in ("restart","repeat","miss"):
        if name not in groups:
            continue
        grp = groups[name]
        rows.extend((name,*row) for row in visits(grp))
        s = grp[0]
        writing.append((name,fmt(s["archive_bytes"]/MiB,1),fmt(s["fresh_elapsed_s"]),fmt(s["elapsed_s"]),
                        fmt(s["fingerprint_s"]),fmt(s["transfer_s"])))
    if not rows:
        return []
    return ["#### New process with warm files",
            table(["Block","Request","Result","Reused IDs","Read MiB","Fresh s","Return s","Return saved",
                   "Two visits saved","Projected returns"],rows),
            "The first visit runs to process exit. The second visit stops at first visible text. The two-visit "
            "calculation compares a full save plus one return against two fresh visits, with the second fresh "
            "visit also stopped at first text. Each row describes a separate scenario. A dash omits cross-power "
            "or unavailable comparisons. Projected returns count the first return that saves time. The projection "
            "assumes each intervening return runs to completion at the observed cost, without another save, "
            "eviction or further edits. Only the last return stops at visible text.",
            table(["Initial visit","Written MiB","Fresh process s","Save process s","Fingerprint s","Write s"],writing)]


def session_report(comparisons):
    rows = []
    for order,value in comparisons.items():
        for route in ("independent","shared","live"):
            v = value["routes"][route]
            rows.append((order,route,fmt(v["agents_mean_visible_s"]),fmt(v["process_s"]),
                         f'{v["processed"]:,}',fmt(v["retained_kv_bytes"]/MiB,1),fmt(v["peak_bytes"]/GiB)))
    if not rows:
        return []
    return ["#### Two independent questions and a project chat",
            table(["Order","Path","Agent wait s","Process s","Processed IDs","Final KV MiB","Peak GiB"],rows),
            "Agent wait averages the two agents from each request start until visible text. The process includes "
            "the initial read, both questions, the project chat and audits. The live route overwrites one history. "
            "The independent and shared paths retain private branches. Requests run in sequence on one loaded model."]


def arrivals(path):
    v = read(path)
    rows = []
    labels = {"chat-alone":"Alone","chat-fifo":"After both agents","chat-turn":"After agent A",
              "chat-yield":"At a chunk boundary"}
    for label,title in labels.items():
        trials = [r for r in v["trials"] if r["schedule"]==label]
        check(trials,"absent chat route")
        med = lambda k:median(t[k] for t in trials)
        high = lambda k:max(t[k] for t in trials)
        score = sum(t["task_correct"] for t in trials)
        tasks = sum(t["tasks"] for t in trials)
        rows.append((title,len(trials),fmt(med("visible_s")),fmt(high("queue_s")),fmt(med("last_s")),
                     fmt(med("emitted_tps"),2),fmt(med("correct_per_min"),2),f"{score}/{tasks}",fmt(high("peak_gib"))))
    return ["#### A short unrelated chat arrives during the first read",
            table(["Service","Orders","Visible s","Worst queue s","Finish s","Forced IDs/s","Correct/min","Exact","Peak GiB"],rows),
            "The loaded chat is a private, short question arriving 250 ms after both agents. Its timer starts at "
            "arrival. Finish is the last completion relative to the first request. Rates include all tasks in each "
            "order and their audit delays. Center values are medians. The worst queue and peak are maxima. "
            "Fresh control jobs are excluded. These two orders cannot establish p95."]


def classic(name,cross):
    folder = root/"evidence"/name
    d = read(folder/"project.json")
    n, = [n for n,g in d["lengths"].items() if g["complete_requests"]]
    p = d["lengths"][n]
    rows = []
    for k in ("baseline","agent_a","agent_b","chat"):
        q = p["fresh_quality"][k]
        rows.append((k,"Yes" if q["exact"] else "No",sum(q["correct"].values()),len(q["correct"]),
                     q["malformed_runs"],"Yes" if q["correct"]["private"] else "No",
                     "Yes" if cross["private_present"][k] else "No",len(q["foreign_anywhere"])))
    m = p["phase_memory"]
    phases = [(k,fmt(v["sampled_peak_bytes"]/GiB) if v["sampled_peak_bytes"] else "—",v["samples"],
               v["missed_polls"],v["other_missed_polls"]) for k,v in sorted(m.items())]
    reg = read(folder/"registry.json")
    check(p["status"] in ("diagnostic_subset","diagnostic_complete"),"unrecognized project state")
    phase_note = ("Open phases include "+", ".join(p["pending_phases"])+".") if p["pending_phases"] else (
        "All ten project phases ran. The chat interruption study is accounted for separately.")
    out = [f"### [{name}](evidence/{name}/registry.json) · {int(n):,} input IDs",
           f'Local research build `{reg["source_revision"][:7]}`. '+phase_note,
           f'{p["complete_requests"]} completed requests, {p["cancelled"]} cancelled, '
           f'{p["matched_ids"]:,}/{p["expected_ids"]:,} predictions and '
           f'{p["matching_caches"]}/{p["comparisons"]} comparable active cache digests matched. '
           f'The sealed phases recorded {p["samples"]:,} process samples and {p["missed_polls"]} missed polls. '
           'The separate interruption study has its own controls.',
           table(["Fresh case","Exact","Correct","Fields","Malformed runs","Ticket in position","Ticket present","Foreign tickets"],rows),
           "Ticket present checks for that ticket as a six-digit number anywhere in visible text. The positional "
           "score requires it in the requested slot. The foreign-ticket check also examines the forced tail."]
    if "history" in cross:
        h = cross["history"]
        excess = h["default_limit_exceeded_at_recorded_state"]
        out.append(f'Independent replay reconstructed the allowed prefix and private histories for '
                   f'{len(h["measured_phases"])} phases. It checked {len(h["cancellations"])} retries and '
                   f'counted requests refused across project boundaries ({h["scope_rejections"]}). The pilot allowed 6 GiB of KV. '
                   f'Requests over the ordinary 2,560 MiB limit at the recorded states numbered {len(excess)}. '
                   'These are independent estimates at each state. A real deferral changes the next state.')
        if excess:
            out.append(table(["Request","Required KV and reserve MiB"],
                             [(r["run"],fmt(r["required_mib"],1)) for r in excess]))
    out.extend(session_report(p["session_comparisons"]))
    out.extend(visit_report(cross["restart_visits"]))
    if (folder/f"chat-{n}.json").exists():
        out.extend(arrivals(folder/f"chat-{n}.json"))
    if phases:
        out.extend(["#### Process memory by phase",
                    table(["Phase","Peak GiB","Samples","Missed","Other than possible exit"],phases)])
    return out


def accounting(v):
    rows = [(x["action"],x["state"],x["live_slots"],fmt(x["held_bytes"]/MiB,1),
             fmt(x["required_bytes"]/MiB,1),fmt(x["retained_bytes"]/MiB,1),fmt(x["reused"],0))
            for x in v["trials"]]
    return [f'The real reader used its {v["limit_bytes"]/MiB:,.0f} MiB default. The planner includes '
            f'{v["reserve_bytes"]/MiB:,.1f} MiB for chat. {v["deferred"]} requests waited without returning tokens. '
            f'Sampled process peak was {v["process"]["sampled_peak_bytes"]/GiB:.3f} GiB. '
            'The reset and chat release were explicit owner actions. Slot digests were checked after every request.',
            table(["Request","Decision","Live slots","Held MiB","Required MiB","Final MiB","Reused IDs"],rows)]


def reopens(v):
    rows = [(q["writer"],q["case"],q["reused"],fmt(q["fresh_s"]),fmt(q["serial_s"]),fmt(q["parallel_s"]),
             fmt(q["serial_fingerprint_s"]),fmt(q["parallel_fingerprint_s"]),fmt(q["serial_to_parallel_s"]))
            for q in v["pairs"]]
    return ["A serial and a parallel reader open the same authenticated archive within a block. The second "
            "block changes the writer and reverses service order. Times start at process launch with warm files.",
            table(["Writer","Request","Reused IDs","Fresh s","Serial s","Parallel s","Serial hash s",
                   "Parallel hash s","Saved vs serial s"],rows),
            f'Parallel verification won {v["parallel_wins"]}/{len(rows)} comparisons. '
            f'{v["correct_tasks"]}/{len(v["trials"])} responses were exactly correct. '
            'The task count includes repeated, related prompts. '
            + ("This screen qualified for the next controlled experiment."
               if v["eligible_for_next_screen"] else "The combined timing, correctness and memory screen did not pass.")]


def waves(v):
    rows = []
    for x in v["trials"]:
        rows.append((x["slots"],x["mode"],f'{x["completed"]}/{x["tasks"]}',x["correct"],
                     fmt(x["service_s"]),fmt(x["median_visible_s"]),fmt(x["queue_max_s"]),
                     fmt(x["output_ids_per_s"],2),fmt(x["correct_per_minute"],2),fmt(x["retained_bytes"]/MiB,1),
                     fmt(x["sampled_peak_bytes"]/GiB)))
    speed = [(m["slots"],fmt(m["vs_serial"]),fmt(m["vs_independent"]),pct(m["fraction_total_saved"]*100),
              pct(m["fraction_prefix_saved"]*100)) for m in v["comparisons"]]
    return ["All sessions arrive together. One loaded model serves them in order. The serial control releases "
            "its history. The independent route retains each branch. The provisioned arm raises the cache budget "
            "to 4 GiB to finish eight separate sessions. An incomplete count marks a deferred request.",
            table(["Slots","Path","Done","Exact","Finish s","Median visible s","Max queue s","IDs/s",
                   "Correct/min","KV MiB","Peak GiB"],rows),
            table(["Slots","Shared vs serial ×","Shared vs independent ×","Total KV saved","Public copies saved"],speed),
            "Ratios compare equal total work. The eight-way independent control for the ratios is provisioned. "
            "The percentage for public copies counts duplicate shared-prefix storage only. "
            "All rates use forced 64-ID outputs. Each row is one process and cannot support p95."]


def layer_yields(v):
    rows = []
    for k in sorted(v["visible_median_s"]):
        if k=="chat-control":
            continue
        batch = [x for x in v["trials"] if x["route"]==k]
        med = lambda col:median(x[col] for x in batch)
        rows.append((k,fmt(med("visible_s")),fmt(max(x["queue_s"] for x in batch)),fmt(med("last_s")),
                     fmt(med("forced_tps"),2),fmt(med("correct_per_minute"),2),
                     fmt(max(x["peak_bytes"] for x in batch)/GiB)))
    return ["A short chat arrives 250 ms after the two background requests. The layer route can yield "
            "after two layers inside the first prompt chunk. Each timing is the median of two orders.",
            table(["Route","Visible s","Max queue s","Finish s","IDs/s","Correct/min","Peak GiB"],rows)]


def decoder(v):
    rows = []
    for x in v["trials"]:
        route = x["command"][0]
        if route in ("fresh","chat-control"):
            continue
        rows.append((route,x.get("ordinal","—"),fmt(x["visible_s"]),fmt(x["queue_s"]),fmt(x["finish_s"]),
                     fmt(x.get("arrival_to_a_stop_s")),fmt(x.get("a_forced_tail_s")),fmt(x["sampled_peak_bytes"]/GiB)))
    return ["Arrival was set in advance at generated ID 8 or 20. Two serial arms wait until ID 64. "
            "An interrupted answer resumes after private chat. The retry includes one cancelled four-ID request.",
            table(["Method","ID","Chat visible s","Queue s","Finish s","Until A stops s","A forced tail s","Peak GiB"],rows),
            "The first normal stop and the forced tail after it are distinct. The forced tail inflates serial "
            "waiting compared with stopping normally. The test omits real asynchronous arrival detection."]


def staggered(v):
    rows = []
    for k,t in sorted(v["results"].items()):
        rows.append((k,t["n"],fmt(t["median_s"]),fmt(t["p95_s"]),fmt(t["max_queue_s"]),
                     fmt(t["median_finish_s"]),fmt(t["forced_tps"],2),fmt(t["correct_per_minute"],2),
                     f'{t["correct"]}/{t["tasks"]}',fmt(t["peak_bytes"]/GiB),t["unclassified_poll_misses"]))
    d = v["decision"]
    if v["study"]=="screen":
        result = ("Advance "+d["selected"]+" to confirmation." if d["selected"] else
                  "Neither layer variant qualified for confirmation.")
    else:
        spread = [b["p95_ratio_without"] for b in d["sensitivity"]]
        result = (f'Loaded p95 divided by chat-alone p95 was {d["p95_ratio"]:.3f}. '
                  f'Leaving out one block at a time gave ratios from {min(spread):.3f} to {max(spread):.3f}. '
                  f'The 1.10× limit with correctness and memory checks {"passed" if d["p95_gate"] else "failed"}.')
    return ["One short ticket arrives during the first prompt chunk with another agent waiting. The one and two "
            "routes poll after every layer or every two layers. Only 100 complete arrivals qualify for p95.",
            table(["Method","Chats","Median s","p95 s","Max queue s","Median finish s","IDs/s","Correct/min","Exact",
                   "Peak GiB","Other missed polls"],rows),result]


def boundaries(v):
    rows = [(q["command"],q["case"],q["length"],q["reused"],q["processed"],fmt(q["ttft_s"]),
             fmt(q["visible_s"]),fmt(q["spawn_visible_s"]),"Yes" if q["exact"] else "No") for q in v["trials"]]
    return ["The complete synthetic prefix is public within the authorized project. The short suffix has one ID. "
            "Changing chunk width forces a fresh read. Spawn times are available for the first turn only.",
            table(["Command","Case","Input","Reused","Processed","First s","Visible s","Launch s","Exact"],rows),
            f'{len(v["differences"])} parity differences and {len(v["warnings"])} warnings. '
            'The ordinary aligned 16K milestone has a different follow-up.']


def admission_plans():
    workload = read(root/"evidence/length-mix.json")
    p = read(root/"evidence/capacity.json")
    rows = []
    for x in workload["layouts"]:
        lengths = x["lengths"][0]+x["lengths"][1]
        note = "ticket" if x["private"]=="ticket" else "notes + ticket"
        low,high = (fmt(t/MiB,1) for t in x["required_bytes"])
        rows.append([f'{min(lengths):,}–{max(lengths):,}',note,x["same_question"]["eligible"],
                     x["ordered_distinct"]["eligible"],x["pair_admissions"],x["replacements"],
                     f'{low}–{high}'])
    detail = []
    for v in p["rows"]:
        if v["prompt_ids"]=="32704" and (v["old_chat_ids"]=="41" or v["agents"]=="8"):
            detail.append([v["agents"],v["slot_support"],v["old_chat_ids"],v["held_mib"],
                           v["replace_and_reserve_mib"],v["min_hit_once"] if v["min_hit_once"]!="-1" else "defer",
                           v["min_hit_repeat"] if v["min_hit_repeat"]!="-1" else "defer",v["miss_plus_64_mib"]])
    return ["### [Variable questions and the 2.5 GiB KV budget](evidence/length-mix.json)",
            "These are CPU decisions from the [prefix matcher and planner](../../../Research/ProjectLengthMix/README.md). "
            "Two agents share synthetic public files and have different private tickets. They ask one of 16 questions "
            "each. The equal-question column is out of 16. The next three counts are out of 240 ordered pairs with "
            "distinct questions. Admitted means the host can retain the first history while starting the second. "
            "Replace adds a new version of the second answer before freeing its old state. The range is the "
            "KV charge for starting the second request, including a small prior chat and a protected reserve.",
            table(["Prompt IDs","Private text","Equal eligible","Distinct eligible","Admitted","Replace","MiB"],rows),
            "Inputs in the fixed 8K control use width 2,048 over the interval 8,190–8,193. The 32K control uses "
            "width 2,044 from 32,690–32,705. Adding two IDs to either control changes the width. More distant "
            "lengths can return to the same width. Only full matching chunks before the permission boundary "
            "can be shared. The 1,090 C++ and Python comparisons agree. No weights were loaded. These counts "
            "show how sensitive sharing is to wording and do not estimate an app hit rate.",
            "### [Replacing 32K histories](evidence/capacity.json)",
            "The [16 static budget tests](../../../Research/ProjectCapacity/README.md) start with 30,660 public "
            "IDs and 64 outputs per agent. Only one or two agents have live slots in this version. The first "
            "threshold is the minimum retained public match for a single edit. The repeated threshold assumes "
            "all old branches have already been edited. The last column adds 64 IDs and loses the match.",
            table(["Agents","Slots","Chat IDs","Held MiB","Replace + reserve MiB","One edit IDs",
                   "Repeated IDs","+64 MiB"],detail),
            "Four and eight slots are hypothetical. A larger resident chat can change the admission decision. "
            "The table isolates KV storage from weights, Metal workspaces, I/O and other process memory."]


def attention_budget():
    repo = HERE.parents[1]
    d = repo/"Research/ProjectHistoryBudget"
    m = runpy.run_path(str(d/"history.py"))
    v = m["report"](repo)
    api["require"](v,read(d/"report.json"),"history access accounting")
    rows = []
    for n in ("8192","32704"):
        x = v["lengths"][n]
        s = x["measured"]
        rows.append([n,fmt(s["conversion"]["command_union_ns"]*1e-9),
                     fmt(s["attention"]["command_union_ns"]*1e-9),
                     fmt(s["attention"]["command_exclusive_ns"]*1e-9),
                     fmt(x["zero_conversion_prompt_saving_pct"])+"%"])
    return ["### [What preparing attention history costs](../../../Research/ProjectHistoryBudget/README.md)",
            table(["IDs","Conversion s","Attention s","Exclusive attention s","Remove conversion"],rows),
            "These commands cover chunks with earlier history. The last column estimates the most time "
            "removing conversion alone could save. At 32K attention reads expanded values repeatedly. "
            "Sharing one expanded tile between adjacent query blocks could remove repeated device references "
            "but adds scratch traffic and synchronization. The model cannot measure physical bytes transferred. "
            "Require a 10% reduction across the 15 long shapes and exact outputs before a whole-document test."]


def host_targets():
    repo = HERE.parents[1]
    d = repo/"Research/ProjectSelection"
    v = runpy.run_path(str(d/"selection.py"))["report"](repo)
    api["require"](v,read(d/"report.json"),"hardware selection")
    rows = []
    for device in ("Apple M5 Pro","Apple M4"):
        for n in ("8192","32704"):
            t = v["archived_controls"][device][n]
            w = t["waits"]
            rows.append([device[6:],n,t["research_control"],fmt(float(w["saved_pct"]),2)+"%",
                         fmt(float(w["30"]["gap_s"])),fmt(float(w["60"]["gap_s"])),
                         f'{t["fields_of_16"]}/16'])
    m = v["m4_schedule"]
    return ["### [Device decisions](../../../Research/ProjectSelection/README.md)",
            table(["Host","IDs","Research build","Wait saved","Gap to 30% s","Gap to 60% s","Fields"],rows),
            f'Gaps use the original wait on that host. These are separate archived comparisons. '
            f'The M4 registration contains {m["timings"]} timing jobs and {m["audits"]} cache audits. '
            'None ran here. The earlier M4 record checked a dictionary cache between the original and one '
            'candidate. It cannot stand in for a direct audit of the current control. An unknown device '
            'or a different checkpoint, precision, input length or build stays on the unmodified reference.']


def stop_score(catalog):
    out = []
    for name,r in sorted(catalog["experiments"].items()):
        if r["study"]!="Chat with natural stops":
            continue
        v = read(root/"evidence"/name/"verified.json")
        q,c = v["fresh_quality"],v["controls"]
        rows = []
        for pair in v["pairs"]:
            rows.append([str(pair["fifo"])+" / "+str(pair["yielding"]),
                         *(fmt(pair[k]/1e9) if pair[k] is not None else "—" for k in
                           ("fifo_visible_ns","yield_visible_ns","fifo_last_ns","yield_last_ns")),
                         fmt((pair["completion_ratio"]-1)*100,2)+"%"])
        out.append(f'### Chat during natural generation · [{name}](evidence/{name}/verified.json)')
        out.append(table(["Pair","FIFO chat s","Yield chat s","FIFO end s","Yield end s","Time added"],rows))
        out.append(f'Both agents arrived together. Private chat arrived 250 ms later. First visible chat time '
                   f'starts at that arrival. Completion ends at the last generated ID across the three jobs. '
                   f'The natural controls generated {c["natural_ids"]} IDs including stops, avoiding '
                   f'{c["forced_tail_ids"]} forced IDs. Loaded orders matched all {v["loaded_matched_ids"]} '
                   f'predictions and {v["loaded_matched_caches"]} cache digests. Fresh exact answers '
                   f'{q["exact"]}/{q["requests"]}, correct fields {q["correct"]}/{q["fields"]}.')
        out.append(f'Peak sample {fmt(v["memory"]["sampled_peak_bytes"]/GiB)} GiB with '
                   f'{v["memory"]["missed_polls"]} missed polls. The provisional screen requires visible '
                   'chat earlier twice with at most 10% longer completion per pair, correct private tickets, '
                   'complete sampling, and peaks below 12 GiB. '+r["rationale"])
    return out


def neighbor_kernel(catalog):
    if "adjacent-01" not in catalog["experiments"]:
        return []
    v = read(root/"evidence/adjacent-01/verified.json")
    rows = []
    for n in ("8192","32704"):
        d = v["lengths"][n]
        med = d["sum_median_ms"]
        trial = d["vs_resident"]["adjacent"]
        rows.append([n,d["shapes"],fmt(med["resident"]),fmt(med["adjacent"]),
                     fmt(trial["saved_pct"],2)+"%",trial["faster_rounds"]])
    return ["### [Sharing attention history between neighboring blocks](evidence/adjacent-01/verified.json)",
            table(["IDs","Shapes","Resident ms","Adjacent ms","Wait saved","Pair wins"],rows),
            f'The sum of medians includes conversion, attention and stream completion. The '
            f'{v["trials"]} timed commands covered eight pairs per shape. Results matched across '
            f'{v["kv_words"]:,} K/V words and {v["attention_words_per_pass"]:,} output words per '
            'pass with three short fallbacks. The 10% long-shape threshold was missed. Retire the '
            'implementation before document tests. This is an operator measurement only.']


def anchor_score(catalog):
    out = []
    for name,r in sorted(catalog["experiments"].items()):
        if r["study"]!="Private suffix":
            continue
        v = read(root/"evidence"/name/"verified.json")
        out.append(f'### Fixed public boundary · [{name}](evidence/{name}/verified.json)')
        a,b = (v["quality"][profile] for profile in ("balanced","balanced_private"))
        work = v["measured_work"]
        d = v["original_vs_anchored"]["agent_b"]
        out.append(table(["Original fields","New fields","Fresh IDs","Loaded IDs","Retained MiB",
                          "B then C s","C then B s","Peak GiB"],
                         [[f'{a["correct"]}/{a["fields"]}',f'{b["correct"]}/{b["fields"]}',
                           work["fresh_processed"],work["each_loaded_processed"],
                           fmt(v["final_allocated_bytes"]/MiB,1),fmt(work["bc_pair_active_ns"]*1e-9),
                           fmt(work["cb_pair_active_ns"]*1e-9),fmt(v["memory"]["sampled_peak_bytes"]/GiB)]]))
        out.append(f'Only B has a different chunk list. Compared with the original, B matched '
                   f'{d["matched_ids"]}/64 predictions. Its displayed text '
                   f'{"matched" if d["visible_text_identical"] else "changed"} and its active KV '
                   f'{"matched" if d["cache_identical"] else "changed"}. The two loaded orders matched '
                   'all 512 predictions and eight active cache digests against the new fresh controls, '
                   'with the same final state. Pair times include audits and begin after the seed and '
                   'private chat. Prompt counts include both. '+r["rationale"])
    return out


def budgets():
    repo = HERE.parents[1]
    base = repo/"Research/ProjectBlockBudget"
    module = runpy.run_path(str(base/"budget.py"))
    estimate = module["report"](repo)
    api["require"](estimate,read(base/"report.json"),"packed feed-forward accounting")
    rows = []
    for n in ("8192","32704"):
        v = estimate["lengths"][n]
        measured = v["measured_clocks"]["ffn"]
        m = v["scenarios"]
        rows.append([n,fmt(measured["command_union_ns"]/1e9),fmt(measured["command_exclusive_ns"]/1e9),
                     fmt(m["conservative_fusion_only"]["saved_pct"],2)+"%",
                     fmt(m["optimistic_no_exposed_overhead"]["saved_pct"],2)+"%",
                     fmt(m["historical_targets"]["30pct"]["required_padded_tops"],2)])
    return ["### [Cost of a complete packed feed-forward block](../../../Research/ProjectBlockBudget/README.md)",
            table(["IDs","Union s","Exclusive s","Fusion estimate","Ideal proxy","Padded TOP/s for 30%"],rows),
            "The first two columns come from instrumented commands. The last three are conditional estimates. "
            "The first scenario credits the measured fusion ratio only where no other command overlapped. "
            "The second hides all overhead, uses favorable arithmetic proxies and gives the whole overlap "
            "to the block. The final column changes only this stage, with a historical battery target and AC controls. "
            "A design that spills partial sums for every 64-channel slice adds about 21.17 GiB of logical traffic "
            "per aligned block to remove at most 5.65 GiB. Retire that design. Physical traffic is unmeasured."]


def private_lengths():
    d = HERE.parents[1]/"Research/ProjectPrefixPlan"
    m = runpy.run_path(str(d/"compare.py"))
    study = m["compare"]((root/"evidence/length-mix.json").read_bytes())
    check(m["encode"](study)==(d/"reference.json").read_bytes(),"changed private suffix comparison")
    rows,changed = [],0
    for layout in study["layouts"]:
        old,new = (layout["policies"][k] for k in ("balanced","balanced_private"))
        changed += new["changed_lists"]
        rows.append([layout["base"],layout["layout"],old["matches"],new["matches"],old["admissions"],
                     new["admissions"],new["changed_lists"]])
    return ["### [Fixed public chunks with a balanced private suffix](../../../Research/ProjectPrefixPlan/README.md)",
            table(["Seed","Layout","Old share","New share","Old fit","New fit","Changed shapes"],rows),
            f'The CPU comparison reproduces {study["comparisons"]:,} previous admission calculations. '
            f'Each row tests 240 ordered pairs from 32 inputs. Sharing counts any full public chunk. '
            f'The new calculation preserves the two canonical prompt shapes, but changes {changed}/128 '
            'variable schedules. Processing the same tokens in different chunks can change arithmetic. '
            'Treat the proposal as a distinct execution profile and test it against both its own fresh '
            'results and the existing reader. This calculation measures neither speed nor correctness.']


def named_records(catalog):
    name = "labels-01"
    if name not in catalog["experiments"]:
        return []
    v = read(root/"evidence"/name/"verified.json")
    rows = []
    for role,label in (("target","Target name"),("neighbor","Unchanged Hazel")):
        t = v[role]
        rows.append([label,t["exact_elm_layout"],t["exact_ash_layout"],t["outcomes"]["both"],
                     t["outcomes"]["neither"],t["visible_changes"],t["full_id_changes"]])
    anchors = [sum(q["target"][key]["exact"] for q in v["anchors"]) for key in ("Elm","Ash")]
    return ["### [Matched name change](evidence/labels-01/verified.json)",
            table(["Question","Elm layout","Ash layout","Both exact","Neither exact","Visible changes","64-ID changes"],rows),
            f'Each column counts four new 32K logbooks. The two separate 8K anchors gave {anchors[0]}/2 '
            f'with Elm and {anchors[1]}/2 with Ash. Each target comparison changes only the record name and '
            'the name in the question. For Hazel only the other record name changes. The within-document '
            'edit isolates label sensitivity. The positions, codes and surrounding text vary together across '
            'documents. The results cannot isolate a positional cause.']


def ready_scheduling(catalog):
    out = []
    for name,r in sorted(catalog["experiments"].items()):
        if r["study"]!="Service order":
            continue
        v = read(root/"evidence"/name/"verified.json")
        out.append(f'### Service order · [{name}](evidence/{name}/verified.json)')
        q = v["quality_on_four_fresh_cases"]
        rows = []
        for i,proc in enumerate(v["runs"][4:],4):
            rows.append([i,("In order" if i in (4,7) else "One bypass"),proc["processed"],
                         proc["deferrals"],fmt(proc["pair_work_ns"]*1e-9),
                         fmt(proc["agent_b_through_delivery_ns"]*1e-9),
                         fmt(proc["agent_a_through_delivery_ns"]*1e-9),
                         fmt(proc["sampled_peak_bytes"]/GiB)])
        out.append(table(["Index","Rule","Prompt IDs","Deferrals","Active pair s",
                          "Older B s","Later C s","Peak GiB"],rows))
        out.append('Four fresh controls preceded the four policy runs. Prompt IDs include the seed and private '
                   'chat. Active time starts after setup and includes measured deferrals and releases. '
                   'Delivery includes all 64 IDs, with waiting for owner consent excluded. At 32K the policies '
                   'use different release points and leave different private histories. These results cannot '
                   'establish a change in user wait or concurrent throughput.')
        out.append(f'{v["matched_ids"]:,} predictions and {v["matching_active_caches"]} active cache matches. '
                   f'{q["correct"]}/{q["fields"]} correct fields and {q["strict"]}/{q["cases"]} exact '
                   f'fresh responses. {r["rationale"]}')
    return out


def eight_histories(catalog):
    return [line for key in ("eight-01","eight-02") if key in catalog["experiments"]
            for line in history_trial(catalog,key)]


def history_trial(catalog,key):
    x = read(root/"evidence"/key/"verified.json")
    rows = []
    for r in x["runs"]:
        rows.append([r["index"],r["route"],r["state_count"],r["processed"],r["correct"],
                     fmt(r["service_s"]),fmt(r["elapsed_s"]),fmt(r["correct_per_min"],2),
                     fmt(r["retained_bytes"]/2**20,1),fmt(r["sampled_peak_bytes"]/GiB),r["missed_polls"]])
    comparisons = []
    for pair in x["pairs"]:
        comparisons.append([" / ".join(map(str,pair["indices"])),fmt(pair["over_fresh"]),
                            fmt(pair["over_live"]),fmt(pair["extra_percent"],2)+"%",
                            fmt(pair["extra_bytes"]/2**20,1)])
    return [f"### Eight branches versus one ordinary live history · [{key}](evidence/{key}/verified.json)",
            table(["Run","Mode","Histories","Processed","Exact","Service s","Process s",
                   "Correct/min","Retained MiB","Peak GiB","Missed polls"],rows),
            table(["Reset / live / shared","Shared vs reset ×","Shared vs live ×",
                   "Time change vs live","Extra MiB vs live"],comparisons),
            f'{x["matched_ids"]:,} matching predictions and {x["matching_caches"]} active cache checks '
            'against the original serial runs. Each row covers the same 16 audited requests. The single live '
            'history reuses exact chunks but overwrites the prior private state. Service includes the first '
            'read. The process clock includes launch, model opening, final branch checks and exit. '
            'A positive percentage means more service time than the ordinary live reader.',
            "Checks for a subsequent experiment. "+", ".join(f'{key} {"pass" if ok else "fail"}'
                  for key,ok in x["checks"].items())+". "+catalog["experiments"][key]["rationale"]]


def device_trials(catalog):
    out = []
    for name,r in sorted(catalog["experiments"].items()):
        if r["study"]!="Allocator probe":
            continue
        v = read(root/"evidence"/name/"verified.json")
        runs = v["runs"]
        out.append(f'### Returning unused MLX buffers · [{name}](evidence/{name}/verified.json)')
        rows = []
        for p in v["pairs"]:
            a,b = (runs[f'{p[k]:02}'] for k in ("baseline","clear"))
            rows.append([str(p["baseline"]+1)+" vs "+str(p["clear"]+1),
                         *(fmt(t["phase_memory"]["sampled_peak_bytes"]/2**30) for t in (a,b)),
                         fmt(p["process_saved_bytes"]/2**20,1),fmt(p["target_saved_bytes"]/2**20,1),
                         fmt(p["clear_released_bytes"]/2**20,1),fmt(p["process_delta_s"])])
        out.append(table(["Processes","Control GiB","Clear GiB","Process saving MiB",
                          "Edit saving MiB","Pool released MiB","Elapsed change s"],rows))
        checks = sum(x["active_cache_checks"] for x in runs.values())
        failures = sum(x["deferred"] for x in runs.values())
        out.append(f'{checks} completed requests including controls, {failures} budget deferrals. '
                   'Each completed request reproduced the earlier predictions and active KV. '
                   'A positive saving means a lower sampled peak. Positive time means more elapsed time. '
                   'Pool counters and resident memory measure different things. The edit column covers '
                   'the protected edit after chat release. Each process also contains other requests.')
        missed = sum(x["phase_memory"]["missed_polls"] for x in runs.values())
        snapshots = [t["allocator"] for x in runs.values() for p in x["processes"]
                     for t in p["requests"] if t["allocator"]]
        before = sum(a["before"]["active"]!=a["after"]["active"] for a in snapshots)
        after = sum(a["boundary_before"]["active"]!=a["boundary_after"]["active"] for a in snapshots)
        pool = sum(not a["cache_as_expected"] for a in snapshots)
        out.append(f'Missed samples across all arms including controls and edits, {missed}. Of '
                   f'{len(snapshots)} sets of allocator readings, active counts varied in {before} '
                   f'pre-tail and {after} first-chunk checks. {pool} unexpected pool readings.')
        out.append(r["rationale"])
    return out


def experiments(catalog):
    methods = {"ceiling":("Normal KV ceiling",accounting),"restart":("Checkpoint verification",reopens),
               "scaling":("Simultaneous arrivals",waves),"layers":("Layer boundaries",layer_yields),
               "interruption":("Interruption during token generation",decoder),
               "arrivals":("Staggered private requests",staggered),"boundary":("One uncached token",boundaries)}
    out = admission_plans()
    for kind,(title,fn) in methods.items():
        for name,row in sorted(catalog["experiments"].items()):
            if row["study"]!=kind:
                continue
            v = read(root/"evidence"/name/"verified.json")
            out.append(f'### {title} · [{name}](evidence/{name}/registry.json)')
            out.append(f'{v["matched_ids"]:,} matching predictions and {v["matching_caches"]} matching '
                       'active KV digests. See the registered packet for the controls and full coverage.')
            out.extend(fn(v))
    return ["## Targeted project and scheduling tests",*out] if out else []


def wording(v):
    rows = []
    for split in ("archive","held_out"):
        for side in ("original","revised"):
            q = v["groups"][split][side]
            by = q["by_source_position"]
            counts = q["diagnostic_counts"]
            ratio = lambda data: f'{data.get("correct",0)}/{sum(data.values())}'
            check(sum(counts.values())==q["fields"]==sum(sum(x.values()) for x in by.values()),"wording totals")
            rows.append((split.replace("_"," "),side,f'{q["correct_positions"]}/{q["fields"]}',
                         f'{q["exact_documents"]}/{q["documents"]}',q["limit_reached"],
                         *(ratio(by[z]) for z in ("beginning","middle","end"))))
    decision = {"confirm_on_more_documents":"Repeat the revised wording on more unseen documents.",
                "retain_original":"Keep the original wording."}[v["decision"]]
    return ["Two archived and two new documents per wording. Each version of the final instruction takes 11 input IDs "
            "at fixed total length. A 64-prediction cap applies. "+decision,
            table(["Documents","Instruction","Fields","Exact","At cap","Start","Middle","End"],rows),
            "Fields and exact documents use the original scorer. Start, middle and end count all numeric runs "
            "by answer slot and source position, including malformed runs. They can disagree with the original "
            "scorer when a malformed run shifts later fields."]


def precision(v):
    rows = []
    for name in ("archive","held_out","project"):
        q = v["by_workload"][name]
        a,b,t = q["cache4"],q["cache16"],q["transitions"]
        gained,lost = t.get("gained",0),t.get("lost",0)
        check(b["correct"]-a["correct"]==gained-lost,"inconsistent field changes")
        rows.append((name.replace("_"," "),q["prompts"],f'{a["correct"]}/{q["fields"]}',
                     f'{b["correct"]}/{q["fields"]}',gained,lost,a["exact"],b["exact"],
                     fmt(a["max_sampled_gib"]),fmt(b["max_sampled_gib"])))
    first = [q["name"] for q in v["pairs"] if q["first_changed_index"]==0]
    later = [q["name"] for q in v["pairs"] if q["prediction_change"]=="only_stop_or_later"]
    low,high = (v["memory"][b] for b in ("4","16"))
    return ["Eight 32,704-ID prompts run once per cache precision on AC power. Only the original wording "
            "is used for the station tasks. The cache changes in both prompt processing and generation.",
            table(["Documents","Pairs","4-bit fields","BF16 fields","Gained","Lost","4-bit exact","BF16 exact",
                   "4-bit GiB","BF16 GiB"],rows),
            "Gains and losses are field transitions from 4-bit to BF16. Memory is maximum sampled resident size. "
            "The four related project prompts carry a separate task and share most of their input. "
            f'{len(v["foreign_ticket_warnings"])} answers contained a ticket assigned to another request.',
            f'First ID differed on {len(first)}/8 prompts ({", ".join(first)}). In {len(later)}/8 cases the '
            'only changes were at the stop or later. The first ID comes from prompt logits before native '
            'token generation. This narrows where some differences arise without identifying the cause.',
            f'Peak resident estimates were {fmt(low["sampled_peak_gib"])} GiB for 4-bit and '
            f'{fmt(high["sampled_peak_gib"])} GiB for BF16. Across {low["samples"]+high["samples"]:,} '
            f'samples there were {low["missed_polls"]+high["missed_polls"]} missed polls, '
            f'{low["other_missed_polls"]+high["other_missed_polls"]} outside possible process exit. '
            f'All {v["trials"]} completed requests ran without swap-outs. Keep this as a quality diagnostic.']


def heldout(v):
    c = v["comparison"]
    rows = []
    for label,counts in sorted(c["cases"].items()):
        a,b = (v[tag]["cases"][label] for tag in ("stock","candidate"))
        rows.append((label,a["outcome"],b["outcome"],counts["matching_ids"],b["thinking_ids"],
                     "Yes" if b["reached_limit"] else "No","Yes" if b["visible"] else "No"))
    return ["The ordinary CLI ran five synthetic tasks in six configurations, including a reasoning question "
            "with two templates. Each configuration forces 96 predictions. This test bypasses project restoration.",
            table(["Case","Reference","Pilot","Matching IDs","Thinking IDs","At cap","Visible"],rows),
            f'{c["matching_ids"]}/{c["total_ids"]} predictions matched. The pilot answered '
            f'{v["candidate"]["exact"]}/{v["candidate"]["total"]} exactly. '
            f'{v["candidate"]["truncated_without_visible"]} reached the cap before any visible answer.']


def aligned(v):
    s = v["streams"]
    rows = []
    for q in sorted(v["workloads"].values(),key=lambda o:o["prompt_tokens"]):
        if "speed_ratio" not in q:
            continue
        m,o = q["mlx"],q["oscilla"]
        recall = q["claimed_recall"]
        before_stop = [pair["recall"]["before_stop"] for pair in q["raw_comparisons"] if "recall" in pair]
        rows.append((f'{q["prompt_tokens"]:,}',q["pairs"],fmt(m["ttft_s"]),fmt(o["ttft_s"]),
                     fmt(m["decode_tps"],2),fmt(o["decode_tps"],2),fmt(q["speed_ratio"]),
                     fmt(m["peak_bytes"]/GiB),fmt(o["peak_bytes"]/GiB),fmt(q["footprint_ratio"]),
                     sum(recall) if recall else "—",sum(before_stop) if before_stop else "—"))
    checks = ", ".join(v["failures"]) or ("none" if v["completed"] else "incomplete")
    out = [f'The separate aligned Qwen3-14B run recorded {s["compared_pair_ids"]:,} matching prediction '
           f'positions. Stock status was {v["status"].replace("_"," ")}. Failed gates were {checks}. '
           f'System swap-outs during the run totaled {s["system_swapouts_pages"]} pages.']
    if rows:
        out.extend([table(["IDs","Pairs","MLX first s","OS first s","MLX IDs/s","OS IDs/s","Speed ratio",
                           "MLX GiB","OS GiB","Footprint ratio","Recall","Before stop"],rows),
                    "MLX ran first in each pair. Times and rates are medians. Physical footprint uses the highest "
                    "reading per arm. Ratios divide OS Inference by MLX. Each recall column counts completely "
                    "correct answers under the published rule and before the first stop, respectively. "
                    "The 32,768-token comparison checks three values, with no speed or memory threshold."])
    if v["follow_up"]:
        q = v["follow_up"]
        out.append(f'The live follow-up reused {q["reused"]:,} IDs. First text took '
                   f'{fmt(1000*q["first_text_s"],1)} ms. A fresh conversation matched all generated IDs ({q["identical"]}). '
                   f'The recall check {"passed" if q["recall"] else "failed"}.')
    return out


def group_report(catalog):
    if "groups-native" not in catalog["experiments"]:
        return []
    evidence = root/"evidence"
    v = read(evidence/"groups-native/verified.json")["checked"]
    a = read(evidence/"groups-calibration/plan.json")
    out = ["### [Smaller groups in the 4-bit cache](evidence/groups-calibration/plan.json)",
           f'The [arithmetic check](evidence/groups-native/verified.json) covered {len(v["positions"])} rows, '
           f'{v["appended_groups"]:,} groups and {v["unpacked_words"]:,} unpacked words. The scalar, guard and '
           'two attention comparisons passed. The model tests keep weights at 4 bits in groups of 64. '
           f'Both builds used the same {len(a["objects"])} linked objects. '
           'Groups of 32 double the number of scales and offsets for attention history. '
           'At 33,792 allocated rows their additional storage is 165 MiB.']
    if "groups-comparison" not in catalog["experiments"]:
        return out
    result = read(evidence/"groups-comparison/verified.json")
    rows = []
    pairs = result["pairs"]
    for x in pairs:
        m,n = x["control"],x["candidate"]
        d = len(m["fields"])
        rows.append([f'{x["n"]:,}',x["name"],f'{m["correct_positions"]}/{d}',f'{n["correct_positions"]}/{d}',
                     len(x["gained"]),len(x["lost"]),x["different_ids"],
                     str(x["first_changed_index"]+1) if x["first_changed_index"] is not None else "—"])
    s = result["long"]
    b,c = s["control"],s["candidate"]
    before = sum(p["change"]=="changed_visible_answer" for p in pairs)
    entered = sum(p["first_changed_index"]==0 for p in pairs)
    out.extend(["Each arm ran once per input in a fresh process. The documents had been seen. The 8K pair is "
                "a separate check. The last column is the one-based position of the first different prediction "
                "including any predictions forced after the end of a reply.",
                table(["IDs","Request","G64","G32","Gained","Lost","Different IDs","First"],rows),
                f'At 32K, {b["correct"]}/{s["fields"]} fields with G64 and {c["correct"]}/{s["fields"]} '
                f'with G32 were correct. Exact answers changed from {b["exact"]}/8 to {c["exact"]}/8. '
                f'There were {s["gained"]} field gains and {s["lost"]} losses, {s["strict_gains"]} strict gains '
                f'and {s["strict_losses"]} strict losses. Peak samples were {fmt(b["max_sampled_gib"])} and '
                f'{fmt(c["max_sampled_gib"])} GiB. All 512 long G64 predictions matched their earlier controls.',
                f'Across nine pairs, {before} visible answers changed. The first ID changed in {entered} pairs. '
                'The group width affects prompt processing and decoding. The [complete comparison]'
                '(evidence/groups-comparison/verified.json) reports every changed field, stop and failure. '
                + ("Eligible only for a new unseen test." if result["eligible_for_unseen"] else
                   "Keep G64 for this research profile.")])
    return out


def position_report(catalog):
    if "positions" not in catalog["experiments"]:
        return []
    v = read(root/"evidence/positions/verified.json")
    rows = []
    for trial in sorted(v["originals"]+v["trials"],key=lambda x:(x["document"],x["rotation"])):
        data = sorted(trial["singles"],key=lambda s:s["position"])
        def response(s):
            return s["matched_label"] or s["kind"]
        t = trial["pattern"]
        rows.append([trial["document"],trial["rotation"],data[1]["station"],response(data[1]),
                     response(next(s for s in data if s["station"]=="Elm")),
                     f'{sum(s["exact"] for s in data)}/4',f'{trial["list_positions"]}/8'])
    x = v["changed"]
    return ["### [Rotate station names with codes fixed](evidence/positions/verified.json)",
            "Rotate Birch, Elm and Maple between the three original records. The label column names the "
            "station at position 14,050. The next two columns name the record whose code the model actually gave. "
            "Rotation zero is the historical reference in each document. Oak stays fixed.",
            table(["Document","Rotation","Label","Asked middle","Asked Elm","Four singles","List"],rows),
            f'In the four changed layouts, asking for Elm returned Maple’s code {x["elm_to_maple"]} times. '
            f'Asking for the station at 14,050 returned the value at 22,858 in {x["middle_to_late"]} cases. '
            f'Oak matched its original 64 predictions in {x["oak_all_ids_unchanged"]} cases. '
            'Every end-of-session list reproduced its own first list for all 64 predictions. The documents '
            'were seen. The test does not separate a position from its code, surrounding words or prompt chunk.']


def individual_recall(catalog):
    if "recall" not in catalog["experiments"]:
        return []
    v = read(root/"evidence/recall/verified.json")
    groups = ["beginning","middle","end"]
    rows = []
    for i,doc in enumerate(v["documents"],1):
        def count(region=None):
            singles = [t for t in doc["singles"] if not region or t["region"]==region]
            return f'{sum(t["exact"] for t in singles)}/{len(singles)}'
        name = ("Archive " if doc["split"]=="archive" else "Later ")+doc["document"]
        rows.append([name,f'{doc["list_positions"]}/8',*(count(z) for z in groups),count()])
    totals = v["total"]
    wrong = [(s["station"],s["other_station"]) for doc in v["documents"] for s in doc["singles"]
             if s["kind"]=="other_station"]
    out = ["### [Single-station questions at 32K](evidence/recall/verified.json)",
           "Each document had been evaluated before this experiment. We kept the same records, length and "
           "eight-code control. The new question asks for one code at a time, reusing 30,660 tokens. "
           "The first score column uses the frozen list extractor. The other columns count individual "
           "answers that contain exactly the requested digits after trimming outer whitespace.",
           table(["Document","List positions","Beginning","Middle","End","All singles"],rows),
           f'{totals["exact"]}/{totals["questions"]} single answers were exact. '
           f'{totals["bare_codes"]} returned only one six-digit code. '
           f'{len(wrong)} returned the code of a different station, including {wrong.count(("Elm","Maple"))} '
           'Elm requests that returned Maple. All four list controls matched the prior and repeated lists '
           'for 64 IDs each. '
           'This test changes the final question and amount of output. It cannot identify a unique cause '
           'of list failures or raise the official score.']
    if "recall-fresh" in catalog["experiments"]:
        f = read(root/"evidence/recall-fresh/verified.json")
        out.append(f'A [clean-process replay](evidence/recall-fresh/verified.json) matched the '
                   f'{f["checked_ids"]["fresh_single_vs_reused"]} predictions for one preselected '
                   'individual question per document. These are duplicate checks, excluded from the total.')
    return out


def diagnostics(catalog):
    out = []
    builders = {"wording":("Instruction wording at 32K",wording),
                "precision":("Cache precision at 32K",precision),
                "heldout":("Short tasks",heldout),"aligned":("Mac milestone",aligned)}
    for kind,(title,fn) in builders.items():
        for name,e in sorted(catalog["experiments"].items()):
            if e["study"]!=kind:
                continue
            v = read(root/"evidence"/name/"verified.json")
            out.extend([f'### [{title} · {e["source"][:7]}](evidence/{name}/study.json)',*fn(v)])
    out.extend(individual_recall(catalog))
    out.append("The [incomplete label-rotation attempt](evidence/positions-incomplete/02.attempt.json) stopped "
               "during the third process, when macOS recorded a change of power source. The two completed "
               "processes in this attempt are retained for audit and excluded from all score totals.")
    out.extend(position_report(catalog))
    out.extend(group_report(catalog))
    out.extend(["### [Incomplete precision run](evidence/precision-rejected.json)",
                "The first precision study stopped after four verified traces. A memory poll failed at index 4 "
                "without a confirmed process exit. No result from that attempt contributes to a comparison. "
                "The [fresh registration](../project-quality/cache-precision.md) keeps the original order and "
                "rejects every missed poll except a documented possible terminal race."])
    q = read(root/"evidence/stream-check.json")
    out.extend(["### [Project-only patch on the public base](evidence/stream-check.json)",
                f'Local revision `{q["revision"][:7]}` preserved the CLI and public Swift interface from '
                f'`{q["base"][:7]}`. It passed {sum(q["python_cases"])} Python cases, 96 storage checks in each '
                'fingerprint mode, 448 balanced length checks, 16 budget scenarios, and a 27-pipeline Metal smoke test. '
                'The existing generic pointer warning and a duplicate library path warning remain.',
                'The host offered one private chat after 1,025 rows in each of two background requests. Intentional early stop produced '
                'the direct two-token controls. Explicit cancellation of the next agent and chat replacements preserved '
                f'all committed active rows in {q["receipt"]["state_checks"]} checks. This is a correctness test on synthetic prompts. '
                'The record holds the build and callback receipts. An offline verifier cannot re-observe device state.'])
    r = read(root/"evidence/admission-check.json")
    cap, iso = r["capacity"],r["isolation"]
    out.extend(["### [Protected chat capacity and rollback](evidence/admission-check.json)",
                f'Local source `{r["source"][:7]}` and the documentation-only follow-up `{r["patch_revision"][:7]}` '
                'form the latest review patch with its two predecessors. The original six stream checks, the '
                'same offline suites and the native smoke test passed again. The same two build warnings remain.',
                f'The dedicated KV limit was {cap["ceiling_bytes"]>>20} MiB. Direct and interrupted private chat '
                f'returned the same IDs and active KV. A maximum short request fit exactly. All {cap["deferred"]} '
                'ineligible or over-limit calls deferred with zero token callbacks.',
                f'Cancellation immediately after sealing a partial restore allowed a retry of {iso["restored_tokens"]:,} '
                'rows without resetting. The synthetic mapping was cleared before inference. With 6,144 actual '
                'shared tokens, slot 0 received a different private suffix. Cancelling after prefill or four '
                'generated IDs preserved all three active KV digests. A successful retry matched the 64 baseline '
                'IDs and active digest. Replaying the saved receipts checks the digests against all four v4 controls.'])
    ios = read(root/"evidence/ios-v7.json")
    diag = ios["diagnostics"]
    out.extend(["### [iOS compile check](evidence/ios-v7.json)",
                f'{ios["compiler"][0]} produced arm64 iOS objects for the C++ engine, Metal kernels and Swift '
                f'session library at `{ios["revision"][:7]}`. The compiler reported {diag["dependency_cpp17"]} '
                'C++ extension warnings in the MLX dependency and one generic pointer warning in MetalContext.swift. '
                'This was an unsigned generic Release build. No installation or phone test was performed.'])
    for tag in ("v7","v9"):
        f = root/"evidence"/f"stock-{tag}.json"
        if not f.exists():
            continue
        raw = read(f)
        suite = api["lib"]("stock_suite")["replay"](raw)
        out.extend([f'### [Standard tests at {raw["revision"][:7]}](evidence/{f.name})',
                    f'The full strict command passed {suite["strict_steps"]} stages with '
                    f'{suite["initial_passed"]} tests passed and {suite["initial_skipped"]} skipped. '
                    f'The kernel repeat passed all {suite["rechecked"]} tests. Together they cover '
                    f'{suite["distinct_tests_passed_across_both"]} distinct cases. The direct 4B outputs '
                    f'match at all 128 positions. The number of opt-in diagnostics with tile differences is '
                    f'{len(suite["experimental_tile_differences"])}. '
                    'None of those layouts qualifies for the exact route.'])
        q = root/"evidence"/f"quick-{tag}.json"
        if q.exists():
            brief = api["lib"]("quick_check")["replay"](read(q),raw)
            out.append(f'The [warm check](evidence/{q.name}) ran all seven standard stages in '
                       f'{brief["elapsed_s"]:.2f} seconds on a built checkout. It '
                       f'{"met" if brief["within_budget"] else "missed"} the ten-minute goal. '
                       f'The quick preset passed {brief["quick_passed"]} tests, skipped {brief["quick_skipped"]} '
                       f'and excluded {brief["omitted_slow"]} slower ones. The expanded runs above cover all omissions.')
    if "ios-v9.json" in catalog["experiments"]:
        v = read(root/"evidence/ios-v9.json")
        t = api["lib"]("ios_build")["replay"](v)
        out.append(f'The [public-base build](evidence/ios-v9.json) also compiled the standard library for '
                   f'arm64 iOS with SDK {t["sdk"]} and minimum {t["minimum"]}. It recorded '
                   f'{t["warnings"]} warnings. This checks compilation only and leaves the experimental host separate.')
    return ["## Answer quality and regression checks",*out]


def render(catalog):
    ref = catalog["independent_checks"]
    md = ["# OS Inference measurement record",
          "Generated by [scorecard.py](../../../scripts/project/scorecard.py) from the "
          "[reviewed inputs](catalog.json). The [engineering plan](PLAN.md) defines the release gates. "
          "Use [the replay guide](REPLAY.md) to regenerate these tables.",
          "## Fresh reads with no token reuse",
          "Qwen3-14B 4-bit on the 48 GiB M5 Pro. Each row averages two documents on battery. The clock runs "
          "from prepared tokens after loading through the first prediction. The original runs were collected "
          "in a separate block. Field scores follow the frozen extractor.",
          basis(ref),*host_targets(),"## GPU stage attribution on external power",
          "One dictionary prompt per length. Each instrumented command trace has a clean control. "
          "Gate and up are included in projections. At 32K their command also computes the activation. "
          "At 8K activation runs separately. These shares do not measure hardware utilization.",
          stages(),"### Residual write experiment",matrices(),
          "Positive percentages mean a shorter wait. The 8K bridge isolates the residual write with all "
          "other operations fixed. A speed candidate needs a win on both documents against both the matched "
          "and installed controls before testing unseen documents.",
          *additional_performance(),*budgets(),*attention_budget(),*neighbor_kernel(catalog),"## Project sessions",
          "The full project tests use the ordinary prompt route and native token generation. The first ID and "
          "first visible text have different clocks. The process peak is sampled, and the retained KV allocation "
          "is a subset of process memory. Brief spikes can escape sampling. A matching output may still be wrong. "
          "Each project uses synthetic content, separate from the earlier station tasks."]
    for name,summary in sorted(ref["classic"].items()):
        if name not in ("prototype","bounded"):
            md.extend(classic(name,summary))
    md.extend(private_lengths())
    md.extend(experiments(catalog))
    md.extend(device_trials(catalog))
    md.extend(ready_scheduling(catalog))
    md.extend(eight_histories(catalog))
    md.extend(anchor_score(catalog))
    md.extend(stop_score(catalog))
    md.extend(named_records(catalog))
    md.extend(diagnostics(catalog))
    md.extend(prior_comparison(catalog["independent_checks"]["prior_backends"]))
    md.extend(["## Earlier pilots",
               "The [initial pilot](evidence/prototype/project.json) exceeded the memory budget. The "
               "[bounded reader](evidence/bounded/project.json) was a checkpoint before further permission "
               "checks. Keep both as historical controls.",
               "### Early short-chat screen with the bounded reader",*arrivals(root/"evidence/bounded/chat-8192.json")[1:],
               "## Evidence coverage",
               f'{len(catalog["experiments"])} registered entries cover {catalog["inventory_files"]:,} files '
               f'and {catalog["observed_seconds"]/60:.2f} minutes of recorded process and trial time. '
               +catalog["timing_scope"],
               "Catalog SHA-256 \u0060"+sha256(encode(catalog)).hexdigest()+"\u0060."])
    return "\n\n".join(md)+"\n"


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer",type=Path,required=True)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    source = api["rebuild"](args.tokenizer)
    check((root/"catalog.json").read_bytes()==encode(source),"review catalog before generating tables")
    print(len(source["experiments"]),"entries,",source["inventory_files"],"files,",
          sha256(encode(source)).hexdigest())
    output = root/"MEASUREMENTS.md"
    content = render(source)
    if args.write:
        output.write_text(content)
    check(output.read_text()==content,"stale scorecard")
    print("Verified",output.name,sha256(content.encode()).hexdigest())
