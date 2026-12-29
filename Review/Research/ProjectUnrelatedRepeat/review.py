"""Fixed 32K unrelated-agent repeat. All clocks are integer ns unless explicitly annotated."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = ROOT / "docs/prefill/project-cycle2/evidence/c-screen-32704-01"
INDEX = "a2b954d21de9656d00bcdb38a4b188d308161f3f722478ce4c563706d5cd46d9"
PLAN = "5e65ecee1d6eefdb3c69107c5f3a86c4cbb1ccb4e86239a812f3fcb45351fcd1"
SEAL = "5b97f3a4635239c8b9759e40e56f4542dc1e922cb4ea8061762ded50faa22c91"
HELPER = "61f7ee225f2619cda408042c5412df718f51cda20e6130baddb1148a3371d8d0"
BINARY = "999c87bfe1c70db9488731725dabba704bc13784f1a4dba836122ce7efe9d3d8"
NAMES = ["agent_a", "unrelated", "chat_short"]
CELL = "unrelated.chat_short.read-250"
ORDER = [16, 15, 15, 16]
CAP = 12 << 30
VM = {"occupied_bytes", "anon_wired_compressor_bytes", "file_backed_bytes", "swapouts_pages", "swapins_pages"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def source():
    path = HERE.parent / "ProjectCorrectThroughput/review.py"
    require(path.resolve() == path and sha256(path.read_bytes()).hexdigest() == HELPER, "changed source")
    return runpy.run_path(str(path))


def parent():
    """The earlier review binds the original collector, audit and manifest and rechecks all 42."""
    helpers = source()
    c, classic = helpers["helpers"]()
    read = c["read"]
    idx = json.loads(read(PARENT, "index.json", INDEX))
    require(idx["study"] == dict(pin=PLAN, evidence=SEAL, kind="combined", stopped=False), "parent pin")
    p, rows, verified = helpers["load"](PARENT / "data", PLAN, SEAL, c)
    helpers["recheck"](c, classic, p, rows, verified)
    require(c["encode"](verified) == read(PARENT, "verified.json", idx["report_sha256"]), "parent copy")
    s = json.loads(read(PARENT, "summary.json", idx["summary_sha256"]))
    require(s["cells"][CELL]["completion_guard"] is False and s["eligibility_for_matched_arrivals"] is False
            and p["binary_sha256"] == BINARY, "expected failed original comparison")
    data = c["D"]["inputs"](None, 32704)  # private copy bound by recheck, no prompt regeneration
    require([(data[k]["project"],data[k]["session"],data[k]["length"],data[k]["project_tokens"])
             for k in NAMES] == [("orchard","agent_a",32704,30660), ("willow","visitor",32704,0),
                                 ("willow","chat",160,0)], "wrong synthetic grants")
    refs, quality = {}, {}
    for name, i in zip(NAMES, (0, 3, 2), strict=True):
        for j in (i, i + 5):
            event, = rows[j]["events"]
            grade = verified["runs"][j]["tasks"][name]["score"]
            refs[name, j == i] = event, grade
        ids = event["ids"]
        require(ids[-1] == 151645 and all(t == 220 or 15 <= t <= 24 for t in ids[:-1]), "reply format")
        words = "".join(" " if t == 220 else str(t-15) for t in ids[:-1]).split()
        case = data[name]
        fields = {k: h < len(words) and words[h] == target
                  for h, (k, target) in enumerate(zip(case["field_names"], case["expected"], strict=True))}
        require(grade["stopped"] and grade["visible"] and fields == grade["correct"]
                and grade["exact"] is (words == case["expected"]) and grade["exact"] == (i != 0)
                and grade["exact"] == all(fields.values())
                and event["active_tokens"] == case["length"] + len(ids) - 1, "quality anchor")
        quality[name] = dict(natural_control=i+5, forced_control=i, stop=ids[-1], ids=len(ids),
                             correct_fields=fields, exact=grade["exact"], prompt=event["prompt_sha256"],
                             ids_sha256=c["digest"](c["encode"](ids)), active=event["cache_sha256"],
                             active_tokens=event["active_tokens"], slot=event["slot"],
                             project=case["project"], session=case["session"], reused=0)
    prior = [describe(rows[i], verified["runs"][i]) for i in (15, 16)]
    result = contrast(prior[1], prior[0])
    require(not result["within_10pct"] and result["earlier_chat"], "wrong original workload")
    return dict(c=c, classic=classic, data=data, refs=refs, quality=quality, plan=p, rows=rows,
                original=dict(cell=CELL, runs=prior, comparison=result, completion_guard=False,
                              eligibility_for_matched_arrivals=False))


def make_plan(base, registered_ns):
    src = base["plan"]
    require(type(registered_ns) is int and registered_ns > base["rows"][-1]["ended_ns"], "registration order")
    commands = []
    for i, n in enumerate(ORDER):
        cmd = ["combined", f"32704-unrelated-{i:03}", "natural", "1", str(int(n == 15)), "read-250", *NAMES]
        require(src["commands"][n] == ["combined", f"32704-screen-{n:03}", *cmd[2:]], "arm drift")
        commands.append(cmd)
    return dict(schema=1, n=32704, profile="unrelated-repeat", registered_ns=registered_ns,
                parent=dict(index=INDEX, pin=PLAN, stamp=SEAL, indices=ORDER),
                source={k:sha256((HERE/k).read_bytes()).hexdigest() for k in ("review.py","study.py")},
                verifier=HELPER, binary_sha256=BINARY, profile_label=src["profile_label"],
                manifest=base["c"]["S"]["MANIFEST"], max_tokens=64, stop_inclusive=src["stop_inclusive"],
                service="unchanged synthetic owner checks, unrelated prefix denied, slot 0 retirement only",
                checkpoint_sha256=src["checkpoint_sha256"], source_tree=src["source_tree"],
                device=src["device"], controls=base["quality"], commands=commands,
                pairs_10_vs_11=[[0,1],[3,2]], arrival_ns=250_000_000, max_gap_s=1.5,
                resident_limit_exclusive=CAP, max_gpu_pct=15, cap_bytes=2560<<20, reserve_bytes=2560*46080,
                rules="Stop on integrity, launch or resource failure. Finish both orders on performance miss.",
                timing_gate="last callback across all requests from A start, ratio 11/10 <= 1.10 in each pair",
                p95_eligible=False, release_eligible=False)


def memory_windows(polls, a, u, t):
    """Attribute points by poll completion. Empty windows have no inferred peak."""
    result = {}
    for p in polls:
        tick = round(p["seconds"] * 1e9)
        if tick < a["start_ns"]:
            key = "before_a"
        elif t["start_ns"] <= tick < t["end_ns"]:
            key = "chat"
        elif tick < a["end_ns"]:
            key = "a"
        elif tick < u["start_ns"]:
            key = "transition"
        elif tick < u["first_ns"]:
            key = "u_to_first"
        elif tick < u["end_ns"]:
            key = "u_after_first"
        else:
            key = "rest"
        total, mapped = (p["rows"][k] for k in ("TOTAL","mapped file"))
        peak = max(total["wired_bytes"],total["resident_bytes"] +
                   max(0,mapped["wired_bytes"]-mapped["resident_bytes"]))
        window = result.setdefault(key,dict(samples=0,peak_bytes=0,swapped_or_compressed_bytes=0))
        window["samples"] += 1
        window["peak_bytes"] = max(window["peak_bytes"],peak)
        window["swapped_or_compressed_bytes"] = max(window["swapped_or_compressed_bytes"],
                                                     total["swapped_or_compressed_bytes"])
    return result


def describe(record, item):
    """Disjoint elapsed-time components, including the attempt denied before retirement."""
    a,u,t = record["events"]
    d = a["deferral"]
    origin, finish = a["clock_ns"], max(x["last_ns"] for x in (a,u,t))
    nested = t["end_ns"] - t["start_ns"] if a["priority"] else 0
    parts = dict(a_start_to_first_excluding_nested=a["first_ns"]-origin-nested, nested_chat=nested,
                 a_first_to_stop=a["last_ns"]-a["first_ns"], a_stop_to_return=a["end_ns"]-a["last_ns"],
                 before_deferral=d["start_ns"]-a["end_ns"], refusal=d["end_ns"]-d["start_ns"],
                 before_reset=d["release_ns"]-d["end_ns"], reset_and_clear=d["released_ns"]-d["release_ns"],
                 reset_to_u=u["start_ns"]-d["released_ns"],
                 u_start_to_first=u["first_ns"]-u["start_ns"], u_first_to_stop=u["last_ns"]-u["first_ns"],
                 after_u_stop_to_last=finish-u["last_ns"])
    require(min(parts.values()) >= 0 and sum(parts.values()) == finish-origin == item["finish_ns"]
            and all(r["visible_ns"] <= r["token_times_ns"][1] for r in (a,u,t)), "accounting or visibility")
    tasks = {}
    for r in (a,u,t):
        arrival = r["arrival_ns"]
        tasks[r["case"]] = dict(arrival=arrival-origin, start=r["start_ns"]-origin, wait=r["start_ns"]-arrival,
            response_id=r["first_ns"]-arrival, response_text=r["visible_ns"]-arrival,
            stop=r["last_ns"]-arrival, returned=r["end_ns"]-arrival, service_to_first=r["first_ns"]-r["start_ns"],
            call=r["end_ns"]-r["start_ns"])
    polls = record["trace"]["samples"]
    high = max(polls,key=lambda x:x["rows"]["TOTAL"]["swapped_or_compressed_bytes"])
    return dict(index=record["index"], arm=item["switches"], started_ns=record["started_ns"],
                ended_ns=record["ended_ns"], process_ns=record["elapsed_ns"], tasks_ns=tasks,
                pieces_ns=parts, finish_ns=item["finish_ns"], done_ns=item["done_ns"],
                final_audit_ns=a["final_audit_ns"], setup_ns=origin, ack_ns=record["ack_ns"],
                polls=len(polls), memory_by_poll_completion=memory_windows(polls,a,u,t),
                layer_polls=len(a["layer_events_ns"]),
                peak_swapped_or_compressed_bytes=high["rows"]["TOTAL"]["swapped_or_compressed_bytes"],
                peak_swapped_or_compressed_sample_s=high["seconds"], sampled_peak_bytes=item["sampled_peak_bytes"],
                peak_mlx_bytes=item["peak_mlx_bytes"], denied_required_bytes=d["admission"]["required"],
                admitted_bytes={r["case"]:r["admission"]["required"] for r in (a,u,t)},
                retired_slot=0, retained_slots_after_reset=sorted(d["retained"]),
                final_slots=sorted(a["final"]), final_retained_bytes=item["retained"])



def contrast(serial, nested):
    require((serial["arm"],nested["arm"]) == ("10","11"), "pair direction")
    first, last = sorted((serial,nested),key=lambda r:r["started_ns"])
    pieces = {k:v-serial["pieces_ns"][k] for k,v in nested["pieces_ns"].items()}
    delta = nested["finish_ns"] - serial["finish_ns"]
    chat = nested["tasks_ns"]["chat_short"]["response_text"] - serial["tasks_ns"]["chat_short"]["response_text"]
    require(sum(pieces.values()) == delta and first["ended_ns"] < last["started_ns"], "pair accounting")
    return dict(order=[first["arm"],last["arm"]],indices=[first["index"],last["index"]],
                between_ns=last["started_ns"]-first["ended_ns"], chat_text_delta_ns=chat, earlier_chat=chat<0,
                delta_ns=delta, delta_components_ns=pieces,
                task_deltas_ns={case:{k:t-serial["tasks_ns"][case][k] for k,t in trace.items()}
                                for case,trace in nested["tasks_ns"].items()}, process_delta_ns=nested["process_ns"]-serial["process_ns"],
                finish_ratio=nested["finish_ns"]/serial["finish_ns"],
                within_10pct=10*nested["finish_ns"] <= 11*serial["finish_ns"])


def comparison(runs):
    pairs = [contrast(runs[0],runs[1]),contrast(runs[3],runs[2])]
    first, second = [p["delta_components_ns"] for p in pairs]
    within_arm = {runs[i]["arm"]:{name:value-runs[i]["pieces_ns"][name]
                  for name,value in runs[j]["pieces_ns"].items()} for i,j in ((0,3),(1,2))}
    # Cov(parts_i, sum(parts)) adds to the variance. Center in integer ns first.
    total = sum(r["finish_ns"] for r in runs)
    centered = [4*r["finish_ns"]-total for r in runs]
    variance = sum(x*x for x in centered)/(16*3*10**18)
    contributions = {k:sum(r["pieces_ns"][k]*x for r,x in zip(runs,centered))/(4*3*10**18)
                     for k in first}
    return dict(pairs=pairs, later_minus_earlier_same_arm_ns=within_arm,
                finish_sample_variance_s2=variance, covariance_with_finish_s2=contributions,
                mean_delta_ns=sum(p["delta_ns"] for p in pairs)/2,
                mean_components_ns={k:(x+second[k])/2 for k,x in first.items()},
                delta_spread_by_component_ns={k:x-second[k] for k,x in first.items()},
                delta_spread_ns=pairs[0]["delta_ns"]-pairs[1]["delta_ns"],
                both_orders_within_10pct=all(p["within_10pct"] for p in pairs),
                both_orders_chat_earlier=all(p["earlier_chat"] for p in pairs))


def check_load(load):
    require(set(load) == {"cpu_idle_pct", "gpu_busy_pct"} and type(load["cpu_idle_pct"]) is list
            and len(load["cpu_idle_pct"]) == 2 and all(type(n) is int and 0 <= n <= 100
            for n in load["cpu_idle_pct"]) and type(load["gpu_busy_pct"]) is int
            and 0 <= load["gpu_busy_pct"] <= 15, "prelaunch load")


def pressure(row, prior):
    vm, trace = row["vm"], row["trace"]
    require(type(vm) is list and len(vm) == 2 + trace["attempted"], "pressure coverage")
    for x in vm:
        require(set(x) == VM | {"power"} and x["power"] == "AC Power"
                and all(type(x[k]) is int and x[k] >= 0 for k in VM)
                and x["swapouts_pages"] == row["swap_before"]
                and 0 < x["occupied_bytes"] <= 48<<30, "power or pressure")
    require(all(x["swapins_pages"] <= y["swapins_pages"] for x,y in zip(vm,vm[1:])), "system counter reset")
    previous = prior["vm"][-1] if prior else vm[0]
    delta = {k:vm[0][k]-previous[k] for k in ("swapouts_pages","swapins_pages")}
    require(min(delta.values()) >= 0, "system counters changed epoch")
    return dict(gap_ns=row["started_ns"]-prior["ended_ns"] if prior else None,
                gap_swaps=delta if prior else None, swapins_pages=vm[-1]["swapins_pages"]-vm[0]["swapins_pages"],
                swapouts_pages=0, start=vm[0], end=vm[-1],
                peak_anon_wired_compressor_bytes=max(x["anon_wired_compressor_bytes"] for x in vm))


def audit(base, plan, pin, rows, failure=None):
    require(len(rows) <= len(ORDER) and not (len(rows)==4 and failure), "process count")
    c = base["c"]
    require(c["digest"](c["encode"](plan)) == pin
            and c["encode"](plan) == c["encode"](make_plan(base, plan["registered_ns"])), "plan drift")
    # A command rename or wall-clock edit must not turn the historical failure into a repeat.
    fingerprints = lambda r: c["digest"](c["encode"](r["events"][0]["token_times_ns"]))
    seen = {c["digest"](c["encode"](q["trace"]["samples"])) for q in base["rows"]}
    clocks = {fingerprints(q) for q in base["rows"]}
    prior = plan["registered_ns"]
    runs, owners = [], {}
    for i, observation in enumerate(rows):
        row = dict(observation)
        load = row.pop("load")
        row.pop("vm")
        check_load(load)
        require(fingerprints(row) not in clocks, "duplicate callback trajectory")
        clocks.add(fingerprints(row))
        # Full original admission, callback, first eligible layer, release, ACK and parent checks.
        item = c["A"]["process"](({"classic":base["classic"]},None),plan,pin,i,row,prior,seen,
                                 base["refs"],owners,base["data"])
        require(item["deferred"] and item["emitted"] == 56 and item["exact"] == 2 and item["ticket_ok"]
                and item["all_visible"] and all(t["reused"] == 0 and t["score"]["stopped"]
                for t in item["tasks"].values()), "quality or authority change")
        prior = row["ended_ns"]
        require(row["ack_ns"] < 630_000_000_000 and row["elapsed_ns"]-row["ack_ns"] < 10_000_000_000,
                "completion acknowledgement")
        result = describe(row,item)
        offsets = [0] + [v["seconds"] for v in row["trace"]["samples"]] + [row["ack_ns"]/1e9]
        gap = max(y-x for x,y in zip(offsets,offsets[1:]))
        require(gap <= plan["max_gap_s"] and not item["missed_polls"]
                and max(item["sampled_peak_bytes"],item["peak_mlx_bytes"]) < CAP, "memory coverage")
        info = pressure(observation, rows[i-1] if i else None)
        result.update(load=load, pressure=info, max_sample_gap_s=gap)
        runs.append(result)
    complete = len(runs)==4
    interval_swapouts = sum(r["pressure"]["gap_swaps"]["swapouts_pages"] for r in runs[1:])
    return dict(pin=pin, profile=plan["profile"], n=32704, complete=complete, failure=failure,
                status="failed" if failure else "complete" if complete else "partial",
                pending=list(range(len(rows)+int(bool(failure)),4)),
                quality_per_triplet=base["quality"], tasks=3*len(rows), correct_stops=2*len(rows),
                correct_triplets=0, matched_active_states=3*len(rows), matched_ids=56*len(rows),
                parent=plan["parent"], original=base["original"], runs=runs,
                interprocess_swapouts_pages=interval_swapouts,
                comparison=comparison(runs) if complete and not interval_swapouts else None,
                comparison_hold="interprocess swapouts" if interval_swapouts else None,
                p95_eligible=False, release_eligible=False, original_failure_overturned=False)

