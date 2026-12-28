"""Independent arithmetic checks on one probe's complete classic project phases.

Use fresh process traces and raw output rows only. Keep legacy TTFT separate
from process launch, and exclude partial generations from completed work.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
from statistics import mean


HERE = Path(__file__).resolve().parent
helpers = runpy.run_path(str(HERE / "support.py"))
check, parse, compact, fields, positive = (helpers[k] for k in ("check", "parse", "compact", "fields", "positive"))
ROW, GIB = 46080, 1 << 30
FIXTURE = "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7"
DRIVER = "63bbb95d1e0add8dac04a3f9f905aa27c153b0b4589724424deaf75ef257178e"
HOST = dict(device="Apple M5 Pro", os="27.2", ram=48*GIB)
BASE = ["baseline", "agent_a", "agent_b", "chat"]
EDITS = ["edit_before", "edit_at", "edit_after", "changed_width"]
OTHER = ["unrelated", "foreign_scope", "chat_short"]
SAVE = ["save", "baseline"]
PHASES = {
    "controls": [["fresh", x] for x in BASE],
    "restart": [SAVE, ["restored", "baseline"], ["restored", "agent_a"],
                ["restored", "edit_at"], ["fresh", "edit_at"]],
    "repeat": [SAVE, ["fresh", "agent_a"], ["restored", "agent_a"], ["restored", "agent_b"], ["fresh", "agent_b"]],
    "miss": [SAVE, ["restored", "changed_width"], ["damaged", "agent_a"], ["absent", "agent_a"]],
    "agents": [[m, *BASE] for m in ("independent", "shared", "live")],
    "reverse": [[m, "baseline", "agent_b", "agent_a", "chat"] for m in ("live", "shared", "independent")],
    "cancel": [["shared", *BASE, "prefill/agent_a", "agent_b", "agent_a", "decode/agent_b", "agent_a", "agent_b"]],
    "short": [["fresh", "chat_short"], ["shared", "chat_short"]],
    "edits": [["fresh", x] for x in EDITS] + [["shared", "baseline", *EDITS]],
    "isolation": [["fresh", x] for x in OTHER] +
                 [["shared", "baseline", "agent_a", "foreign_scope", "unrelated", "chat_short"]],
}


def sha(raw):
    return sha256(raw).hexdigest()


def pinned(path, pin):
    raw = path.read_bytes()
    check(sha(raw) == pin, "changed registered file")
    return raw


def aligned(rows):
    return (rows+511)//512 * 512


def resident(total, mapped):
    def columns(values):
        dirty, compressed, clean, reclaim, wired = values
        check(all(type(v) is int and v >= 0 for v in values) and compressed <= dirty, "invalid counters")
        return dirty - compressed + clean + reclaim, wired

    base, wired = columns(total)
    part, gpu = columns(mapped)
    check(part <= base and gpu <= wired and max(base, wired) > 0, "impossible mapped or total sample")
    return max(wired, base - part + max(part, gpu))


def process(trace, rows, spec, binary):
    duration, power = trace["elapsed_s"], trace["power_start"]
    polls, misses = trace["samples"], trace["missed"]
    fields(trace, "monitor", command=spec, power_end=power, swapouts=0, binary_sha256=binary,
           attempted=len(polls)+len(misses))
    check(power in ("Battery Power", "AC Power") and positive(duration) and positive(trace["wall_s"])
          and abs(duration-trace["wall_s"]) < .1 and polls, "power, clock or missing samples")
    times = [p["seconds"] for p in polls]
    all_times = sorted([0, *times, *misses])
    check(all(positive(t) for t in all_times[1:]) and times == sorted(times) and misses == sorted(misses)
          and all_times[-1] <= duration+1e-6 and all(b-a >= .749 for a,b in zip(all_times, all_times[1:])),
          "bad poll times")
    estimates = []
    for p in polls:
        parts = []
        for label in ("TOTAL", "mapped file"):
            m = p["rows"][label]
            parts.append([m[k+"_bytes"] for k in ("dirty", "swapped_or_compressed", "clean", "reclaimable", "wired")])
            d, c, clean, reclaim, _ = parts[-1]
            fields(m, "resident arithmetic", resident_bytes=d-c+clean+reclaim)
        estimates.append(resident(*parts))
    peak = max(estimates)
    fields(trace, "peak mismatch", sampled_peak_bytes=peak)
    entry, init = rows[0]["entry_from_spawn_s"], rows[0]["initialize_s"]
    check(positive(entry) and positive(init), "invalid initialization")
    end = entry+init
    for i, r in enumerate(rows):
        fields(r, "process start", entry_from_spawn_s=entry, initialize_s=init)
        start, wall, prep = r["request_from_spawn_s"], r["wall_s"], r["prepare_s"]
        check(all(positive(t) for t in (start, wall, prep, r["since_entry_s"])) and
              start+1e-8 >= end+prep, "overlapping requests")
        end = entry+r["since_entry_s"]
        check(-1e-8 <= end-start-wall < .01 and end <= duration, "inconsistent process endpoint")
        if r["ids"]:
            first, visible, last = r["ttft_s"], r["visible_s"], r["total_s"]
            check(positive(first) and positive(last) and first <= last <= wall and
                  (visible is None or positive(visible) and first <= visible <= last), "invalid visible clock")
        else:
            fields(r, "empty turn", total_s=0, ttft_s=None, visible_s=None)
        if i or r["visible_s"] is None:
            fields(r, "spurious launch claim", spawn_visible_s=None)
        else:
            check(positive(r["spawn_visible_s"]) and abs(start+r["visible_s"]-r["spawn_visible_s"]) < 1e-8,
                  "launch time omitted or counted twice")
    completed = sum(not r["cancelled"] for r in rows)
    return dict(power=power, elapsed_s=duration, sampled_peak_bytes=peak, sampled_below_12_gib=peak < 12*GIB,
                samples=len(polls), missed=len(misses), possible_exit_miss=bool(misses and misses[-1] >= end
                and misses[-1] == all_times[-1]), requests=len(rows), completed=completed,
                completed_per_minute=60*completed/duration, completed_ids_per_s=64*completed/duration)


def restore(r, mode, case, count):
    width, cap = case["width"], case["project_tokens"]
    check(positive(r["fingerprint_s"]), "missing fingerprint interval")
    if mode == "save":
        fields(r, "save size", archive_write_bytes=52+cap*ROW+1180*(cap//width))
        check(positive(r["write_s"]) and r["wall_s"] >= r["total_s"]+r["write_s"]+r["fingerprint_s"],
              "save interval outside turn")
        return
    fields(r, "loaded rows", restored_tokens=count)
    check(positive(r["restore_s"]) and r["fingerprint_s"]+r["restore_s"] <= r["ttft_s"],
          "restore interval outside first token")
    if mode != "restored":
        fields(r, "rejected read", reason="archive unavailable or rejected")
        check("archive_read_bytes" not in r, "false completed read")
    else:
        # 52-byte header, 60-byte ID record, 40 layers with 28 bytes framing each.
        size = 52+count*ROW+1180*(count//width)+60*int(0 < count < cap)
        fields(r, "read size", archive_read_bytes=size, reason="" if count else "no compatible prefix")


def inspect(rows, spec, stem, cases):
    mode = spec[0]
    public = reserved = 0
    slots, scope = {}, None
    for i, (key, r) in enumerate(zip(spec[1:], rows, strict=True)):
        cancel, _, name = key.rpartition("/")
        case = cases[name]
        n, width, cap = (case[k] for k in ("length", "width", "project_tokens"))
        count = case["expected_reuse"] if (mode == "restored" or i and mode in ("shared", "live")) else 0
        route = "shared" if mode == "save" else mode
        if mode in ("damaged", "absent") or mode == "restored" and not count:
            route = "fallback"
        fields(r, stem, case=name, route=route, size=case["size"], sequence=i, run=f"{stem}-{i}",
               length=n, prompt_sha256=case["sha256"], audit=True, cancelled=bool(cancel))
        ids = r["ids"]
        check(type(ids) is list and len(ids) == {"":64, "prefill":0, "decode":4}[cancel]
              and all(type(v) is int and 0 <= v < 151936 for v in ids), "bad prediction count or ID")
        if cancel:
            fields(r, "cancellation", reason=cancel, preserved=True)
            check(not {"cache_sha256", "cache_bytes", "reused", "processed", "allocated_bytes"}.intersection(r),
                  "cancelled result claims committed state")
            continue
        fields(r, "active KV", cache_bytes=(n+63)*ROW, reused=count, processed=n-count)
        check(re.fullmatch("[a-f0-9]{64}", r["cache_sha256"]) and r["cache_sha256"] != "0"*64, "cache digest")
        if mode in ("save", "damaged", "absent", "restored"):
            restore(r, mode, case, count)
        else:
            fields(r, "unexpected failure", reason="")
        if mode in ("fresh", "live"):
            fields(r, "private allocation", allocated_bytes=aligned(n+64+1024)*ROW)
            continue
        changed = scope is not None and scope != case["project"]
        if changed:
            fields(r, "scope rejection", wrong_scope_rejected=True, reused=0)
            slots.clear()
        used = count
        if not i or changed:
            scope = case["project"]
            reserved = 0 if mode == "independent" else cap//width*width
            public = count if route == "restored" else reserved
            used = public
        private = n+63-used
        slots[{"agent_b":1,"chat":2}.get(case["session"],0)] = private
        fields(r, "retained KV", prefix_used=used, shared_tokens=public, shared_bytes=public*ROW,
               current_private_bytes=private*ROW, private_bytes=sum(slots.values())*ROW,
               allocated_bytes=(aligned(reserved)+sum(aligned(v+1) for v in slots.values()))*ROW)


def launches(rows, controls, monitors, specs):
    local = {r["case"]:r for r in rows if r["route"] == "fresh"}
    def proc(r):
        return monitors[r["run"].rsplit("-",1)[0]]
    result = []
    for spec, r in zip(specs, rows, strict=True):
        if r["route"] == "fresh":
            continue
        control = local.get(r["case"]) or controls[r["case"]]
        a, b = [s["request_from_spawn_s"]+s["visible_s"] if s["visible_s"] is not None else None
                for s in (control, r)]
        same = proc(r)["power"] == proc(control)["power"]
        result.append(dict(run=r["run"], case=r["case"], reference=control["run"], route=r["route"],
                           operation=spec[0], reason=r["reason"], fingerprint_s=r["fingerprint_s"],
                           transfer_s=r.get("write_s", r.get("restore_s")),
                           power=proc(r)["power"],
                           reused=r["reused"], launch_visible_s=b, fresh_launch_visible_s=a,
                           same_power=same, saved_pct=100*(1-b/a) if same and a and b else None,
                           elapsed_s=proc(r)["elapsed_s"], fresh_elapsed_s=proc(control)["elapsed_s"],
                           archive_bytes=r.get("archive_read_bytes", r.get("archive_write_bytes"))))
    # Charge a complete initial save or a complete initial fresh read. Stop
    # the subsequent visit at visible text on both paths.
    save = result[0]
    for pair in result[1:]:
        if not (pair["power"] == save["power"] and pair["same_power"] and save["same_power"] and pair["launch_visible_s"]
                and pair["fresh_launch_visible_s"]):
            continue
        fresh = save["fresh_elapsed_s"] + pair["fresh_launch_visible_s"]
        reopen = save["elapsed_s"] + pair["launch_visible_s"]
        pair.update(two_visits_saved_pct=100*(1-reopen/fresh))
    return result


def crosscheck(folders, pin=None, tokenizer=None):
    data = parse(pinned(HERE.parents[1]/"docs/prefill/project-verification/manifest.json", FIXTURE))
    if tokenizer:
        tokenizer = helpers["replay_tokenizer"](pinned(tokenizer, data["profile_sha256"]["tokenizer.json"]))
    evidence, phases, summary, controls, signatures = {}, {}, {}, {}, {}
    first = None
    for folder in sorted(folders):
        def raw(name):
            content = (folder/name).read_bytes()
            evidence[folder.name+"/"+name] = sha(content)
            return content
        plan = parse(raw("plan.json"))
        n, phase, binary = plan["size"], plan["phase"], plan["binary_sha256"]
        first = first or (n, binary)
        check(first == (n, binary) and n in (8192,32704) and re.fullmatch("[a-f0-9]{64}",binary)
              and binary != "0"*64 and folder.name == f"{n}-{phase}" and phase not in phases, "wrong or mixed study")
        schedule = PHASES[phase]
        fields(plan, "control", manifest_sha256=FIXTURE, model=data["profile_sha256"], driver_sha256=DRIVER,
               platform=HOST, schedule=schedule, cache_policy="warm files, new process for each command")
        cases = {c["name"]: c for c in data["cases"] if c["size"] == n}
        rows = phases[phase] = [parse(line) for line in raw("results.jsonl").splitlines()]
        check(len(rows) == sum(len(s)-1 for s in schedule), "partial or extra rows")
        names = [f"{folder.name}-{i:02}.trace.json" for i in range(len(schedule))]
        check(sorted(p.name for p in folder.glob("*.trace.json")) == names, "missing or extra process")
        procs, at = {}, 0
        for spec, name in zip(schedule, names, strict=True):
            group = rows[at:at+len(spec)-1]
            at += len(group)
            inspect(group, spec, name.split(".")[0], cases)
            m = process(parse(raw(name)), group, spec, binary)
            if phase in ("agents", "reverse"):
                m.update(final_retained_bytes=group[-1]["allocated_bytes"],
                         mean_agent_ttft_s=mean(r["ttft_s"] for r in group[1:3]))
            procs[name.split(".")[0]] = m
        for r in rows:
            if r["route"] == "fresh" and (phase == "controls" or r["case"] not in controls):
                controls[r["case"]] = r
        summary[phase] = dict(processes=procs, sampled_peak_gib=max(v["sampled_peak_bytes"] for v in procs.values())/GIB)
    checksum = sha((compact(evidence)+"\n").encode())
    check(pin is None or checksum == pin, "changed evidence")
    check("controls" in phases, "fresh controls required")
    monitors = {k:m for part in summary.values() for k,m in part["processes"].items()}
    outputs = {}
    for phase, rows in phases.items():
        if phase in ("restart", "repeat", "miss"):
            summary[phase]["launches"] = launches(rows, controls, monitors, PHASES[phase])
            restored = sum(r["route"] == "restored" for r in rows)
            summary[phase].update(restored_pairs=restored, matched_restored_ids=64*restored)
        for r in rows:
            c = controls[r["case"]]
            check(r["ids"] == c["ids"][:len(r["ids"])], "fresh prediction mismatch")
            if r["cancelled"]:
                continue
            fields(r, "active KV parity", cache_sha256=c["cache_sha256"])
            outcome = (r["cache_sha256"], r["ids"])
            check(outputs.setdefault(r["prompt_sha256"], outcome) == outcome, "same input changed output")
            check(signatures.setdefault(r["cache_sha256"], r["prompt_sha256"]) == r["prompt_sha256"],
                  "repeated cache across different prompts")
        compared = sum(not r["cancelled"] and r["route"] != "fresh" for r in rows)
        summary[phase].update(completed_nonfresh=compared, matching_caches=compared, matched_ids=64*compared,
                              cancelled=sum(r["cancelled"] for r in rows),
                              cancelled_partial_ids=sum(len(r["ids"]) for r in rows if r["cancelled"]))
    qualities = None
    if tokenizer:
        qualities = {}
        for r in phases["controls"]:
            stop = next((i for i,v in enumerate(r["ids"]) if v in (151643,151645)),64)
            text = tokenizer.decode(r["ids"][:stop], skip_special_tokens=True).strip()
            expected = cases[r["case"]]["expected"]
            runs = re.findall(r"(?<!\d)\d{6}(?!\d)", text)
            qualities[r["case"]] = dict(exact=text.split() == expected, fields=len(expected),
                                         correct=sum(a==b for a,b in zip(runs, expected)),
                                         private_present=expected[-1] in runs,
                                         private_at_position=len(runs)>=len(expected) and runs[len(expected)-1]==expected[-1])
    processes = list(monitors.values())
    pairs = sum(p["completed_nonfresh"] for p in summary.values())
    return dict(size=n, binary_sha256=binary, evidence_sha256=checksum, phases=summary, quality_controls=qualities,
                pending=sorted(PHASES.keys()-phases.keys()), power=sorted({p["power"] for p in processes}),
                sampled_peak_gib=max(p["sampled_peak_bytes"] for p in processes)/GIB,
                samples=sum(p["samples"] for p in processes), missed=sum(p["missed"] for p in processes),
                nonfresh_pairs=pairs, matched_ids=64*pairs, matching_caches=pairs,
                swapouts=0, release_qualified=False)


def legacy(docs):
    """Compute the earlier scheduling decision from registered timing and audit rows."""
    root = docs / "scheduling"
    index = pinned(root/"SHA256SUMS", "c88e58645724fca120da3988e3319625b3a10b06896cad4f27f06216a0938bca")
    pins = {path:h for h,path in (line.split("  ",1) for line in index.decode().splitlines())}
    def get(path):
        return parse(pinned(root/path, pins[path]))

    note = {}
    for n, audit in [(8192, "94a61f3ccede6de11523712e28d0e7ab7863f3715e272e80d2bf2c3b3305a4b1"),
                     (32704, "1b47f49512113e1a20268ff036c5979bdfb56875df180a962545179b794ce8aa")]:
        archive = parse(pinned(docs/f"low-precision/m5/audit-original-{n}.json", audit))
        folder = f"m5/{n}"
        memory = get(folder+"/memory.json")["traces"]
        routes = ["original","current","matrix"] + (["attention","combined"] if n == 32704 else [])
        timings, controls, stats = {}, {}, {}
        for route in routes:
            readings, peaks = [], []
            for task in ("dictionary","logbook"):
                name = f"{task}-{route}-{n}"
                source = ("m5/original" if route == "original" else folder)+"/"+name
                row, clock = get(source+".json"), get(source+".clock.json")
                fields(clock, "power", start_power="Battery Power", end_power="Battery Power")
                ids = row["token_ids"]
                fields(row, "old timing", n=n, document=task, active_count=64, completed=True, cache_bits=4,
                       reused_tokens=0, swapouts_pages=0, tokens_sha256=sha(compact(ids).encode()))
                same = (ids, row["prompt_sha256"], row["correct_positions"], row["exact_answer"])
                check(len(ids) == 64 and controls.setdefault(task, same) == same, "legacy prediction mismatch")
                trace = get(source+".samples.json") if route == "original" else memory[name]
                peak = max(resident(sample[2:7], sample[7:]) for sample in trace)/GIB
                check(abs(peak-row["peak_gib"]) < 1e-8, "legacy peak")
                readings.append(row["ttft_s"])
                peaks.append(peak)
            if route != "original":
                diag = get(f"{folder}/audit-{route}-{n}.json")
                fields(diag, "dictionary audit", active_bytes=n*ROW, cache_sha256=archive["cache_sha256"],
                       token_ids=controls["dictionary"][0], prompt_sha256=controls["dictionary"][1])
            timings[route] = readings
            stats[route] = dict(mean_first_id_s=mean(readings), peak_gib=max(peaks),
                                saved_vs_original_pct=100*(1-mean(readings)/mean(timings["original"])))
        wins = sum(a<b for route in routes[2:] for a,b in zip(timings[route], timings["current"]))
        note[n] = dict(routes=stats, candidate_wins=wins, candidate_pairs=2*len(routes[2:]),
                       matched_candidate_ids=128*len(routes[2:]), matched_candidate_audits=len(routes[2:]),
                       archived_fields_correct=sum(c[2] for c in controls.values()), fields=16,
                       thirty_pct_target_s=.70*mean(timings["original"]), sixty_pct_target_s=.40*mean(timings["original"]))
    return note


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--pin", help="Expected SHA-256 of the compact sorted file digest map plus newline")
    p.add_argument("--tokenizer", type=Path, help="Rescore the four fresh controls with tokenizers 0.22.2")
    p.add_argument("--legacy", type=Path, help="Optional docs/prefill root containing the earlier scheduling study")
    args = p.parse_args()
    try:
        result = crosscheck(args.folders, args.pin, args.tokenizer)
        if args.legacy:
            result["earlier_battery_ttft"] = legacy(args.legacy)
    except helpers["Invalid"] as error:
        raise SystemExit(str(error)) from None
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        raise SystemExit("Missing or invalid classic evidence") from None
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
