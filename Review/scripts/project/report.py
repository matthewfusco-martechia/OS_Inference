"""CPU replay of closed project-session phases, excluding the separate chat scheduler.

    python -I -B scripts/project/report.py --tokenizer PATH [--pin SHA256] PHASE_DIR ...

Supply one probe build per report. Each listed phase must match its entire
registered schedule. Omitted phases and unavailable fresh controls stay pending.
The optional pin covers all measured files, including their relative paths.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import mean
import sys


verify = runpy.run_path(str(Path(__file__).with_name("verify.py")))
work = verify["workload"]
check, parse, positive = (verify[k] for k in ("check", "parse", "positive"))
fields, compact = (verify["helpers"][k] for k in ("fields", "compact"))
DRIVER = "63bbb95d1e0add8dac04a3f9f905aa27c153b0b4589724424deaf75ef257178e"
HOST = {"device": "Apple M5 Pro", "os": "27.2", "ram": 48 << 30}
ROW = 46080
LIMIT = 12 << 30
SESSIONS = ("independent", "shared", "live")
NAMES = ["baseline", "agent_a", "agent_b", "chat"]
EDITS = ["edit_before", "edit_at", "edit_after", "changed_width"]
FOREIGN = ["unrelated", "foreign_scope", "chat_short"]
PHASES = {
    "controls": [["fresh", name] for name in NAMES],
    "agents": [[route, *NAMES] for route in SESSIONS],
    "reverse": [[route, "baseline", "agent_b", "agent_a", "chat"] for route in reversed(SESSIONS)],
    "cancel": [["shared", *NAMES, "prefill/agent_a", "agent_b", "agent_a",
                "decode/agent_b", "agent_a", "agent_b"]],
    "restart": [["save", "baseline"], ["restored", "baseline"], ["restored", "agent_a"],
                ["restored", "edit_at"], ["fresh", "edit_at"]],
    "repeat": [["save", "baseline"], ["fresh", "agent_a"], ["restored", "agent_a"],
               ["restored", "agent_b"], ["fresh", "agent_b"]],
    "edits": [["fresh", name] for name in EDITS] + [["shared", "baseline", *EDITS]],
    "miss": [["save", "baseline"], ["restored", "changed_width"], ["damaged", "agent_a"],
             ["absent", "agent_a"]],
    "isolation": [["fresh", name] for name in FOREIGN] +
                 [["shared", "baseline", "agent_a", "foreign_scope", "unrelated", "chat_short"]],
    "short": [["fresh", "chat_short"], ["shared", "chat_short"]],
}


def integer(x):
    return type(x) is int and x >= 0


def load_phase(folder, evidence):
    def read(name):
        raw = (folder / name).read_bytes()
        evidence[folder.name + "/" + name] = sha256(raw).hexdigest()
        return raw

    plan = parse(read("plan.json"))
    matches = [k for k, schedule in PHASES.items() if plan["schedule"] == schedule]
    check(len(matches) == 1, "unregistered schedule")
    phase, size, binary = matches[0], plan["size"], plan["binary_sha256"]
    check(type(size) is int and size in work["SIZES"] and folder.name == f"{size}-{phase}",
          "wrong size or phase directory")
    check(type(binary) is str and len(binary) == 64 and all(v in "0123456789abcdef" for v in binary)
          and binary != "0"*64, "invalid probe digest")
    expected = dict(platform=HOST, binary_sha256=binary, driver_sha256=DRIVER, size=size, phase=phase,
                    manifest_sha256=verify["MANIFEST_PIN"], model=work["prior"]["PROFILE"],
                    schedule=PHASES[phase], cache_policy="warm files, new process for each command")
    check(compact(plan) == compact(expected), "changed plan " + folder.name)
    names = [f"{folder.name}-{i:02}.trace.json" for i in range(len(plan["schedule"]))]
    check(sorted(p.name for p in folder.glob("*.trace.json")) == names, "missing or unexpected process trace")
    raw = read("results.jsonl")
    rows = [parse(line) for line in raw.splitlines()]
    check(len(rows) == sum(len(spec)-1 for spec in plan["schedule"]), "incomplete or extra requests")
    return size, phase, binary, rows, [parse(read(name)) for name in names]


def estimate(sample):
    """Reconstruct resident memory with mapped pages counted once per observation."""
    counters = sample["rows"]
    check(set(sample) == {"rows", "seconds"} and {"TOTAL", "mapped file"} <= set(counters)
          <= {"TOTAL", "mapped file", "IOKit", "IOKit (graphics)"}, "missing or unexpected memory counters")
    for c in counters.values():
        check(set(c) == {"dirty_bytes", "swapped_or_compressed_bytes", "clean_bytes", "reclaimable_bytes",
                         "resident_bytes", "wired_bytes"} and all(integer(v) for v in c.values()), "counter types")
        active = c["dirty_bytes"] - c["swapped_or_compressed_bytes"]
        check(active >= 0 and c["resident_bytes"] == active + c["clean_bytes"] + c["reclaimable_bytes"],
              "resident columns do not add up")
    total, mapped = counters["TOTAL"], counters["mapped file"]
    check(mapped["resident_bytes"] <= total["resident_bytes"] and mapped["wired_bytes"] <= total["wired_bytes"],
          "mapped counters exceed process totals")
    adjusted = total["resident_bytes"] + max(0, mapped["wired_bytes"] - mapped["resident_bytes"])
    peak = max(total["wired_bytes"], adjusted)
    check(peak > 0, "empty memory sample")
    return peak


def process(trace, spec, binary, last):
    fields(trace, "trace", command=spec, binary_sha256=binary, swapouts=0)
    elapsed, wall = trace["elapsed_s"], trace["wall_s"]
    check(positive(elapsed) and positive(wall) and abs(elapsed-wall) < .1 and elapsed >= last,
          "invalid process clocks or sleep")
    power = trace["power_start"]
    check(power in ("Battery Power", "AC Power") and trace["power_end"] == power, "unexpected power change")
    samples, misses = trace["samples"], trace["missed"]
    check(type(samples) is list and type(misses) is list, "invalid poll arrays")
    fields(trace, "polls", attempted=len(samples)+len(misses))
    times = [s["seconds"] for s in samples]
    check(all(positive(t) and t <= elapsed + 1e-6 for t in times+misses)
          and times == sorted(times) and misses == sorted(misses), "invalid poll times")
    ordered = sorted(times+misses)
    check(all(b-a >= .749 for a, b in zip([0]+ordered, ordered)), "overlapping memory polls")
    peak = max(map(estimate, samples), default=0)
    fields(trace, "memory", sampled_peak_bytes=peak)
    # The sampler cannot establish process exit at the instant of a failed poll.
    # Only the last failure, after the last response, can be a terminal race.
    terminal = int(bool(misses) and misses[-1] == ordered[-1] and misses[-1]+1e-6 >= last)
    return dict(command=spec, elapsed_s=elapsed, wall_s=wall, power=power, swapouts=0,
                sampled_peak_bytes=peak or None, samples=len(samples), missed_polls=len(misses),
                possible_exit_polls=terminal, other_missed_polls=len(misses)-terminal,
                sampled_below_12_gib=peak < LIMIT if peak else None)


def clocks(row, previous):
    entry, start, end = (row[k] for k in ("entry_from_spawn_s", "request_from_spawn_s", "since_entry_s"))
    init, prep, wall = (row[k] for k in ("initialize_s", "prepare_s", "wall_s"))
    check(all(positive(x) for x in (entry, start, end, init, prep, wall)) and
          0 <= entry+end-(start+wall)+1e-8 < .01, "inconsistent spawn and request clocks")
    peak = row["peak_mlx_bytes"]
    check(integer(peak) and peak > 0, "invalid MLX peak")
    if previous:
        fields(row, "same process", entry_from_spawn_s=previous["entry_from_spawn_s"],
               initialize_s=previous["initialize_s"])
        check(peak >= previous["peak_mlx_bytes"], "decreasing lifetime peak")
    check(start >= entry + (previous["since_entry_s"] if previous else init) + prep - 1e-8,
          "request overlaps setup or a preceding request")
    total, visible, token = row["total_s"], row["visible_s"], row["ttft_s"]
    if row["ids"]:
        check(positive(total) and positive(token) and token <= total <= wall and
              (visible is None or positive(visible) and token <= visible <= total), "invalid delivery times")
    else:
        check(type(total) in (float, int) and total == 0 and visible is None and token is None, "cancel clocks")
    spawn = row["spawn_visible_s"]
    if previous is None and visible is not None:
        check(positive(spawn) and abs(start+visible-spawn) <= 1e-8, "incorrect spawn-to-visible time")
    else:
        check(spawn is None, "unexpected spawn measurement")
    return entry + end


def pitch(x):
    return (x + 511)//512 * 512


def retained(row, case, state):
    """Model the single immutable mapping and the latest suffix in each private slot."""
    route, length = row["route"], row["length"]
    if route in ("fresh", "live"):
        fields(row, "control allocation", allocated_bytes=pitch(length+64+1024)*ROW)
        return
    if case["project"] != state.get("project"):
        state.clear()
        state.update(project=case["project"], public=0, reserved=0, private={})
    slot = {"agent_b": 1, "chat": 2}.get(case["session"], 0)
    if row["cancelled"]:
        check(slot in state["private"], "no committed branch before cancellation")
        return
    used = row["reused"]
    if not state["public"] and route != "independent":
        cap = case["project_tokens"] // case["width"] * case["width"]
        # A partial restore allocates the entire allowed pitch before discovering the edit.
        state["reserved"] = pitch(cap)
        state["public"] = used if route == "restored" else cap
        used = state["public"]
    check(used <= min(case["project_tokens"], state["public"]), "private rows in a public prefix")
    rows = length+63-used
    state["private"][slot] = rows
    retained_rows = sum(state["private"].values())
    allocated = state["reserved"] + sum(pitch(v+1) for v in state["private"].values())
    fields(row, "retained KV", prefix_used=used, shared_tokens=state["public"],
           shared_bytes=state["public"]*ROW, current_private_bytes=rows*ROW,
           private_bytes=retained_rows*ROW, allocated_bytes=allocated*ROW)


def archive(row, mode, case):
    count, width = row["reused"], case["width"]
    miss = mode in ("damaged", "absent") or case["name"] == "changed_width"
    expected = "fallback" if miss else "restored"
    if mode == "save":
        chunks = case["project_tokens"]//width
        fields(row, "save", route="shared", archive_write_bytes=52+chunks*(60+40*(1152*width+28)))
        check(positive(row["fingerprint_s"]) and positive(row["write_s"]) and
              row["total_s"] + row["fingerprint_s"] + row["write_s"] <= row["wall_s"], "save clock")
    else:
        fields(row, "restore", route=expected, restored_tokens=count)
        check(positive(row["fingerprint_s"]) and positive(row["restore_s"]) and
              row["fingerprint_s"]+row["restore_s"] <= row["ttft_s"], "restore clock")
        if mode in ("damaged", "absent"):
            fields(row, "rejection", reason="archive unavailable or rejected", reused=0)
            check("archive_read_bytes" not in row, "unexpected successful import")
        elif miss:
            fields(row, "width miss", reason="no compatible prefix", reused=0, archive_read_bytes=52)
        else:
            check(count > 0 and count == case["expected_reuse"], "missing restore")
            # One additional token sequence record is read to detect a partial edit.
            size = 52 + (count//width)*(60+40*(1152*width+28)) + (60 if count < case["project_tokens"] else 0)
            fields(row, "archive extent", archive_read_bytes=size)


BASE = set(("run size case length prompt_sha256 route ids sequence audit cancelled reason initialize_s prepare_s "
            "ttft_s visible_s total_s wall_s since_entry_s request_from_spawn_s entry_from_spawn_s spawn_visible_s "
            "peak_mlx_bytes").split())
COMPLETE = set("reused processed allocated_bytes cache_sha256 cache_bytes".split())
PRIVATE = set("current_private_bytes private_bytes shared_tokens shared_bytes prefix_used".split())


def request(row, label, seq, spec, size, previous, state, index, tok):
    mode, name = spec[0], spec[seq+1]
    cancel, _, name = name.rpartition("/")
    fields(row, label, run=f"{label}-{seq}", sequence=seq, size=size, case=name, audit=True,
           cancelled=bool(cancel))
    expected = BASE.copy()
    if cancel:
        fields(row, label, reason=cancel, preserved=True)
        check(len(row["ids"]) == (4 if cancel == "decode" else 0), "wrong cancellation point")
        expected.add("preserved")
    else:
        expected.update(COMPLETE)
        if mode not in ("live", "fresh"):
            expected.update(PRIVATE)
    if mode == "live" and previous:
        fields(row, label, prior_case=previous["case"])
        expected.add("prior_case")
    if name == "foreign_scope" and mode == "shared":
        fields(row, label, wrong_scope_rejected=True)
        expected.add("wrong_scope_rejected")
    case = index[size, name]
    if mode in ("save", "restored", "damaged", "absent"):
        archive(row, mode, case)
        expected.update(("fingerprint_s", "write_s", "archive_write_bytes") if mode == "save"
                        else ("fingerprint_s", "restore_s", "restored_tokens"))
        if mode == "restored":
            expected.add("archive_read_bytes")
    else:
        fields(row, label, route=mode)
    if not cancel and row["route"] != "fallback":
        fields(row, label, reason="")
    check(set(row) == expected, "unexpected evidence fields " + row["run"])
    _, score = verify["validate"](row, index, tok, label)
    check(score["visible"] == (row["visible_s"] is not None), "incorrect visible state")
    retained(row, case, state)
    return clocks(row, previous), score


def sessions(commands):
    """Compare the same two private requests, including the initial read separately."""
    result = {}
    for proc in commands:
        rows = proc["requests"]
        agents = rows[1:3]
        final = rows[-1]
        # Request timers exclude diagnostics. Process elapsed includes auditing and initialization.
        result[proc["command"][0]] = dict(
            power=proc["power"], seed_ttft_s=rows[0]["ttft_s"], chat_ttft_s=final["ttft_s"],
            agents_mean_ttft_s=mean(r["ttft_s"] for r in agents),
            agents_mean_visible_s=mean(r["visible_s"] for r in agents)
                if all(r["visible_s"] is not None for r in agents) else None,
            agents_total_s=sum(r["total_s"] for r in agents), all_requests_s=sum(r["total_s"] for r in rows),
            process_s=proc["elapsed_s"], peak_bytes=proc["sampled_peak_bytes"],
            processed=sum(r["processed"] for r in rows), retained_kv_bytes=final["allocated_bytes"],
            retained_payload_bytes=final.get("shared_bytes", 0) + final.get("private_bytes", final["cache_bytes"]))
    shared = result["shared"]
    versus = {}
    for kind in ("independent", "live"):
        base = result[kind]
        versus[kind] = dict(same_power=base["power"] == shared["power"],
            agent_ttft_saved_s=base["agents_mean_ttft_s"]-shared["agents_mean_ttft_s"],
            all_requests_saved_s=base["all_requests_s"]-shared["all_requests_s"],
            process_saved_s=base["process_s"]-shared["process_s"],
            retained_kv_saved_bytes=base["retained_kv_bytes"]-shared["retained_kv_bytes"])
    return dict(routes=result, shared_vs=versus)


def memory(procs):
    peak = max((p["sampled_peak_bytes"] or 0 for p in procs), default=0)
    missing = [p["command"] for p in procs if not p["samples"]]
    return dict(sampled_peak_bytes=peak or None,
                sampled_below_12_gib=(False if peak >= LIMIT else None if missing or not peak else True),
                missing_memory=missing, samples=sum(p["samples"] for p in procs),
                missed_polls=sum(p["missed_polls"] for p in procs),
                possible_exit_polls=sum(p["possible_exit_polls"] for p in procs),
                other_missed_polls=sum(p["other_missed_polls"] for p in procs))


def restart(commands, controls):
    # Include every process. Save's visible time precedes its actual write.
    saved = commands[0]["requests"][0]
    results = []
    for command in commands:
        row, = command["requests"]
        if command["command"][0] == "fresh":
            continue
        case = row["case"]
        paired = next((p["requests"][0] for p in commands if p["command"] == ["fresh", case]), controls.get(case))
        visible = row["spawn_visible_s"]
        fresh = paired["spawn_visible_s"] if paired else None
        results.append(dict(case=case, operation=command["command"][0], route=row["route"],
                            power=command["power"], reused=row["reused"], reason=row["reason"],
                            elapsed_s=command["elapsed_s"], spawn_visible_s=visible,
                            fresh_run=paired["run"] if paired else None, fresh_spawn_visible_s=fresh,
                            fresh_saved_s=fresh-visible if fresh and visible else None,
                            save_to_restore_saved_s=saved["spawn_visible_s"]-visible
                            if case == saved["case"] and row["route"] == "restored"
                            and saved["spawn_visible_s"] and visible else None))
    return results


def replay(size, phases, binary, index, tok, digests):
    controls, observed, issues, reports, pairs = {}, [], [], {}, {}
    outputs = {}
    for phase, schedule in PHASES.items():
        if phase not in phases:
            continue
        rows, traces = phases[phase]
        commands = []
        cursor = 0
        for number, spec in enumerate(schedule):
            label = f"{size}-{phase}-{number:02}"
            previous, state, details = None, {}, []
            command = rows[cursor:cursor+len(spec)-1]
            cursor += len(command)
            for seq, row in enumerate(command):
                last, score = request(row, label, seq, spec, size, previous, state, index, tok)
                previous = row
                if score["foreign_anywhere"] or score["foreign_visible"]:
                    issues.append(dict(run=row["run"], issue="foreign synthetic ticket"))
                if not row["cancelled"]:
                    key = row["cache_sha256"]
                    if digests.setdefault(key, row["prompt_sha256"]) != row["prompt_sha256"]:
                        issues.append(dict(run=row["run"], issue="cache digest repeated across prompts"))
                    # baseline and foreign_scope intentionally supply byte-identical inputs.
                    result = key, row["ids"]
                    if outputs.setdefault(row["prompt_sha256"], result) != result:
                        issues.append(dict(run=row["run"], issue="inconsistent output on identical prompt"))
                if row["route"] == "fresh":
                    controls.setdefault(row["case"], row)
                detail = {k: row[k] for k in sorted(row.keys() - {"ids", "audit", "size", "prompt_sha256"})}
                detail.update(quality=score, predictions=len(row["ids"]))
                details.append(detail)
                observed.append((row, detail))
            proc = process(traces[number], spec, binary, last)
            proc["requests"] = details
            commands.append(proc)
            if phase == "cancel":
                # Both cancelled slots have an intervening successful turn by the other agent.
                for seq in (4, 7):
                    retry = command[seq+2]
                    details[seq]["retry"] = retry["run"]
                    first = command[1 if seq == 4 else 2]
                    if (retry["cache_sha256"], retry["ids"]) != (first["cache_sha256"], first["ids"]):
                        issues.append(dict(run=retry["run"], issue="post-cancel branch divergence"))
        reports[phase] = commands
        if phase in ("agents", "reverse"):
            pairs[phase] = sessions(commands)

    pending, matched, compared, caches = set(), 0, 0, 0
    for row, detail in observed:
        control = controls.get(row["case"])
        if control is None:
            pending.add(row["case"])
            continue
        if control is row:
            continue
        detail["fresh_run"] = control["run"]
        diff = [i for i, token in enumerate(row["ids"]) if token != control["ids"][i]]
        if diff:
            issues.append(dict(run=row["run"], issue="prediction differs from fresh", first_index=diff[0]))
        if row["cancelled"]:
            continue
        same = control["cache_sha256"] == row["cache_sha256"]
        if not same:
            issues.append(dict(run=row["run"], issue="active cache differs from fresh"))
        detail.update(matched_ids=64-len(diff), cache_match=same)
        if row["route"] != "fresh":
            compared += 1
            matched += 64-len(diff)
            caches += int(same)
            detail["fresh_ttft_saved_s"] = control["ttft_s"]-row["ttft_s"]
            if row["spawn_visible_s"] is not None and control["spawn_visible_s"] is not None:
                detail["fresh_spawn_visible_saved_s"] = control["spawn_visible_s"]-row["spawn_visible_s"]

    procs = [p for commands in reports.values() for p in commands]
    powers = sorted({p["power"] for p in procs})
    pending_phases = [p for p in PHASES if p not in phases]
    samples = memory(procs)
    fresh_quality = {r["case"]: d["quality"] for r, d in observed if controls.get(r["case"]) is r}
    return dict(status="failed" if issues else "pending" if not observed else
                "diagnostic_subset" if pending_phases or pending or samples["missing_memory"] else "diagnostic_complete",
                phases=reports, pending_phases=pending_phases, missing_fresh=sorted(pending), failures=issues,
                process_count=len(procs), complete_requests=sum(not r["cancelled"] for r, _ in observed),
                cancelled=sum(r["cancelled"] for r, _ in observed), fresh_cases=len(controls),
                comparisons=compared, matched_ids=matched, expected_ids=64*compared, matching_caches=caches,
                fresh_quality=fresh_quality, session_comparisons=pairs,
                restart_comparisons={p: restart(reports[p], controls) for p in ("restart","repeat","miss") if p in reports},
                phase_memory={p: memory(c) for p, c in reports.items()},
                power=powers, single_power_source=len(powers) == 1 if procs else None, **samples)


def report(folders, tokenizer, pin=None):
    tok = work["tokenizer"](tokenizer)
    index = verify["fixture"](tok, work["FROZEN"])
    evidence, probes, digests = {}, set(), {}
    plans = {n: {} for n in work["SIZES"]}
    for folder in map(Path, folders):
        if folder.name.startswith("chat-") or folder.name.startswith(("8192-chat-", "32704-chat-")):
            continue
        size, phase, binary, rows, traces = load_phase(folder, evidence)
        probes.add(binary)
        check(phase not in plans[size], "duplicate phase for one size")
        plans[size][phase] = rows, traces
    check(len(probes) == 1, "expected exactly one probe binary")
    binary, = probes
    checksum = sha256((compact(evidence)+"\n").encode()).hexdigest()
    check(pin is None or pin == checksum, "changed measured files")
    lengths = {str(n): replay(n, phases, binary, index, tok, digests) for n, phases in plans.items()}
    states = {d["status"] for d in lengths.values()}
    return dict(status="failed" if "failed" in states else
                "diagnostic_complete" if states == {"diagnostic_complete"} else "diagnostic_subset",
                release_qualified=False, platform=HOST, driver_sha256=DRIVER, binary_sha256=binary,
                manifest_sha256=verify["MANIFEST_PIN"], evidence_sha256=checksum,
                files=dict(sorted(evidence.items())), lengths=lengths,
                scope="Classic phases only. Diagnostics cannot qualify a release. Requested inputs are frozen and "
                      "fresh controls use the same probe. Missing controls contribute no parity credit. "
                      "Session timings cover serialized requests. Only the first request measures time since spawn. "
                      "Restores include fingerprinting and may use warm files. Lifecycle times include audits. "
                      "Peak resident memory is estimated per sample. Terminal poll misses may reflect process exit. "
                      "Private ticket checks cannot prove general isolation or device key management.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--pin", help="SHA-256 of the sorted compact file digest map plus newline")
    args = parser.parse_args()
    try:
        summary = report(args.folders, args.tokenizer, args.pin)
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError) as exc:
        sys.exit("INVALID  " + str(exc))
    print(json.dumps(summary, indent=2, allow_nan=False))
    if summary["status"] == "failed":
        sys.exit(1)
