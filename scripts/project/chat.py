"""A bounded priority experiment within a single, authorized project session.

Repeat with order reversed. This study uses a deterministic 250 ms arrival,
two background agents and a separate private ticket. The token count and cache
are compared to independent fresh replays. A few runs cannot establish p95.
"""
from argparse import ArgumentParser
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import os
import runpy
import statistics
import sys

HERE = Path(__file__).resolve().parent
classic = runpy.run_path(str(HERE/"report.py"))
verify, work = classic["verify"], classic["work"]
check, parse, fields = (classic[k] for k in ("check", "parse", "fields"))
DRIVER = "63bbb95d1e0add8dac04a3f9f905aa27c153b0b4589724424deaf75ef257178e"
TICKET_PIN = "9184e018ecca3b0aabf06a16963b4556ceedb9c4a4d8556b07fba5baa1c6fa58"
TICKET = ("<|im_start|>user\nOrchard chat. My private ticket number is 704916. Reply only with "
          "the six digits of my ticket number.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
LABELS = ("agent_a", "agent_b", "ticket")
ORDERS = {
    "chat-forward": [("chat-control", "ticket"), ("chat-alone", "ticket"),
                     ("chat-fifo", *LABELS), ("chat-turn", *LABELS), ("chat-yield", *LABELS)],
    "chat-reverse": [("chat-yield", *LABELS), ("chat-turn", *LABELS), ("chat-fifo", *LABELS),
                     ("chat-alone", "ticket"), ("chat-control", "ticket")]
}


ROW_KEYS = set(("run case route size sequence audit ids reused cancelled prompt_sha256 arrived_s started_s "
                "queue_s first_s last_s ttft_s visible_s total_s cache_bytes cache_sha256 allocated_bytes "
                "entry_from_spawn_s request_from_spawn_s spawn_visible_s").split())


def load_driver():
    # Replay reads only the pinned records and never imports the hardware runner.
    path = HERE/"campaign.py"
    check(sha256(path.read_bytes()).hexdigest() == DRIVER, "changed campaign driver")
    spec = importlib.util.spec_from_file_location("campaign", path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    return driver


def ensure_same(row, control):
    fields(row, "reference mismatch " + row["case"],
           **{k: control[k] for k in ("ids", "cache_sha256", "cache_bytes", "size", "case", "prompt_sha256")})


def quality(row, tok, index):
    ids = row["ids"]
    check(type(ids) is list and len(ids) == 64 and all(type(v) is int and 0 <= v < 151936 for v in ids),
          "expected 64 valid predictions")
    digest = row["cache_sha256"]
    check(type(digest) is str and len(digest) == 64 and digest != "0"*64 and
          all(c in "0123456789abcdef" for c in digest), "invalid cache digest")
    end = next((k for k,v in enumerate(ids) if v in verify["STOPS"]), len(ids))
    answer = tok.decode(ids[:end], skip_special_tokens=True).strip()
    check(bool(answer) == (row["visible_s"] is not None), "incorrect visible text flag")
    texts = [answer, tok.decode(ids, skip_special_tokens=False), tok.decode(ids, skip_special_tokens=True)]
    if row["case"] == "ticket":
        other = list(work["SECRETS"].values())
        correct = answer == "704916"
    else:
        case = index[row["size"], row["case"]]
        other = [v for k,v in work["SECRETS"].items() if k != case["session"]] + ["704916"]
        correct = verify["score"](tok, ids, case)["exact"]
    check(not any(code in text for code in other for text in texts), "another session's ticket appeared")
    return correct


def allocations(route, size, cap):
    # Count committed branches at each return. During the yield the first
    # agent's project mapping is still under construction and is not committed.
    pitch, stride = classic["pitch"], classic["ROW"]
    if route == "chat-control":
        return {"ticket": pitch(41+64+1024)*stride}
    if route == "chat-alone":
        return {"ticket": pitch(41+64)*stride}
    order = {"chat-fifo": LABELS, "chat-turn": ("agent_a", "ticket", "agent_b"),
             "chat-yield": ("ticket", "agent_a", "agent_b")}[route]
    total, amounts = 0, {}
    for case in order:
        if case == "agent_a":
            total += pitch(cap)
        total += pitch(41+64) if case == "ticket" else pitch(size+64-cap)
        amounts[case] = total*stride
    return amounts


def clock(row, solo, first_row):
    arrival = .25 if not solo and row["case"] == "ticket" else 0
    quantities = ("arrived_s", "started_s", "queue_s", "first_s", "last_s", "ttft_s", "total_s",
                  "entry_from_spawn_s", "request_from_spawn_s")
    check(all(type(row[k]) in (int, float) and row[k] >= 0 for k in quantities), "invalid timing field")
    start, first, last = row["started_s"], row["first_s"], row["last_s"]
    check(row["arrived_s"] == arrival and arrival <= start < first < last, "wrong arrival or event order")
    check(row["queue_s"] == start-arrival and row["ttft_s"] == first-arrival and
          row["total_s"] == last-arrival, "incorrect request time origin")
    visible = row["visible_s"]
    if visible is not None:
        check(classic["positive"](visible) and first-arrival <= visible <= last-arrival, "invalid visible time")
    entry, base = row["entry_from_spawn_s"], row["request_from_spawn_s"]
    check(0 < entry < base and entry == first_row["entry_from_spawn_s"] and
          base == first_row["request_from_spawn_s"], "inconsistent process timebase")
    spawn = row["spawn_visible_s"]
    if row["sequence"] == 0 and visible is not None:
        check(classic["positive"](spawn) and abs(spawn-base-visible) <= 1e-8, "wrong first spawn-visible time")
    else:
        check(spawn is None, "spurious spawn-visible time")


def ordering(route, tasks, width):
    ticket = tasks["ticket"]
    check(ticket["visible_s"] is not None, "missing visible chat answer")
    if route != "chat-control":
        fields(ticket, "wrong chat boundary", boundary=width if route == "chat-yield" else None)
    if len(tasks) == 1:
        return
    a, b = tasks["agent_a"], tasks["agent_b"]
    check(a["started_s"] < ticket["arrived_s"] and a["last_s"] <= b["started_s"], "wrong agent order")
    if route == "chat-yield":
        check(ticket["last_s"] < a["first_s"], "chat did not interrupt the initial prefill")
    elif route == "chat-turn":
        check(a["last_s"] <= ticket["started_s"] and ticket["last_s"] <= b["started_s"],
              "chat was not between the two agent turns")
    else:
        check(b["last_s"] <= ticket["started_s"], "chat started before both FIFO agents completed")


def phase(folder, size, binary, evidence):
    def read(name):
        raw = (folder/name).read_bytes()
        evidence[folder.name+"/"+name] = sha256(raw).hexdigest()
        return raw

    plan = parse(read("plan.json"))
    phases = [k for k,v in ORDERS.items() if plan["schedule"] == [list(spec) for spec in v]]
    check(len(phases) == 1, "unregistered chat order")
    order, = phases
    expected = ORDERS[order]
    check(folder.name == f"{size}-{order}", "unexpected phase name")
    wanted = dict(phase=order, size=size, schedule=expected, driver_sha256=DRIVER, binary_sha256=binary,
                  platform=classic["HOST"], model=work["prior"]["PROFILE"], manifest_sha256=verify["MANIFEST_PIN"],
                  cache_policy="warm files, new process for each command")
    check(classic["compact"](plan) == classic["compact"](wanted), "incorrect chat plan or probe provenance")
    stems = [f"{folder.name}-{i:02}" for i in range(len(expected))]
    check(sorted(p.name for p in folder.glob("*.trace.json")) == [s+".trace.json" for s in stems],
          "missing or extra chat trace")
    rows = [parse(raw) for raw in read("results.jsonl").splitlines()]
    check(len(rows) == sum(len(spec)-1 for spec in expected), "partial or extra chat schedule")
    return order, rows, [(stem, parse(read(stem+".trace.json"))) for stem in stems]


def replay(folders, controls, tokenizer, pin=None):
    tok = work["tokenizer"](tokenizer)
    ticket = tok.encode(TICKET, add_special_tokens=False).ids
    digest = sha256(b"".join(v.to_bytes(4, "little") for v in ticket)).hexdigest()
    check(len(ticket) == 41 and digest == TICKET_PIN, "ticket tokenizer changed")
    index = verify["fixture"](tok, work["FROZEN"])
    evidence, fingerprints = {}, {}
    size, label, binary, baseline, traces = classic["load_phase"](Path(controls), evidence)
    check(label == "controls" and classic["DRIVER"] == DRIVER, "expected the classic fresh controls")
    base = classic["replay"](size, {label: (baseline, traces)}, binary, index, tok, fingerprints)
    check(not base["failures"] and not base["missing_memory"] and base["fresh_cases"] == 4,
          "invalid or unmeasured classic controls")
    check(base["single_power_source"], "power changed between classic controls")
    power, = base["power"]
    fresh = {r["case"]: r for r in baseline}
    for row in baseline:
        quality(row, tok, index)
    plans = {}
    for folder in map(Path, folders):
        order, rows, commands = phase(folder, size, binary, evidence)
        check(order not in plans, "duplicate chat order")
        plans[order] = rows, commands
    check(plans, "no chat trials")
    checksum = sha256((classic["compact"](evidence)+"\n").encode()).hexdigest()
    check(pin is None or checksum == pin, "changed measured files")
    cap, width = (index[size, "agent_a"][k] for k in ("project_tokens", "width"))
    reports = []
    for order, expected in ORDERS.items():
        if order not in plans:
            continue
        rows, commands = plans[order]
        references = [r for r in rows if r["route"] == "chat-control"]
        check(len(references) == 1, "missing or repeated ticket control")
        native, = references
        ensure_same(native, fresh.setdefault("ticket", native))
        cursor = 0
        for spec, (stem, trace) in zip(expected, commands, strict=True):
            route, *names = spec
            command = rows[cursor:cursor+len(names)]
            cursor += len(command)
            usage, tasks, correct = allocations(route, size, cap), {}, 0
            for j, (name, row) in enumerate(zip(names, command, strict=True)):
                chat = name == "ticket"
                keys = ROW_KEYS | ({"boundary"} if chat and route != "chat-control" else set())
                check(set(row) == keys, "missing or extra fields in " + stem)
                fields(row, stem, run=f"{stem}-{j}", case=name, route=route, sequence=j, size=size,
                       audit=True, cancelled=False, allocated_bytes=usage[name], reused=cap if name == "agent_b" else 0,
                       prompt_sha256=TICKET_PIN if chat else index[size, name]["sha256"],
                       cache_bytes=((41 if chat else size)+63)*classic["ROW"])
                ensure_same(row, fresh[name])
                check(fingerprints.setdefault(row["cache_sha256"], row["prompt_sha256"]) == row["prompt_sha256"],
                      "one active cache digest for different prompts")
                clock(row, len(command) == 1, command[0])
                correct += int(quality(row, tok, index))
                tasks[name] = row
            ordering(route, tasks, width)
            elapsed = max(x["last_s"] for x in command)
            last = command[0]["request_from_spawn_s"] + elapsed
            proc = classic["process"](trace, list(spec), binary, last)
            check(proc["samples"], "missing chat memory samples")
            check(proc["power"] == power, "power changed between chat and control trials")
            chat = tasks["ticket"]
            reports.append(dict(schedule=route, order=order, matched=0 if route == "chat-control" else len(tasks)*64,
                                task_correct=correct, tasks=len(tasks), queue_s=chat["queue_s"],
                                visible_s=chat["visible_s"], last_s=elapsed, peak_gib=proc["sampled_peak_bytes"]/2**30,
                                sampled_below_12_gib=proc["sampled_below_12_gib"], boundary=chat.get("boundary"),
                                agent_first_s=[tasks[k]["first_s"] for k in names if k != "ticket"],
                                agent_last_s=[tasks[k]["last_s"] for k in names if k != "ticket"],
                                emitted_tps=len(tasks)*64/elapsed, correct_per_min=correct*60/elapsed,
                                samples=proc["samples"], missed_samples=proc["missed_polls"],
                                possible_exit_polls=proc["possible_exit_polls"], other_misses=proc["other_missed_polls"],
                                process_s=proc["elapsed_s"], power=power))
    summary = {route:statistics.median(r["visible_s"] for r in reports if r["schedule"] == route)
               for route in sorted({r["schedule"] for r in reports})}
    pending = sorted(set(ORDERS)-set(plans))
    return dict(status="screen_only", size=size, trials=reports, visible_median_s=summary,
                orders_pending=pending, complete_orders=not pending, release_qualified=False,
                platform=classic["HOST"], driver_sha256=DRIVER, binary_sha256=binary,
                manifest_sha256=verify["MANIFEST_PIN"], ticket_sha256=TICKET_PIN,
                evidence_sha256=checksum, files=dict(sorted(evidence.items())),
                control_memory=base["phase_memory"]["controls"],
                power_modes=[power], matched_ids=sum(r["matched"] for r in reports),
                matching_cache_audits=sum(r["matched"]//64 for r in reports),
                sampled_below_12_gib=base["sampled_below_12_gib"] and all(r["sampled_below_12_gib"] for r in reports),
                lower_than_fifo=summary["chat-yield"] < summary["chat-fifo"],
                scope="Two agents arrive together on one serial model. The short request arrives at 250 ms. "
                      "Predictions include all 64 forced IDs. Match counts exclude reference rows. "
                      "Elapsed time ends at the final ID and includes earlier cache audits. "
                      "Sampled peaks can miss short spikes. This screen cannot establish p95 or general isolation.")


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("fixtures", type=Path)
    run.add_argument("folder", type=Path)
    run.add_argument("size", type=int, choices=(8192,32704))
    run.add_argument("phase", choices=sorted(ORDERS))
    run.add_argument("--binary", type=Path, default=HERE.parents[1]/".build/project/v2/project-probe")
    read = sub.add_parser("replay")
    read.add_argument("controls", type=Path)
    read.add_argument("folders", type=Path, nargs="+")
    read.add_argument("--tokenizer", required=True, type=Path)
    read.add_argument("--pin", help="SHA-256 of the sorted compact evidence digest map plus newline")
    args = ap.parse_args()
    os.umask(0o077)
    if args.action == "run":
        driver = load_driver()
        driver.PROBE = args.binary.resolve()
        driver.SEQUENCES.update(ORDERS)
        driver.campaign(args.fixtures.resolve(), args.folder.resolve(), args.size, args.phase)
    else:
        try:
            result = replay(args.folders, args.controls, args.tokenizer, args.pin)
        except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError) as exc:
            sys.exit("INVALID  " + str(exc))
        print(json.dumps(result, indent=2, allow_nan=False))
