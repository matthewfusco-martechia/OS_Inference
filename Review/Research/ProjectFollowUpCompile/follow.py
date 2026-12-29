"""Ordered, unprimed follow-up diagnostic and offline replay. Never changes the original gate."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import json
import os
import re
import runpy
import signal

HERE = Path(__file__).resolve().parent
T = SimpleNamespace(**runpy.run_path(str(HERE/"stage.py")))
F, S, check, compact, digest = T.F, T.S, T.check, T.compact, T.digest
FAMILIES = ["other", "split_k", "split_sum", "qmm32", "qmm64", "attention", "qmv"]
OPS = ["file_library", "source_builder", "function", "pipeline", "erase", "driver_source"]
TARGET = 300_000_000
ALIGNED = 424_070_541
META = {"schema": 1, "purpose": "first_use_localization_only",
        "order": ["first_diagnostic", "stock", "last_diagnostic"],
        "missing_gate_ns": ALIGNED - TARGET + 1, "target_exclusive_ns": TARGET,
        "cap": 4096, "families": FAMILIES, "ops": OPS, "promotion": False}


def sha(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x)


def plan(binary, host):
    check(set(binary) == {"exe", "objects", "count"} and sha(binary["exe"]) and sha(binary["objects"])
          and type(binary["count"]) is int and 100 <= binary["count"] < 1000, "build identity")
    return dict(META, binary=binary, base=F.plan(binary["exe"], host), original=T.SOURCE,
                generated=T.PATCHED, inputs=T.PINS, scripts={p: digest(HERE/p)
                for p in ["stage.py", "Trace.h", "follow.py"]})


def vector(row, n):
    return type(row) is list and len(row) == n and all(type(x) is int for x in row)


def union_ns(items, lo, hi):
    edge, result = lo, 0
    for a, b in sorted(items):
        a, b = max(edge, a), min(hi, b)
        if a < b:
            result += b - a
            edge = b
    return result


def inspect(row):
    data = row["trace"]
    if row["arm"] == "stock":
        check(data is None, "instrumented stock")
        return None
    check(type(data) is dict and set(data) == {"between_ns", "stop_ns", "calibration_ns", "calls", "commands", "requests"},
          "trace schema")
    first = row["result"]
    second = first["warm"]
    marks = second["phase"]["elapsed_ns"]
    sep, stop = data["between_ns"], data["stop_ns"]
    check(type(sep) is type(stop) is int and sep >= first["phase"]["elapsed_ns"]["native_return"]
          and stop >= marks["native_return"] and
          sep + stop <= row["end"]["monotonic_ns"] - row["start"]["monotonic_ns"], "turn bounds")
    cal = data["calibration_ns"]
    check(vector(cal, 2) and all(0 <= offset <= turn["phase"]["elapsed_ns"]["assembled"]
          for turn, offset in zip((first, second), cal)), "host clock calibration")
    req = data["requests"]
    check(type(req) is list and len(req) == 3 and all(vector(r, 7) and all(0 <= x < 10**7 for x in r)
          for r in req) and sum(req[1]) > 0 and sum(req[2]) > 0, "request counts")
    calls, commands = data["calls"], data["commands"]
    check(all(type(x) is list and 0 < len(x) <= META["cap"] for x in (calls, commands)), "trace bounds")
    spans = [[] for _ in OPS]
    family = [[] for _ in FAMILIES]
    creates = [[0]*7 for _ in range(3)]
    for v in calls:
        check(vector(v, 5), "call")
        turn, op, fam, a, b = v
        check(0 <= turn <= 2 and 0 <= op < len(OPS) and 0 <= fam < len(FAMILIES), "call tag")
        low, high = [(-F.LIMIT_NS, cal[0]), (cal[0], sep + cal[1]), (cal[1], stop)][turn]
        check(low <= a <= b <= high, "initialization or turn clock")
        if op == 3:
            creates[turn][fam] += 1
        if turn == 2:
            spans[op].append((a, b))
            if op < 4:
                family[fam].append((a, b))
    check(all(n <= req[i][j] for i, counts in enumerate(creates)
              for j, n in enumerate(counts)), "pipelines exceed requests")
    check(all(any(c <= a <= b <= d for c, d in spans[1]) for a, b in spans[5]),
          "source API outside builder")
    gpu, missing, empty, submissions = [], 0, 0, []
    for v in commands:
        check(vector(v, 6), "command")
        status, n, submit, begin, end, callback = v
        if status == 0:
            check(not any(v), "invalid pending record")
            missing += 1
            continue
        check(status == 1 and 0 <= n < 10**6 and cal[1] <= submit <= callback <= stop,
              "failed command or submission clock")
        if begin == end == 0 and n == 0:
            empty += 1
        elif submit <= begin < end <= callback:
            gpu.append((begin, end))
            submissions.append((submit, begin, end))
        else:
            missing += 1  # Incomparable or absent Metal clock. Preserve the host observations.
    lo, hi = marks["graph"], marks["predicted"]
    visible = round(second["first_text_s"] * 1e9)
    charge = [p for group in spans[:4] for p in group]
    elapsed = lambda items: union_ns(items, lo, hi)
    setup, occupied = elapsed(charge), elapsed(gpu)
    # This is observed exposure against MLX buffers alone, never a causal speedup.
    exposed = elapsed(charge + gpu) - occupied if not missing and occupied else None
    expected = all(req[2][i] > 0 for i in (1, 2, 3, 5)) and req[1][4] > 0 and req[1][5] > 0
    observed = [r for r in submissions if r[1] < hi and r[2] > lo]
    direct = spans[0] + spans[2] + spans[3] + spans[5]
    return dict(visible_ns=visible, visible_under_300ms=visible < TARGET, prediction_ns=hi-lo,
                request_counts=req, pipeline_creations=creates, expected_families=expected,
                prediction_call_ns={op: elapsed(spans[i]) for i, op in enumerate(OPS)},
                prediction_by_family_ns={f: elapsed(family[i]) for i, f in enumerate(FAMILIES)},
                misses_by_turn=[[sum(v[:2]==[t,i] for v in calls) for i in range(len(OPS))]
                                for t in range(3)],
                creation_union_ns=setup, previsible_creation_ns=union_ns(charge, 0, visible),
                commands=len(commands), empty_no_clock=empty, incomplete_gpu=missing,
                gpu_observed_union_ns=occupied, creation_outside_gpu_ns=exposed,
                creation_excluding_source_assembly_outside_gpu_ns=(
                    elapsed(direct+gpu) - occupied if exposed is not None else None),
                first_command_submit_from_graph_ns=(min(r[0] for r in observed)-lo if exposed is not None else None),
                first_gpu_from_graph_ns=(min(r[1] for r in observed)-lo if exposed is not None else None),
                neither_creation_nor_gpu_ns=(hi-lo-occupied-exposed if exposed is not None else None),
                covers_previous_gap=None if exposed is None or not expected else exposed >= META["missing_gate_ns"],
                theoretical_remaining_ns=None if exposed is None else visible - exposed,
                own_excess_ns=max(0, visible-TARGET+1))


def review(rows, frozen, pin, ref):
    check(len(rows) == len(F.ORDER), "incomplete diagnostic")
    prev = 0
    for row in rows:
        check(set(row) == {"arm","index","pin","binary","result","trace","start","end","stable",
                           "ac_observations"} and type(row["index"]) is type(row["ac_observations"]) is int,
              "unexpected row")
        for point in ("start", "end"):
            item = row[point]
            check(set(item) == {"unix_ns","monotonic_ns","power","swapouts_pages"} and
                  all(type(v) is int for k,v in item.items() if k!="power") and item["unix_ns"] > prev,
                  "boundary")
            prev = item["unix_ns"]
        a = row["end"]["unix_ns"]-row["start"]["unix_ns"]
        b = row["end"]["monotonic_ns"]-row["start"]["monotonic_ns"]
        check(abs(a-b) < 100_000_000, "wall clock discontinuity")
    base = F.review(rows, frozen["base"], pin, ref)
    one, _, last = [inspect(r) for r in rows]
    first, final = one["creation_outside_gpu_ns"], last["creation_outside_gpu_ns"]
    difference = first-final if first is not None and final is not None else None
    return dict(pin=pin, **META, aligned_pass=False, observations=base["observations"],
                first=one, last=last, visible_difference_ns=one["visible_ns"]-last["visible_ns"],
                uncovered_difference_ns=difference,
                threshold_crossed=None if difference is None or not all(d["expected_families"]
                    for d in (one,last)) else one["visible_ns"] >= TARGET > last["visible_ns"]
                    and min(difference, one["visible_ns"]-last["visible_ns"]) >= META["missing_gate_ns"])


def frozen_plan(folder, pin, host):
    p = folder/"plan.json"
    check(sha(pin) and not p.is_symlink() and digest(p) == pin, "plan pin")
    data = json.loads(p.read_bytes())
    check(p.read_bytes() == compact(plan(data["binary"], host))+b"\n", "changed registration")
    return data


def replay(folder, pin, evidence):
    check(not folder.is_symlink() and folder.is_dir() and
          {p.name for p in folder.iterdir()} == {"plan.json","rows.jsonl","seal.sha256"} and
          all(p.is_file() and not p.is_symlink() and 0 < p.stat().st_size < 2**21 for p in folder.iterdir()),
          "incomplete or unexpected export")
    _, ref, host = F.archives()
    frozen = frozen_plan(folder, pin, host)
    raw = (folder/"rows.jsonl").read_bytes()
    check(sha(evidence) and T.sha(raw) == evidence and
          (folder/"seal.sha256").read_bytes() == (evidence+"\n").encode(), "seal")
    rows = [json.loads(line) for line in raw.splitlines()]
    check(raw == b"".join(compact(r)+b"\n" for r in rows), "noncanonical observations")
    return dict(review(rows, frozen, pin, ref), evidence_sha256=evidence)


def collect(slot, pin, model, host, ref):
    folder = slot/"data"
    check(not folder.is_symlink(), "data symlink")
    frozen = frozen_plan(folder, pin, host)
    def stable():
        F.locked(host)
        check(frozen_plan(folder, pin, host) == frozen and T.identity(slot) == frozen["binary"], "asset drift")
        return [(s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                for name in F.C.MODEL for s in [(model/name).stat()]]
    def checkpoint():
        check({name:digest(model/name) for name in F.C.MODEL} == frozen["base"]["checkpoint"],
              "wrong aligned model")
    initial = stable()
    F.exclusive(slot/"started", (pin+"\n").encode())
    checkpoint()
    path = folder/"rows.jsonl"
    rows = []
    with path.open("xb") as out:
        for i, arm in enumerate(F.ORDER):
            check(stable() == initial, "preflight drift")
            F.exclusive(slot/f"attempt-{i}", (arm+"\n").encode())
            row = F.child_row(slot, arm, model)
            trace = row["result"]["warm"].get("phase", {}).pop("metal", None)
            row.update(index=i, arm=arm, pin=pin, binary=frozen["base"]["binaries"][arm],
                       stable=False, trace=trace)
            try:
                row["stable"] = stable() == initial
            finally:
                out.write(compact(row)+b"\n")
                out.flush()
            check(row["stable"] and row["start"]["swapouts_pages"] == row["end"]["swapouts_pages"]
                  == (rows or [row])[0]["start"]["swapouts_pages"], "asset change or swap")
            F.validate(row["result"], ref, arm)
            inspect(row)
            rows.append(row)
    checkpoint()
    check(stable() == initial, "final drift")
    review(rows, frozen, pin, ref)
    evidence = digest(path)
    F.exclusive(folder/"seal.sha256", (evidence+"\n").encode())
    return replay(folder, pin, evidence)


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("dry")
    for op in ("build","collect","replay"):
        p = sub.add_parser(op)
        p.add_argument("slot")
        if op != "build":
            p.add_argument("--pin", required=True)
        if op == "collect":
            p.add_argument("--model", required=True, type=Path)
        if op == "replay":
            p.add_argument("--evidence", required=True)
    a = parser.parse_args()
    if a.action == "dry":
        result = T.dry()
        check(result["source_match"], "unregistered source")
        return result
    if a.action == "replay":
        return replay(Path(a.slot), a.pin, a.evidence)
    check(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", a.slot), "single slot basename")
    slot = S.ROOT/".build"/a.slot
    check(not slot.is_symlink() and not slot.parent.is_symlink(), "physical scratch")
    def interrupt(*_):
        raise RuntimeError("interrupted, keep this slot")
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    os.umask(0o077)
    _, ref, host = F.archives()
    F.locked(host)
    if a.action == "build":
        binary = T.build(slot, host)
        p = slot/"data/plan.json"
        F.exclusive(p, compact(plan(binary, host))+b"\n")
        F.locked(host)
        return dict(slot=a.slot, pin=digest(p), binary=binary)
    return collect(slot, a.pin, a.model.resolve(strict=True), host, ref)


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, allow_nan=False))
