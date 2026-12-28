"""Check one packed/stock pilot pair member offline against natural-stop controls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "tests/project/check_interactive.py"
if sha256(PILOT.read_bytes()).hexdigest() != "abd578f87e541e91cf0fad9fc5b2def22e068b735a9ed4884bfa058d9da0576b":
    raise ValueError("changed interactive verifier")
check = runpy.run_path(str(PILOT))
demand, exact = check["demand"], check["exact"]
BASE = "qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-g64-v1"
MARKER = b"PROJECT_PACKED "
SLOTS = ("agent_a", "agent_b", "chat")


def parse(stdout, stderr, ack=False):
    lines = stdout.splitlines()
    if ack:
        demand(lines and lines.pop() == b"ready", "missing sampling ACK")
    demand(len(lines) == 1, "expected exactly one pilot")
    log = stderr.splitlines()
    demand(len(log) == 1 and log[0].startswith(MARKER), "expected exactly one projection marker")
    return tuple(json.loads(data, object_pairs_hook=check["unique"]) for data in (lines[0], log[0][len(MARKER):]))


def verify(row, marker, refs, *, run, n, mode, value, arm):
    report = check["verify"](row, refs, run)
    exact([row["n"], row["mode"], row["value"]], [n, mode, value], "wrong registered pilot")
    demand(arm in ("stock", "packed"), "unknown arm")
    packed = arm == "packed"
    width = 2048 if n == 8192 else 2044
    cap = n - width
    roles = ["naxlocal64"] * 7
    roles[3 if n == 8192 else 4] = "nax64"
    jobs = marker["jobs"]
    demand(type(jobs) is list, "expected job array")
    expected, clocks = [], {}
    slots = [2] if mode == "alone" else [0, 1, 2]
    demand(len(jobs) == len(slots), "wrong job count")
    for slot, audit in zip(slots, jobs):
        name = SLOTS[slot]
        job = row[name]
        chat = slot == 2
        prefix = 0 if chat else cap
        prompt = (128 if n == 8192 else 160) if chat else n
        reused = cap if slot == 1 else 0
        chunks = [] if chat else [min(width, n - 1 - k) for k in range(reused, n - 1, width)]
        count = 39 * 7 if packed and not chat else 0
        rows = prompt + len(job["ids"]) - 1
        predicted = audit["prediction_ns"]
        check["timeline"](job["begin_ns"], predicted, job["first_ns"], job["visible_ns"])
        if not chat:
            # Every layer-1..39 poll precedes the single-token forward.
            # Any ready/token poll follows the first host-readable prediction.
            for p in job["polls"]:
                demand((p["at_ns"] <= predicted if 1 <= p["layer"] <= 39 else p["at_ns"] >= predicted),
                       "prediction outside poll boundaries")
        expected.append(dict(slot=slot, prompt_rows=prompt, reused_rows=reused,
                             processed_rows=prompt-reused, prefix_rows=prefix,
                             chunk_rows=chunks, calls=count*len(chunks), tail_calls=count,
                             active_rows=rows, active_bytes=rows*46080, private_rows=rows-prefix,
                             allocated_bytes=job["allocated_bytes"], prediction_ns=predicted,
                             first_ns=job["first_ns"], visible_ns=job["visible_ns"]))
        clocks[name] = {
            "pickup_to_prediction_ns": predicted - job["begin_ns"],
            "pickup_to_id_ns": job["first_ns"] - job["begin_ns"],
            "queue_to_id_ns": job["first_ns"] - job["enqueued_ns"],
            "pickup_to_visible_ns": job["visible_ns"] - job["begin_ns"],
            "queue_to_visible_ns": job["visible_ns"] - job["enqueued_ns"],
        }
    target = dict(schema=1, run=run, n=n, mode=mode, value=value,
                  profile=BASE + (f"-p7-v1-{n}" if packed else ""), requested=packed, route=arm,
                  fallback="none", modes=roles if packed else [], jobs=expected)
    exact(marker, target, "route, profile, active rows, clocks or projection counts differ")
    report.update(arm=arm, run=run, n=n, mode=mode, value=value, jobs=expected, latency=clocks)
    return report


def replay(stdout, stderr, refs, *, ack=False, **registration):
    row, marker = parse(stdout, stderr, ack)
    report = verify(row, marker, check["references"](refs, registration["n"]), **registration)
    report.update(trace_sha256=sha256(stdout).hexdigest(), telemetry_sha256=sha256(stderr).hexdigest())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--stderr", required=True, type=Path)
    parser.add_argument("--refs", required=True, type=Path)
    parser.add_argument("--run", required=True)
    parser.add_argument("--n", type=int, choices=(8192, 32704), required=True)
    parser.add_argument("--mode", choices=("alone", "deadline", "decode"), required=True)
    parser.add_argument("--value", type=int, required=True)
    parser.add_argument("--arm", choices=("stock", "packed"), required=True)
    parser.add_argument("--ack", action="store_true")
    args = vars(parser.parse_args())
    result = replay(args.pop("trace").read_bytes(), args.pop("stderr").read_bytes(), **args)
    print(json.dumps(result, sort_keys=True))
