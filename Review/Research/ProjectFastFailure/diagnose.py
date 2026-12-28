"""Read only the sealed Fast-K32 stop. No inference, model assets or hidden trials."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parents[1]/"docs/prefill/project-cycle2/evidence/fast-k32-01"
INDEX = "ba4605eafcdd752e6eeb938ce1d0b994b1e371f7e2e201a6438ffb97fbeb67b4"
RUNNER = "0a5942c3c928fbad2e3085bc9cfca87bd26ef87cfb5e7ac2d8728fa53b2c156d"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return sha256(data).hexdigest()


def encode(x):
    return (json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def read(path, pin):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 2**21, "invalid source")
    raw = path.read_bytes()
    require(sha(raw) == pin, "different "+path.name)
    return raw


def helpers():
    source = HERE.parent/"ProjectFastK32Check/fast.py"
    read(source, RUNNER)
    return runpy.run_path(str(source))


def package(folder):
    manifest = json.loads(read(folder/"index.json", INDEX))
    files, meta = manifest["files"], manifest["study"]
    names = {"plan.json", "07.attempt.json", "07.trace.json"} | {
        f"{i:02}.{suffix}.json" for i in range(7) for suffix in ("attempt", "result", "trace")}
    require(set(files) == names and meta["stopped"] is True and meta["kind"] == "fast-k32"
            and files["plan.json"] == meta["pin"] and sha(encode(files)) == meta["evidence"],
            "unexpected evidence set")
    records = {name: json.loads(read(folder/"data"/name, files[name])) for name in names}
    prior = meta["pin"]
    for i in range(8):
        require(records[f"{i:02}.attempt.json"] == dict(index=i, plan=meta["pin"], previous=prior), "attempt")
        trace = records[f"{i:02}.trace.json"]
        if i == 7:
            require(trace == dict(index=7, previous=prior, failed_phase="verify", exit_code=0), "failure receipt")
        else:
            require(trace["previous_sha256"] == prior and trace["index"] == i, "broken chain")
        prior = files[f"{i:02}.trace.json"]
    return meta, records, json.loads(read(folder/"verified.json", manifest["report_sha256"]))


def poll_summary(trace, row, job, plan, api):
    duration = max(row["ttft_s"] + 63/row["decode_tps"], row["first_text_s"] or 0)
    seen = api["lib"]["classic"]["process"](trace, job["command"], plan["binary"], duration)
    times = [0] + [s["seconds"] for s in trace["samples"]] + trace["missed"] + [seen["elapsed_s"]]
    gaps = [b-a for a,b in zip(times, times[1:])]
    require(seen["power"] == "AC Power" and seen["elapsed_s"] <= api["g"]["TTL"]
            and seen["samples"] >= 2 and not seen["missed_polls"] and not trace["exit_poll"]
            and max(gaps) <= plan["max_gap_s"] == api["g"]["MAX_GAP"], "retained trace failed")
    return dict(index=job["index"], arm=job["arm"], case=job["name"], samples=seen["samples"],
                longest_gap_s=round(max(gaps),6), over_one_second=sum(x>1 for x in gaps),
                margin_s=round(plan["max_gap_s"] - max(gaps),6))


def diagnose(folder=DEFAULT):
    meta, records, report = package(folder)
    api, plan = helpers(), records["plan.json"]
    require(plan["runner"] == RUNNER and report["plan_sha256"] == meta["pin"]
            and report["evidence_sha256"] == meta["evidence"], "study mismatch")
    intervals, proof = [], []
    for i, j in enumerate(plan["jobs"][:7]):
        row, t = (records[f"{i:02}.{key}.json"] for key in ("result", "trace"))
        ids = row["token_ids"]
        end = next((k+1 for k, v in enumerate(ids) if v in (151643,151645)), 64)
        anchor = j["prior"]["score"]
        require(j["audit"] is True and len(ids) == 64 and sha(encode(ids)[:-1]) == anchor["ids_sha256"]
                and sha(encode(ids[:end])[:-1]) == anchor["through_stop_sha256"], "retained predictions")
        require(t["exit_code"] == 0 and t["stderr_sha256"] == sha(b"M5_K32 "+encode(t["route"])), "route")
        api["c"]["sidecar"](t["route"], j)
        proof.append(t["route"]["active_kv"])
        if i%2:
            api["kv"]["compare"](proof[i-1], proof[i])
        intervals.append(poll_summary(t, row, j, plan, api))
    left, right = plan["jobs"][6:8]
    require((left["arm"], right["arm"]) == ("native","reference")
            and left["name"] == right["name"] == "archive_dictionary"
            and left["prompt_file_sha256"] == right["prompt_file_sha256"] and left["prior"] == right["prior"],
            "affected pair")
    require(report["partial"] is True and not report["complete"] and not report["faster_screen"]
            and report["audit_pairs"] == report["matched_active_pairs"] == 3 and report["matched_ids"] == 448
            and report["timed_pairs"] == 0 and not report["release_qualified"], "different outcome")
    return dict(pin=meta["pin"], evidence=meta["evidence"], status="stopped", observed_ids=448,
                observed_active_pairs=3, timed_pairs=0, failed_audit=dict(index=7, arm=right["arm"],
                case=right["name"], exit_code=0, phase="verify", ids=None, cache=None,
                memory=None, reason=None), retained_poll_intervals=intervals, limit_s=plan["max_gap_s"],
                timing_eligible=False, release_qualified=False)


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("folder", nargs="?", type=Path, default=DEFAULT)
    print(json.dumps(diagnose(ap.parse_args().folder), indent=2, allow_nan=False))
