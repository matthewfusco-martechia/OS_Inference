"""Offline consistency checks on the public observation. Cannot authenticate a launch."""
from pathlib import Path
from hashlib import sha256
import json
import runpy

ROOT = Path(__file__).resolve().parent
PIN = "8d885e03bf0002e202b8258cc98ea299700cd21add5be67d44d00efa763ccf1a"
REFERENCE = runpy.run_path(str(ROOT / "audit.py"))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate(row):
    # Keep types exact. True and 1 compare equal in ordinary Python dictionaries.
    def same(actual, expected):
        return json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True, allow_nan=False)

    fixed = {"device": "M5 Pro", "power": "AC", "commands": 2, "compiler_exit": 0, "worker_exit": 0,
             "supervisor_exit": 0, "wrapper_exit": 0, "replay_exit": 0, "compiler_output_bytes": 0,
             "worker_stderr_bytes": 0, "swap_in_delta": 0, "swap_out_delta": 0, "engine": False,
             "private_data": False, "model": False, "decision": "exchange_fixture_only",
             "claim": dict(latency=False, launch_eligible=False, memory_improvement=False, quality=False)}
    fields = {"admission_idle_pct", "admission_gpu_pct", "guard_checks", "minimum_free_pct", "observed", "events_ns", "status"}
    require(type(row) is dict and set(row) == set(fixed) | fields, "inventory")
    require(all(same(row[k], v) for k, v in fixed.items()), "scope")
    for k, lo, hi in (("admission_idle_pct", 65, 100), ("admission_gpu_pct", 0, 15)):
        pair = row[k]
        require(type(pair) is list and len(pair) == 2 and all(type(z) is int for z in pair)
                and lo <= pair[0] <= pair[1] <= hi, "admission")
    require(type(row["guard_checks"]) is int and row["guard_checks"] >= 9
            and type(row["minimum_free_pct"]) is int and 32 <= row["minimum_free_pct"] <= 100, "guards")
    status = row["status"]
    require(type(status) is dict and set(status) == {"direct", "reaped", "group_live", "closed", "cancelled", "diagnostic_eof"}, "status")
    t = row["events_ns"]
    require(type(t) is dict and t.get("handoff") == 0, "clock")
    expected = REFERENCE["audit"](*REFERENCE["vectors"](), times=t, **status)["hashes"]
    require(same(row["observed"], expected), "known answer")
    return row["decision"]


def replay():
    raw = (ROOT / "observed.json").read_bytes()
    require(sha256(raw).hexdigest() == PIN, "observation changed")
    return validate(json.loads(raw))


if __name__ == "__main__":
    print(replay())
