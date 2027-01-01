"""Replay one bounded, redacted diagnostic with no promotion path."""
from hashlib import sha256
from pathlib import Path
import json
import runpy
import struct

D = Path(__file__).resolve().parent
S = runpy.run_path(str(D.parent / "StageDependency/audit.py"))
P = S["P"]
need, same, whole = P["need"], S["same"], P["whole"]
PIN = "6233682ea87bfe499a362c712901bec00d95325a838dd66d1135b28b826eb8f4"
CHECK = "99036bf28142cd665c2a9ed0fd2a590edead79ee6fe5e71479f334e88ee34d15"
HOST = "1d6a79c051f18a55adea98ab70c538ebfcf637351891ff78dd1defd12fbc9542"
PROGRAM = "d20089dcb8a3d6fd1205608060745fb0018a9ab39fb9809de699ead8e8691053"


def evidence():
    held = S["audit"](*S["evidence"]())
    need(held["decision"] == "hold_stage_dependency" and not held["advancement"], "prior hold")
    need(sha256((D / "check.py").read_bytes()).hexdigest() == CHECK, "reference")
    return P["load"](D / "observed.json", PIN), runpy.run_path(str(D / "check.py"))


def audit(d, ref):
    need(same(d["schema"], 1) and d["device"] == "M5 Pro 48 GiB" and d["power"] == "AC"
         and d["previous"] == "hold_stage_dependency", "scope")
    need(same(d["claims"], dict.fromkeys(
        ["model","service","timing","previous_accepted","promoted"], False)), "claims")
    need(same(d["first_registration"], dict(phase="pre-submit", delta=[4,0],
         wrapper=1, supervisor=None, compiler=None, registered=True, submitted=False, replay=0)), "refusal")
    b, t = d["build"], d["trial"]
    P["admission"](b)
    P["admission"](t)
    need(b["host"] == HOST and b["program"] == PROGRAM and
         same([b["steps"], b["guards"], b["exits"]], [1, 9, [0,0]]), "build")
    need(t["libraries"] == ["858414d4243ba9a12f09f5e1d076f8431899ee6570231fb4da208ba8b9349cff","7e98657565c9c21b34d673063f310fe5af8d706c496120ca31bc490c8ba40976"], "libraries")
    extent = 5 * 2048 * 5120 * 2 + 5120**2 * 9 // 16 + 8*512
    need(same([t[k] for k in ("order","input","group","buffers","guarded_bytes","wire_length")],
              [["split","adjacent"],[2048,5120],64,8,extent,1120]), "fixture")
    need(same(t["exit_codes"], dict.fromkeys(["wrapper","supervisor","child","reap","audit"], 0)), "exits")
    a, samples = t["sample_age_ns"], t["sampled_bytes"]
    need(len(a) == len(samples) >= 2 and all(whole(q, 1, 19_999_999_999) for q in a)
         and all(0 < x-y <= 1_500_000_000 for x,y in zip(a,[0]+a))
         and 0 < t["reap_ns"] - a[-1] <= 1_500_000_000 and all(whole(q, 1, (12<<30)-1) for q in samples)
         and same(max(samples), t["sampled_peak_bytes"]), "coverage")
    times = t["cpu_gpu_relative_ticks"]
    need(len(times) == 20 and times[0] == times[1] == 1
         and all(whole(v, 1, 2**64-2) for v in times), "clock domains")
    proof = ref["oracle"]()
    need(len(proof) == 960 and proof == ref["PROOF"] and
         sha256(proof).hexdigest() == t["planes_sha256"], "signed planes")
    result = ref["classify"](struct.pack("<20Q", *times) + proof)
    need(same(t["result"],result) and result["ordered_gap_ticks"] > 0 and
         not any(v for v in result.values() if type(v) is bool), "scope and clock replay")
    return dict(**result, prior_accepted=False, sampled_peak_bytes=max(samples))


if __name__ == "__main__":
    print(json.dumps(audit(*evidence()), sort_keys=True))
