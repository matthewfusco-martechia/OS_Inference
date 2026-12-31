"""Offline adapter from trusted supervisor envelopes and worker events."""
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE/"plan.py"))
G = runpy.run_path(str(HERE.parent/"StartupDiagnostics/gate.py"))
DONOR = 6144*46080


def control(index):
    name, digest = P["PINS"][8192]
    root = P["REVIEW"]/"docs/prefill/project-cycle2/evidence"/name
    hashes = json.loads(P["checked"](root/"index.json", digest))["files"]

    def read(file):
        return json.loads(P["checked"](root/"data"/file, hashes[file]))

    event, = read(f"{index:02}.json")["events"]
    run = read("verified.json")["runs"][index]
    if run["exact"] != 1 or event["forced"] or event["reused"]:
        raise ValueError("reference")
    return event


def references():
    missing, wrong = [], []
    for n in P["PINS"]:
        spec = P["plan"](n)
        for c in spec["cases"]:
            if c["reference"] is None:
                missing.append(dict(n=n, role=c["role"], prompt=c["prompt"],
                                    checkpoint=spec["checkpoint"], grant=0, reused=0,
                                    donor=None, limit=64, stop=spec["stop"]))
            elif not c["reference"]["exact"]:
                wrong.append((n, c["role"]))
    return dict(fresh_only=missing, held=wrong, launch=False)


def clocks(event, ref):
    for key in ("case", "prompt_sha256", "length", "ids", "active_tokens", "cache_sha256"):
        if event[key] != ref[key]:
            raise ValueError("answer or active state")
    if (event["forced"] is not False or event["exact"] is not True
            or any(type(x) is not int for x in event["ids"])):
        raise ValueError("natural answer")
    times = event["token_times_ns"]
    a, v, end = event["arrival_ns"], event["visible_ns"], event["end_ns"]
    if (len(times) != len(ref["ids"]) or times != sorted(times)
            or any(type(t) is not int or t <= 0 for t in [a, v, end, *times])
            or not a < times[0] <= v <= times[-1] <= end
            or times[0] != event["first_ns"] or times[-1] != event["last_ns"]):
        raise ValueError("clock")
    return dict(visible=v-a, stop=times[-1]-a, complete=end-a)


def collect(records):
    spec = P["plan"](8192)
    case = spec["cases"][0]
    agent, chat = control(6), control(7)
    rows, metrics = [], []
    if len(records) != 4:
        raise ValueError("incomplete")
    for i, r in enumerate(records):
        b, c = r["events"]
        d = r["donor"]
        bt, ct = clocks(b, agent), clocks(c, chat)
        if (type(r["index"]) is not int or r["index"] != i
                or d["prompt"] != spec["donor"] or d["verified"] is not True
                or d["bytes"] != DONOR or d["digest"] != records[0]["donor"]["digest"]
                or type(d["digest"]) is not str or len(d["digest"]) != 64
                or any(x not in "0123456789abcdef" for x in d["digest"])
                or type(d["begin_ns"]) is not int or type(d["end_ns"]) is not int
                or not 0 < d["begin_ns"] < d["end_ns"] <= b["arrival_ns"]):
            raise ValueError("donor")
        if (b["reuse_enabled"] is not (r["mode"] == "auto")
                or c["arrival_ns"]-b["arrival_ns"] != 250_000_000
                or c["reused"] != 0 or c["reuse_enabled"] is not False
                or c["end_ns"] > b["end_ns"]):
            raise ValueError("service")
        samples = r["samples"]
        peaks = [G["observe"](s, G["independent"]) for s in samples]
        if (len(peaks) < 2 or samples[0]["seconds"] > 1.5
                or samples[0]["seconds"]*1e9 > d["begin_ns"]
                or samples[-1]["seconds"]*1e9 < b["end_ns"]
                or any(not 0 < y["seconds"]-x["seconds"] <= 1.5
                       for x, y in zip(samples, samples[1:]))
                or type(r["lifetime_peak"]) is not int or r["lifetime_peak"] <= 0):
            raise ValueError("memory coverage")
        peak = max(*peaks, r["lifetime_peak"])
        # The short ticket occupies the protected reserve during interruption.
        tail = (8704-b["reused"])*46080
        total = DONOR + tail + spec["reserve"]
        if (b["tail_bytes"] != tail or c["tail_bytes"] != 512*46080
                or r["reserved"] != total):
            raise ValueError("reservation")
        rows.append(dict(mode=r["mode"], checkpoint=r["checkpoint"], donor=d["prompt"],
                         role=b["case"], prompt=b["prompt_sha256"], ids=b["ids"],
                         state=b["cache_sha256"], active=b["active_tokens"], exact=b["exact"],
                         reused=b["reused"], processed=b["processed"], grant=r["grant"],
                         isolated=r["isolated"], guards=r["guards"], startup=peaks[0],
                         peak=peak, reserved=total, first_ns=bt["visible"],
                         complete_ns=bt["complete"]))
        metrics.append(dict(mode=r["mode"], donor_ns=d["end_ns"]-d["begin_ns"],
                            donor_bytes=DONOR, private_bytes=tail, reserved_bytes=total,
                            startup_bytes=peaks[0], sampled_peak_bytes=max(peaks),
                            lifetime_peak_bytes=r["lifetime_peak"], peak_bytes=peak,
                            agent_ns=bt, chat_ns=ct))
    P["compare"](spec, case, rows)
    return metrics


if __name__ == "__main__":
    print(json.dumps(references(), indent=2))
