"""Offline v1 review for the two small RelayPanel arithmetic programs.

Callers supply an independently retained enrollment, process exit and immutable
file snapshots. No execution, retry, publication or launch authority here.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import re
import runpy

NS = 1_000_000_000
REPORT = Path(__file__).resolve().parents[2] / "scripts/project/report.py"
if sha256(REPORT.read_bytes()).hexdigest() != "f7dddd78d02c1e6f4f833052a5054fdb8159423aedfbdf4d68bff75f113cdc93":
    raise ValueError("estimator identity")
ESTIMATE = runpy.run_path(str(REPORT))["estimate"]
COUNTS = {
    "witness": dict(ok=True, passes=3, coefficients=8192, prefixes=62976,
                    final_fp32=15744, final_bf16=23616),
    "order": dict(ok=True, passes=3, coefficients=8192, prefixes=65536,
                  final_fp32=16384, final_bf16=24576),
}


def require(value, reason):
    if not value:
        raise ValueError(reason)


def integer(x, low=0, high=2**63-1):
    return type(x) is int and low <= x <= high


def digest(data):
    return sha256(data).hexdigest()


def valid(pin):
    return type(pin) is str and re.fullmatch("[0-9a-f]{64}",pin) and int(pin,16) != 0


def same(a, b):
    def encode(x):
        return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",",":"))
    return encode(a) == encode(b)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON field")
    return result


def lines(data):
    require(data.endswith(b"\n") and b"\r" not in data, "partial or noncanonical stream")
    rows = [json.loads(line, object_pairs_hook=unique) for line in data[:-1].split(b"\n")]
    require(all(type(row) is dict for row in rows), "object stream required")
    return rows


@dataclass(frozen=True)
class Enrollment:
    role: str
    attempt: str
    submitted_sha: str     # entire observer prefix through the submitted line
    executable_sha: str
    library_sha: str
    predecessor: dict       # first observer record without its timestamp
    supervisor_sha: str    # independent controller inventory identity


@dataclass(frozen=True)
class Blob:
    data: bytes
    created: int
    written: int


def check_submission(enroll, stream):
    """The original observer has no run ID. Bind its pre-exit bytes externally."""
    rows = lines(stream)
    require(len(rows) >= 5, "missing admission observations")
    start = rows[0]
    require(same({k:v for k,v in start.items() if k != "at"},enroll.predecessor),
            "predecessor")
    times = [r["at"] for r in rows]
    require(all(integer(t,1) for t in times) and all(a < b for a,b in zip(times,times[1:])),
            "observer clock")
    submit = [i for i,row in enumerate(rows) if "submitted" in row]
    require(len(submit)==1 and 4 <= submit[0] and len(rows)-submit[0] in (1,2), "submission")
    i = submit[0]
    require(same(rows[i],dict(at=times[i],submitted=True)), "submission format")
    prefix = b"\n".join(stream.split(b"\n")[:i+1])+b"\n"
    require(digest(prefix)==enroll.submitted_sha, "crossed or changed observer")
    for row in rows[i-3:i]:
        require(set(row)=={"at","gpu","idle"} and integer(row["gpu"],0,15) and
                type(row["idle"]) is list and len(row["idle"])==2 and
                all(integer(v,65,100) for v in row["idle"]), "passive admission")
    return times[i], rows[-1] if i+2==len(rows) else None


def load_window(window, raw, swaps):
    require(type(swaps) is list and len(swaps)==2 and all(integer(x) for x in swaps),
            "swap counters")
    rows = lines(raw)
    require(len(rows)==9, "locked window incomplete")
    gpu = []
    for row in rows[::2]:
        require(same(row,dict(initial=swaps,observed=swaps)), "swap changed")
    for row in rows[1::2]:
        cpu = row["cpu"]
        require(type(cpu) is list and len(cpu)==2 and all(integer(x,65,100) for x in cpu)
                and integer(row["gpu"],0,15) and
                same(row,dict(cpu=cpu,gpu=row["gpu"],before=swaps,after=swaps,causes=[])),
                "locked admission")
        gpu.append(row["gpu"])
    times = window["samples_ns"]
    elapsed = window["elapsed_ns"]
    require(type(times) is list and len(times)==4 and all(integer(x) for x in times) and
            all(1_800_000_000 <= b-a <= 8*NS for a,b in zip([0]+times,times)) and
            integer(elapsed,7_500_000_000,30*NS) and 0 <= elapsed-times[-1] <= 3*NS and
            same(window,dict(phase="before_registration_or_launch",gpu_busy_pct=gpu,
                             elapsed_ns=elapsed,samples_ns=times,swaps_unchanged=True,
                             attempt_started=False)), "window mismatch")
    return elapsed


def supervisor_output(raw, submitted, load_at, result, peak):
    """Require a complete transcript ending in the host's exact JSON and peak."""
    prefix = raw.splitlines(keepends=True)
    encoded = json.dumps(result,separators=(",",":")).encode()+b"\n"
    require(len(prefix)>=3 and prefix[-1] == (repr(encoded)+" "+str(peak)+"\n").encode(),
            "supervisor output disagrees")
    ready = 0
    previous = submitted//NS
    for line in prefix[:-1]:
        text = line.decode("ascii")
        stamp = int(datetime.strptime(text[:20], "%Y-%m-%dT%H:%M:%SZ")
                    .replace(tzinfo=timezone.utc).timestamp())
        require(previous<=stamp<=load_at//NS, "outer clock")
        previous = stamp
        if text[20:]==" Waiting for an idle, unlocked M5\n":
            ready = 0
            continue
        event = re.fullmatch(r" GPU=(\d+) memory_free=(\d+) battery=(\d+)\n", text[20:])
        require(event is not None, "unexpected supervisor record")
        gpu,free,battery = map(int,event.groups())
        require(0<=gpu<=15 and 32<=free<=100 and 32<=battery<=100, "host limits")
        ready += 1
    require(ready>=2, "missing lock or power admission")


def sample_peak(observations):
    require(len(observations)>=2,"missing startup or final memory")
    last, peak = 0, 0
    for row in observations:
        require(set(row)=={"sample"} and type(row["sample"]) is dict,"sample schema")
        sample = row["sample"]
        t = sample["seconds"]
        require(type(t) in (float,int) and 0<t<60 and 0<t-last<=1.5, "sample gap")
        value = ESTIMATE(sample)
        total, mapped = sample["rows"]["TOTAL"], sample["rows"]["mapped file"]
        adjusted = total["resident_bytes"]-mapped["resident_bytes"]+max(
            mapped["resident_bytes"],mapped["wired_bytes"])
        require(value==max(total["wired_bytes"],adjusted) and 0<value<12<<30, "peak")
        last, peak = t, max(peak,value)
    return peak,last


def evidence(enroll, files, process_exit, supervisor_sha):
    """Check one completed transcript. Structural errors are never partial passes."""
    require(enroll.role in COUNTS and re.fullmatch("[0-9]{2}",enroll.attempt) and
            all(valid(x) for x in (enroll.submitted_sha,enroll.executable_sha,
                                   enroll.library_sha,enroll.supervisor_sha)) and
            supervisor_sha==enroll.supervisor_sha, "enrollment")
    observer = f"observer-{enroll.attempt}.ndjson"
    logfile = f"outer-{enroll.attempt}.log"
    require({observer,logfile}<=files.keys(),"missing observer or supervisor")
    obs,log = files[observer],files[logfile]
    submitted,terminal = check_submission(enroll,obs.data)
    require(terminal is not None,"no terminal")
    end = terminal["at"]
    require(set(terminal)=={"at","outer_exit","launch","log"} and
            type(terminal["launch"]) is bool and integer(terminal["outer_exit"],-255,255)
            and terminal["log"]==digest(log.data),"outer digest or terminal")
    require(submitted<=log.created<=log.written<=end and end<=obs.written<=end+NS,
            "stale supervisor or observer")
    require(terminal["outer_exit"]==0 and terminal["launch"] is True, "supervisor did not pass")
    require(set(files)=={observer,logfile,"load","launch","err","executable","library"},
            "receipt set")
    launch,err,load = files["launch"],files["err"],files["load"]
    require(all(integer(b.created,1) and integer(b.written,1) and b.created<=b.written+1000
                for b in files.values()), "file times")
    require(log.created<=load.created<=load.written<=launch.created<=launch.written<=log.written
            and launch.created<=err.created<=launch.written and err.written<=end and err.data==b"",
            "stale or conflicting launch")
    pins = [enroll.executable_sha,enroll.library_sha]
    for name,pin in zip(("executable","library"),pins):
        require(files[name].written<submitted and digest(files[name].data)==pin,"binary identity")
    trace = lines(launch.data)
    require(len(trace)>=6 and set(trace[0])=={"window","swaps","pins"} and trace[0]["pins"]==pins,
            "launch identity")
    duration = load_window(trace[0]["window"],load.data,trace[0]["swaps"])
    require(duration <= launch.created-load.created+10_000_000 and
            launch.created-load.created-duration<=3*NS, "locked window time")
    result = COUNTS[enroll.role]
    peak,last = sample_peak(trace[1:-3])
    elapsed = launch.written-launch.created
    require(0<elapsed<=61*NS and -1_000_000<=elapsed-round(last*NS)<=1_500_000_000,
            "child duration or exit gap")
    require(same(trace[-3],dict(result=result)), "arithmetic mismatch")
    require(same(trace[-2],dict(exit=0,sampled_peak=peak)) and
            same(trace[-1],dict(reaped=0,contained=True)), "child exit or containment")
    supervisor_output(log.data,submitted,load.created,result,peak)
    require(integer(process_exit,-255,255), "missing independent process exit")
    return dict(role=enroll.role,attempt=enroll.attempt,outer_exit=terminal["outer_exit"],
                verifier_exit=process_exit,child_exit=0,reaped=0,arithmetic="exact",
                decision="hold" if process_exit else "pass",samples=len(trace)-4,
                sampled_peak=peak,launch_sha=digest(launch.data),timing_eligible=False)


def review(enroll, files, process_exit, supervisor_sha):
    """Missing, malformed or conflicting data holds. Do not infer success from a child."""
    try:
        return evidence(enroll,files,process_exit,supervisor_sha)
    except (ValueError,TypeError,KeyError,IndexError,OverflowError,AttributeError) as exc:
        return dict(decision="hold",arithmetic="unverified",reason=type(exc).__name__,
                    timing_eligible=False)
