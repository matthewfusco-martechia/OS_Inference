"""Read-only classification of a completely expired M5 order request.

Inputs are supplied by the independent operator. Never execute or admit a process.
The absence of a marker in an arbitrary directory is insufficient evidence.
"""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import runpy

SOURCE = Path(__file__).resolve().parents[1] / "RelayReceipt/review.py"
if sha256(SOURCE.read_bytes()).hexdigest() != "384b93e6a8d3df51754fe71937365103781c401b93402b5d4746a839542e465d":
    raise ValueError("changed replay")
R = runpy.run_path(str(SOURCE))
require, NS = R["require"], R["NS"]
WAIT = b" Waiting for an idle, unlocked M5"
LINES = 2200 // 20


def classify(enroll, files, *, process_exit, supervisor_sha, queue_idle, live_children):
    """Only a fully attributable expiry qualifies as unlaunched. No arithmetic credit."""
    require(enroll.role == "order" and enroll.attempt == "05", "wrong attempt")
    require(all(R["valid"](k) for k in (enroll.submitted_sha, enroll.executable_sha,
                                        enroll.library_sha, supervisor_sha))
            and supervisor_sha == enroll.supervisor_sha, "registration")
    require(type(process_exit) is int and process_exit == 75 and queue_idle is True
            and type(live_children) is int and live_children == 0, "unresolved owner")
    obs, log = "observer-05.ndjson", "outer-05.log"
    require(set(files) == {obs, log, "executable", "library"}, "missing or conflicting record")
    observer, outer = files[obs], files[log]
    start, terminal = R["check_submission"](enroll, observer.data)
    require(terminal is not None and R["same"](terminal, dict(at=terminal["at"], outer_exit=75,
            launch=False, log=R["digest"](outer.data))), "observer outcome")
    end = terminal["at"]
    require(all(R["integer"](f.created, 1) and R["integer"](f.written, 1)
                and f.created <= f.written + 1000 for f in files.values()), "file times")
    require(observer.created <= start <= outer.created <= outer.written <= end
            <= observer.written <= end + NS, "stale outcome")
    for key, pin in (("executable", enroll.executable_sha), ("library", enroll.library_sha)):
        require(files[key].written < start and R["digest"](files[key].data) == pin, "binary drift")
    data = outer.data
    require(data.endswith(b"\n") and data.count(b"\n") == LINES, "incomplete waiting record")
    previous = None
    for row in data[:-1].split(b"\n"):
        require(row[20:] == WAIT, "unexpected supervisor output")
        stamp = datetime.strptime(row[:20].decode("ascii"), "%Y-%m-%dT%H:%M:%SZ")
        t = int(stamp.replace(tzinfo=timezone.utc).timestamp())
        require(outer.created // NS <= t <= outer.written // NS
                and (previous is None or previous < t), "invalid wait clock")
        previous = t
    return dict(attempt=enroll.attempt, decision="hold", cause="queue_expiry",
                waiting_records=LINES, outer_exit=75, wrapper_exit=75, verifier_executed=False,
                locked_load_records=0, launch_record=False, child_error_stream=False,
                children_remaining=0, queue_idle=True, order_claimed=False,
                arithmetic=None, process_peak=None, first_token_ns=None, timing_eligible=False)
