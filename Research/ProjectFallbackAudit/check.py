"""Offline two-process audit. Reads only pinned public sources and supplied path-free records."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOC = ROOT / "Review/docs/prefill/project-cycle/evidence"
V9 = DOC / "v9-8192"
MANIFEST = "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7"
SCRIPTS = "b343fc8bb0e9e056de273343d237f2fb0d4175d1585a112867ccb5e5bc998b06"
NATIVE = "348c97fe2972419aa1ad33ed8cd2d78eee13301ddcaaf281cbf0ea26148d9dea"
KERNELS = "8260aec5255698f822da7bf9d35260b87f56d1e272ea533317c5c48de97df0e2"
ANCHOR = "6e2a14047349c3db3c71a5b6d964d284ca1ef9405db7461cf99486e9409f5ba1"
COMMANDS = [["8192", "fresh", "cutover-00", "baseline"],
            ["8192", "restored", "cutover-01", "baseline"]]
ENVELOPE = set("index pin command approved launched exit_code status stderr_empty before after "
               "start_ns end_ns stdin_bytes archive event".split())
FAILURES = {"denied", "preflight", "launch", "timeout", "exit", "output", "postflight", "interrupted"}
EMPTY = dict(private=True, empty_before=True, empty_after=True, same_dir=True)
ROW = 46080
N, CAP, STEPS = 8192, 6144, 64
ACTIVE = N + STEPS - 1
EVENT = set("run case size length route prompt_sha256 cancelled reason initialize_s prepare_s audit "
            "sequence clock_ns entry_ns allocated_bytes cache_bytes cache_sha256 reused processed ids "
            "ttft_s visible_s total_s wall_s since_entry_s peak_mlx_bytes".split())
FALLBACK = set("fingerprint_s restore_s restored_tokens shared_bytes private_bytes "
               "current_private_bytes shared_tokens prefix_used".split())


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


def pin_ok(value):
    return type(value) is str and value != "0"*64 and bool(re.fullmatch("[0-9a-f]{64}", value))


class Refused(ValueError):
    """A fixed local code, never a command's stderr or a supplied exception."""


def require(ok, reason):
    if not ok:
        raise Refused(reason)


def pinned(path, pin):
    require(path.resolve() == path, "linked_dependency")
    raw = path.read_bytes()
    require(digest(raw) == pin, "changed_dependency")
    return raw


def inventory(root, paths):
    hashes = {}
    for path in paths:
        require(path.resolve() == path and path.is_file(), "source_identity")
        hashes[path.relative_to(root).as_posix()] = digest(path.read_bytes())
    return digest(encode(hashes))


def sources(root=ROOT):
    """Use on the build side. Replay remains possible once the native tree moves on."""
    root = Path(root).absolute()
    files = [root / "scripts/project/build.sh"]
    for folder in ("Sources/OscillaEngine", "Apps/BaselineBench/Sources/OscillaSessionKit",
                   "Research/ProjectSession"):
        files.extend(f for f in (root / folder).rglob("*")
                     if f.suffix in {".swift", ".h", ".hpp", ".metal", ".cpp", ".mm"})
    kernels = list((root / "Sources/OscillaKernels").rglob("*.swift"))
    require(inventory(root, files) == NATIVE and inventory(root, kernels) == KERNELS, "native_drift")
    return dict(source_sha256=NATIVE, kernel_sha256=KERNELS)


def dependencies():
    files = [ROOT / "scripts/project" / (s+".py") for s in
             ("registration", "chat", "report", "verify", "workload", "support")]
    require(inventory(ROOT, files) == SCRIPTS, "scorer_drift")
    return runpy.run_path(str(files[0]))


R = dependencies()
VERIFY = R["classic"]["verify"]
parse = R["parse"]


def anchor():
    """Reauthenticate the exact v9 fresh answer and score. No tokenizer emulation."""
    manifest = parse(pinned(ROOT / "docs/prefill/project-verification/manifest.json", MANIFEST))
    case, = [c for c in manifest["cases"] if c["size"] == N and c["name"] == "baseline"]
    saved = parse(pinned(DOC / "v9.registration.json",
                         "a1c84d426679985b8315c7c83a711016cbcc8f6dd0b03e0b5e7f4524dd444dbb"))
    linked = parse(pinned(DOC / "v9.verified.json",
                          "fbc4b59e9b3edff5e6fbfa6d9e88d7bb29a9305272fd18ebb9d9b257cdc0b662"))
    cert = parse(pinned(V9 / "registry.json",
                        "4c22d6872dc557c4a2a71f0541ce8844fbd51143b0a3862603b59307fd7a3495"))
    report = parse(pinned(V9 / "project.json", ANCHOR))
    require(cert["summary_sha256"]["project"] == ANCHOR and
            cert["reports"]["project"] == report["evidence_sha256"] and
            report["manifest_sha256"] == saved["manifest_sha256"] == MANIFEST and
            report["binary_sha256"] == linked["binary_sha256"] == saved["binary_sha256"] and
            linked["sidecar_sha256"] == digest(encode(saved)) and linked["checked_live_inputs"] is True and
            encode(saved) == encode(R["registration"](saved["binary_sha256"])), "historical_identity")

    def rows(phase):
        key = f"8192-{phase}"
        require(report["files"][key+"/plan.json"] == linked["checked_plan_sha256"][key],
                "unregistered_control")
        p = parse(pinned(V9/key/"plan.json", report["files"][key+"/plan.json"]))
        require(p["binary_sha256"] == saved["binary_sha256"] and p["schedule"] == R["PHASES"][phase],
                "control_plan")
        return [parse(line) for line in pinned(V9/key/"results.jsonl",
                      report["files"][key+"/results.jsonl"]).splitlines()]

    fresh = rows("controls")[0]
    shared = rows("agents")[4]
    require(fresh["run"] == "8192-controls-00-0" and fresh["route"] == "fresh" and
            shared["run"] == "8192-agents-01-0" and shared["route"] == "shared" and
            all(e["case"] == "baseline" and e["prompt_sha256"] == case["sha256"] and
                e["audit"] is True and e["cancelled"] is False and e["reused"] == 0 and
                e["processed"] == N and e["cache_bytes"] == ACTIVE*ROW for e in (fresh, shared)) and
            fresh["cache_sha256"] == shared["cache_sha256"] and fresh["ids"] == shared["ids"] and
            len(fresh["ids"]) == STEPS and stops(fresh["ids"]) == [(28,151645),(30,151643)] and
            case["width"] == 2048 and case["project_tokens"] == CAP, "control_parity")
    quality = report["lengths"]["8192"]["fresh_quality"]["baseline"]
    require(quality == dict(correct={k:True for k in case["field_names"]}, exact=True, stopped=True,
                            visible=True, foreign_anywhere=[], foreign_visible=[],
                            limit_without_answer=False, malformed_runs=0), "unscorable_control")
    return case, fresh


def stops(ids):
    return [(i, x) for i, x in enumerate(ids, 1) if x in VERIFY["STOPS"]]


def _plan(registration, build_sha256, collector_sha256):
    binary = registration["binary_sha256"]
    require(all(pin_ok(pin) for pin in (binary, build_sha256, collector_sha256)), "invalid_digest")
    require(encode(registration) == encode(R["registration"](binary)), "registration_drift")
    case, fresh = anchor()
    return dict(schema=1, study="cutover-empty-8192", commands=[list(cmd) for cmd in COMMANDS],
                build_mode="serial", source_sha256=NATIVE, kernel_sha256=KERNELS, scorer_sha256=SCRIPTS,
                checker_sha256=digest(Path(__file__).read_bytes()), build_sha256=build_sha256,
                collector_sha256=collector_sha256, binary_sha256=binary,
                registration_sha256=digest(encode(registration)), checkpoint_sha256=registration["checkpoint_sha256"],
                execution=registration["execution"], manifest_sha256=MANIFEST, prompt_sha256=case["sha256"],
                control_sha256=ANCHOR, ids_sha256=digest(encode(fresh["ids"])),
                active_sha256=fresh["cache_sha256"], limit=STEPS, active_rows=ACTIVE)


def plan(registration, build_sha256, collector_sha256):
    sources()
    return _plan(registration, build_sha256, collector_sha256)


def same(actual, expected):
    return encode(actual) == encode(expected)


def envelope(row, i, pin, plan, previous):
    require(type(row) is dict and set(row) == ENVELOPE, "envelope")
    require(type(row["index"]) is int and row["index"] == i and row["pin"] == pin and
            row["command"] == plan["commands"][i], "attempt_identity")
    require(type(row["approved"]) is bool and type(row["launched"]) is bool, "host_flags")
    status = row["status"]
    require(type(status) is str and status in FAILURES | {"ok"}, "unknown_status")
    require(status == "ok", status)
    require(row["approved"] is True, "denied")
    require(row["launched"] is True, "launch")
    require(type(row["exit_code"]) is int and row["exit_code"] == 0, "exit")
    require(row["stderr_empty"] is True, "stderr")
    require(row["before"] == row["after"] == plan["registration_sha256"], "registration")
    require(type(row["stdin_bytes"]) is int and row["stdin_bytes"] == (0,32)[i], "input_channel")
    require(same(row["archive"], EMPTY if i else None), "empty_directory")
    start,end = row["start_ns"], row["end_ns"]
    require(type(start) is type(end) is int and previous < start < end, "process_clocks")


def observed(event, i, row, status):
    case, fresh = anchor()
    require(type(event) is dict, "output")
    require(event.get("cancelled") is False, "cancelled")
    require(not {"archive_read_bytes","archive_write_bytes","write_s"}.intersection(event), "archive_counter")
    require(set(event) == (EVENT | FALLBACK if i else EVENT), "event_schema")
    require(event["run"] == COMMANDS[i][2]+"-0" and event["audit"] is True and
            event["case"] == case["name"] and event["prompt_sha256"] == case["sha256"] and
            same([event[k] for k in ("size","length","sequence")], [N,N,0]), "case_identity")
    require((event["route"],event["reason"]) == (("fallback","archive unavailable or rejected")
            if i else ("fresh","")), "wrong_route")
    expected = VERIFY["reuse"](event,case,{})
    require(expected == 0 and same([event["reused"], event["processed"]], [expected,N]) and
            (not i or same(event["restored_tokens"], 0)), "unexpected_reuse")
    status["zero_reuse"] += 1
    if i:
        private = (ACTIVE-CAP)*ROW
        require(same([event[k] for k in ("prefix_used","shared_tokens","shared_bytes",
                    "current_private_bytes","private_bytes")], [CAP,CAP,CAP*ROW,private,private]),
                "rebuilt_state")
    require(same(event["allocated_bytes"], (9728,8704)[i]*ROW), "allocation")
    ids = event["ids"]
    require(type(ids) is list and len(ids) == STEPS and
            all(type(x) is int and 0 <= x < 151936 for x in ids), "prediction_inventory")
    require(stops(ids) == stops(fresh["ids"]), "stop_positions")
    status["strict_stops"] += 1
    require(ids[:27] == fresh["ids"][:27], "visible_answer")
    status["correct_answers"] += 1
    require(ids == fresh["ids"], "forced_suffix")
    status["full_id_matches"] += 1
    require(same(event["cache_bytes"],ACTIVE*ROW) and event["cache_sha256"] == fresh["cache_sha256"],
            "active_state")
    status["active_matches"] += 1
    entry, clock = event["entry_ns"], event["clock_ns"]
    require(type(entry) is type(clock) is int and row["start_ns"] <= entry <= clock < row["end_ns"],
            "child_clocks")
    require(type(event["peak_mlx_bytes"]) is int and event["peak_mlx_bytes"] > 0, "missing_peak")
    durations = ("initialize_s","prepare_s","ttft_s","visible_s","total_s","wall_s","since_entry_s")
    if i:
        durations += ("fingerprint_s","restore_s")
    require(all(type(event[k]) in (int,float) and math.isfinite(event[k]) and event[k]>0
                for k in durations), "duration")
    require(event["ttft_s"] <= event["visible_s"] <= event["total_s"] <= event["wall_s"] and
            event["initialize_s"] + event["prepare_s"] <= (clock-entry+1000)*1e-9 and
            (clock-entry-1000)*1e-9 + event["wall_s"] <= event["since_entry_s"] <=
            (row["end_ns"]-entry+1000)*1e-9 and
            (not i or event["fingerprint_s"] + event["restore_s"] <= event["ttft_s"]+1e-6),
            "clock_order")


def review(plan, rows, pin):
    """Invalid plans raise. A bad attempt closes the registration without dropping later records."""
    require(type(plan) is dict and pin_ok(pin) and digest(encode(plan)) == pin, "plan_identity")
    require(same(plan, _plan(R["registration"](plan["binary_sha256"]),
                             plan["build_sha256"], plan["collector_sha256"])), "plan_drift")
    require(type(rows) is list, "record_list")
    counts = dict(expected=2, attempts=len(rows), approved=0, launched=0, verified=0, cancelled=0,
                  correct_answers=0,strict_stops=0,full_id_matches=0,active_matches=0,zero_reuse=0)
    first = None
    end = 0
    for i,row in enumerate(rows):
        if type(row) is dict:
            counts["approved"] += int(row.get("approved") is True)
            counts["launched"] += int(row.get("launched") is True)
            e = row.get("event")
            counts["cancelled"] += int(type(e) is dict and e.get("cancelled") is True)
        if first is not None:
            continue
        try:
            require(i < 2, "extra_attempt")
            envelope(row,i,pin,plan,end)
            observed(row["event"],i,row,counts)
            counts["verified"] += 1
            end = row["end_ns"]
        except (ValueError,TypeError,KeyError,OverflowError,RecursionError) as err:
            first = dict(index=i,reason=err.args[0] if isinstance(err, Refused) else "invalid_record")
    counts["after_stop"] = len(rows)-first["index"]-1 if first else 0
    passed = first is None and counts["verified"] == 2
    return dict(schema=1,pin=pin,status="failed" if first else "verified" if passed else "incomplete",
                passed=passed,next_index=None if first or passed else len(rows),
                first_failure=first,coverage=counts,empty_archive_fallback=passed,
                active_parity=counts["active_matches"] == 2,full_prediction_parity=counts["full_id_matches"] == 2,
                release_qualified=False,latency_claim=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan",type=Path)
    p.add_argument("rows",type=Path)
    p.add_argument("--pin",required=True)
    args = p.parse_args()
    try:
        raw = args.plan.read_bytes()
        spec = parse(raw)
        require(raw == encode(spec),"noncanonical_plan")
        data = args.rows.read_bytes()
        require(not data or data.endswith(b"\n"),"truncated_data")
        out = review(spec,[parse(line) for line in data.splitlines()],args.pin)
    except (OSError,ValueError,TypeError,LookupError,OverflowError,RecursionError):
        raise SystemExit("Invalid or unbound audit material")
    print(encode(out).decode(),end="")
    return 0 if out["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
