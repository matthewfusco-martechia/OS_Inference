"""Fresh dictionary-only observations. Only run can start an inference process."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import signal
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BANK = HERE.parents[1]/"docs/prefill/project-cycle2/evidence"
FAST = HERE.parent/"ProjectFastK32Check/fast.py"
RUNNER = "0a5942c3c928fbad2e3085bc9cfca87bd26ef87cfb5e7ac2d8728fa53b2c156d"
OLD = "da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10"
OLD_EVIDENCE = "ed4ac870c7ed7b1753d124b7f8c05eb6dbac3fe9561593b44a933926e150421b"
PARENT = "e90de834c8b97a1cc9d4c2b7a9efad230cbd5ba051a7003fc7e47c562898df9d"
STOPPED = "b3aa35f88587ed5e778fb45fe5ba53915b23f03e03d7f8c5bb0eb50305b35d92"
BINARY = "252a33087b4897246acc045be11b7899a94e464ad6c37c6493f7e5b120a1a833"
STAGE = "ef211da71b490b0f26e3e89410e8a28bcd00e2baa56d670b05d479ceaf718976"
REQUEST = "05cc91505cbdbc8eefd908023cd56bf20d99f31c1b14151d63fc11845f406d69"

if FAST.resolve() != FAST or sha256(FAST.read_bytes()).hexdigest() != RUNNER:
    raise ValueError("unregistered parent verifier")
api = runpy.run_path(str(FAST))
c, g, lib, device, kv = [api[k] for k in ("c", "g", "lib", "device", "kv")]
check, encode, digest, read, write = [api[k] for k in ("check", "encode", "digest", "bounded", "write")]
parse = lib["parse"]

# The persisted codes are literals. Never put an exception, raw stderr or a path in a receipt.
REASONS = {
    "unobserved memory interval": "poll_gap",
    "invalid process clocks or sleep": "process_clock",
    "overlapping memory polls": "poll_overlap",
    "invalid poll times": "poll_clock",
    "unconfirmed footprint miss": "unconfirmed_exit_poll",
    "late exit after missed poll": "late_exit_poll",
    "resident calculation drift": "resident_estimate",
    "power or elapsed guard": "power_or_elapsed",
    "overlapping trials": "launch_order",
    "reconstructed CLI bytes changed": "stdout_roundtrip",
    "unredacted result or invalid IDs": "redaction",
    "ambiguous stock payload": "stdout_redaction",
    "diagnostic hash": "diagnostic_digest",
    "station scorer drift": "station_score",
    "positional extraction mismatch": "slot_score",
    "scorer divergence": "scorer_disagreement",
    "wrong route or counters": "route_counters",
    "changed KV metadata, prefix or plane list": "kv_metadata",
    "missing or duplicate plane digest": "plane_digest",
    "invalid trace fields": "trace_schema",
    "unexpected power change": "power",
    "bad latency or rate": "latency",
    "invalid process counter": "process_memory",
    "bad first nonblank clock": "first_visible",
    "different input identity": "input_identity",
    "input identity": "input_identity",
    "unconfirmed missed sample": "missed_sample",
    "nonzero exit": "nonzero_exit",
    "power or swap change": "power_or_swap",
    "elapsed guard": "timeout",
    "missing route receipt": "missing_route",
    "noncanonical stderr or extra diagnostics": "unexpected_stderr",
}
FLAG_CODES = {"anchor_predictions", "anchor_score_or_sequence", "foreign_ticket",
              "sampled_peak_at_or_above_12_gib"}
PHASES = device["PHASES"] | {"sanitize"}


def finite(t):
    return type(t) in (int, float) and math.isfinite(t)


def privacy(kept, trace, job, previous):
    """Only the original redacted numeric response and validated audit/counter fields may persist."""
    obj = parse(kept)
    check(set(obj) == g["STANDARD"] | {"kv_group_size"}, "response keys")
    lib["fields"](obj, "response", prompt_ids=None, text=None, engine="oscilla-cpp-metal", prefill="mlx",
                  kv_bits=4, kv_group_size={"key":32, "value":64}, kv_allocated_bytes=33792*48640,
                  dense_prefill=False, split_prefill=False, grouped_prefill=False, prefill_step=2048,
                  reused_tokens=0, split_projections=0, overlapped_attention=0)
    check(lib["valid_ids"](obj["token_ids"], 64) and all(finite(obj[k]) for k in
          ("ttft_s","decode_tps","phys_footprint_peak_bytes","resident_bytes"))
          and obj["decode_tps"] > 0 and (obj["first_text_s"] is None or finite(obj["first_text_s"])),
          "numeric fields")
    check(set(trace) == set(lib["TRACE"]) | {"route","stderr_sha256","exit_code"}, "trace keys")
    lib["fields"](trace, "capture", index=job["index"], command=job["command"], previous_sha256=previous,
                  binary_sha256=BINARY, checkpoint_sha256=kv["CHECKPOINT"], exit_code=0,
                  power_start="AC Power", power_end="AC Power", swapouts=0, preflight_swapouts=0)
    check(c["valid"](trace["result_sha256"]) and c["valid"](trace["stderr_sha256"])
          and type(trace["exit_poll"]) is bool and type(trace["samples"]) is list
          and type(trace["missed"]) is list and all(map(finite, trace["missed"]))
          and all(finite(trace[k]) for k in ("spawn_ns","elapsed_s","wall_s","attempted","sampled_peak_bytes")),
          "measurement schema")
    for sample in trace["samples"]:
        check(finite(sample["seconds"]), "sample clock")
        lib["classic"]["estimate"](sample)
    c["sidecar"](trace["route"], job)


def diagnosis(why, metrics):
    """Categorize distinct checks even when the parent combines them into one guard."""
    code = REASONS.get(str(why), "verification_exception")
    if code == "process_clock":
        if metrics["clock_skew_s"] >= .1:
            return "wall_monotonic_disagreement"
        if metrics["duration_shortfall_s"] > 0:
            return "process_shorter_than_output"
    if code == "unconfirmed_exit_poll" and metrics["sample_count"] < 2:
        return "insufficient_samples"
    return code


def observe(study, job, kept, trace, previous, end, expected_kv):
    """Keep the parent verifier authoritative and rederive the bounded reason code on replay."""
    row = parse(kept)
    times = [0]+[s["seconds"] for s in trace["samples"]]+trace["missed"]+[trace["elapsed_s"]]
    gaps = [b-a for a,b in zip(times, times[1:])]
    duration = max(row["ttft_s"]+63/row["decode_tps"], row["first_text_s"] or 0)
    metrics = dict(sample_count=len(trace["samples"]), missed=len(trace["missed"]),
                   max_gap_s=max(gaps), gap_end_index=gaps.index(max(gaps))+1,
                   clock_skew_s=abs(trace["wall_s"]-trace["elapsed_s"]),
                   duration_shortfall_s=max(0,duration-trace["elapsed_s"]),
                   sampled_peak_bytes=trace["sampled_peak_bytes"], exit_code=trace["exit_code"])
    try:
        item, cache, finish = study.observation(kept, trace, job, BINARY, previous, end)
    except Exception as exc:
        return dict(metrics, phase="verify", codes=[diagnosis(exc, metrics)]), None, end
    codes = item["failures"][:]
    check(set(codes) <= FLAG_CODES, "unexpected flag")
    summary = dict(metrics, phase="observed", codes=codes, matching_ids=item["matching_ids"],
                   matched_through_stop=item["matched_through_stop"], first_changed_index=item["first_changed_index"],
                   stop_id=item["stop_id"], strict=item["strict"], correct=item["correct"], cache=item["cache"])
    try:
        kv["compare"](expected_kv, cache)
    except ValueError:
        different = [dict(stage=k, plane=i) for k in ("prefill","final") for i,(x,y) in
                     enumerate(zip(expected_kv[k]["planes"],cache[k]["planes"],strict=True)) if x != y]
        summary["first_changed_plane"] = different[0] if different else None
        codes.append("native_vs_retained_06" if job["index"] == 6 else "reference_vs_new_native")
    return summary, cache, finish


class Audit:
    def __init__(self, tokenizer):
        screen = (BANK/"k32-02/data", OLD, OLD_EVIDENCE)
        self.study = api["Study"](tokenizer, screen)
        root = BANK/"fast-k32-01/data"
        original = self.study.registered(root, PARENT)
        prior = self.study.replay(root, PARENT, partial=True, evidence=STOPPED)
        check(prior["attempts"] == 8 and prior["processes"] == 7 and prior["matched_ids"] == 448
              and prior["matched_active_pairs"] == 3 and prior["timed_pairs"] == 0
              and prior["failures"] == [dict(index=7, reasons=["verify"], exit_code=0)], "parent outcome")
        self.jobs = original["jobs"][6:8]
        check(original["binary"] == BINARY and original["stage"] == STAGE and
              [(j["index"], j["arm"]) for j in self.jobs] == [(6,"native"), (7,"reference")] and
              all(j["name"] == "archive_dictionary" and j["prompt_file_sha256"] == REQUEST
                  and j["audit"] is True and j["prior"]["index"] == 11 for j in self.jobs), "not scoped")
        trace = parse(read(root/"06.trace.json"))
        self.after = trace["spawn_ns"] + round(trace["wall_s"]*1e9)
        self.cache = trace["route"]["active_kv"]
        self.plan = dict(schema=1, study="dictionary-audit-only", runner=digest(read(Path(__file__))),
                         helper=RUNNER, parent_pin=PARENT, parent_evidence=STOPPED,
                         failed_index=7, failed_trace=digest(read(root/"07.trace.json")),
                         active_06=digest(read(root/"06.trace.json")), control_pin=OLD, control_evidence=OLD_EVIDENCE,
                         stage=STAGE, binary=BINARY, checkpoint=original["checkpoint"], host=original["host"],
                         max_gap_s=g["MAX_GAP"], jobs=self.jobs, timing_eligible=False, release_qualified=False)

    def build(self, cli):
        check(device["build"](c,cli,STAGE,self.study.old) == BINARY, "stage")

    def collect(self, root, pin):
        check(c["valid"](pin) and root.is_dir() and not root.is_symlink(), "registration")
        check(read(root/"plan.json",pin) == encode(self.plan), "changed plan")
        names = {p.name for p in root.iterdir()}
        files = {"plan.json":pin}
        details, previous, end, expected = [], pin, self.after, self.cache
        def blob(name):
            data = read(root/name)
            files[name] = digest(data)
            return data
        for i,job in enumerate(self.jobs):
            start, event, review = (f"{i:02}.{tag}.json" for tag in ("attempt","capture","review"))
            if start not in names:
                break
            check(not details or not details[-1]["codes"], "continued after failure")
            check(blob(start) == encode(dict(index=i, job=job["index"], pin=pin, previous=previous)), "attempt")
            if event in names:
                data = blob(event)
                obj = parse(data)
                kept, trace = obj["result_json"].encode(), obj["trace"]
                check(data == encode(dict(result_json=kept.decode(), trace=trace)), "capture schema")
                privacy(kept, trace, job, previous)
                outcome, expected, end = observe(self.study, job, kept, trace, previous, end, expected)
                if review in names:
                    receipt = blob(review)
                    check(receipt == encode(dict(index=i, capture=digest(data), outcome=outcome)), "review drift")
                    previous = digest(receipt)
                else:
                    outcome = dict(outcome, phase="interrupted", codes=["missing_review"])
            elif review in names:
                receipt = blob(review)
                entry = parse(receipt)
                phase, code, status = entry["phase"], entry["code"], entry["exit_code"]
                check(phase in PHASES and code in set(REASONS.values()) | {phase} and
                      (status is None or type(status) is int and -128 <= status <= 255)
                      and receipt == encode(dict(index=i,phase=phase,code=code,exit_code=status)),
                      "unrecognized failure")
                outcome = dict(phase=phase, codes=[code], exit_code=status)
            else:
                outcome = dict(phase="interrupted", codes=["missing_capture"])
            details.append(dict(outcome,index=i,job=job["index"],arm=job["arm"]))
        check(set(files) == names, "unregistered or out-of-order record")
        return details, files, previous, end, expected

    def replay(self, root, pin, evidence=None, allow_pending=False):
        rows, files, *_ = self.collect(root,pin)
        stamp = digest(encode(files))
        check(evidence is None or evidence == stamp, "changed evidence")
        failures = [dict(index=r["index"], reasons=r["codes"]) for r in rows if r["codes"]]
        check((allow_pending or len(rows)==2 or failures) and rows, "incomplete pair")
        return dict(plan_sha256=pin,evidence_sha256=stamp,parent_pin=PARENT,parent_evidence=STOPPED,
                    attempts=len(rows),rows=rows,failures=failures,complete=len(rows)==2 and not failures,
                    dictionary_pair_matched=len(rows)==2 and not failures,
                    original_failure_preserved=True,timing_eligible=False,release_qualified=False)

    def seal(self, root, pin, out):
        result = self.replay(root,pin)
        _,files,*_ = self.collect(root,pin)
        check(digest(encode(files)) == result["evidence_sha256"] and root.resolve() not in out.resolve().parents,
              "changed source or nested export")
        out.mkdir(mode=0o700,parents=True,exist_ok=False)
        for name, h in files.items():
            write(out/name, read(root/name,h))
        check(encode(self.replay(out,pin,result["evidence_sha256"])) == encode(result), "export drift")
        return result


def run(study, root, pin, index, cli, model):
    check(os.getenv("OS_CORE_QUEUE") == os.getenv("OS_LOCAL_M5_QUEUE") == "1", "exclusive queue")
    check(lib["driver"]["platform"]() == lib["classic"]["HOST"] and shutil.disk_usage(root).free > 10*g["GIB"],
          "host or storage")
    records, _, previous, end, expected = study.collect(root,pin)
    check(type(index) is int and index in (0,1) and len(records) == index
          and all(not x["codes"] for x in records), "started, rejected or out of order")
    study.build(cli)
    job = study.jobs[index]
    stem = f"{index:02}"
    write(root/(stem+".attempt.json"), encode(dict(index=index,job=job["index"],pin=pin,previous=previous)))
    state = dict(phase="prepare",code=None)
    try:
        with TemporaryDirectory(prefix="dict-audit-") as tmp:
            kept, trace = device["capture"](c,study.study,model,cli,job,BINARY,previous,Path(tmp),state)
        state["phase"] = "stage"
        study.build(cli)
        state["phase"] = "sanitize"
        privacy(kept,trace,job,previous)
    except BaseException as exc:
        phase = "interrupted" if isinstance(exc,(KeyboardInterrupt,InterruptedError)) else state["phase"]
        code = REASONS.get(str(exc), phase)
        write(root/(stem+".review.json"), encode(dict(index=index,phase=phase,code=code,exit_code=state["code"])))
    else:
        # Retain the safe observation before any exception from the original verifier.
        event = encode(dict(result_json=kept.decode(),trace=trace))
        write(root/(stem+".capture.json"), event)
        summary, _, _ = observe(study.study,job,kept,trace,previous,end,expected)
        write(root/(stem+".review.json"), encode(dict(index=index,capture=digest(event),outcome=summary)))
    return study.replay(root,pin,allow_pending=True)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("init","run","seal","replay"):
        p = commands.add_parser(action)
        p.add_argument("folder",type=Path)
        if action in ("init","run"):
            p.add_argument("--cli",type=Path,required=True)
        if action != "run":
            p.add_argument("--tokenizer",type=Path,required=True)
        if action != "init":
            p.add_argument("--pin",required=True)
        if action == "run":
            p.add_argument("--index",type=int,choices=(0,1),required=True)
        if action == "seal":
            p.add_argument("--out",type=Path,required=True)
        if action == "replay":
            p.add_argument("--evidence",required=True)
    args = parser.parse_args()
    if args.command=="run":
        for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
            signal.signal(sig,g["interrupted"])
        model = Path(os.environ["OSCILLA_MODEL_DIR"]).resolve(strict=True)
    study = Audit(model/"tokenizer.json" if args.command=="run" else args.tokenizer)
    if args.command=="init":
        study.build(args.cli.absolute())
        args.folder.mkdir(mode=0o700,parents=True,exist_ok=False)
        data = encode(study.plan)
        write(args.folder/"plan.json",data)
        print(digest(data))
        return 0
    if args.command=="run":
        report = run(study,args.folder,args.pin,args.index,args.cli.absolute(),model)
    elif args.command=="seal":
        report = study.seal(args.folder,args.pin,args.out)
    else:
        report = study.replay(args.folder,args.pin,args.evidence)
    print(json.dumps(report,indent=2,allow_nan=False))
    return int(bool(report["failures"]))


if __name__ == "__main__":
    try:
        result = main()
    except Exception:
        print("Dictionary audit rejected. Check registration, prior replay, inputs and record integrity.",
              file=sys.stderr)
        result = 2
    raise SystemExit(result)
