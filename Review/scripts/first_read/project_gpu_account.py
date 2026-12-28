"""Investigate a failed paired profile using its private raw monitor logs.

    python3 -I -B -S project_gpu_account.py OUT --pin PLAN_SHA256

Never yields an eligible comparison, even if every command is present.
A trailing zero reading must consist solely of an all-zero TOTAL row
and is retained in the compact record. Null process polls are listed.
The original strict validator is called unchanged and must have rejected
that same memory trace. Any other failure stops this investigation.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
strict = runpy.run_path(str(HERE/"project_gpu_verify.py"))
v, p = strict["v"], strict["p"]
check, fields, parse, pinned = (strict[k] for k in ("check", "fields", "parse", "pinned"))


def monitor(raw, samples, row, name):
    fields(raw, name, input_tokens=row["n"], **{k:row[k] for k in (
        "prompt_sha256", "token_ids", "tokens_sha256", "ttft_s", "decode_tps",
        "cache_allocated_bytes", "cache_bits", "completed", "swapouts_pages", "reused_tokens")})
    check(not raw.get("error") and not raw.get("stopped_by_guard"), "interrupted run")
    missed, zeros, present = [], [], []
    last, peak = 0, 0
    elapsed = row["ttft_s"] + 63/row["decode_tps"]
    for i, poll in enumerate(raw["samples"]):
        t = poll["system"]["seconds"]
        check(t > last and t >= .799 + 1.25*i and t <= row["ended_unix"]-row["created_unix"],
              "invalid raw poll clock")
        last = t
        event = poll["process"]
        if event is None:
            missed.append(t)
            continue
        counters = event["rows"]
        check("TOTAL" in counters, "missing TOTAL counters")
        item = [event["seconds"], t]
        for k in ("TOTAL", "mapped file"):
            item += [counters[k][c] for c in v["memory"]["counters"]] if k in counters else [0]*5
        b = v["memory"]["estimated_bytes"](item)
        fields(event["estimate"], name, seconds=t, estimated_resident_bytes=b)
        peak = max(peak, b)
        if not b:
            check(i+1 == len(raw["samples"]) and t > elapsed and item[0] == item[1]
                  and set(counters) == {"TOTAL"} and set(counters["TOTAL"].values()) == {0},
                  "unexplained zero process sample")
            zeros.append(t)
        present.append(item)
    check(present == samples and len(missed) == raw.get("missed_process_samples", 0),
          "raw versus compact monitor discrepancy")
    check(peak == raw["peak_estimate"]["estimated_resident_bytes"] == row["peak_gib"]*2**30,
          "raw peak mismatch")
    positive = present[:-1] if zeros else present
    gap = v["trace"](positive, row, name)
    return dict(raw_polls=len(raw["samples"]), positive=len(positive), missed_s=missed, zero_total_s=zeros,
                max_positive_interval_s=gap, positive_peak_bytes=peak, ttft_plus_decode_s=elapsed,
                last_positive_s=positive[-1][0], compact_matches_raw=True)


def public_monitor(raw):
    # Only copy counters consumed by monitor(). No command, path or prompt text.
    result = {k:raw[k] for k in (
        "input_tokens", "prompt_sha256", "token_ids", "tokens_sha256", "ttft_s", "decode_tps",
        "cache_allocated_bytes", "cache_bits", "completed", "swapouts_pages", "reused_tokens")}
    for k in ("error", "stopped_by_guard", "missed_process_samples"):
        if k in raw:
            check(not raw[k] or k=="missed_process_samples", "failed trial")
            result[k]=raw[k]
    result["peak_estimate"] = {"estimated_resident_bytes":raw["peak_estimate"]["estimated_resident_bytes"]}
    result["samples"]=[]
    for poll in raw["samples"]:
        event = poll["process"]
        if event is not None:
            rows = {k:r for k,r in event["rows"].items() if k in ("TOTAL","mapped file")}
            event = dict(seconds=event["seconds"], rows=rows,
                         estimate={k:event["estimate"][k] for k in ("seconds","estimated_resident_bytes")})
        result["samples"].append(dict(system={"seconds":poll["system"]["seconds"]},process=event))
    return result


def accounting(output, pin, *, exported=False):
    folder = output/"records"
    try:
        strict["verify"](folder, pin)
    except v["helpers"]["Invalid"] as failure:
        reason = str(failure)
        check(reason.endswith(" sampled peak"), "unexpected strict failure")
    else:
        raise ValueError("Use project_gpu_verify.py for a strict profile")
    # The strict validator checked registration, all source fingerprints,
    # allowed records and memory trace keys before checking the first peak.
    plan = parse(pinned(folder/"plan.json", pin))
    traces = v["load_traces"](folder, plan["schedule"])
    _, controls = v["archive"]()
    polls, lengths, previous = {}, {}, (0,0)
    for name in plan["schedule"]:
        task, arm, n = name.split("-")
        key = "-".join((task, "reference" if arm == "current" else "core", n))
        private = output/"private"/name
        row = parse((folder/(name+".json")).read_bytes())
        clock = parse((folder/(name+".clock.json")).read_bytes())
        if not exported:
            check(row == parse((private/(key+"-report.json")).read_bytes())
                  and clock == parse((private/"clock.json").read_bytes()), "changed compact trial")
        spec = plan["builds"][n][arm]
        ref = controls[n,task]
        v["observation"](row, name, spec, ref)
        fields(row, name, token_ids=ref["token_ids"])
        previous, power, gap = v["clocks"](clock, row, name, previous)
        source = (output/"polls"/(name+".json")) if exported else (private/(key+".json"))
        readings = parse(source.read_bytes())
        if exported:
            check(public_monitor(readings)==readings, "unexpected diagnostic fields")
        polls[name] = monitor(readings, traces[name], row, name)
        raw = [] if exported else [
            line[11:] for line in (private/(key+".stderr")).read_bytes().splitlines()
            if line.startswith(b"PROJECTGPU ")]
        if arm == "current":
            check(not raw, "instrumented control")
            clean, src, clean_gap = row, power, gap
            continue
        check(src == power, "power changed")
        packed = (folder/(name+".metal.json")).read_bytes()
        if not exported:
            check(len(raw) == 1 and raw[0] + b"\n" == packed, "different command trace")
        summary = strict["trace_summary"](parse(packed), row, clean)
        stages = summary["stages"]
        stores = sum(stages[k]["logical_output_bytes"] for k in ("output", "down"))
        # Even deleting all four adjacent commands would remove no more
        # than this amount from this trace if the rest stayed constant.
        ceiling = sum(stages[k]["gpu_ns"] for k in ("input", "post", "output", "down"))/1e9
        lengths[n] = dict(summary, power=power, max_abs_clock_gap_s=max(clean_gap, gap),
                          projected_temporary_bytes=stores, logical_store_plus_read_bytes=2*stores,
                          input_post_output_down_command_sum_s=ceiling)
    check([k+" sampled peak" for k,val in polls.items() if val["zero_total_s"]] == [reason],
          "strict rejection disagrees with raw monitor")
    return dict(status="rejected_diagnostic_only", eligible=False, strict_failure=reason, pin=pin,
                scope="Retained failed timing pair for investigation only. Command timestamps include "
                      "overlap. Tensor bytes are logical, not measured memory traffic. A final zero "
                      "or null footprint poll may reflect child exit. No trial is promoted.",
                monitor=polls, lengths=lengths)


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--pin", required=True)
    ap.add_argument("--exported",action="store_true",help="diagnostic replay with sanitized monitor counts only")
    ap.add_argument("--write-polls",type=Path,help="review a private capture and save just the monitor inputs")
    args = ap.parse_args()
    result = accounting(args.output, args.pin, exported=args.exported)
    if args.write_polls:
        check(not args.exported,"export from original records only")
        args.write_polls.mkdir()
        for name in result["monitor"]:
            task, arm, n = name.split("-")
            key = "-".join((task,"reference" if arm=="current" else "core",n))
            data = parse((args.output/"private"/name/(key+".json")).read_bytes())
            (args.write_polls/(name+".json")).write_text(json.dumps(public_monitor(data),sort_keys=True)+"\n")
    print(json.dumps(result, indent=2, allow_nan=False))
