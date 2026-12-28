"""Recompute the Mac Milestone 1 measurement gates without running an engine.

    milestone.py replay REPORT.json [--raw STREAMS.jsonl] [--tokenizer TOKENIZER.json]
    milestone.py capture --output NEW.json --raw NEW.jsonl

Only 'capture' invokes compare.py. Use it in the same inference lock as --measure.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import runpy
from statistics import median
import sys


CAPTURE = Path(__file__).with_name("milestone_capture.py")
wrapper = runpy.run_path(str(CAPTURE))
ROOT, FIXTURES, MODEL, ORDER, fingerprint = (wrapper[k] for k in ("ROOT", "FIXTURES", "MODEL", "ORDER", "fingerprint"))
REVISION = "f7184693987515412daf57f0fc2f4e2066a57524"
LAUNCHERS = {"1c879f3b113d652e3e74c1c28624d63dc4ab2f07b19a09f8d497011c2425e011",
             "4b02b7bc2d9cc851f7975de14629abbe3ca293cb135853fbb9624605a34cd7e3"}
ARMS = ("mlx", "oscilla")
PROFILE = dict(model_type="qwen3", hidden=5120, layers=40, measured=True, memory_only=False,
               mlx_revision=REVISION, memory_definition="peak process physical footprint, excludes clean mapped weights",
               rss_definition="maximum resident set reported by wait4 for this process in bytes on macOS")
FOLLOW = [151644,872,198,3838,572,518,10684,30,17841,448,1172,279,25652,829,13,
          151645,198,151644,77091,198,151667,271,151668,271]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def parse(raw):
    def unique(items):
        result = dict(items)
        check(len(items) == len(result), "duplicate JSON key")
        return result

    def finite(s):
        x = float(s)
        check(math.isfinite(x), "nonfinite number")
        return x

    return json.loads(raw, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)


def same(actual, expected, label):
    check(json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True), label)


def fields(record, **wanted):
    for k, v in wanted.items():
        same(record[k], v, "changed " + k)


def count(x, minimum=0):
    return type(x) is int and x >= minimum


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def valid_hash(x):
    return type(x) is str and x != "0"*64 and re.fullmatch("[a-f0-9]{64}", x)


def valid_ids(ids):
    return type(ids) is list and all(count(v) and v < 151936 for v in ids)


def fixtures():
    check(wrapper["digest"](wrapper["DRIVER"]) == wrapper["DRIVER_PIN"], "different compare.py")
    inputs = {}
    for case, (n, _, pin) in FIXTURES.items():
        ids = parse((ROOT/"tests/fixtures"/(case+".qwen3.ids.json")).read_bytes())
        check(valid_ids(ids) and len(ids) == n and fingerprint(ids) == pin, "changed workload " + case)
        inputs[case] = ids
    return inputs


def load(values):
    cpu, gpu = [], []
    for r in values:
        check(type(r) is dict, "invalid load sample")
        if not r:
            continue
        idle, busy = r["cpu_idle_pct"], r["gpu_busy_pct"]
        check(set(r) == {"cpu_idle_pct", "gpu_busy_pct"} and type(idle) is list and len(idle) == 2 and
              all(count(x) and x <= 100 for x in idle) and (busy is None or count(busy) and busy <= 100),
              "invalid pre-run percentage")
        cpu.extend(idle)
        if busy is not None:
            gpu.append(busy)
    return dict(cpu_idle_min_pct=min(cpu, default=None), gpu_busy_max_pct=max(gpu, default=None),
                missing_cpu=len(values)-len(cpu)//2, missing_gpu=len(values)-len(gpu), before=values)


def metrics(arm):
    check(set(arm) in ({"ttft_s", "decode_tps", "phys_footprint_peak_bytes"},
                       {"ttft_s", "decode_tps", "phys_footprint_peak_bytes", "peak_rss_bytes"}) and
          positive(arm["ttft_s"]) and positive(arm["decode_tps"]) and
          count(arm["phys_footprint_peak_bytes"], 1) and count(arm.get("peak_rss_bytes", 1), 1),
          "invalid time, speed or memory measurement")


def workload(case, saved, failures):
    n, limit, digest = FIXTURES[case]
    fields(saved, prompt_tokens=n, prompt_sha256=digest)
    pairs = saved["pairs"]
    check(type(pairs) is list and len(pairs) <= 5, "invalid pair count")
    for pair in pairs:
        fields(pair, identical=limit)
        check(valid_hash(pair["tokens_sha256"]), "missing token digest")
        check(set(pair["before"]) == set(ARMS), "missing pre-run observations")
        for arm in ARMS:
            metrics(pair[arm])
        if n >= 16384:
            check(type(pair["recall"]) is bool, "missing cargo recall")
            if not pair["recall"]:
                failures.append(case + " retrieval")
    report = dict(prompt_tokens=n, generated_per_arm=limit, prompt_sha256=digest, pairs=len(pairs),
                  claimed_identical_ids=len(pairs)*limit,
                  pair_output_sha256=[pair["tokens_sha256"] for pair in pairs],
                  distinct_output_digests=len({pair["tokens_sha256"] for pair in pairs}),
                  claimed_recall=[pair["recall"] for pair in pairs] if n >= 16384 else None,
                  pre_run={arm: load([p["before"][arm] for p in pairs]) for arm in ARMS})
    if len(pairs) < 5:
        check("summary" not in saved, "summary for incomplete workload")
        return report
    summary = {}
    for arm in ARMS:
        rows = [p[arm] for p in pairs]
        data = {key: median(r[key] for r in rows) for key in ("ttft_s", "decode_tps")}
        data["peak_bytes"] = max(r["phys_footprint_peak_bytes"] for r in rows)
        if all("peak_rss_bytes" in r for r in rows):
            data["peak_rss_bytes"] = max(r["peak_rss_bytes"] for r in rows)
        summary[arm] = data
    speed = summary["oscilla"]["decode_tps"]/summary["mlx"]["decode_tps"]
    ratio = summary["oscilla"]["peak_bytes"]/summary["mlx"]["peak_bytes"]
    summary.update(speed_ratio=speed, footprint_ratio=ratio)
    if "summary" in saved:
        same(saved["summary"], summary, "changed workload summary " + case)
    if n < 32768 and speed < .97:
        failures.append(case + " speed")
    if n == 16384 and ratio > .5:
        failures.append(case + " footprint")
    return dict(**report, **summary, speed_pass=speed >= .97 if n < 32768 else None,
                footprint_pass=ratio <= .5 if n == 16384 else None)


def stock(data):
    fields(data, **PROFILE)
    check(count(data["created_unix"], 1) and type(data["passed"]) is bool, "invalid report header")
    saved = data["cases"]
    check(type(saved) is dict and set(saved) == set(list(FIXTURES)[:len(saved)]), "unexpected workload set")
    failures, reports = [], {}
    for i, case in enumerate(FIXTURES):
        if case not in saved:
            break
        if i:
            check("summary" in saved[list(FIXTURES)[i-1]], "missing prior summary")
        reports[case] = workload(case, saved[case], failures)
    follow = data.get("follow_up")
    if follow is not None:
        check(count(follow["reused"], 16384) and follow["reused"] < 16384+64 and
              count(follow["identical"], 1) and follow["identical"] <= 64 and
              positive(follow["first_text_s"]) and type(follow["recall"]) is bool, "invalid follow-up")
        fields(follow, latency_pass=follow["first_text_s"] < .300)
        if not follow["latency_pass"]:
            failures.append("follow-up latency")
        if not follow["recall"]:
            failures.append("follow-up answer")
    complete = all("summary" in saved.get(k, {}) for k in FIXTURES) and follow is not None and "running" not in data
    if saved:
        fields(data, streaming=True)
    if complete:
        fields(data, passed=not failures)
        if failures:
            fields(data, error="Failed: " + ", ".join(failures))
        else:
            check("error" not in data, "success report has an error")
    else:
        check(not data["passed"], "incomplete success report")
    return dict(status=("incomplete" if not complete else "failed" if failures else "stock_gates_met"),
                completed=complete, streaming_claim=data.get("streaming"), stock_passed=data["passed"],
                failures=failures, error=data.get("error"), interrupted_at=data.get("running"),
                workloads=reports, follow_up=follow,
                claimed_pair_ids=sum(x["claimed_identical_ids"] for x in reports.values()))


def verify_output(row, arm, n, limit, prompt_pin, warm=False, stop=False):
    ids = row["token_ids"]
    check(valid_ids(ids) and (len(ids) <= limit if stop else len(ids) == limit), "wrong generated ID count")
    if stop:
        check(not set(ids).intersection((151643,151645)), "unexpected stop ID in visible-only generation")
    fields(row, tokens_sha256=fingerprint(ids), prefill_step=2048)
    check(positive(row["ttft_s"]) or (not ids and row["ttft_s"] is None), "invalid first-token time")
    check(positive(row["decode_tps"]) if len(ids) > 1 else row["decode_tps"] == 0, "invalid output rate")
    check(count(row["phys_footprint_peak_bytes"], 1) and (warm or count(row["peak_rss_bytes"], 1)), "missing peak")
    if arm == "mlx":
        fields(row, runtime="mlx-swift-lm", api="iterator", loop="upstream", stream="default",
               mlx_swift_lm_commit=REVISION, mlx_swift_version="0.33.0",
               mlx_swift_revision="7ede4fd6d05f63305c1c0ebf4f8c1909a637c574", cache_eval="on",
               prefill_chunking="balanced", prompt_len=n, gen_len=limit,
               eos_ignored=True, warm_requests=0, sampler="ArgMaxSampler", wired_limit_bytes=None)
        stamps = row["token_times_ms"]
        check(type(stamps) is list and len(stamps) == limit and all(positive(t) for t in stamps) and
              all(b>a for a,b in zip(stamps, stamps[1:])), "invalid MLX token times")
        check(math.isclose(row["ttft_s"], stamps[0]/1000, rel_tol=1e-9) and
              math.isclose(row["decode_tps"], 1000*(limit-1)/(stamps[-1]-stamps[0]), rel_tol=1e-9),
              "MLX token clocks disagree")
    else:
        fields(row, prompt_tokens=n, prompt_sha256=prompt_pin, engine="oscilla-cpp-metal", prefill="mlx",
               dense_prefill=False, split_prefill=False, grouped_prefill=False,
               split_projections=0, overlapped_attention=0, kv_bits=16)
        check(valid_hash(row["text_sha256"]) and count(row["kv_allocated_bytes"], 1), "invalid native evidence")
        if not warm:
            fields(row, reused_tokens=0)
    return ids


def recall(tok, result, follow=False):
    # Reproduce the incremental native decoder, then separately check the first answer before EOS.
    ids = result["token_ids"]
    pieces, pending = [], []
    for token in ids:
        pending.append(token)
        piece = tok.decode(pending, skip_special_tokens=True)
        if not piece.endswith("\ufffd"):
            pieces.append(piece)
            pending.clear()
    text = "".join(pieces)+tok.decode(pending, skip_special_tokens=True)
    first = text.splitlines()[0] if text and not follow else text
    end = next((i for i,v in enumerate(ids) if v in (151643,151645)), len(ids))
    before = tok.decode(ids[:end], skip_special_tokens=True)
    expected = ["amber"] if follow else ["cobalt", "amber", "jade"]
    words = re.findall("[a-z]+", before.lower())
    return dict(original_rule=re.findall("[a-z]+", first.lower()) == expected, before_stop=words == expected,
                streamed_text_hash_matches=sha256(text.encode()).hexdigest()==result["text_sha256"],
                positions_before_stop=[i<len(words) and words[i] == word for i,word in enumerate(expected)])


def compare_ids(x, y):
    return dict(left=len(x), right=len(y), matching_positions=sum(a==b for a,b in zip(x,y)),
                first_difference=next((i for i,(a,b) in enumerate(zip(x,y)) if a!=b),
                                      min(len(x),len(y)) if len(x)!=len(y) else None))


def sidecar(raw, report_pin, source, out, inputs, tok):
    records = [parse(line) for line in raw.splitlines()]
    header = records.pop(0)
    fields(header, type="capture", schema=1, compare_sha256=wrapper["DRIVER_PIN"],
           wrapper_sha256=wrapper["digest"](CAPTURE), fixtures={k:v[2] for k,v in FIXTURES.items()}, profile=MODEL)
    files = header["executables"]
    check(set(files) == {"mlx","oscilla","launcher"} and files["launcher"] in LAUNCHERS
          and all(valid_hash(d) for d in files.values())
          and files["mlx"] != files["oscilla"] and count(header["ram_bytes"], 1), "invalid provenance")
    footer = records.pop() if records and records[-1]["type"] == "end" else None
    if footer is not None:
        fields(footer, normal_return=out["stock_passed"], report_sha256=report_pin, assets_stable=True)
    check(len(records) <= len(ORDER), "unexpected extra processes")
    if out["completed"]:
        check(footer is not None and len(records) == len(ORDER), "incomplete sidecar")
    pairs, clocks, unreported = {}, [], []
    first, parent, conversation, warm, fresh = None, None, None, None, None
    for i, item in enumerate(records):
        case, pair, arm = ORDER[i]
        fields(item, type="process", index=i, case=case, pair=pair, arm=arm)
        for boundary in ("start","end"):
            clock = item[boundary]
            check(count(clock["monotonic_ns"], 1) and count(clock["unix_ns"], 1)
                  and (not clocks or clocks[-1]["monotonic_ns"] < clock["monotonic_ns"])
                  and clock["power"] in ("AC Power","Battery Power",None)
                  and (clock["swapouts_pages"] is None or count(clock["swapouts_pages"])), "invalid boundary")
            clocks.append(clock)
        if item["completed"] is not True:
            check(item["completed"] is False and not out["completed"] and i == len(records)-1,
                  "failed process in complete run")
            break
        if case == "stream":
            check(out["streaming_claim"] is True and "result" not in item, "stream evidence disagrees")
            continue
        result = item["result"]
        # Outer timestamps surround a complete child and its initialization.
        # Both native turns run serially in the follow-up process.
        lower_bound = 0
        for turn in (result, result.get("warm")):
            if turn and turn["token_ids"]:
                lower_bound += turn["ttft_s"]
                if len(turn["token_ids"]) > 1:
                    check(positive(turn["decode_tps"]), "invalid token rate")
                    lower_bound += (len(turn["token_ids"])-1)/turn["decode_tps"]
        check(lower_bound <= (clocks[-1]["monotonic_ns"]-clocks[-2]["monotonic_ns"])/1e9,
              "reported generation longer than process")
        if case in FIXTURES:
            n, limit, digest = FIXTURES[case]
            fields(item, input_tokens=n, input_sha256=digest, limit=limit, stop_at_eos=False)
            ids = verify_output(result, arm, n, limit, digest)
            saved = source["cases"][case]["pairs"]
            if pair <= len(saved):
                row = saved[pair-1]
                same(row["before"][arm], item["before"], "changed pre-run load")
                fields(result, **row[arm], tokens_sha256=row["tokens_sha256"])
            else:
                check(not out["completed"], "missing pair")
                unreported.append(i)
            if arm == "mlx":
                fields(item, requested_source=True)
                first = ids
                continue
            diagnostic = compare_ids(first, ids)
            if pair <= len(saved):
                check(first == ids, "claimed equality disagrees with IDs")
            if tok is not None and case != "coding_prompt":
                diagnostic["recall"] = recall(tok, result)
                if pair <= len(saved):
                    same(row["recall"], diagnostic["recall"]["original_rule"], "changed recall")
            pairs.setdefault(case, []).append(diagnostic)
        else:
            check(item["before"] is None, "unexpected follow-up load sample")
            if case == "follow_up":
                n, limit, digest = FIXTURES["context_16k"]
                fields(item, input_tokens=n, input_sha256=digest, limit=limit, stop_at_eos=True)
                parent = verify_output(result, arm, n, limit, digest, stop=True)
                warm = result["warm"]
                tail = warm["continuation_ids"]
                same(tail, parent + [151645,198] + FOLLOW, "changed follow-up prompt")
                conversation = inputs["context_16k"] + tail
                verify_output(warm, arm, len(conversation), limit, fingerprint(conversation), warm=True, stop=True)
                if out["completed"]:
                    check(count(warm["reused_tokens"], n) and warm["reused_tokens"] <= n+len(parent),
                          "incorrect reused prefix")
                    fields(out["follow_up"], reused=warm["reused_tokens"], identical=len(warm["token_ids"]),
                           first_text_s=warm["first_text_s"])
            else:
                fields(item, input_tokens=len(conversation), input_sha256=fingerprint(conversation),
                       limit=64, stop_at_eos=True)
                fields(result, continuation_ids=warm["continuation_ids"])
                fresh = verify_output(result, arm, len(conversation), 64, fingerprint(conversation), stop=True)

    for name, report in out["workloads"].items():
        rows = pairs.get(name, [])
        check(len(rows) >= report["pairs"], "missing measured prediction streams")
        report["raw_comparisons"] = rows
    follow = None
    if fresh is not None:
        follow = compare_ids(warm["token_ids"], fresh)
        if out["completed"]:
            check(follow["first_difference"] is None, "claimed follow-up equality disagrees with IDs")
        if tok is not None:
            follow["recall"] = recall(tok, warm, follow=True)
            if out["completed"]:
                same(out["follow_up"]["recall"], follow["recall"]["original_rule"], "changed follow-up recall")

    swaps = [b["swapouts_pages"] for b in clocks]
    powers = [b["power"] for b in clocks]
    total_swapouts = None
    if swaps and None not in swaps:
        check(all(x<=y for x,y in zip(swaps,swaps[1:])), "regressing system swap counter")
        total_swapouts = swaps[-1]-swaps[0]
    gaps = [abs((b["unix_ns"]-a["unix_ns"])-(b["monotonic_ns"]-a["monotonic_ns"]))/1e9
            for a,b in zip(clocks,clocks[1:])]
    return dict(raw_sha256=sha256(raw).hexdigest(), process_count=len(records),
                order="MLX then Oscilla in every pair", recorded_footer=footer is not None,
                provenance=dict(executables=files, cpu=header["cpu"], macos=header["macos"],
                                ram_bytes=header["ram_bytes"], model=MODEL),
                compared_pair_ids=sum(r["matching_positions"] for group in pairs.values() for r in group),
                unreported_process_indices=unreported, follow_up=follow,
                system_swapouts_pages=total_swapouts, max_abs_clock_gap_s=max(gaps, default=None),
                power_modes=sorted(set(powers)-{None}), missing_power_samples=powers.count(None),
                constant_power=bool(powers) and None not in powers and len(set(powers)) == 1)


def replay(report, raw=None, tokenizer=None):
    inputs = fixtures()
    data = Path(report).read_bytes()
    original = parse(data)
    result = stock(original)
    pin = sha256(data).hexdigest()
    tok = None
    if tokenizer:
        check(raw is not None, "supply raw streams for token decoding")
        from tokenizers import Tokenizer, __version__
        binary = Path(tokenizer).read_bytes()
        check(__version__ == "0.22.2" and sha256(binary).hexdigest() == MODEL["tokenizer.json"],
              "expected the pinned 14B tokenizer and tokenizers 0.22.2")
        tok = Tokenizer.from_str(binary.decode("utf-8"))
    evidence = sidecar(Path(raw).read_bytes(), pin, original, result, inputs, tok) if raw else None
    result.update(report_sha256=pin, streams=evidence, parity_evidence="raw_ids" if raw else "runner_claim_only",
                  recall_evidence="decoded_ids" if tok else "runner_claim_only",
                  scope="Stock Milestone 1 comparison only. The summary alone stores one digest per pair and "
                        "a follow-up count. Its pre-run percentages cannot establish continuous idle conditions. "
                        "The wrapper records power and system swapouts only between processes and may warm files. "
                        "Streaming is a runner claim. The 16K memory gate uses peak physical footprint, excluding "
                        "clean mapped pages. RSS overlaps. 32,768 + 64 has no speed or memory threshold and "
                        "tests three cargo records, without determining a maximum context. Build, wrapper, "
                        "phone compilation and regression checks remain separate.")
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    start = sub.add_parser("capture")
    start.add_argument("--output", type=Path, required=True)
    start.add_argument("--raw", type=Path, required=True)
    read = sub.add_parser("replay")
    read.add_argument("report", type=Path)
    read.add_argument("--raw", type=Path)
    read.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    if args.mode == "capture":
        os.umask(0o077)
        wrapper["capture"](args.output, args.raw)
    else:
        try:
            result = replay(args.report, args.raw, args.tokenizer)
        except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, OSError, ImportError) as exc:
            sys.exit("INVALID  " + str(exc))
        print(json.dumps(result, indent=2, allow_nan=False))
        if result["status"] != "stock_gates_met":
            sys.exit(1)
