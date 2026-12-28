"""Replay the ordinary command's correctness checks separately from the project experiments."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from statistics import median
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
STOCK=runpy.run_path(str(HERE/"milestone.py"))
SUITE=runpy.run_path(str(ROOT/"scripts/project/stock_suite.py"))
SOURCE="a21dc7fac2ce96e5e376af82a3367e11bbeb2167"
check=STOCK["check"]
encode=SUITE["encoded"]


def audit(result):
    """Count the token arrays and the three-record probes separately from the stock return code."""
    streams=result["streams"]
    check(result["completed"] and streams["recorded_footer"] and streams["process_count"]==33
          and not streams["unreported_process_indices"],"incomplete comparison")
    check(result["parity_evidence"]=="raw_ids" and result["recall_evidence"]=="decoded_ids",
          "require raw and decoded evidence")
    check(streams["compared_pair_ids"]==result["claimed_pair_ids"]==2890 and
          streams["follow_up"]["first_difference"] is None,"incomplete aligned coverage")
    check(len(result["workloads"])==3,"different workload set")
    probes={}
    for name,(n,budget,pin) in STOCK["FIXTURES"].items():
        w=result["workloads"][name]
        rows=w["raw_comparisons"]
        check(w["prompt_tokens"]==n and w["prompt_sha256"]==pin and w["pairs"]==len(rows)==5 and
              all(a["first_difference"] is None and a["matching_positions"]==budget for a in rows),
              "incomplete raw pairs")
        if name!="coding_prompt":
            probes[name]=[a["recall"] for a in rows]
    probes["follow_up"]=[streams["follow_up"]["recall"]]
    recall={name:{key:sum(x[key] for x in seq) for key in
                  ("original_rule","before_stop","streamed_text_hash_matches")}|{"n":len(seq)}
            for name,seq in probes.items()}
    conditions=(streams["power_modes"]==["AC Power"] and streams["constant_power"] and
                streams["system_swapouts_pages"]==0 and streams["max_abs_clock_gap_s"]<1)
    return dict(recorded_ac_no_swaps_no_gap=conditions,stock_pass=result["stock_passed"],
                order=streams["order"],aligned_id_matches=streams["compared_pair_ids"],
                follow_up_identical=streams["follow_up"]["matching_positions"],decoded=recall,
                release_qualified=False)


def sensitivity(run):
    """Use every paired observation. Omitting a pair here never changes the benchmark verdict."""
    effects={}
    for case,(n,limit,_) in STOCK["FIXTURES"].items():
        rows=run["cases"][case]["pairs"]
        check(len(rows)==5 and all(p["identical"]==limit for p in rows),"paired speed coverage")
        def ratio(group):
            return median(p["oscilla"]["decode_tps"] for p in group)/median(p["mlx"]["decode_tps"] for p in group)
        rates=[ratio([p]) for p in rows]
        omissions=[ratio(rows[:i]+rows[i+1:]) for i in range(5)]
        observed=ratio(rows)
        check(observed==run["cases"][case]["summary"]["speed_ratio"],"speed ratio disagreement")
        probes=[p["before"][key].get("gpu_busy_pct") for p in rows for key in ("mlx","oscilla")]
        applicable=n<32768
        effects[case]=dict(ratio_of_medians=observed,pair_ratios=rates,omitting_one_pair=omissions,
             pairs_meeting_floor=sum(r>=.97 for r in rates) if applicable else None,
             omissions_meeting_floor=sum(r>=.97 for r in omissions) if applicable else None,
             change_to_floor_pct=100*(.97/observed-1) if applicable else None,
             earlier_first_id=sum(p["oscilla"]["ttft_s"]<p["mlx"]["ttft_s"] for p in rows),
             missing_prelaunch_gpu=probes.count(None),
             prelaunch_gpu_above_15=sum(x is not None and x>15 for x in probes))
    return effects


def tiles(suite):
    """Keep tested safe and mixed math separate, including both layouts and pass counts."""
    expected={f"{mode} {layout} {p}":n
              for mode in ("safe","mixed") for layout in ("head-major","position-major")
              for p,n in (("one-pass",864),("two-pass",4224))}
    got=suite["tiles"]
    check(set(got)==set(expected) and all(row["total"]==expected[k] and
          type(row["equal"]) is int and 0<=row["equal"]<=expected[k] for k,row in got.items()),
          "different tile diagnostics")
    return {key:{f:sum(v[f] for k,v in got.items() if k.startswith(key+" "))
                 for f in ("equal","total")} for key in ("safe","mixed")}


def receipt(root,tokenizer=None,suite_only=False):
    expected={"suite.json"} if suite_only else {"suite.json","results.json","processes.jsonl"}
    check(not root.is_symlink() and {f.name for f in root.iterdir()}==expected,"unexpected evidence files")
    for f in root.iterdir():
        check(not f.is_symlink() and f.is_file() and f.stat().st_size<=2000000,"invalid input")
    suite=STOCK["parse"]((root/"suite.json").read_bytes())
    check(suite["revision"]==SOURCE,"different source attribution")
    report=SUITE["replay"](suite)
    check(report["initial_passed"]==88 and report["initial_skipped"]==56 and
          report["rechecked"]==91 and report["distinct_tests_passed_across_both"]==144,"coverage difference")
    hashes={k:sha256((root/k).read_bytes()).hexdigest() for k in sorted(expected)}
    answer=dict(schema=1,source=SOURCE,files=hashes,checks=report,tiles=tiles(suite),release_qualified=False)
    if not suite_only:
        check(tokenizer is not None,"require the pinned tokenizer")
        result=STOCK["replay"](root/"results.json",root/"processes.jsonl",tokenizer)
        answer.update(comparison=result,summary=audit(result),
                      sensitivity=sensitivity(STOCK["parse"]((root/"results.json").read_bytes())))
    return encode(answer)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--tokenizer",type=Path)
    ap.add_argument("--suite-only",action="store_true")
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--create",type=Path)
    mode.add_argument("--pin")
    a=ap.parse_args()
    raw=receipt(a.root,a.tokenizer,a.suite_only)
    pin=sha256(raw).hexdigest()
    if a.create:
        with a.create.open("xb") as f:
            f.write(raw)
    else:
        check(a.pin==pin,"different comparison summary")
        expected=a.root.parent/"verified.json"
        check(not expected.is_symlink() and expected.read_bytes()==raw,"different stored summary")
    print(pin)
