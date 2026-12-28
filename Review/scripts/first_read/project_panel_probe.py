"""Replay the 18-shape attention panel audit. No device or model required.

    python3 -I -B -S "$SRC/project_panel_probe.py" FULL.jsonl
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from types import FunctionType


HERE = Path(__file__).resolve().parent
stage = runpy.run_path(str(HERE/"project_panel_stage.py"))
api = runpy.run_path(str(HERE/"m5_next_verify.py"))
check = api["check"]
RECEIPT = "16302023e5557933ca10f71bbe4e6c87b9e0a351f933cba8ff3f21a2a512c680"
IDENTITY = "7cb61215148346680bd5f1ac069c9309fd3620eb0db0c6f7de2b22a24a11d770"
METHODS = ("resident","panels")
ORDER = (0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0)
check(tuple(x for pair in stage["ROUNDS"] for x in pair)==ORDER, "Changed pair order")


def replay(raw):
    # A private module instance reuses the original shape/timing validator
    # with the two-method order. The four-method source stays immutable.
    original = api["inspect"]
    inspect = FunctionType(original.__code__, dict(original.__globals__, ORDER=ORDER))
    cases = list(api["attention_cases"](False))
    lines = raw.splitlines()
    check(len(cases)==len(lines)==18, "Expected all 18 historical shapes")
    rows, failures, elements = [], [], 0
    for line,(pos,geo) in zip(lines,cases):
        row = api["parse"](line)
        count = (pos["start"]+pos["m"])*1024
        elements += 2*count
        check(type(row) is dict and type(row.get("inverse_bf16_diff_count")) is list
              and all(type(x) is int for x in row["inverse_bf16_diff_count"]), "Invalid inverse audit")
        proof = dict(geo,inverse_bf16_diff_count=[0]*4,inverse_values_each=count,
                     panel_sources=IDENTITY,fallback_checks=12)
        rows.append(inspect(row,pos,proof,"full",api["M5"],METHODS,failures))
    lengths = {}
    for n in (8192,32704):
        detail = api["summarize"]([r for r in rows if r["n"]==n],METHODS)
        detail.pop("faster_than_both",None)
        lengths[str(n)] = detail
    return dict(phase="full",device=api["M5"],methods=METHODS,reference="MLX causal SDPA",
                panel_sources=IDENTITY,sha256=sha256(raw).hexdigest(),shapes=len(rows),
                trials=len(rows)*len(ORDER),inverse_values_per_method=elements,
                attention_values_per_pass=sum(row["values"] for row in rows),
                fallback_guards=len(rows)*12,exact=not failures,failures=failures,lengths=lengths,
                by_shape=[{k:v for k,v in row.items() if k!="times"} for row in rows],
                scope="Seeded BF16 tensors and quantized histories. Each timing includes conversion, "
                      "resident attention, host dispatch and stream synchronization. The 8K shapes "
                      "test correctness only. No 8K engine settings are changed.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    args = p.parse_args()
    report = replay(args.path.read_bytes())
    print(json.dumps(report,allow_nan=False,indent=2))
    if not report["exact"]:
        sys.exit("DISQUALIFIED   BF16 mismatch or nonfinite output")
