"""Authenticate measured predecessors before any native output or child action."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
RUNNER = "43b5578dae19e593d400d73a1ee4095198f4eb8e4c70d143f41e544f301e6264"
src = HERE.parent / "ProjectOlderKeys/study.py"
if src.resolve() != src or sha256(src.read_bytes()).hexdigest() != RUNNER:
    raise ValueError("changed older-key runner")
K = runpy.run_path(str(src))
check, digest, encode, R = (K[k] for k in ("check","digest","encode","R"))
VALUES = ("29478c6bef2060f68c49844a74263d247f04156e0d995237bc7f2bed3f688fdd",
          "c8bd067ba87a200cc781b6120c8af718a12e38397b6aded758cfeeb3392989d2")
HOLD = ["birch_not_recovered", "no_positional_gain", "missing_full_recovery"]


def disposition(report):
    """Classify a recomputed triplet. Failure to diverge at 42 remains a failed study."""
    rows = report["cases"]
    if any("token_ids" not in r for r in rows):
        return "interrupted" if any("interrupted" in r["failures"] for r in rows) else "process_hold"
    if any(r["failures"] for r in rows[:2]):
        return "control_hold"
    if report["pending"] or len(rows) != 3:
        return "partial"
    c = rows[2]
    comp = c["comparison"]
    first = comp["first_difference"]
    if (first is not None and first < 42) or not comp["comparable_cut"]:
        return "history_hold"
    state = [] if first == 42 else ["wrong_first_divergence"]
    if (comp["state_holds"] != state or not comp["changed_cut_planes"] or
            comp["first_changed_cut_plane"] < 24 or not comp["changed_final_planes"] or
            c["failures"] != state + c["quality"]["quality_holds"]):
        return "state_or_resource_hold"
    if report["complete"] and first == 42 and not c["failures"]:
        return "recovered_for_review"
    if c["quality"]["quality_holds"] == HOLD and c["correct_positions"] == 6 and not c["exact"]:
        return "scored_negative"
    return "other_quality_hold"


def negative(source, folder, pin, evidence):
    check(all(R["stamp"](v) for v in (pin,evidence)), "both external older-key pins required")
    report = source.replay(folder,pin,evidence)
    plan, rows, files, _, end = source.collect(folder,pin)
    check(plan["study"] == "older-keys" and plan["stage"] == K["STAGE"]
          and plan["keys"] == source.keys and plan["values"] == source.values
          and digest(encode(files)) == evidence and report["cases"] == rows
          and report["failures"] and not report["complete"]
          and disposition(report) == "scored_negative", "clean scored older-key negative required")
    a,b,c = rows
    check(a["token_ids"] == b["token_ids"] == source.anchor and
          c["token_ids"][:42] == source.anchor[:42] and
          a["state"]["cut_sha256"] == b["state"]["cut_sha256"] and
          c["state"]["changed_samples"] > 0, "older-key controls or witness")
    return dict(pin=pin,evidence=evidence,stage=plan["stage"],binary=plan["registered_cli"]["k32"],
                holds=c["failures"],first_difference=c["comparison"]["first_difference"],
                cut=a["state"]["cut_sha256"],candidate_ids=c["predictions_sha256"],
                sidecar=b["state"]["sidecar_sha256"],inputs=b["state"]["inputs_sha256"],
                samples=[r["state"]["samples_sha256"] for r in (b,c)]), end


def admit(tokenizer, keys, values, older):
    check(tuple(keys[1:]) == R["KEY_PINS"] and tuple(values[1:]) == VALUES,
          "exact early-02 and tailv-01 required")
    source = K["Study"](tokenizer,keys,values)
    receipt, end = negative(source,Path(older[0]),*older[1:])
    return source, receipt, end


def parents(parser, required=True):
    parser.add_argument("--tokenizer",type=Path,required=required)
    for name in ("keys","values","older"):
        parser.add_argument("--"+name,nargs=3,metavar=("DATA","PIN","SHA"),required=required)
