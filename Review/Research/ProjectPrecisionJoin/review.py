"""Compare K32 control snapshots after each study's independent primary replay."""
from hashlib import sha256
import json
from pathlib import Path
import re


ORDER, CHOICE = "list-order", "choice-margin"
STUDIES = ("early-keys", "tail-values", "question-precision", "generated-history")
# Canonical, sorted, compact report JSON with LF. No filesystem discovery.
PUBLIC = {
    "order-01": (ORDER, "435204c687c9fe3b87193452433836ea941a341de5072dbee9ba53e831eedd04"),
    "choice-01": (CHOICE, "81c781c13d61c96bbfbef221cc101d14ccc3cd4a716855fc749d956420a4dcc3"),
}
PROMPTS = {
    "sham": "12e989659d4f8da91b0b97d3625a492036c0928dca5872118bbdf24bc30ee5af",
    "original": "229f084a4246613c7c7df4507b2611fca60e984d61174e853deb91239f88b1b8",
    "exchange": "72f8f8c00ef7c0a03bc0e7aa47fb6d9db2ee79955b79ae263f12fea897ca3ac1",
}
SCORE = ("slots", "visible", "visible_ids", "stop", "exact", "correct_positions", "shape",
         "format_ok", "numeric_runs", "malformed_runs", "predictions_sha256")
ROOTS = ("prefill_sha256", "final_sha256")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(obj, end=b""):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()+end).hexdigest()


def stamp(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) and value != "0"*64


def identity(report):
    return report["plan_sha256"], report["evidence_sha256"]


def registration(kind, name, report, parent):
    modes = ("off", "on") if kind == CHOICE else ("reference", "shadow", "bf16")
    rows = report["cases"]
    n, total = len(rows), 3*len(modes)
    check(all(map(stamp, identity(report))) and 0 < n <= total and report["documents"] == 1 and
          report["eligible_for_unseen"] is report["timing_eligible"] is report["release_qualified"] is False and
          report["original_gate_unchanged"] is True and report.get("assisted", False) is False and
          report.get("supplied_history", False) is False, "scope")
    failures = []
    for i, r in enumerate(rows):
        j, m = divmod(i, len(modes))
        codes = r["failures"]
        check((r["index"], r["name"], r["arm"], r["mode"]) == (i, tuple(PROMPTS)[j], "k32", modes[m])
              and type(codes) is list and all(isinstance(x, str) and x for x in codes), "schedule")
        if codes:
            check(i == n-1, "continued after failure")
            failures.append(dict(index=i, codes=codes))
    check(report["pending"] == list(range(n,total)) and failures == report["failures"] and
          report["complete"] is (n == total and not failures), "coverage")
    origin = report["parent_pin"], report["parent_evidence"]
    check(all(map(stamp,origin)), "parent identity")
    linked = parent is not None and origin == identity(parent)
    return dict(study=name, plan=identity(report)[0], evidence=identity(report)[1],
                status="complete" if report["complete"] else "stopped" if failures else "partial",
                linked=linked, attempted=n, pending=report["pending"],
                first_failure=failures[0] if failures else None)


def negative(parent, kind):
    """Only the registered, scored sham negative can precede the next study."""
    if not parent or len(parent["cases"]) != 3:
        return False
    row = parent["cases"][2]
    proof = row.get("comparison") or {}
    holds = (row.get("quality") or {}).get("quality_holds", [])
    question = kind == "question-precision"
    return ("birch_not_recovered" in holds and
            row["failures"] == holds + (["incomplete_answer"] if question else []) and
            proof.get("candidate_checked") is True and proof.get("controls_match") is True and
            (not question or bool(proof.get("changed_attention_layers"))))


def control(kind, r, anchor):
    """Check the complete forced trajectory separately from the frozen visible grade."""
    name = r["name"]
    s, ids = r["state"], r["token_ids"]
    check(len(ids) == 64 and all(type(x) is int and 0 <= x < 151936 for x in ids) and
          digest(ids) == r["predictions_sha256"] == anchor["predictions_sha256"], "forced_ids")
    stop = next((i for i,x in enumerate(ids) if x in (151643,151645)), 64)
    check(stop == s["stop_index"] == r["visible_ids"] < 64 and ids[stop] == r["stop"], "stop")
    check(digest([r[k] for k in SCORE]) == digest([anchor[k] for k in SCORE]), "score")
    check(s["prompt_sha256"] == PROMPTS[name], "prompt")
    if kind != CHOICE:
        check((s["case"], s["mode"], s["predictions_sha256"], s["stop_id"]) ==
              (name, r["mode"], r["predictions_sha256"], r["stop"]), "state_identity")
    if kind not in STUDIES[:2]:
        check(s["anchor_match"] is True, "anchor")
    check((s["prompt_rows"],s["final_rows"],s["active_bytes"]) == (32704,32767,32767*48640) and
          all(stamp(s[k]) for k in ROOTS) and s[ROOTS[0]] != s[ROOTS[1]], "state_geometry")
    return {k:s[k] for k in ROOTS}


def pair(kind, report, j, anchor):
    i = j*(2 if kind == CHOICE else 3)
    rows = report["cases"][i:i+2]
    result = dict(question=tuple(PROMPTS)[j], indices=[i,i+1])
    if not rows:
        return dict(result,status="not_attempted")
    if rows[-1]["failures"]:
        return dict(result,status="failed",codes=rows[-1]["failures"])
    try:
        states = [control(kind,r,anchor) for r in rows]
        if len(rows) != 2:
            return dict(result,status="partial")
        check(states[0] == states[1], "within_pair_state")
        if kind == CHOICE:
            check(rows[1]["off_index"] == i and rows[1]["matching_planes_per_snapshot"] == 240,
                  "observer_proof")
        else:
            proof = rows[1]["comparison"]
            pre,final = (("reference_prefill","reference_final") if kind == "question-precision"
                         else ("prefill_sha256","reference_final_sha256"))
            check(proof["controls_match"] is True and proof["candidate_checked"] is False and
                  [proof[pre],proof[final]] == [states[0][k] for k in ROOTS], "shadow_proof")
        return dict(result,status="valid",**states[0])
    except (ValueError,KeyError,TypeError,IndexError) as error:
        return dict(result,status="invalid",reason=str(error) if isinstance(error,ValueError) else "malformed")


def review(bank):
    """Use a trusted ProjectOutcomes bank. No lookup, registration, scoring credit or launch."""
    reports, names = {}, {}
    for name,(kind,_,report) in bank.items():
        if name in PUBLIC:
            check((kind,digest(report,b"\n")) == PUBLIC[name], "changed public anchor")
        elif kind in (ORDER, CHOICE):
            raise ValueError("unregistered anchor")
        elif kind not in STUDIES:
            continue
        check(kind not in reports, "ambiguous study")
        reports[kind], names[kind] = report, name
    order = reports.get(ORDER)
    anchors = {r["name"]:r for r in order["cases"] if r["arm"]=="k32"} if order else {}
    studies, controls, mismatches = {}, {}, []
    compared = matched = planned = 0
    for kind in (CHOICE,*STUDIES):
        if kind not in reports:
            studies[kind] = dict(status="absent")
            continue
        parent = ORDER if kind in (CHOICE,STUDIES[0]) else STUDIES[STUDIES.index(kind)-1]
        doc = reports[kind]
        try:
            info = registration(kind,names[kind],doc,reports.get(parent))
        except (KeyError,TypeError,IndexError) as error:
            raise ValueError("malformed report") from error
        if parent != ORDER:
            info["linked"] &= (studies[parent].get("linked",False) and
                               (doc.get("order_pin"),doc.get("order_evidence")) == identity(order) and
                               negative(reports[parent],parent) and
                               studies[parent]["pairs"][0]["status"] in ("match","mismatch","no_observer"))
        studies[kind] = info
        info["pairs"] = []
        for j,question in enumerate(PROMPTS):
            item = pair(kind,doc,j,anchors[question]) if order else dict(question=question,status="no_order")
            info["pairs"].append(item)
            if kind != CHOICE:
                planned += 1
                item["eligible"] = False
            if item["status"] != "valid":
                continue
            if not info["linked"]:
                item["status"] = "unlinked"
            elif kind == CHOICE:
                controls[question] = item
                item.update(prompt_sha256=PROMPTS[question],predictions_sha256=anchors[question]["predictions_sha256"])
            elif question not in controls:
                item["status"] = "no_observer"
            else:
                compared += 1
                diff = [k.removesuffix("_sha256") for k in ROOTS if item[k]!=controls[question][k]]
                item["status"] = "mismatch" if diff else "match"
                item["eligible"] = not diff
                if diff:
                    mismatches.append(dict(study=names[kind], question=question, snapshots=diff))
                else:
                    matched += 1
    return dict(order_anchor=dict(plan=identity(order)[0],evidence=identity(order)[1]) if order else None,
                studies=studies, observer_pairs=len(controls), planned=planned, compared=compared,
                matched=matched, unavailable=planned-compared, unexplained=mismatches,
                all_planned_match=planned>0 and matched==planned, historical_state_observed=False,
                eligible_for_unseen=False, release_qualified=False, timing_eligible=False)


def public_bank():
    base = Path(__file__).resolve().parents[2]/"docs/prefill/project-cycle2/evidence"
    return {n:(k,{},json.loads((base/n/"verified.json").read_bytes())) for n,(k,_) in PUBLIC.items()}


if __name__ == "__main__":
    print(json.dumps(review(public_bank()),sort_keys=True,allow_nan=False))
