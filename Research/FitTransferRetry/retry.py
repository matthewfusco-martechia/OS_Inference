"""Frozen design and offline checks only. No collector or device permission."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent / "FitTransfer/review.py"
HOLD = HERE.parent / "FitTransferHold/summary.json"
REVIEW_SHA = "ad8ccdd83e2387471cae131f0a94bb7b5a8a062aeefef216f35344969332e9f9"
HOLD_SHA = "4003d4d96a718fcfdb1ed824787fec4ab58577fae4fc104a841f44cf46b53151"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


require(digest(REVIEW) == REVIEW_SHA and digest(HOLD) == HOLD_SHA, "reference drift")
X = runpy.run_path(str(REVIEW))
F, N = X["F"], X["N"]
V = F["V"]


def register(ctx):
    jobs = []
    for index, (name, mode) in enumerate(X["SCHEDULE"]):
        a = ctx["anchor"][name]
        jobs.append(dict(index=index, name=name, mode=mode, prompt=a["prompt"],
                         off_ids=F["stamp"](a["ids"]), prior_state=X["pin"](a["kv"]) if a["kv"] else None,
                         bridge=X["pin"](ctx["panel"][index]) if index < 3 else None,
                         fields=len(a["target"]), transfer=int(index >= 3 and mode == "fit")))
    return dict(study="fit-transfer-02", interrupted=HOLD_SHA, replay=REVIEW_SHA,
                source=X["G"]["STAGE"], parent=X["PARENT_EVIDENCE"],
                input_inventory=X["pin"](ctx["old"]["inputs"]), prompt_rows=N,
                phases=["forced64", "natural"], stop=151645, max_predictions=64,
                reuse=0, assisted=False, halt_on_first_failure=True, jobs=jobs,
                cpu_idle_min=65, gpu_max=15, swaps_allowed=0, power="AC Power",
                deadline_seconds=360, max_gap_seconds=1.5, process_limit=X["LIMIT"],
                kv_cap=X["CAP"], startup_memory_required=True, launch_allowed=False)


def natural(ctx, tok, forced, row):
    """Compare one natural observation with its authenticated forced replay case."""
    i = forced["index"]
    name, mode = X["SCHEDULE"][i]
    a = ctx["anchor"][name]
    require(0 <= i < 21 and not forced["failures"] and forced["name"] == name
            and forced["mode"] == mode and row["index"] == i and row["mode"] == mode
            and row["name"] == name and row["reuse"] == 0 and row["assisted"] is False
            and row["finish"] == "eos", "identity or termination")
    ids = row["token_ids"]
    ref = row["forced_ids"]
    F["stamp"](ref)
    require(X["O"]["stamp"](ref) == forced["state"]["predictions_sha256"], "forced digest")
    end = next((j for j, token in enumerate(ref) if token in (151643, 151645)), 64)
    require(0 < end < 64 and ref[end] == 151645 and F["same"](ids, ref[:end+1]),
            "natural stream drift")
    # The original diagnostics require exactly 64 observations. Never pad a natural answer.
    grade = X["_answer"](ctx, tok, name, ref)
    require(not grade["foreign"] and grade["stop_index"] == end, "privacy or stop")
    if mode == "fit":
        require(grade["canonical"] and grade["exact"] and grade["correct"] == len(a["target"]),
                "fitted answer regression")
    else:
        require(ref == a["ids"], "control drift")
    state = row["active_kv"]
    pre = V["mark"]("k32", a["prompt"], N, N, state["prefill"]["planes"])
    require(pre["sha256"] == forced["state"]["prefill_sha256"], "prefill drift")
    # Same v1 serialization as the forced checker, with the actual natural cursor.
    rows = N + end
    planes = state["final"]["planes"]
    V["mark"]("k32", a["prompt"], N, N+63, planes)  # validates 240 unique digests
    header = f"oscilla-kv-v1|{V['CHECKPOINT']}|{a['prompt']}|{N}|{rows}|40|8|4|32|64\n"
    root = sha256((header + "root\n" + "\n".join(planes) + "\n").encode()).hexdigest()
    final = dict(active_tokens=rows, active_bytes=rows*V["ROW_BYTES"], planes=planes, sha256=root)
    expected = dict(schema=1, profile="k32", key=32, value=64, checkpoint=V["CHECKPOINT"],
                    pitch=33792, prompt_sha256=a["prompt"], prefill=pre,
                    prefix_after_decode=pre["sha256"], final=final)
    require(set(pre["planes"]).isdisjoint(planes) and F["same"](state, expected), "active state")
    return grade


def check_panel(ctx, tok, replayed, rows):
    """Input must be the unmodified result of the pinned forced replay."""
    summary = X["summary"](replayed)
    require(summary["complete"] and summary["retained_questions"] == 6
            and len(rows) == 21, "incomplete panel")
    grades = []
    for i, (forced, row) in enumerate(zip(replayed["cases"], rows, strict=True)):
        grade = natural(ctx, tok, forced, row)
        if i % 3 == 1:
            require(F["same"](rows[i-1]["active_kv"], row["active_kv"]), "shadow drift")
        grades.append(grade)
    return grades


if __name__ == "__main__":
    plan = register(X["_parents"]()[0])
    require((HERE/"registration.json").read_text() == json.dumps(plan, indent=2, sort_keys=True)+"\n",
            "changed registration")
    print(digest(HERE/"registration.json"))
