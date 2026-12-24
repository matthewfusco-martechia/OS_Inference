"""Offline regression and tamper checks. No inference or archive writes.

python3 -I -B -S ff_verify_test.py [ARCHIVE]
Without ARCHIVE only synthetic fixtures run. An archive, including a partially
completed campaign, also exercises replay and mutations of its actual rows.
"""
from copy import deepcopy
from pathlib import Path
import runpy
import sys


api = runpy.run_path(str(Path(__file__).with_name("ff_verify.py")))
verify, digest, targets = api["verify"], api["digest"], api["targets"]


def expect(condition, label):
    if not condition:
        raise AssertionError(label)


def invalid(label, call):
    try:
        call()
    except api["Invalid"]:
        return
    raise AssertionError("Accepted " + label)


def fixture():
    plans, rows, traces = [], [], {}
    for n in (8192, 32704):
        small = n == 8192
        prior = "dayj-attnrectc-1536" if small else "dayp-attnclip-768"
        selected = "dayff8-attnrectc-768" if small else "dayff32-attnclip-512"
        methods = ["original", prior, selected]
        screens = [] if small else ["dayffmem-attnclip-512"]
        order = [[0, 1, 2], [2, 1, 0], [1, 2, 0], [0, 2, 1]]
        p = dict(n=n, seed=10569031, methods=methods, screens=screens, order=order,
                 sha_by_mode={}, env={}, metal={})
        plans.append(p)
        for m in methods + screens:
            p["sha_by_mode"][m] = [digest(m), digest("audit " + m)]
            p["metal"][m] = {} if m == "original" else {
                k: digest(k) for k in ("attention.h", "attention.inc", "gemm.h")}
            p["env"][m] = {}
        p["env"][selected] = {"OS_FF_SPEED": "pair"}
        if not small:
            p["env"][selected]["OS_FF_TAIL_BLOCKS"] = "4"
            p["env"][screens[0]] = {"OS_FF_TAIL_BLOCKS": "5", "OS_FF_SPEED": "split"}
            p["sha_by_mode"][screens[0]][1] = None

        def add(phase, i, task, seed, names):
            ref = None
            block = f"{phase}-{i:02}-{n}"
            audit = phase == "audit"
            count = 256 if phase == "holdout" else 64
            expected = targets(task, seed)
            # Reproduce one wrong visible answer on every method.
            answer = "0" if task == "program" else " ".join(expected)
            visible = [220 if c == " " else 15 + int(c) for c in answer]
            ids = visible + [151645] + [198] * (count - len(visible) - 1)
            for m in names:
                label = block + "-" + m
                original = m == "original"
                build, style, cap = ("ref", "original", "0") if original else m.split("-")
                wait = {"original": 100., prior: 75., selected: 65. if small else 60.}.get(m, 20.)
                if phase != "holdout":
                    wait = 499. if audit else (20. if m == selected else 80.)
                peak = 15. if phase != "holdout" else (11.5 if m == selected else 13.)
                generation = (count - 1) / 10
                projections = {"original": 0, prior: 195 if small else 780,
                               selected: 156 if small else 741}.get(m, 1014)
                row = dict(
                    n=n, id=label, block=block, mode=m, build=build, prefill=style, cache_mib=int(cap),
                    decoder="standard", env=p["env"][m].copy(), ok=True, phase=phase, task=task, seed=seed,
                    binary_sha256=p["sha_by_mode"][m][int(audit)], metal_sha256=p["metal"][m].copy(),
                    split_projections=projections, overlapped_attention=0 if original else (39 if small else 156),
                    mlx_revision=api["MLX"], cache_allocated_bytes=448266240 if small else (
                        1580728320 if count == 256 else 1557135360),
                    prompt_sha256=api["PROMPTS"].get((n, phase), digest(block)),
                    record_positions=[80] if task == "program" else list(range(80, 88)),
                    token_ids=ids[:], tokens_sha256=digest(ids), answer=answer, expected=expected[:],
                    prediction_count=count, correct_positions=0 if task == "program" else len(expected),
                    exact_answer=task != "program", reused_tokens=0, swapouts_pages=0,
                    created_unix=1800000000 + len(rows) * 1000, seconds=wait+generation+2,
                    ttft_s=wait, first_text_s=wait+.01, engine_seconds=wait+generation,
                    decode_tps=10., generation_seconds=generation, samples=10, lifetime_peak=None,
                    peak_gib=peak, late_gib=peak)
                if audit:
                    row.update(active_bytes=n*46080, cache_sha256=digest(block + " state"))
                if original:
                    ref = row
                elif ref:
                    row.update(ref_id=ref["id"], ref_ttft=ref["ttft_s"], ref_peak=ref["peak_gib"],
                               agrees=True, saving_pct=100 * (1 - wait / ref["ttft_s"]))
                rows.append(row)
                # 64 mapped wired bytes are absent from the resident columns.
                traces["ff/" + label] = [
                    [t, t, int(peak*2**30)-64, 0, 0, 0, 128, 0, 0, 0, 0, 64]
                    for t in ((wait+4)*k/10 for k in range(1, 11))]

        add("tune", 0, "logbook", 902033+n, methods + screens)
        add("audit", 0, "routing", 827401+n, methods)
        for i, task in enumerate(("dictionary", "logbook", "program", "routing")):
            add("holdout", i, task, 10569031+n+193*i, [methods[j] for j in order[i]])
    return plans, rows, dict(columns=api["COLUMNS"], traces=traces)


def synthetic():
    expect(targets("routing", 835593) == ["690146", "235690", "275268", "999552"], "routing")
    expect(targets("program", 5000161+8192+386) == ["44"], "program")
    expect(targets("logbook", 910225) ==
           "431287 393555 645003 288479 991867 138316 320701 796065".split(), "logbook")
    plans, rows, memory = fixture()
    result = verify(plans, rows[::-1], memory, digest(plans))
    expect(result["status"] == "verified" and result["memory_recomputed"], "complete trial")
    expect(result["gates"] == {"combined_35": True, "combined_40": False}, "35% threshold")
    long = result["lengths"]["32704"]
    expect(long["gates"]["combined_40"] and long["paired"]["positions"] == 1024, "40% threshold")
    chosen = long["methods"][2]
    expect(long["paired"]["metrics"][chosen]["exact"] == 3, "shared failures")
    index = next(i for i, r in enumerate(rows) if r["mode"] == chosen and r["block"] == "holdout-01-32704")
    trial = rows[index]

    def edit(**changes):
        return verify(plans, rows[:index] + [dict(trial, **changes)] + rows[index+1:])

    high = edit(peak_gib=12.)
    expect(not high["gates"]["combined_35"], "12 GiB is not below 12 GiB")
    partial = verify(plans, rows[:-1])
    expect(partial["status"] == "partial" and partial["gates"] is None, "incomplete holdouts")
    subset = deepcopy(plans[1:])
    subset[0]["screens"].append(subset[0]["methods"].pop())
    screens = [r for r in rows if r["phase"] == "tune" and r["n"] == 32704]
    expect(verify(subset, screens)["status"] == "partial", "screen-only plan")
    expect(verify(plans, [])["gates"] is None, "empty results")
    extra = screens[-1]
    failure = {k: extra[k] for k in ("n", "id", "block", "mode", "build", "prefill", "cache_mib",
                                    "decoder", "env", "phase", "task", "seed")}
    failure.update(ok=False, seconds=3., error="fixture failed")
    failed = verify(plans, [failure if r is extra else r for r in rows])
    expect(failed["failures"] == [extra["id"]] and failed["gates"] == result["gates"],
           "failed exploratory screen retained and excluded")
    changed = trial["token_ids"][:]
    changed[-1] += 1
    rejected = edit(token_ids=changed, tokens_sha256=digest(changed))
    expect(rejected["status"] == "rejected" and rejected["gates"] is None, "last forced prediction")
    bad = deepcopy(rows)
    audit = next(r for r in bad if r["phase"] == "audit" and r["mode"] == chosen)
    audit.update(cache_sha256=digest("different"), agrees=False)
    expect(verify(plans, bad)["status"] == "rejected", "cache disagreement")
    invalid("plan digest", lambda: verify(plans, rows, plans_sha256=digest([])))
    wrong = deepcopy(plans)
    p = wrong[1]
    key = p["screens"][0]
    p["screens"][0] = key.replace("attnclip", "attnrectc")
    for field in ("env", "metal", "sha_by_mode"):
        p[field][p["screens"][0]] = p[field].pop(key)
    invalid("wrong schedule", lambda: verify(wrong, []))
    early = dict(rows[1], created_unix=rows[0]["created_unix"]-10)
    for field in api["REF_FIELDS"]:
        early.pop(field, None)
    invalid("early screen", lambda: verify(plans, [rows[0], early]))
    invalid("duplicate", lambda: verify(plans, rows + [rows[-1]]))
    invalid("missing trace", lambda: verify(plans, rows, dict(memory, traces={})))
    bad_trace = deepcopy(memory)
    bad_trace["traces"]["ff/" + trial["id"]][0][2] += 64
    invalid("altered process bytes", lambda: verify(plans, rows, bad_trace))
    for key, value in dict(
        env={}, seed=15, created_unix=1, split_projections=780, overlapped_attention=39,
        prompt_sha256=digest("wrong"), binary_sha256=digest("wrong"), metal_sha256={},
        swapouts_pages=1, reused_tokens=True, samples=9, ttft_s=0, first_text_s=float("inf"),
        decode_tps=11, engine_seconds=10, late_gib=14, cache_allocated_bytes=1,
        tokens_sha256=digest([]), expected=[], answer="0", correct_positions=0, exact_answer=False,
    ).items():
        invalid(key, lambda: edit(**{key: value}))
    print("PASS   synthetic reference, partials, thresholds, quality and tamper checks")


def replay(folder):
    result = api["archive"](folder)
    plans = api["load"](folder / "plans.json")
    rows = api["load"](folder / "trials.json")
    for i, row in enumerate(rows):
        if row["ok"]:
            def change(**updates):
                return verify(plans, rows[:i] + [dict(row, **updates)] + rows[i+1:])
            invalid("archived swap", lambda: change(swapouts_pages=1))
            invalid("archived output length", lambda: change(token_ids=row["token_ids"][:-1]))
            invalid("archived score", lambda: change(exact_answer=not row["exact_answer"]))
    print("Replayed", result["status"], "archive with", result["completed"], "successful measurements")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit("Usage: ff_verify_test.py [ARCHIVE]")
    synthetic()
    if len(sys.argv) == 2:
        replay(Path(sys.argv[1]))
