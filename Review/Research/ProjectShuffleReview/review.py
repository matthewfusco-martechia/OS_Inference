"""Check the one-prompt shuffle screen. This never issues a stock milestone verdict."""
from argparse import ArgumentParser
from decimal import Decimal as D, localcontext
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy
from statistics import mean, median

HERE = Path(__file__).resolve().parent
DOCS = HERE.parents[1] / "docs/prefill/project-cycle2"
DRIVER = "40d5647898600f65b896b9473ad88fa992f4d9c844a8532dee75202fc094e103"
STAGER = "b66e8ac59e087a494fa2640feddcd2b344bfc6b3ac9b0701a2b70f3a7b870584"
STAGE = "60a686e80ba84b8010938259486009861f106ed5b7fd8589db02c927d0add5f8"
INPUTS = "9d39ead125f7779d0d953141a832d6fef20b7082283facb39a43f6231142e759"
BACKEND = "d4c683888f5f7c4f95facd087a267ccb1bcadbb3b8bee6d335581ad513fe9fb9"
SHADER = "c6f90042469c32922f203550edface596241a8f9edce7b65dc123fdabde99f35"
SCREEN = "891402d6d0704210aab3d9eac18483527a9a67748b81dcf49c0090b44aabdcd9"
EVIDENCE = "c511aff7b1b31e655e783989b47c073756b565fb5a8ba3b27845f854af4ae794"
VERIFIED = "c11fd47f7902ccbe268bb1a7b5041faadba916939846615881f9e96aea51fd3f"
PROMPT = "context_16k"
CASES = {PROMPT: (16384, 64), "coding_prompt": (42, 450), "context_32k": (32768, 64)}
ARMS = ("reference", "shuffle")


def need(test, why):
    if not test:
        raise ValueError(why)


def raw(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return sha256(data).hexdigest()


def pinned(path, pin):
    need(not path.is_symlink() and path.is_file() and path.stat().st_size < 2**22, "invalid input")
    data = path.read_bytes()
    need(sha(data) == pin, "changed " + path.name)
    return data


def fields(row, **values):
    for k, v in values.items():
        need(k in row and raw(row[k]) == raw(v), "different " + k)


def uint(x, minimum=0):
    return type(x) is int and x >= minimum


def archive():
    """Obtain the anchors and historical threshold solely from sealed observations."""
    prior = DOCS / "evidence/shuffle-01/verified.json"
    proof = json.loads(pinned(prior, "b2cb2a3387b8e451213362191a993322b0b47bbb54bcecf5d89090a8a76818f8"))
    fields(proof, pin=SCREEN, evidence=EVIDENCE, allow_full_comparison=True, release_qualified=False,
           wins=484, pairs=504, positions=63, compared_bf16=232243200)
    root = DOCS / "aligned"
    old = json.loads(pinned(root / "verified.json", VERIFIED))
    report = json.loads(pinned(root / "data/results.json", old["files"]["results.json"]))
    processes = old["files"]["processes.jsonl"]
    lines = [json.loads(s) for s in pinned(root / "data/processes.jsonl", processes).splitlines()]
    host = lines[0]
    anchors, medians = {}, {}
    for name, (n, limit) in CASES.items():
        paired = report["cases"][name]["pairs"]
        streams = [v for v in lines if v.get("case") == name]
        need(len(paired) == 5 and len(streams) == 10, "historical coverage")
        first = streams[1]["result"]
        ids = first["token_ids"]
        need(len(ids) == limit, "historical predictions")
        stamp = sha(raw(ids))
        prompt = host["fixtures"][name]
        for i, row in enumerate(streams):
            arm = ("mlx", "oscilla")[i % 2]
            pair = paired[i // 2]
            fields(row, completed=True, arm=arm, pair=i//2+1, input_sha256=prompt,
                   input_tokens=n, stop_at_eos=False, limit=limit)
            fields(pair, identical=limit, tokens_sha256=stamp)
            fields(row["result"], token_ids=ids, tokens_sha256=stamp, decode_tps=pair[arm]["decode_tps"])
            if arm == "oscilla":
                fields(row["result"], kv_bits=16, reused_tokens=0, text_sha256=first["text_sha256"],
                       kv_allocated_bytes=first["kv_allocated_bytes"])
        anchors[name] = dict(prompt_sha256=prompt, prompt_tokens=n, limit=limit, ids=ids,
                             tokens_sha256=stamp, text_sha256=first["text_sha256"],
                             kv_allocated_bytes=first["kv_allocated_bytes"])
        if name == PROMPT:
            medians = {k: median(D(str(p[k]["decode_tps"])) for p in paired) for k in ("oscilla", "mlx")}
    with localcontext() as ctx:
        ctx.prec = 40
        os_rate, mlx = medians["oscilla"], medians["mlx"]
        gap = D(10)**6 * (1/os_rate - 1/(D(".97") * mlx))
    need(gap > 0 and old["comparison"]["failures"] == ["context_16k speed", "follow-up latency"],
         "different historical decision")
    registration = dict(host={k: host[k] for k in ("cpu", "ram_bytes", "macos")},
                        stock=dict(binary=host["executables"]["oscilla"], processes=processes, verified=VERIFIED),
                        model=host["profile"], anchors=anchors)
    history = dict(oscilla_tps=float(os_rate), mlx_tps=float(mlx), ratio=float(os_rate/mlx),
                   old_failures=old["comparison"]["failures"], floor_gap_us_per_id=str(gap))
    return registration, gap, history


def schedule():
    jobs = []
    for i, name in enumerate([*CASES] + [PROMPT]*12):
        merge = 1 if i < 3 else (0, 1, 1, 0)[(i-3) % 4]
        jobs.append(dict(index=i, case=name, merge=merge, pair=0 if i < 3 else 1+(i-3)//2,
                         command=["probe", name+".qwen3.ids.json", "--max-tokens", str(CASES[name][1])]))
    return jobs


def route(n, count, requested):
    eligible = n == 16384
    return dict(schema=1, available=True, requested=bool(requested), steps=count-1, fallback=0,
                eligible=63 if eligible else 0, first=16385 if eligible else 0,
                last=16447 if eligible else 0, shuffled=2520 if eligible and requested else 0)


def validate_plan(plan, registered):
    fields(plan, schema=1, profile="shuffle-16k-01", driver=DRIVER, stager=STAGER, screen_pin=SCREEN,
           screen_evidence=EVIDENCE, review=sha(Path(__file__).read_bytes()), audit=True, timeout_s=1200,
           schedule=schedule(), **registered)
    build = plan["engine"]
    fields(build, schema=1, shader=SHADER, binary=plan["binary"], exe="oscilla",
           stage=STAGE, inputs=INPUTS, backend=BACKEND)
    need(plan["binary"] != registered["stock"]["binary"], "expected a dedicated executable")
    objects = build["objects"]
    need(set(objects) == {"Checkpoint.mm.o", "Engine.cpp.o", "ProjectBudget.cpp.o", "ProjectPrefix.cpp.o",
                          "MetalBackend.mm.o"}, "wrong object inventory")
    need(len({plan["binary"], registered["stock"]["binary"], *objects.values()}) == 7, "duplicate executable or object")
    for pin in [build["binary"], *objects.values()]:
        need(re.fullmatch("[0-9a-f]{64}", pin) and pin != "0"*64, "invalid build receipt")
    return sha(raw(plan) + b"\n")


def validation(row, job, plan, pin, previous):
    anchor = plan["anchors"][job["case"]]
    n, count = CASES[job["case"]]
    fields(row, **job, pin=pin, binary_sha256=plan["binary"], audit=True,
           route=route(n, count, job["merge"]), exit=0, engine="oscilla-cpp-metal", prefill="mlx",
           kv_bits=16, reused_tokens=0, **{k: v for k, v in anchor.items() if k not in ("limit", "ids")})
    ids = row["ids"]
    stop = next((i+1 for i, t in enumerate(anchor["ids"]) if t in (151643, 151645)), count)
    need(raw(ids[:stop]) == raw(anchor["ids"][:stop]), "changed through first stop")
    need(raw(ids[stop:]) == raw(anchor["ids"][stop:]), "changed after stop")
    need(sha(raw(ids)) == row["tokens_sha256"], "different stream digest")
    for k in ("ttft_s", "first_text_s", "decode_tps", "wall_s"):
        x = row[k]
        need(type(x) in (float, int) and math.isfinite(x) and x > 0, "invalid " + k)
    first = round(row["ttft_s"] * 1e9)
    last = first + round(1e9 * (count-1) / row["decode_tps"])
    fields(row, first_ns=first, visible_ns=round(row["first_text_s"]*1e9), last_ns=last)
    need(last > first and row["ttft_s"] == first/1e9 and row["first_text_s"] == row["visible_ns"]/1e9
         and row["decode_tps"] == (count-1)/(last/1e9-first/1e9), "rate differs from callback offsets")
    begin, end = row["start"], row["end"]
    need(type(row["checks"]) is list, "missing power checks")
    earlier = None
    for clock in (begin, *row["checks"], end):
        fields(clock, power="AC Power")
        need(uint(clock["swapouts_pages"]) and uint(clock["monotonic_ns"], 1) and uint(clock["unix_ns"], 1),
             "invalid host counters")
        need(clock["swapouts_pages"] == begin["swapouts_pages"], "swapout")
        if earlier:
            diff = clock["monotonic_ns"]-earlier["monotonic_ns"]
            need(0 < diff <= 20*10**9 and abs(clock["unix_ns"]-earlier["unix_ns"]-diff) < 500000000,
                 "power check gap")
        earlier = clock
    if previous:
        need(previous["swapouts_pages"] == begin["swapouts_pages"], "swapout between launches")
        gaps = [begin[k]-previous[k] for k in ("unix_ns", "monotonic_ns")]
        need(min(gaps) > 0 and abs(gaps[0]-gaps[1]) < 500000000, "overlap or clock gap")
    wall = end["unix_ns"] - begin["unix_ns"]
    duration = end["monotonic_ns"] - begin["monotonic_ns"]
    need(abs(wall-duration) < 500000000 and abs(row["wall_s"] - wall/1e9) < 1e-8, "wall clock")
    need(uint(row["spawn_ns"], 1) and uint(row["elapsed_ns"], 1)
         and 0 < first <= row["visible_ns"] <= last <= row["elapsed_ns"] <= plan["timeout_s"]*10**9
         and begin["monotonic_ns"] <= row["spawn_ns"] <= end["monotonic_ns"] - row["elapsed_ns"],
         "inconsistent timing")
    need(all(uint(row[k], 1) for k in ("phys_footprint_peak_bytes", "resident_bytes", "peak_rss_bytes")),
         "missing process memory")
    before = row["before"]
    if before != {}:
        need(set(before) == {"cpu_idle_pct", "gpu_busy_pct"}, "invalid prelaunch fields")
        idle, busy = before["cpu_idle_pct"], before["gpu_busy_pct"]
        need(type(idle) is list and len(idle) == 2 and all(uint(x) and x <= 100 for x in idle)
             and (busy is None or uint(busy) and busy <= 100), "invalid prelaunch values")
    return count-stop


def compare(rows, gap):
    """Compare per-ID times within pairs. First-token and completion clocks remain separate."""
    items = []
    for i in range(3, 15, 2):
        x, y = rows[i:i+2]
        off, on = (x, y) if not x["merge"] else (y, x)
        a, b = (D(r["last_ns"] - r["first_ns"]) / D(63000) for r in (off, on))
        items.append(dict(pair=x["pair"], first=ARMS[x["merge"]], reference_us=float(a), shuffle_us=float(b),
                          saved_us=a-b, first_id_delta_ms=(on["first_ns"]-off["first_ns"])/1e6,
                          last_id_delta_ms=(on["last_ns"]-off["last_ns"])/1e6))
    changes = [it["saved_us"] for it in items]
    by_first = {k: [it["saved_us"] for it in items if it["first"] == k] for k in ARMS}
    need(len(changes) == 6 and all(len(v) == 3 for v in by_first.values()), "unbalanced schedule")
    omissions = [mean(changes[:i]+changes[i+1:]) for i in range(6)]
    checks = dict(all_six_cheaper=min(changes) > 0, mean_reaches_gap=mean(changes) >= gap,
                  median_reaches_gap=median(changes) >= gap,
                  both_orders_positive=all(mean(v) > 0 for v in by_first.values()),
                  leave_one_out_positive=min(omissions) > 0)
    for it in items:
        it["saved_us"] = float(it["saved_us"])
    observed = {}
    for i, arm in enumerate(ARMS):
        selected = [r for r in rows[3:] if r["merge"] == i]
        busy = [r["before"].get("gpu_busy_pct") for r in selected]
        observed[arm] = dict(mean_us_per_id=mean(1e6/r["decode_tps"] for r in selected),
                             peak_footprint_bytes=max(r["phys_footprint_peak_bytes"] for r in selected),
                             peak_rss_bytes=max(r["peak_rss_bytes"] for r in selected),
                             missing_prelaunch_gpu=busy.count(None),
                             prelaunch_gpu_above_15=sum(v is not None and v > 15 for v in busy))
    return dict(pairs=items, arms=observed, wins=sum(x > 0 for x in changes), mean_saved_us=float(mean(changes)),
                median_saved_us=float(median(changes)),
                by_first={k: dict(pairs=len(v), mean_saved_us=float(mean(v)), median_saved_us=float(median(v)))
                          for k, v in by_first.items()}, omit_one_mean_saved_us=list(map(float, omissions)),
                mean_first_id_delta_ms=mean(p["first_id_delta_ms"] for p in items),
                mean_last_id_delta_ms=mean(p["last_id_delta_ms"] for p in items), checks=checks,
                advance_to_new_comparison=all(checks.values()))


def review(plan, rows):
    registered, gap, history = archive()
    pin = validate_plan(plan, registered)
    need(isinstance(rows, list) and len(rows) == 15, "require 15 complete launches")
    previous, tail = None, 0
    for row, job in zip(rows, schedule(), strict=True):
        tail += validation(row, job, plan, pin, previous)
        previous = row["end"]
    return dict(schema=1, pin=pin, binary=plan["binary"], processes=len(rows),
                matched_ids=sum(len(r["ids"]) for r in rows), after_first_stop_ids=tail,
                sentinels=["coding_prompt", "context_32k"], historical=history,
                dispatches=sum(r["route"]["shuffled"] for r in rows), timed_processes=12,
                scope="One 16K input, six pairs. The prior speed and follow-up failures remain. "
                      "This gate can only support a new official comparison.",
                release_qualified=False, **compare(rows, gap))


def verify(folder, pin, stamp):
    helper = HERE.parent / "ProjectShuffleRun/probe.py"
    pinned(helper, DRIVER)
    pinned(HERE.parent / "ProjectShuffleEngine/stage.py", STAGER)
    result = runpy.run_path(str(helper))["replay"](folder, pin, stamp)
    fields(result, pin=pin, stamp=stamp)
    checked = review(result["plan"], result["rows"])
    fields(checked, pin=pin)
    return dict(checked, stamp=stamp)


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--pin", required=True)
    ap.add_argument("--stamp", required=True)
    print(json.dumps(verify(**vars(ap.parse_args())), indent=2, allow_nan=False))
