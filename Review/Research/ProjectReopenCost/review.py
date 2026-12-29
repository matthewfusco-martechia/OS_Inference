"""Read only pinned synthetic process records. All payback decisions use nanoseconds."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parents[1] / "docs/prefill/project-cycle/evidence"
PINS = {
    "prototype": "33a1930b4e7a0200572297f766d6a7b8242ce8bb6f0ef04e309b9ff6929d73ef",
    "v4-8192": "1ab910c8fe2071a9d5fa8d49602139ec8cb153ed73850d59652ab4bcd5802f2c",
    "v6-32704": "3eb20780acc58bd410d5754fa50020967f00f3bce9e59c2b80acb53821ebe752",
    "v7-8192": "1528b1a84ade5ca6278a23cf26102b37e4c420d69b4de90c02014a3eee9bda70",
    "v7-32704": "b9a89c263387fff26d9a7d40c226b8ef6cb6f5f8dcc6a1e91b1757461bf69962",
    "v9-8192": "6e2a14047349c3db3c71a5b6d964d284ca1ef9405db7461cf99486e9409f5ba1",
    "v9-32704": "c8104c34d06fadb6b5c11c9dd15590825dc15c5f07118fc1ab819af22815bca9",
    "hash-8192": "c7ab45dd1e330955bcab84804b5daec96861a299e8d7f663af22336a0e3c0e6d",
    "hash-32704": "6c1d7a347bdf735defcffe8a84612beb3109536c713780bb96dfbc8d0511cb48",
}
NS = 10**9


def check(ok, why):
    if not ok:
        raise ValueError(why)


def encode(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def pinned(path, expected):
    check(path.is_file() and not path.is_symlink(), "missing regular input")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == expected, "changed evidence: " + path.name)
    return raw


def ns(s):
    check(type(s) in (int, float) and 0 <= s < 3600, "clock")
    return round(s * NS)


def sec(n):
    return round(n / NS, 6)


def first_win(cost, final, complete):
    """Strict positive margin through the last return. One initial visit precedes it."""
    if final > cost:
        return 1
    return None if complete <= 0 else 2 + (cost - final) // complete


def returns(cost, text, complete):
    return [first_win(cost, text, complete), first_win(cost, complete, complete)]


def payback(premium, fingerprint, write, text, complete):
    # Sensitivity only. Replace the observed premium when it is smaller than
    # the timed save stages. Never add those stages twice to the original save.
    charge = max(premium, fingerprint + write)
    return dict(observed_cost=returns(premium, text, complete),
                stage_floor=returns(charge, text, complete),
                rewrite_after_each=returns(charge, text, complete - write))


def blend(cost, hit, miss):
    """Whole-process sensitivity. The last return also runs to process exit."""
    check(cost > 0 and hit > 0 > miss, "mixed outcome")
    def needed(n):
        count = (cost - n * miss) // (hit - miss) + 1
        return count if count <= n else None
    return dict(hit_gain_s=sec(hit), width_loss_s=sec(-miss), initial_s=sec(cost),
                after_one_width_miss=first_win(cost - miss, hit, hit),
                hits_in_3=needed(3), hits_in_10=needed(10),
                limiting_hit_pct=round(-100 * miss / (hit - miss), 3))


def process(row, trace, correct):
    """One command, one request, starting at process spawn."""
    v = ns(row["spawn_visible_s"])
    elapsed = ns(trace["elapsed_s"])
    check(0 < v < elapsed and abs(v - ns(row["request_from_spawn_s"]) - ns(row["visible_s"])) <= 1
          and ns(row["request_from_spawn_s"]) + ns(row["total_s"]) <= elapsed + 1, "launch clock mismatch")
    check(row["sequence"] == 0 and row["audit"] and not row["cancelled"]
          and len(row["ids"]) == 64 and row["cache_bytes"] == (row["length"] + 63) * 46080,
          "unscorable process")
    check(trace["power_start"] == trace["power_end"] and trace["swapouts"] == 0
          and trace["samples"] and trace["sampled_peak_bytes"] > 0, "trace conditions")
    op, name = trace["command"]
    check(name == row["case"] and type(correct) is bool, "case")
    return SimpleNamespace(r=row, name=name, op=op, run=row["run"], ok=correct,
            visible=v, elapsed=elapsed, power=trace["power_end"], binary=trace["binary_sha256"],
            peak=trace["sampled_peak_bytes"], missed=len(trace["missed"]))


def match(test, control):
    check(control.op == control.r["route"] == "fresh" and control.r["reused"] == 0 and
          all(test.r[k] == control.r[k] for k in ("case","length","prompt_sha256","ids","cache_sha256"))
          and test.ok == control.ok, "wrong fresh control or changed output")


def cycle(rows, controls, n):
    save, *rest = rows
    control = controls["baseline"]
    match(save, control)
    check(save.op == "save" and save.r["archive_write_bytes"] > 0 and
          save.binary == control.binary, "unmatched initial save")
    premium = save.elapsed - control.elapsed
    identity, write = ns(save.r["fingerprint_s"]), ns(save.r["write_s"])
    check(0 < identity + write <= save.elapsed - save.visible, "save stages")
    charge = max(premium, identity + write)
    exposure = {}
    launches = {v.run:v for v in (save,control)}
    table = []
    for r in rest:
        if r.op == "fresh":
            continue
        f = controls[r.name]
        match(r, f)
        launches.update({r.run:r, f.run:f})
        hit = r.r["reused"]
        width = 2048 if n == 8192 else 2044
        expected = (0 if r.r["route"] == "fallback" else
                    (4096 if n == 8192 else 16352) if r.name == "edit_at" else
                    (6144 if n == 8192 else 30660))
        check(r.r["restored_tokens"] == hit == expected and hit % width == 0 and
              r.r["processed"] + hit == r.r["length"], "prefix count")
        same_power = len({control.power, save.power, r.power, f.power}) == 1
        same_build = save.binary == f.binary == r.binary
        exact = save.ok and r.ok
        text, whole = f.visible - r.visible, f.elapsed - r.elapsed
        priced = same_build and same_power and exact
        if priced and r.name in ("baseline", "edit_at", "changed_width"):
            exposure[r.name] = (charge, whole)
        table.append(dict(case=r.name, op=r.op, run=r.run, fresh=f.run,
            exact=exact, same_power=same_power, same_build=same_build, reason=r.r["reason"],
            reader_matches_writer=r.binary == save.binary, reader_matches_control=r.binary == f.binary,
            reused=hit, chunks=hit // width, read_bytes=r.r.get("archive_read_bytes"),
            identity_s=sec(ns(r.r["fingerprint_s"])), restore_s=sec(ns(r.r["restore_s"])),
            visible_s=[sec(f.visible),sec(r.visible)], exit_s=[sec(f.elapsed),sec(r.elapsed)],
            signed_net_s=[sec(text-premium),sec(whole-premium)] if same_build and same_power else None,
            two_return_net_s=[sec(whole+text-premium),sec(2*whole-premium)] if priced and hit else None,
            returns=payback(premium,identity,write,text,whole) if priced and hit else None))
    return dict(initial=dict(run=save.run, fresh=control.run, power=save.power,
            visible_s=[sec(control.visible),sec(save.visible)], exit_s=[sec(control.elapsed),sec(save.elapsed)],
            identity_s=sec(identity), write_s=sec(write), written_bytes=save.r["archive_write_bytes"],
            premium_s=sec(premium), stage_floor_s=sec(charge)),
            sampled_peak_bytes=max(a.peak for a in launches.values()),
            missed_polls=sum(a.missed for a in launches.values()), visits=table), exposure


def study(root, key):
    paired = key.startswith("hash-")
    n = 8192 if key == "prototype" else int(key.split("-")[1])
    root = Path(root) / key
    report = json.loads(pinned(root / ("verified.json" if paired else "project.json"), PINS[key]))
    files = report["files"]
    check(sha256(encode(files)).hexdigest() == report["evidence_sha256"]
          and report["release_qualified"] is False, "source receipt")
    def raw(name):
        return pinned(root / name, files[name])
    if paired:
        plan = json.loads(raw("plan.json"))
        trials = report["trials"]
        failed = sorted({a["case"] for a in trials if not a["correct"]})
        peak = max(a["sampled_peak_bytes"] for a in trials)
        missed = sum(a["other_missed_polls"] for a in trials)
        phases = ["serial", "parallel"]
    else:
        summary = report["lengths"][str(n)]
        failed = sorted(k for k,v in summary["fresh_quality"].items() if not v["exact"])
        peak, missed = summary["sampled_peak_bytes"], summary["other_missed_polls"]
        phases = [k for k in ("restart","repeat","miss") if k in summary["phases"]]

    def commands(phase):
        folder = phase if paired else f"{n}-{phase}"
        schedule = plan["blocks"][phase] if paired else json.loads(raw(folder+"/plan.json"))["schedule"]
        logs = [json.loads(line) for line in raw(folder+"/results.jsonl").splitlines()]
        primary = [a for a in logs if a["sequence"] == 0]
        check(len(primary) == len(schedule), "command count")
        for i, (row, command) in enumerate(zip(primary,schedule)):
            if phase == "edits" and command[0] != "fresh":
                continue  # A live edit has no disk launch clock.
            tag = f"{folder}-{i:02}"
            check(row["run"] == tag+"-0" and row["size"] == n, "process index")
            trace = json.loads(raw(folder+"/"+tag+".trace.json"))
            if paired:
                kind, *command = command
                trial = [t for t in trials if t["writer"] == phase][i]
                check(trial["kind"] == kind and trial["command"] == command and
                      trial["elapsed_s"] == trace["elapsed_s"] and trial["spawn_visible_s"] == row["spawn_visible_s"],
                      "wrong paired process")
                correct = trial["correct"]
                binary = plan["profile"][kind]["binary_sha256"]
            else:
                correct = summary["fresh_quality"][row["case"]]["exact"]
                binary = report["binary_sha256"]
            check(trace["binary_sha256"] == binary and trace["command"] == command, "command identity")
            yield process(row, trace, correct)

    refs = {} if paired else {r.name:r for r in commands("controls")}
    if "miss" in phases:
        refs.update({r.name:r for r in commands("edits") if r.name == "changed_width"})
    results, exposures = {}, {}
    for phase in phases:
        rows = list(commands(phase))
        controls = {**refs, **{r.name:r for r in rows if r.op == "fresh"}}
        results[phase], exposures[phase] = cycle(rows, controls, n)
    mixture = {}
    if "miss" in phases:
        cost_m, miss = exposures["miss"]["changed_width"]
        for case in ("baseline","edit_at"):
            cost_h, hit = exposures["restart"][case]
            mixture[case] = blend(max(cost_h,cost_m), hit, miss)
    return dict(input_ids=n, study_inexact_cases=failed, study_sampled_peak_bytes=peak,
                study_below_12_gib=peak < 12*(1<<30), study_unclassified_missed_polls=missed,
                blocks=results, width_sensitivity=mixture)


def review(root=DEFAULT):
    return dict(schema=1, release_qualified=False, consent_tested=False,
        clocks=["launch through visible text","launch through process exit"],
        paired_seconds=["fresh","saved or reopened"], returns=["final visible text","final process exit"],
        scope="Synthetic warm files. No disk evidence for edit_before or edit_after. No measured rewrite after edit.",
        studies={key:study(root,key) for key in PINS})


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT)
    parser.add_argument("--check", action="store_true", help="require the published compact report byte for byte")
    args=parser.parse_args()
    raw=encode(review(args.evidence))
    if args.check:
        check((HERE/"report.json").read_bytes()==raw, "report differs")
        print(sha256(raw).hexdigest())
    else:
        print(raw.decode(),end="")
