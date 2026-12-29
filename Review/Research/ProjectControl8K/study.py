"""Fresh 8K same-binary projection control. Only run dispatches a single device job."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import signal
from statistics import fmean, median
from types import FunctionType
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BANK = ROOT/"docs/prefill/project-cycle2/evidence/k32-02"
INDEX = "94a76b8a8bdac96859684776123919b6c6cae624873c6fbfca2f17c38f1f606b"
OLD = "da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10"
EVIDENCE = "ed4ac870c7ed7b1753d124b7f8c05eb6dbac3fe9561593b44a933926e150421b"
STAGER = "2d4c433210d9f4b18475a68e53c9d25932dfb06e00cf7c0538e136ede4284e0d"
STAGES = {"g64": "62ad1ea5af3663ecaf52450cfad80ab7a9ef45e67ef99ba88670e01c3cc69ab9",
          "k32": "735de963c041dca9492c2b8acd29b7276cdb934cc59ebc2c9f9719b8648d8bd0"}
COLLECTOR = "1610d2d84391af27cda3c573caee89820517a448c982afac1802c9f54abc803c"
LAUNCH = "a2a4043a259612db18e52575a98160af56be3ac8b50ca88e6c3b588ed68ac6c8"
N, PITCH, CASE = 8192, 9728, "baseline"
ARMS = ("g64", "k32")
WIDTH = {"g64": 64, "k32": {"key": 32, "value": 64}}
BYTES = {"g64": 46080, "k32": 48640}
CELLS = {"A": ("g64", "reference"), "B": ("g64", "packed"),
         "C": ("k32", "reference"), "D": ("k32", "packed")}
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")
SCHEDULE = "ABDC" + "".join(ORDERS)
PREFIX = b"CONTROL8K "
CLOCKS = ("ttft_s", "forced_s")
OBSERVED = CLOCKS + ("first_text_s", "tokens_2_64_s", "setup_s", "elapsed_s", "entry_to_first_s")
FAILURES = {"foreign marker": "privacy", "unobserved memory interval": "poll_gap",
            "unconfirmed footprint miss": "poll_miss", "late exit after missed poll": "poll_exit",
            "timeout, swap or power change": "resource", "swap or power change in preflight": "preflight",
            "invalid process clocks or sleep": "clocks", "power or elapsed guard": "clock_power",
            "unexpected power change": "power", "trace swapouts": "swap", "nonzero CLI exit": "exit",
            "reconstructed CLI bytes changed": "stdout", "overlapping trials": "chronology",
            "marker": "route_line", "audit separation": "wrong_audit", "logical planes": "planes",
            "reused audit plane": "planes", "route or active state": "route_state",
            "session clocks": "clock_setup", "turn clocks": "clock_turn",
            "early missing poll": "poll_miss", "different host": "host",
            "unconfirmed missed sample": "poll_miss", "power or swap change": "resource"}


def trusted(path, pin):
    if path.resolve() != path or sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("source identity")
    return runpy.run_path(str(path))


stage = trusted(HERE/"stage.py", STAGER)
g = trusted(HERE.parent/"ProjectG32Check/g32.py", COLLECTOR)
check, read, digest, encode, write = (g[k] for k in ("check", "bounded", "digest", "encode", "write"))
lib = g["library"](ROOT)
launch = trusted(HERE.parent/"ProjectFastK32Check/launch.py", LAUNCH)
parse = lib["parse"]
CHECKPOINT = lib["assets"]["checkpoint_sha256"]
stamp = lib["quality"]["stamp"]


def fixture(tok):
    # Restrict the sealed generator in a fresh namespace, leaving its own globals unchanged.
    source = lib["work"]["generate"]
    generate = FunctionType(source.__code__, dict(source.__globals__, SIZES=(N,), CASES=(CASE,)))
    project, files = generate(tok)
    case, = project["cases"]
    raw = files[case["path"]]
    check((case["name"], case["size"], case["width"]) == (CASE, N, 2048) and
          set(files) == {"8192/baseline.json"} and lib["valid_ids"](parse(raw), N) and
          digest(raw) == case["sha256"] == stage["PROMPT"] == g["SHORT_PROMPT"], "8K identity")
    return {(N, CASE): (raw, case, None, None)}


def proof(paths, old):
    objects = dict(zip(g["OBJECTS"], old["objects"], strict=True))
    binaries = {}
    for arm in ARMS:
        cli = paths[arm]
        check(cli.name == "oscilla" and cli.resolve() == cli and cli.is_file() and
              os.access(cli, os.X_OK), "binary")
        receipt = parse(read(cli.parent/"stage.json", STAGES[arm]))
        check(receipt["parent_stage"] == stage["PARENT"][arm] and
              receipt["prompts"] == {"8192/baseline": stage["PROMPT"]} and
              receipt["kv_group_size"] == WIDTH[arm] and receipt["overlay"]["stage.py"] == STAGER,
              "stage")
        for name, pin in receipt["output"].items():
            stage["read"](cli.parent/name, pin)
        check(read(cli.parent/"build-inputs.json") == encode(dict(stage=STAGES[arm], objects=objects)),
              "release objects")
        binaries[arm] = digest(cli.read_bytes())
    return binaries


def valid(pin):
    return type(pin) is str and re.fullmatch("[0-9a-f]{64}", pin) and pin != "0"*64


def mark(arm, n, planes):
    check(type(planes) is list and len(planes) == len(set(planes)) == 240 and
          all(valid(h) for h in planes), "logical planes")
    k = 64 if arm == "g64" else 32
    header = f"oscilla-kv-v1|{CHECKPOINT}|{stage['PROMPT']}|{N}|{n}|40|8|4|{k}|64\nroot\n"
    root = digest((header + "".join(h+"\n" for h in planes)).encode())
    return dict(active_tokens=n, active_bytes=n*BYTES[arm], planes=planes, sha256=root)


def active_kv(arm, pre, final):
    left = mark(arm, N, pre)
    right = mark(arm, N+63, final)
    check(set(pre).isdisjoint(final), "reused audit plane")
    return dict(schema=1, profile=arm, key=64 if arm == "g64" else 32, value=64,
                checkpoint=CHECKPOINT, prompt_sha256=stage["PROMPT"], pitch=PITCH,
                prefill=left, final=right, prefix_after_decode=left["sha256"])


def stderr(raw, job):
    check(raw.startswith(PREFIX), "marker")
    record = parse(raw[len(PREFIX):])
    arm, mode = CELLS[job["cell"]]
    active = None
    check(record.get("audit") is job["audit"] and
          (isinstance(record.get("active_kv"), dict) if job["audit"] else record.get("active_kv") is None),
          "audit separation")
    if job["audit"]:
        kv = record["active_kv"]
        active = active_kv(arm, kv["prefill"]["planes"], kv["final"]["planes"])
    setup, ready, turn, returned = (record[k+"_ns"] for k in ("setup", "ready", "turn", "returned"))
    check(all(type(t) is int for t in (setup, ready, turn, returned)) and
          0 < setup < ready <= turn < returned <= g["TTL"]*10**9, "session clocks")
    expected = dict(schema=1, profile=arm, mode=mode, audit=job["audit"],
                    n=N, pitch=PITCH, prompt_sha256=stage["PROMPT"],
                    calls=1092 if mode == "packed" else 0, tails=273 if mode == "packed" else 0,
                    setup_ns=setup, ready_ns=ready, turn_ns=turn, returned_ns=returned, active_kv=active)
    check(raw == PREFIX + encode(expected), "route or active state")
    return expected


def cost(row, proc):
    first = row["ttft_s"]
    after = 63 / row["decode_tps"]
    return dict(ttft_s=first, forced_s=first+after, first_text_s=row["first_text_s"], tokens_2_64_s=after,
                elapsed_s=proc["elapsed_s"], outside_forced_s=proc["elapsed_s"] - (first+after),
                peak_bytes=proc["sampled_peak_bytes"], footprint_peak_bytes=row["phys_footprint_peak_bytes"],
                resident_bytes=row["resident_bytes"], allocated_bytes=row["kv_allocated_bytes"],
                samples=proc["samples"], exit_misses=proc["possible_exit_polls"],
                power=proc["power"], swapouts=proc["swapouts"])


def comparison(blocks, base, candidate):
    pairs = [(table[base], table[candidate]) for table in blocks]
    first = [a["index"] < b["index"] for a, b in pairs]
    check(first.count(True) == first.count(False) == 2, "order balance")
    by_clock = {}
    for key in OBSERVED:
        ref, alt = ([p[j][key] for p in pairs] for j in (0, 1))

        def delta(which):
            return 100*(sum(alt[i] for i in which) / sum(ref[i] for i in which) - 1)

        all_pct = delta(range(4))
        order = [delta([i for i in range(4) if first[i] == flag]) for flag in (True, False)]
        omit = [delta([j for j in range(4) if i != j]) for i in range(4)]
        by_clock[key] = dict(mean=[fmean(ref), fmean(alt)], median=[median(ref), median(alt)],
                             pairs_pct=[delta([i]) for i in range(4)], mean_delta_pct=all_pct,
                             base_first_pct=order[0], candidate_first_pct=order[1], leave_one_out_pct=omit,
                             worst_mean_delta_pct=max(all_pct, *order, *omit))
    return dict(base=base, candidate=candidate, base_first=first, clocks=by_clock)


def timing(rows):
    measured = [r for r in rows if not r["audit"]]
    check(len(measured) == 16 and not any(r["failures"] for r in rows), "timing coverage")
    blocks = [{r["cell"]: r for r in measured[i:i+4]} for i in range(0, 16, 4)]
    check(["".join(t) for t in blocks] == list(ORDERS), "block membership")
    results = {a+b: comparison(blocks, a, b) for a, b in ("AB", "CD", "AC", "BD", "AD")}
    # Avoid comparing only to an unoptimized G64. Averages, both orders and every
    # one-block omission must agree before flagging any further 8K investigation.
    passes = all(results["CD"]["clocks"][key]["worst_mean_delta_pct"] < 0 and
                 max(results[code]["clocks"][key]["worst_mean_delta_pct"] for code in ("BD", "AD")) <= 0
                 for key in CLOCKS)
    interaction = {}
    for key in CLOCKS:
        # Descriptive difference in seconds of the two projection effects.
        values = [(t["D"][key]-t["C"][key])-(t["B"][key]-t["A"][key]) for t in blocks]
        interaction[key] = dict(per_block_s=values, mean_s=fmean(values))
    return dict(comparisons=results, warrants_follow_up_8k_only=passes,
                projection_effect_difference_k32_minus_g64=interaction,
                peak_bytes_by_cell={c:max(t[c]["peak_bytes"] for t in blocks) for c in CELLS})


class Study(g["Study"]):
    def __init__(self, tokenizer):
        self.lib = lib
        self.tok = lib["work"]["tokenizer"](tokenizer)
        self.data = fixture(self.tok)
        # Only the sealed plan and its two 8192 processes are opened.
        idx = parse(read(BANK/"index.json", INDEX))
        files = idx["files"]
        check(digest(encode(files)) == idx["study"]["evidence"] == EVIDENCE and
              files["plan.json"] == idx["study"]["pin"] == OLD, "parent pins")

        def old(key):
            return read(BANK/"data"/key, files[key])

        self.old = parse(old("plan.json"))
        check(self.old["inputs"] == lib["assets"]["inputs_sha256"] and
              self.old["checkpoint"] == CHECKPOINT and self.old["host"] == lib["classic"]["HOST"],
              "parent profile")
        self.anchors, self.original, self.after = {}, {}, 0
        for i, arm in enumerate(ARMS):
            job = self.old["jobs"][i]
            group = job["group"]
            check((job["name"], job["n"], group) == (CASE, N, 64 if arm == "g64" else "k32") and
                  job["prompt_file_sha256"] == stage["PROMPT"] and job["allocated"] == PITCH*BYTES[arm] and
                  self.old["stage"][str(group)] == stage["PARENT"][arm], "wrong anchor")
            prev = files["00.trace.json"] if i else OLD
            check(old(f"{i:02}.attempt.json") == encode(dict(index=i, plan=OLD, previous=prev)), "old attempt")
            row, proc, self.after = self.validate(old(f"{i:02}.result.json"), parse(old(f"{i:02}.trace.json")),
                                                  job, self.old["registered_cli"][str(group)], prev, self.after)
            self.anchors[arm] = row["token_ids"]
            score = self.grade(row)
            # The parent job's control key always refers to G64, even on K32.
            # Preserve the two distinct post-stop streams from their sealed rows.
            check(proc["sampled_below_12_gib"] and score["exact"] and
                  stamp(self.anchors["g64"]) == job["control"]["ids_sha256"], "old anchor")
            self.original[arm] = dict(index=i, **cost(row, proc), score=score)

    def grade(self, row):
        ids = row["token_ids"]
        case = self.data[N, CASE][1]
        score, _, _ = lib["evaluate"](self.tok, CASE, case, ids)
        diag = score["diagnostics"]
        check(not diag["foreign_visible"] and not diag["foreign_anywhere"] and
              not any(v in row["text"] for k, v in lib["work"]["SECRETS"].items() if k != case["session"]),
              "foreign marker")
        end = score["visible_ids"]
        return dict(score, stop_id=ids[end] if end < 64 else None)

    def response(self, row, job):
        return super().response(row, dict(job, group=WIDTH.get(job["group"], job["group"])))

    def plan(self, binaries):
        check(set(binaries) == set(ARMS) and len(set(binaries.values())) == 2 and
              all(valid(v) and v not in self.old["registered_cli"].values() for v in binaries.values()),
              "binary pins")
        jobs = []
        for i, cell in enumerate(SCHEDULE):
            group, mode = CELLS[cell]
            audit = i < 4
            jobs.append(dict(index=i, name=CASE, n=N, cell=cell, group=group, mode=mode, block=i//4,
                             audit=audit, env={"OS_CONTROL8K": mode, "OS_CONTROL8K_AUDIT": str(int(audit))},
                             command=["probe", "baseline.ids.json", "--kv-bits", "4", "--max-tokens", "64"],
                             prompt_file_sha256=stage["PROMPT"], allocated=PITCH*BYTES[group],
                             anchor_sha256=stamp(self.anchors[group])))
        return dict(schema=1, study="control_8k", runner=digest(read(Path(__file__))), collector=COLLECTOR,
                    launcher=LAUNCH, stager=STAGER, stages=STAGES, parent_pin=OLD, parent_evidence=EVIDENCE,
                    host=self.old["host"], checkpoint=CHECKPOINT, inputs=self.old["inputs"],
                    objects=self.old["objects"], registered_cli=binaries, jobs=jobs,
                    max_gap_s=g["MAX_GAP"], release_qualified=False, eligible_for_unseen=False)

    def observation(self, kept, trace, job, binary, previous, end):
        data = dict(trace)
        route = data.pop("route")
        side = PREFIX + encode(route)
        check(digest(side) == data.pop("stderr_sha256") and encode(data.pop("exit_code")) == b"0\n",
              "stderr or exit")
        stderr(side, job)
        host = data.pop("host")
        check(encode(host) == encode(self.old["host"]), "different host")
        row, proc, stop = self.validate(kept, data, job, binary, previous, end)
        score = self.grade(row)
        metrics = cost(row, proc)
        returned = route["returned_ns"]/1e9
        turn = route["turn_ns"]/1e9
        check(returned <= proc["elapsed_s"] and
              returned-turn+1e-8 >= max(metrics["forced_s"], row["first_text_s"] or 0), "turn clocks")
        if data["exit_poll"]:
            check(data["missed"][0]+1e-6 >= returned, "early missing poll")
        arm = job["group"]
        anchor = self.anchors[arm]
        different = next((i for i in range(64) if anchor[i] != row["token_ids"][i]), None)
        failures = []
        if different is not None:
            failures.append("anchor_drift")
        if not score["exact"] or not score["diagnostics"]["visible"]:
            failures.append("answer")
        if not proc["sampled_below_12_gib"]:
            failures.append("memory")
        kv = route["active_kv"]
        # Hash the canonical entire audit as well as retaining both readable roots.
        summary = dict(**metrics, score=score, first_changed_id=different, failures=failures,
                       setup_s=(route["ready_ns"]-route["setup_ns"])/1e9, entry_to_turn_s=turn,
                       entry_to_first_s=turn+row["ttft_s"], return_from_entry_s=returned,
                       active_sha256=digest(encode(kv)) if kv else None,
                       prefill_sha256=kv["prefill"]["sha256"] if kv else None,
                       final_sha256=kv["final"]["sha256"] if kv else None)
        return summary, stop

    def collect(self, root, pin):
        check(valid(pin), "registration required")
        raw = read(root/"plan.json", pin)
        plan = self.plan(parse(raw)["registered_cli"])
        check(raw == encode(plan) and root.is_dir() and not root.is_symlink(), "plan drift")
        names = {x.name for x in root.iterdir()}
        files, rows, previous, end = {"plan.json": pin}, [], pin, self.after
        def blob(key):
            data = read(root/key)
            files[key] = digest(data)
            return data
        audits = {}
        for job in plan["jobs"]:
            i, name, arm = job["index"], job["name"], job["group"]
            marker, kept, trace, failure = [f"{i:02}.{k}.json" for k in ("attempt","result","trace","failure")]
            if marker not in names:
                break
            check(not rows or not rows[-1]["failures"], "continued after failure")
            check(blob(marker) == encode(dict(plan=pin, index=i, previous=previous)), "attempt order")
            item = dict(index=i, name=name, arm=arm, cell=job["cell"], mode=job["mode"],
                        block=job["block"], audit=job["audit"])
            if failure in names:
                failure_raw = blob(failure)
                stopped = parse(failure_raw)
                phase, code = stopped["phase"], stopped["code"]
                check(phase in launch["PHASES"] | {"identity", "collect"} and code in {phase, *FAILURES.values()} and
                      failure_raw == encode(dict(phase=phase, code=code)), "failure code")
                rows.append(dict(item, phase=phase, failures=[code]))
                break
            if trace not in names and kept not in names:
                rows.append(dict(item, failures=["interrupted"]))
                break
            data, t = blob(kept), blob(trace)
            record = parse(t)
            check(t == encode(record), "noncanonical trace")
            summary, end = self.observation(data, record, job, plan["registered_cli"][arm], previous, end)
            if job["audit"]:
                kv = record["route"]["active_kv"]
                if arm in audits:
                    other = audits[arm]
                    for part in ("prefill", "final"):
                        if kv[part] != other[part]:
                            summary["failures"].append(part+"_drift")
                else:
                    audits[arm] = kv
            else:
                check(set(audits) == set(ARMS) and len(rows) >= 4, "missing audit")
            rows.append(dict(item, **summary))
            previous = digest(t)
        check(set(files) == names, "incomplete or extra records")
        return plan, rows, files, previous, end

    def replay(self, root, pin, evidence=None, partial=False):
        plan, rows, files, _, _ = self.collect(root, pin)
        stamp_ = digest(encode(files))
        check(evidence is None or stamp_ == evidence, "evidence drift")
        failures = [dict(index=r["index"], codes=r["failures"]) for r in rows if r["failures"]]
        complete = len(rows) == len(SCHEDULE) and not failures
        check(rows and (partial or complete or failures), "unfinished")
        diagnostic = timing(rows) if complete else None
        old_delta = {k:100*(self.original["k32"][k]/self.original["g64"][k]-1) for k in CLOCKS}
        differences = [i for i in range(64) if self.anchors["g64"][i] != self.anchors["k32"][i]]
        first = differences[0] if differences else None
        return dict(plan_sha256=pin, evidence_sha256=stamp_, parent_pin=OLD, parent_evidence=EVIDENCE,
                    complete=complete, failures=failures, cases=rows, timing_diagnostic=diagnostic,
                    original=self.original, original_delta_pct=old_delta, original_gate_unchanged=True,
                    original_changed_ids=len(differences), original_first_changed_id=first,
                    pending=list(range(len(rows), len(SCHEDULE))), documents=1, release_qualified=False,
                    eligible_for_unseen=False, timing_eligible=False)

    def seal(self, root, pin, out):
        result = self.replay(root, pin)
        files = self.collect(root, pin)[2]
        check(digest(encode(files)) == result["evidence_sha256"] and
              root.resolve() not in out.resolve().parents, "changed or nested export")
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        for key, h in files.items():
            write(out/key, read(root/key, h))
        check(encode(self.replay(out, pin, result["evidence_sha256"])) == encode(result), "copy drift")
        return result


def run(study, root, pin, index, paths, model):
    check(os.getenv("OS_CORE_QUEUE") == os.getenv("OS_LOCAL_M5_QUEUE") == "1", "exclusive queue")
    plan, rows, _, previous, end = study.collect(root, pin)
    check(type(index) is int and index == len(rows) < len(SCHEDULE) and
          not any(r["failures"] for r in rows), "started, rejected or out of order")
    host = lib["driver"]["platform"]()
    check(host == plan["host"] and shutil.disk_usage(root).free > 10*g["GIB"], "host or storage")
    check(proof(paths, study.old) == plan["registered_cli"], "build drift")
    job = plan["jobs"][index]
    arm = job["group"]
    binary = plan["registered_cli"][arm]
    sync_write = launch["sync_write"]
    sync_write(root/f"{index:02}.attempt.json", encode(dict(plan=pin, index=index, previous=previous)))
    state = {"phase":"prepare"}
    context = dict(g=g, lib=lib, kv={"CHECKPOINT":CHECKPOINT}, check=check, bounded=read,
                   digest=digest, stderr=stderr, write=write)
    try:
        with TemporaryDirectory(prefix="control-8k-") as tmp:
            kept, trace = launch["capture"](context, study, model, paths[arm], job, binary, previous, Path(tmp), state)
        state["phase"] = "identity"
        check(proof(paths, study.old) == plan["registered_cli"] and
              lib["driver"]["platform"]() == host, "postflight identity")
        state["phase"] = "verify"
        trace["host"] = host
        study.observation(kept, trace, job, binary, previous, end)
    except BaseException as exc:
        phase = state["phase"]
        sync_write(root/f"{index:02}.failure.json", encode(dict(phase=phase, code=FAILURES.get(str(exc), phase))))
    else:
        sync_write(root/f"{index:02}.result.json", kept)
        sync_write(root/f"{index:02}.trace.json", encode(trace))
    return study.replay(root, pin, partial=True)


def main():
    parser = ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for mode in ("init", "run", "replay", "seal"):
        p = subs.add_parser(mode)
        p.add_argument("folder", type=Path)
        if mode != "init":
            p.add_argument("--pin", required=True)
        p.add_argument("--tokenizer", required=True, type=Path)
        if mode == "run":
            p.add_argument("--index", required=True, type=int, choices=range(len(SCHEDULE)))
        if mode in ("init", "run"):
            for key in ARMS:
                p.add_argument("--" + key, required=True, type=Path)
        if mode == "seal":
            p.add_argument("--out", type=Path, required=True)
        if mode == "replay":
            p.add_argument("--partial", action="store_true")
            p.add_argument("--evidence")
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "run":
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, g["interrupted"])
        model = Path(os.environ["OSCILLA_MODEL_DIR"])
        check(args.tokenizer.resolve() == (model/"tokenizer.json").resolve(), "model tokenizer")
    study = Study(args.tokenizer)
    if args.action in ("init", "run"):
        paths = {arm: getattr(args, arm).resolve(strict=True) for arm in ARMS}
    if args.action == "init":
        raw = encode(study.plan(proof(paths, study.old)))
        args.folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        write(args.folder/"plan.json", raw)
        print(digest(raw))
        return
    if args.action == "run":
        report = run(study, args.folder, args.pin, args.index, paths, model)
        print(json.dumps(dict(index=args.index, failures=report["failures"], pending=report["pending"])))
    else:
        if args.action == "replay":
            check(args.partial or args.evidence, "supply sealed evidence")
            report = study.replay(args.folder, args.pin, args.evidence, args.partial)
        else:
            report = study.seal(args.folder, args.pin, args.out)
        print(json.dumps(report, allow_nan=False, sort_keys=True, indent=2))
    if report["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        raise SystemExit("8K control rejected. Check registration, inputs, records or host.") from None
