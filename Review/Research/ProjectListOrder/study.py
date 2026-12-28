"""Fresh ordered-list diagnostic. Only an explicit, queued run launches one process."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import signal
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BANK = ROOT/"docs/prefill/project-cycle2/evidence/k32-02"
INDEX = "94a76b8a8bdac96859684776123919b6c6cae624873c6fbfca2f17c38f1f606b"
OLD = "da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10"
EVIDENCE = "ed4ac870c7ed7b1753d124b7f8c05eb6dbac3fe9561593b44a933926e150421b"
STAGER = "7e86c40670bb5095bab0576985112c3b4073053b10c70ff0ee8a9683891b2fce"
STAGES = {"g64": "4ecbdcd1cce549bae33aa527d027c56a8597bfd4f475555db5e66693aefc166c",
          "k32": "c29426ccddd7825cbc66c423bcb952186aef35d82c49963d2c9d4b5c64e0e449"}
COLLECTOR = "1610d2d84391af27cda3c573caee89820517a448c982afac1802c9f54abc803c"
N, SEED = 32704, 523649910
CASES = ("original", "exchange", "sham")
ARMS = ("g64", "k32")
WIDTH = {"g64": 64, "k32": {"key": 32, "value": 64}}
DIFFS = {"original": [], "exchange": [32670, 32683], "sham": [32670, 32676]}
SCHEDULE = [(name, arm) for name in CASES for arm in (ARMS[::-1] if name == "exchange" else ARMS)]
FAILURES = {"foreign marker": "privacy", "unobserved memory interval": "poll_gap",
            "unconfirmed footprint miss": "poll_miss", "late exit after missed poll": "poll_exit",
            "timeout, swap or power change": "resource", "swap or power change in preflight": "preflight",
            "invalid process clocks or sleep": "clocks", "power or elapsed guard": "clock_power",
            "unexpected power change": "power", "trace swapouts": "swap", "nonzero CLI exit": "exit",
            "reconstructed CLI bytes changed": "stdout", "overlapping trials": "chronology"}


def trusted(path, pin):
    if path.resolve() != path or sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("source identity")
    return runpy.run_path(str(path))


stage = trusted(HERE/"stage.py", STAGER)
g = trusted(HERE.parent/"ProjectG32Check/g32.py", COLLECTOR)
check, read, digest, encode, write = (g[k] for k in ("check", "bounded", "digest", "encode", "write"))
lib = g["library"](ROOT)
parse, prior = lib["parse"], lib["quality"]["prior"]
stamp = lib["quality"]["stamp"]


def layouts(tok):
    codes, first = prior["records_for_seed"](SEED)
    names = prior["NAMES"]
    check([names[i] for i in first] == "Hazel Cedar Maple Pine Oak Alder Birch Elm".split(), "order")
    data, orders = {}, {}
    for name, other in zip(CASES, (1, 7, 4), strict=True):
        order = list(first)
        order[1], order[other] = order[other], order[1]
        ids, positions = prior["prompt"](tok, N, SEED, records=(codes, order), document="logbook")
        raw = encode(ids)[:-1]  # original compact station file, no trailing newline
        check(lib["valid_ids"](ids, N) and digest(raw) == stage["INPUTS"][name] and
              positions == [1001,5243,9809,14050,18617,22858,27424,31665], "input drift")
        if name == "original":
            baseline = ids
        changed = [i for i, (a, b) in enumerate(zip(baseline, ids, strict=True)) if a != b]
        check(changed == DIFFS[name] and all(ids[i] == baseline[j] for i, j in zip(changed, reversed(changed))),
              "non-permutation or source edit")
        data[N, name] = (raw, None, None, None)  # pinned capture/response interface
        orders[name] = order
    return data, orders, codes


def grade(tok, ids, codes, order):
    """Keep the stock score. Only diagnose attempts in structurally aligned replies."""
    check(lib["valid_ids"](ids, 64), "forced predictions")
    end = next((i for i, v in enumerate(ids) if v in (151643, 151645)), 64)
    result = prior["score"](tok, ids, records=(codes, order))
    text = tok.decode(ids[:end], skip_special_tokens=True).strip()
    names = [prior["NAMES"][i] for i in order]
    expected = [codes[i] for i in order]
    runs = re.findall(r"\d+", text)
    found = re.findall(r"(?<!\d)\d{6}(?!\d)", text)
    frozen = [i < len(found) and found[i] == v for i, v in enumerate(expected)]
    check(result == dict(answer=text, answer_tokens=end, expected=expected,
                         correct_positions=sum(frozen), exact_answer=text.split() == expected), "score drift")
    full = [tok.decode(ids, skip_special_tokens=v) for v in (False, True)]
    check(not any(marker in s for marker in lib["work"]["SECRETS"].values()
                  for s in [text, *full]), "foreign marker")
    shape = "unresolved"
    if 0 < len(runs) <= 8:
        if text.split() == runs:
            shape = "plain"
        elif re.fullmatch(r"\s+".join(re.escape(n) + r"\s*:\s*" + x
                                     for n, x in zip(names, runs)), text, flags=re.I | re.ASCII):
            shape = "labelled"
    slots = {}
    for i, (label, key) in enumerate(zip(names, expected, strict=True)):
        observed = runs[i] if i < len(runs) else ""
        status = ("unresolved" if shape == "unresolved" else "absent" if not observed
                  else "correct" if observed == key else "other_station" if observed in codes
                  else "malformed" if len(observed) != 6 else "other_number")
        slots[label] = dict(slot=i+1, official=frozen[i], raw_slot=observed == key, anywhere=key in found,
                            observed=status, source=names[expected.index(observed)] if observed in expected else None)
    return dict(predictions_sha256=stamp(ids), visible_ids=end, stop=ids[end] if end < 64 else None,
                visible=bool(text), exact=result["exact_answer"], correct_positions=sum(frozen),
                shape=shape, format_ok=shape == "plain" and len(runs) == 8 and runs == found,
                numeric_runs=len(runs), malformed_runs=len(runs)-len(found), slots=slots,
                first_field_sha256=digest(text[:re.search(r"\d+", text).end()].encode()) if runs else None)


def compare(rows):
    """No candidate selection. Require both controls and a recognizable unchanged prefix."""
    table = {r["name"]: r for r in rows}
    base, ex, sham = (table[k] for k in CASES)
    prefix = (base["shape"] != "unresolved" and len({r["shape"] for r in rows}) == 1
              and len({r["first_field_sha256"] for r in rows}) == 1)
    def observed(r, name):
        return r["slots"][name]["observed"]
    controls = (prefix and all(observed(r, k) == "correct" for r in (base, sham)
                               for k in ("Cedar", "Oak")) and observed(ex, "Oak") == "correct")
    moved_others = [k for k in ("Hazel", "Maple", "Pine", "Alder", "Birch")
                    if any(r["slots"][k] != base["slots"][k] for r in (ex, sham))]
    controls = controls and not moved_others
    earlier, terminal = observed(ex, "Elm"), observed(ex, "Cedar")
    both_missing = all(observed(r, "Elm") == "absent" for r in (base, sham))
    pattern = "inconclusive"
    if controls and both_missing:
        if earlier == "correct" and terminal == "absent":
            pattern = "late_omission_moves_to_cedar"
        elif earlier in ("other_station", "other_number", "malformed"):
            pattern = "early_elm_attempt_incorrect"
        elif earlier == "correct" and terminal == "correct":
            pattern = "both_correct_after_exchange"
    changed = {}
    for r in (ex, sham):
        changed[r["name"]] = {}
        for metric in ("official", "raw_slot", "anywhere"):
            old = {k for k, v in base["slots"].items() if v[metric]}
            new = {k for k, v in r["slots"].items() if v[metric]}
            changed[r["name"]][metric] = dict(gained=sorted(new-old), lost=sorted(old-new))
    return dict(pattern=pattern, same_first_field_and_shape=prefix, controls_stable=controls,
                other_changed_slot_assessments=moved_others,
                exchange_early_elm=earlier, exchange_terminal_cedar=terminal, changes=changed)


def proof(paths, old):
    binaries = {}
    objects = dict(zip(g["OBJECTS"], old["objects"], strict=True))
    for arm in ARMS:
        cli = paths[arm]
        check(cli.name == "oscilla" and cli.is_file() and os.access(cli, os.X_OK), "binary")
        receipt = parse(read(cli.parent/"stage.json", STAGES[arm]))
        check(receipt["list_order_parent"] == stage["PARENT"][arm] and
              receipt["kv_group_size"] == WIDTH[arm] and receipt["list_order_stage"] == STAGER, "stage")
        for name, pin in receipt["output"].items():
            stage["read"](cli.parent/name, pin)
        check(read(cli.parent/"build-inputs.json") == encode(dict(stage=STAGES[arm], objects=objects)),
              "release objects")
        binaries[arm] = digest(cli.read_bytes())
    return binaries


class Study(g["Study"]):
    def __init__(self, tokenizer):
        self.lib = lib
        self.tok = lib["work"]["tokenizer"](tokenizer)
        self.data, self.orders, self.codes = layouts(self.tok)
        self.data[N, "archive_logbook"] = self.data[N, "original"]
        # Validate only the two original logbook records. No other questions are generated.
        idx = parse(read(BANK/"index.json", INDEX))
        files = idx["files"]
        check(digest(encode(files)) == idx["study"]["evidence"] == EVIDENCE and
              files["plan.json"] == idx["study"]["pin"] == OLD, "parent pins")
        def old(key):
            return read(BANK/"data"/key, files[key])
        self.old = parse(old("plan.json"))
        check(self.old["inputs"] == lib["assets"]["inputs_sha256"] and
              self.old["checkpoint"] == lib["assets"]["checkpoint_sha256"] and
              self.old["host"] == lib["classic"]["HOST"], "parent profile")
        self.anchors = {}
        self.after = 0
        for i, arm in ((12, "k32"), (13, "g64")):
            job = self.old["jobs"][i]
            group = job["group"]
            check((job["name"], job["n"], group) == ("archive_logbook", N, 64 if arm == "g64" else "k32")
                  and job["prompt_file_sha256"] == stage["INPUTS"]["original"]
                  and self.old["stage"][str(group)] == stage["PARENT"][arm], "wrong anchor")
            prev = files[f"{i-1}.trace.json"]
            check(old(f"{i}.attempt.json") == encode(dict(index=i, plan=OLD, previous=prev)), "old attempt")
            row, proc, self.after = self.validate(old(f"{i}.result.json"), parse(old(f"{i}.trace.json")),
                                                  job, self.old["registered_cli"][str(group)], prev, self.after)
            self.anchors[arm] = row["token_ids"]
            grade(self.tok, self.anchors[arm], self.codes, self.orders["original"])
            check(proc["sampled_below_12_gib"], "unsafe old process")

    def response(self, row, job):
        return super().response(row, dict(job, group=WIDTH.get(job["group"], job["group"])))

    def plan(self, binaries):
        check(set(binaries) == set(ARMS) and len(set(binaries.values())) == 2 and
              all(re.fullmatch("[0-9a-f]{64}", v) and v != "0"*64 and
                  v not in self.old["registered_cli"].values() for v in binaries.values()), "binary pins")
        jobs = []
        for index, (name, arm) in enumerate(SCHEDULE):
            jobs.append(dict(index=index, n=N, name=name, group=arm, order=self.orders[name],
                             command=["probe", name+".ids.json", "--kv-bits", "4", "--max-tokens", "64"],
                             prompt_file_sha256=stage["INPUTS"][name], changed_ids=DIFFS[name],
                             allocated=33792 * (46080 if arm == "g64" else 48640),
                             anchor_sha256=stamp(self.anchors[arm])))
        return dict(schema=1, study="list_order", runner=digest(read(Path(__file__))), collector=COLLECTOR,
                    stager=STAGER, stages=STAGES, parent_pin=OLD, parent_evidence=EVIDENCE,
                    host=self.old["host"], checkpoint=self.old["checkpoint"], inputs=self.old["inputs"],
                    objects=self.old["objects"], registered_cli=binaries, jobs=jobs,
                    max_gap_s=g["MAX_GAP"], release_qualified=False, eligible_for_unseen=False)

    def collect(self, root, pin):
        raw = read(root/"plan.json", pin)
        plan = self.plan(parse(raw)["registered_cli"])
        check(raw == encode(plan) and root.is_dir() and not root.is_symlink(), "plan drift")
        names = {x.name for x in root.iterdir()}
        files, rows, previous, end = {"plan.json": pin}, [], pin, self.after
        def blob(key):
            data = read(root/key)
            files[key] = digest(data)
            return data
        for job in plan["jobs"]:
            i, name, arm = job["index"], job["name"], job["group"]
            marker, kept, trace, failure = [f"{i:02}.{k}.json" for k in ("attempt","result","trace","failure")]
            if marker not in names:
                break
            check(not rows or not rows[-1]["failures"], "continued after failure")
            check(blob(marker) == encode(dict(plan=pin, index=i, previous=previous)), "attempt order")
            item = dict(index=i, name=name, arm=arm)
            if failure in names:
                failure_raw = blob(failure)
                stopped = parse(failure_raw)
                phase, code = stopped["phase"], stopped["code"]
                check(phase in ("collect", "identity", "verify") and code in {phase, *FAILURES.values()} and
                      failure_raw == encode(dict(phase=phase, code=code)), "failure code")
                rows.append(dict(item, phase=phase, failures=[code]))
                break
            if trace not in names and kept not in names:
                rows.append(dict(item, failures=["interrupted"]))
                break
            data, t = blob(kept), blob(trace)
            record = parse(t)
            check(t == encode(record), "noncanonical trace")
            row, proc, end = self.validate(data, record, job, plan["registered_cli"][arm], previous, end)
            summary = self.describe(job, row, proc)
            rows.append(dict(item, **summary))
            previous = digest(t)
        check(set(files) == names, "incomplete or extra records")
        return plan, rows, files, previous, end

    def describe(self, job, row, proc):
        name, arm = job["name"], job["group"]
        ids = row["token_ids"]
        answer = grade(self.tok, ids, self.codes, self.orders[name])
        failures = []
        if name == "original" and ids != self.anchors[arm]:
            failures.append("anchor_drift")
        if not proc["sampled_below_12_gib"]:
            failures.append("memory")
        return dict(**answer, failures=failures, ttft_s=row["ttft_s"], first_text_s=row["first_text_s"],
                    forced_s=row["ttft_s"] + 63/row["decode_tps"], elapsed_s=proc["elapsed_s"],
                    peak_bytes=proc["sampled_peak_bytes"], samples=proc["samples"],
                    exit_misses=proc["possible_exit_polls"], power=proc["power"], swapouts=proc["swapouts"])

    def replay(self, root, pin, evidence=None, partial=False):
        plan, rows, files, _, _ = self.collect(root, pin)
        stamp_ = digest(encode(files))
        check(evidence is None or stamp_ == evidence, "evidence drift")
        failures = [dict(index=r["index"], codes=r["failures"]) for r in rows if r["failures"]]
        complete = len(rows) == len(SCHEDULE) and not failures
        check(rows and (partial or complete or failures), "unfinished")
        contrasts = {arm: compare([r for r in rows if r["arm"] == arm]) for arm in ARMS} if complete else {}
        return dict(plan_sha256=pin, evidence_sha256=stamp_, parent_pin=OLD, parent_evidence=EVIDENCE,
                    complete=complete, failures=failures, cases=rows, contrasts=contrasts,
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
    check(lib["driver"]["platform"]() == plan["host"] and shutil.disk_usage(root).free > 10*g["GIB"],
          "host or storage")
    check(proof(paths, study.old) == plan["registered_cli"], "build drift")
    job = plan["jobs"][index]
    arm = job["group"]
    binary = plan["registered_cli"][arm]
    write(root/f"{index:02}.attempt.json", encode(dict(plan=pin, index=index, previous=previous)))
    phase = "collect"
    try:
        with TemporaryDirectory(prefix="list-order-") as tmp:
            kept, trace = g["capture"](study, paths[arm], model, job, binary, previous, Path(tmp))
        phase = "identity"
        check(proof(paths, study.old) == plan["registered_cli"], "postflight identity")
        phase = "verify"
        row, proc, _ = study.validate(kept, trace, job, binary, previous, end)
        study.describe(job, row, proc)
    except BaseException as exc:
        write(root/f"{index:02}.failure.json", encode(dict(phase=phase, code=FAILURES.get(str(exc), phase))))
    else:
        write(root/f"{index:02}.result.json", kept)
        write(root/f"{index:02}.trace.json", encode(trace))
    return study.replay(root, pin, partial=True)


def main():
    parser = ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for mode in ("init", "run", "replay", "seal"):
        p = subs.add_parser(mode)
        p.add_argument("folder", type=Path)
        if mode != "init":
            p.add_argument("--pin", required=True)
        if mode != "run":
            p.add_argument("--tokenizer", required=True, type=Path)
        else:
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
        args.tokenizer = model/"tokenizer.json"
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
        raise SystemExit("List-order diagnostic rejected. Check registration, inputs, records or host.") from None
