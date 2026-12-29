"""Read-only receipts and source identity checks. No experiment execution."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy


REVIEW = Path(__file__).resolve().parents[2] / "Review"
DOCS = REVIEW / "docs/prefill"
BANK = DOCS / "project-cycle2/evidence"
INDEX = {  # SHA-256 of each published index, including its plan, seal and file map
    "smoke": ("c-smoke-32704-01", "0cae81aa6162869a3478fff980ad5a325dc470c0fc80a8b48adc1f2b714762cf"),
    "screen": ("k32-02", "94a76b8a8bdac96859684776123919b6c6cae624873c6fbfca2f17c38f1f606b"),
    "shared": ("sharedk32-32704-01", "7073e6800a72bce689c3fe8ada085e623abd040cd0b56ef839a5b426a1d89386"),
    "receiver": ("receiver-32704-01", "748cbb2811061792868894c6a371cc7904c0518c39ee5d58a9ce7234d481cab0"),
    "fast": ("fast-k32-02", "80c1c38600a6c07146e4125ee11d45cd8d02fafcfa0161baf6499b8231d014a1"),
    "g64": ("w-screen-32704-01", "1a936ada18b679979e4ec05124d48eb53de98002878981c23eb67801c1c8a3ba"),
}
STOP = "41e85944222160fef70e29c940d65596759521cbbba3ba1c8aa9b7150dc7bba1"
COMBINED = "ce2eb9c0aa392b456b92b111fb745ae0ed9c134b878378560a59f1dfe2f29d7c"
WARM = "24a4b527354420977908f0ac3ae8cda5b6aeb3d23b6709e45e6ce5b193c53c1c"
TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
CONTROL = "warm-control"
SCREEN = "warm-screen"
COUNTS = {"late": 5, "packed": 10, CONTROL: 1, SCREEN: 16}
STAGES = {
    "late": ("ProjectLateReceiver", "d8b29c1f2dbf6c7b6d0e3ff6d1e3f92f9d0d2784d6849282ec979c50fc9e44d9",
             "0eedd1962b197f0e2d68d8ed4438a7aba7f6c1d1c53985ef9ba40bf39e7b07b5"),
    "packed": ("ProjectSharedPacked", "739ff3e0c55305db0cab249b6bccfb79e3342dd32874a36a9a851f60daf40851",
               "37f99c52db96135a7353cda40f32580c401c0170d10b8ad2e7ef73d9ba53474b"),
    "warm": ("ProjectWarmKeys", "017ce119813befd7c6cbe2859c9596279d80f8a2b14b645ea1999851ab19f0bc",
             "4f40e8779408ffa2787b10d296ef86727c58dae80c91f18bc9316bb09183be27"),
}
STUDIES = {
    "late": ("ProjectLateReceiver", "25732286953fefc70a3240a2fa771e3c4b05149b5fa79ceb73355a0ad9f7e83e"),
    "packed": ("ProjectSharedPackedCheck", "6027fa49c1eecaa059b6fe747a09d3eb09431a63bc9f4d7d2954c35eadef8107"),
    "warm": ("ProjectWarmKeys", "5fbd32ecc5b6d23f3f78af480823a80c314522f0bbaa0796d01db0142b6a53f7"),
}


class Reject(ValueError):
    pass


def need(ok, code):
    if not ok:
        raise Reject(code)


def family(kind):
    need(kind in COUNTS, "unknown_study")
    return kind.split("-")[0]


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def pin(s):
    return type(s) is str and bool(re.fullmatch("[0-9a-f]{64}", s)) and s != "0"*64


def physical(path, directory=True):
    node = Path(path)
    need(node.is_absolute() and node.resolve(strict=True) == node and
         (node.is_dir() if directory else node.is_file()), "physical_path_required")
    return node


def read(path, expected=None):
    file = physical(path, False)
    need(file.stat().st_size <= 32 << 20, "oversized_input")
    raw = file.read_bytes()
    need(expected is None or digest(raw) == expected, "digest_mismatch")
    return raw


def module(key, stage=False):
    # The only executable inputs are the checked-in, pinned Review collectors.
    folder, expected, *_ = (STAGES if stage else STUDIES)[key]
    path = REVIEW / "Research" / folder / ("stage.py" if stage else "study.py")
    read(path, expected)
    return runpy.run_path(str(path))


def files(root, names):
    need(set(f.name for f in physical(root).iterdir()) == set(names), "unexpected_inventory")
    return {name: digest(read(root / name)) for name in names}


def published(role, receiver=None):
    name, expected = INDEX[role]
    root = physical(receiver if role == "receiver" and receiver is not None else BANK / name)
    index = json.loads(read(root / "index.json", expected))
    data, study = root / "data", index["study"]
    hashes = files(data, index["files"])
    stamp = hashes.get("registry.json", digest(encode(hashes)))
    need(hashes == index["files"] and hashes["plan.json"] == study["pin"] and
         stamp == study["evidence"] and study["stopped"] is False, "unsealed_parent")
    read(root / "summary.json", index["summary_sha256"])
    report = json.loads(read(root / "verified.json", index["report_sha256"]))
    plan = json.loads(read(data / "plan.json", study["pin"]))
    return (data, study["pin"], stamp), plan, report


def lineage(key, links, plans, reports):
    shared, rx = plans["shared"], plans["receiver"]
    src, parent = shared["source"], rx["parent"]
    need((src["pin"], src["evidence"]) == links["screen"][1:] and
         (src["screen"], src["smoke"], src["stop"]) == (INDEX["screen"][1], INDEX["smoke"][1], STOP)
         and plans["smoke"]["source_tree"] == COMBINED, "shared_ancestry")
    stop = DOCS / "project-cycle/evidence/stop-32704"
    old = json.loads(read(stop / "registry.json", STOP))
    for i in range(6):
        name = f"{i:02}.json"
        read(stop / name, old["files"][name])
    need((parent["pin"], parent["stamp"]) == links["shared"][1:] and
         parent["stage"] == shared["stage"] and parent["binary"] == shared["binary_sha256"] != rx["binary_sha256"]
         and all(shared[k] == rx[k] for k in ("profile_label", "fixture_hashes", "device",
                 "checkpoint_sha256", "inputs_sha256", "row_bytes", "prefix_rows", "reserve", "limit")),
         "receiver_ancestry")
    for name, totals in (("shared", (14, 762, 24, 4)), ("receiver", (5, 126, 6, 8))):
        doc = reports[name]
        need((doc["pin"], doc["stamp"]) == links[name][1:] and doc["complete"] and
             doc["contract_verified"] and doc["controls_verified"] and not doc["failures"] and
             (doc["verified"], doc["matched_predictions"], doc["matched_active_caches"],
              doc["cancelled_prefix_ids"]) == totals, "wrong_controls")
    need(reports["receiver"]["receiver_a_verified"], "reverse_missing")
    if key == "packed":
        fast = plans["fast"]["screen"]
        need((fast["plan"], fast["evidence"]) == links["screen"][1:] and
             fast["executable"] == plans["screen"]["registered_cli"]["k32"] and
             reports["fast"]["prior"] == fast and reports["fast"]["complete"] and
             not reports["fast"]["failures"] and reports["fast"]["matched_ids"] == 1024, "fast_ancestry")
    if key == "warm":
        g = reports["g64"]["summary"]
        need(plans["g64"]["sources"] == WARM and g["complete"] and g["eligible"] and
             g["ordinary_delivered"] and g["processes"] == 16, "wrong_warm_control")
    for role in ("screen", "fast", "g64"):
        if role in plans:
            p = plans[role]
            need((p["inputs"], p["checkpoint"], p["host"]) ==
                 (rx["inputs_sha256"], rx["checkpoint_sha256"], rx["device"]), "foreign_profile")


def source_check(kind, combined, warm=None, pbench=None):
    key = family(kind)
    need(combined is not None and (warm is not None) == (key == "warm") and
         (pbench is not None) == (key == "packed"), "source_roles")
    gen = module(key, stage=True)
    roots = [physical(combined)]
    if warm is not None:
        roots.insert(0, physical(warm))
    for root in roots:
        physical(root / "scripts/project/build.sh", False)
        for folder in ("Research/ProjectSession", "Sources/OscillaEngine", "Apps/BaselineBench/Sources/OscillaSessionKit"):
            for path in physical(root / folder).rglob("*"):
                need(not path.is_symlink() and (path.is_dir() or path.is_file()), "nonregular_source")
    if pbench is not None:
        roots.append(physical(pbench))
        packed = physical(roots[-1] / "sourcem5attnl")
        for name, expected in gen["pins"]().items():
            read(packed / name, expected)
    generated, meta = gen["compose"](*roots)  # In memory, never calls stage() or the builder.
    need(meta["files"] == {k: digest(raw) for k, raw in generated.items()} and
         digest(encode(meta)) == STAGES[key][2], "stage_mismatch")
    return dict(kind=kind, status="source_match", stage_sha256=STAGES[key][2], generated_files=len(generated),
                combined_sha256=COMBINED, warm_sha256=WARM if warm else None,
                packed_files=len(meta["sources"]) if pbench else 0,
                parents_replayed=False, parent_eligibility_verified=False, can_launch=False)


def sealed(triple, kind):
    """Never pass a private attempt directory or an arbitrary script to a collector."""
    root, plan_pin, stamp = triple
    need(pin(plan_pin) and pin(stamp), "external_pins_required")
    root = physical(root)
    plan = json.loads(read(root / "plan.json", plan_pin))
    if family(kind) == "warm":
        registry = json.loads(read(root / "registry.json", stamp))
        rows = {f"{i:02}.json" for i in range(COUNTS[kind])}
        hashes = files(root, rows | {"registry.json", "verified.json", "plan.json"})
        need(registry["pin"] == plan_pin and registry["report_sha256"] == hashes["verified.json"]
             and registry["files"] == {name: hashes[name] for name in rows}, "warm_seal")
    else:
        # A stopped study can have one final .started and optional .failure.json.
        names = {p.name for p in root.iterdir()}
        allowed = {f"{i:02}.{suffix}" for i in range(COUNTS[kind])
                   for suffix in ("json", "started", "failure.json")}
        need(names <= allowed | {"plan.json"} and digest(encode(files(root, names))) == stamp,
             "attempt_seal")
    need(plan["stage"] == STAGES[family(kind)][2], "different_stage")
    return (root, plan_pin, stamp), plan


def linked(plan, kind, links, plans, candidate):
    """Precheck external links. The pinned original verifier still owns the verdict."""
    key = family(kind)
    warm = key == "warm"
    binary = plan["binary" if warm else "binary_sha256"]
    need(pin(binary) and binary == candidate, "candidate_mismatch")
    if warm:
        refs = {"shared": plan["parent"], "receiver": plan["receiver"], "g64": plan["g64"]}
        need(plan["profile"] == ("contract" if kind == CONTROL else "screen"), "phase_mismatch")
        if kind == SCREEN:
            refs["control"] = plan["control"]
        else:
            need(plan["control"] is None, "recursive_control")
    else:
        refs = {"receiver": plan["parent"], "shared": plan["parent"]["shared"]}
        if key == "packed":
            refs["fast"] = plan["parent"]["fast"]
    for role, link in refs.items():
        p = plans[role]
        owner = p["binary" if role in ("g64", "control", "fast") else "binary_sha256"]
        need((link["pin"], link["stamp"]) == links[role][1:] and link["binary"] == owner and
             (role == "g64" or link["stage"] == p["stage"]), "foreign_parent")
        need((binary == owner) == (role == "control"), "binary_lineage")


def decision(kind, result):
    """Report a stopped study separately from both a pass and a slow complete panel."""
    if family(kind) == "warm":
        s = result["summary"]
        need(s["complete"] is True and s["release_qualified"] is False and
             s["paired_p95_established"] is False, "incomplete_warm")
        if kind == CONTROL:
            need(s["contract_verified"] is True and s["delivered_ids"] == 63 and
                 s["cancelled_prefix_ids"] == 4 and s["matched_active_states"] == 3, "contract_hold")
            return "contract_verified"
        return "descriptive_screen_pass" if s["screen_pass"] else "service_window_missed"
    if result["failures"]:
        need(result["complete"] is False, "contradictory_failure")
        return "stopped"
    need(result["complete"] and result["verified"] == COUNTS[kind] and result["contract_verified"]
         and result["controls_verified"] and result["receiver_a_verified"], "incomplete_result")
    if kind == "late":
        need(result["feedback_verified"] and result["cancelled_prefix_ids"] == 46, "feedback_hold")
        return "feedback_verified"
    comparison = result["comparison"]
    need(comparison["evaluated"] and comparison["followup_warranted"] == (not comparison["misses"]),
         "comparison_hold")
    return "followup_warranted" if comparison["followup_warranted"] else "performance_miss"


def review(kind, *, receiver=None, tokenizer=None, control=None, candidate=None, receipt=None):
    """Verify published prerequisites, or replay a new independently pinned sealed result."""
    key = family(kind)
    need((control is not None) == (kind == SCREEN), "control_scope")
    need(receipt is None or tokenizer is not None, "tokenizer_required")
    roles = ["smoke", "screen", "shared", "receiver"]
    if key != "late":
        roles.append("fast" if key == "packed" else "g64")
    links, plans, reports = {}, {}, {}
    for role in roles:
        links[role], plans[role], reports[role] = published(role, receiver)
    lineage(key, links, plans, reports)
    if receipt is not None:
        result_link, result_plan = sealed(receipt, kind)
        actual = result_plan["binary" if key == "warm" else "binary_sha256"]
        need(candidate is None or candidate == actual, "candidate_mismatch")
        candidate = actual
    if candidate is not None:
        need(pin(candidate) and candidate not in {
            p.get("binary", p.get("binary_sha256")) for p in plans.values()
        } | {plans["screen"]["registered_cli"]["k32"]}, "reused_binary")
    if control is not None:
        need(pin(candidate), "screen_binary_required")
        links["control"], plans["control"] = sealed(control, CONTROL)
        linked(plans["control"], CONTROL, links, plans, candidate)
    if receipt is not None:
        linked(result_plan, kind, links, plans, candidate)
    out = dict(schema=1, kind=kind, planned_processes=COUNTS[kind], stage_sha256=STAGES[key][2],
               parents={k: dict(pin=v[1], evidence=v[2]) for k, v in links.items()},
               parent_pins_match=True, parents_replayed=False, result_replayed=False,
               parent_eligibility_verified=False,
               candidate_sha256=candidate, status="pins_only", can_launch=False,
               timing_eligible=False, release_qualified=False)
    if tokenizer is None:
        return out
    tok = physical(tokenizer, False)
    read(tok, TOKENIZER)
    study = module(key)
    args = (links["shared"], links["receiver"])
    if key == "packed":
        args = (links["screen"], links["fast"], *args)
    if key == "warm":
        args += (links.get("control"),)
    if receipt is None:
        ctx = study["S"]["context"](REVIEW, tok)
        if key == "warm":
            pending = study["prepare"](ctx, *args)
            if candidate is not None:
                pending.plan(candidate, 32704, "screen" if kind == SCREEN else "contract")
        else:
            parent = study["parents"](ctx, *args) if key == "late" else study["parents"](ctx, tok, *args)
            if candidate is not None:
                study["registration"](ctx, parent, candidate)
        out.update(status="parent_gates_passed", parents_replayed=True)
    else:
        result = study["replay"](*result_link, tok, *args)
        out.update(status=decision(kind, result), parents_replayed=True, result_replayed=True,
                   plan_sha256=result_link[1], evidence_sha256=result_link[2],
                   verified_records=len(result["runs"]), first_failure_index=(
                       result["failures"][0]["index"] if result.get("failures") else None))
    out["parent_eligibility_verified"] = True
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = cli.add_subparsers(dest="action", required=True)
    for action in ("sources", "parents", "replay"):
        sub = actions.add_parser(action, allow_abbrev=False)
        sub.add_argument("kind", choices=COUNTS)
        if action == "sources":
            for name in ("combined", "warm", "pbench"):
                sub.add_argument("--"+name, type=Path, required=name == "combined")
        else:
            sub.add_argument("--receiver", type=Path)
            sub.add_argument("--tokenizer", type=Path, required=action == "replay")
            sub.add_argument("--candidate", help="externally checked probe SHA-256")
            sub.add_argument("--control", nargs=3, metavar=("DATA", "PIN", "STAMP"))
            if action == "replay":
                sub.add_argument("--receipt", nargs=3, required=True, metavar=("DATA", "PIN", "STAMP"))
    argv = vars(cli.parse_args())
    action = argv.pop("action")
    try:
        result = (source_check if action == "sources" else review)(**argv)
    except (Exception, SystemExit) as exc:
        print(json.dumps(dict(can_launch=False, status="rejected",
                              reason=str(exc) if isinstance(exc, Reject) else "invalid_or_missing_input")))
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return int(result.get("status") in ("stopped", "service_window_missed", "performance_miss"))


if __name__ == "__main__":
    raise SystemExit(main())
