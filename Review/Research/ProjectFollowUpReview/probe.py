"""Offline archive review, or one operator-authorized three-process localization study."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import os
import re
import runpy
import signal
import subprocess
import tempfile
import time
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
S = SimpleNamespace(**runpy.run_path(str(HERE / "stage.py")))
require, digest, compact = S.require, S.digest, S.compact
CAPTURE = HERE.parent / "ProjectStockMac/milestone_capture.py"
POWER = HERE.parent / "ProjectOutcomes/kernel_power.py"
GUARDS = {
    CAPTURE: "c7678bd8dafaeee77874e4a98febde3c3e658f25432a96aac6c763aa0b975902",
    POWER: "118e2c627c51deb9590fddde300d9275ce774fc2bc552a4cd96aeb1afe1b60a5",
}
for path, pin in GUARDS.items():
    require(path.is_file() and not path.is_symlink() and digest(path) == pin, "changed collection helper")
C = SimpleNamespace(**runpy.run_path(str(CAPTURE)))
P = SimpleNamespace(**runpy.run_path(str(POWER)))
ANCHORS = {
    "m1-v7": ["353e86cef0463088bda02fa3ed744764e68ece75f02365af6128e7fc1cfb06c7",
              "a11433edb724ca448f23a7399593a7b7058933e7b3e1784266c63a0702f8fe0d"],
    "m1-v9": ["8dbfc9881e3a7f928b9b948a84d1a58b4b89769f7b52a3f766fb71af63562f16",
              "9887bd0e7215a4b54b399feee8d36f8b6fb237ed5d5bd9072039f31b0feb9ae0"],
    "aligned": ["8a6d5da73ccd936020224997ccf15a89781ced1e136ea31ea21d03249e379686",
                "c11fd47f7902ccbe268bb1a7b5041faadba916939846615881f9e96aea51fd3f"],
}
ORDER = ["phase", "stock", "phase"]
GEOMETRY = [[0, 17664, 16384, 1, 80], [17664, 17664, 26, 26, 80]]
IDENTITY = ("prompt_sha256 prompt_tokens engine prefill kv_bits kv_allocated_bytes reused_tokens "
            "token_ids tokens_sha256 text_sha256").split()
LIMIT_NS = 120_000_000_000
FLAGS = ("OS_CORE_QUEUE", "OS_LOCAL_M5_QUEUE", "OS_REQUIRE_POWER")


def archives():
    docs = S.ROOT / "docs/prefill"
    rows = {}
    for label, pins in ANCHORS.items():
        aligned = label == "aligned"
        folder = docs / ("project-cycle2/aligned" if aligned else "project-cycle/evidence/" + label)
        raw = folder / ("data/processes.jsonl" if aligned else "streams.jsonl")
        verified = folder / "verified.json"
        require([digest(raw), digest(verified)] == pins, "archive drift")
        report = json.loads(verified.read_bytes())
        if aligned:
            report = report["comparison"]
        provenance = report["streams"]["provenance"]
        events = list(map(json.loads, raw.read_bytes().splitlines()))[1:-1]
        parent, fresh = events[31]["result"], events[32]["result"]
        warm = parent["warm"]
        require(len(events) == 33 and events[31]["case"] == "follow_up" and
                events[32]["case"] == "fresh_full" and fresh["reused_tokens"] == 0 and
                warm["prompt_sha256"] == fresh["prompt_sha256"] and
                warm["token_ids"] == fresh["token_ids"] == [15221] and
                warm["text_sha256"] == fresh["text_sha256"] and warm["reused_tokens"] == 16388 and
                report["follow_up"]["first_text_s"] == warm["first_text_s"] and
                report["follow_up"]["latency_pass"] is (not aligned), "archive disagreement")
        rows[label] = dict(binary=provenance["executables"]["oscilla"], fresh_s=fresh["ttft_s"],
                           original_gate=report["follow_up"]["latency_pass"], **metrics(parent))
    require(rows["aligned"]["binary"] == S.STOCK_PIN and provenance["model"] == C.MODEL,
            "wrong stock anchor")
    return rows, parent, {k: provenance[k] for k in ("cpu", "ram_bytes", "macos")}


def metrics(row):
    warm = row["warm"]
    return dict(parent_s=row["ttft_s"], parent_three_intervals_ms=3000 / row["decode_tps"],
                first_id_ms=1000 * warm["ttft_s"], visible_ms=1000 * warm["first_text_s"],
                after_id_us=1e6 * (warm["first_text_s"] - warm["ttft_s"]))


def phase_times(turn, index):
    phase, memory = turn["phase"], turn["memory"]
    t = phase["elapsed_ns"]
    require(set(phase) == set(S.GEOMETRY + ["elapsed_ns"]) and
            compact([phase[k] for k in S.GEOMETRY]) == compact(GEOMETRY[index]), "KV layout or residual")
    require(set(t) == set(S.MARKS) and set(memory) == set(S.MEMORY) and
            all(type(x) is int and 0 <= x < 2**63 for x in [*t.values(), *memory.values()]), "counter")
    keys = S.MARKS[:-1] + ["callback", "visible", "native_return"]
    offsets = [0] + [t[k] for k in S.MARKS[:-1]] + [
        round(turn["ttft_s"] * 1e9), round(turn["first_text_s"] * 1e9), t["native_return"]]
    require(offsets == sorted(offsets) and offsets[-1] <= LIMIT_NS, "misordered host phases")
    return {k: (b - a) / 1e6 for k, a, b in zip(keys, offsets, offsets[1:])}


def validate(row, reference, arm):
    result = {"arm": arm}
    turns = [row, row["warm"]]
    elapsed = 0
    for i, (turn, ref) in enumerate(zip(turns, [reference, reference["warm"]])):
        locked = IDENTITY + (["continuation_ids"] if i else [])
        keys = locked + ["first_text_s", "ttft_s", "decode_tps", "phys_footprint_peak_bytes"]
        keys += [] if i else ["warm"]
        keys += ["memory", "phase"] if arm == "phase" else []
        require(arm in ORDER and set(turn) == set(keys), "unexpected fields")
        require(compact([turn[k] for k in locked]) == compact([ref[k] for k in locked]), "reply/KV/prompt")
        require(0 < turn["ttft_s"] <= turn["first_text_s"] < LIMIT_NS / 1e9 and
                type(turn["phys_footprint_peak_bytes"]) is int and turn["phys_footprint_peak_bytes"] > 0 and
                (turn["decode_tps"] == 0 if i else 0 < turn["decode_tps"] < 1e5), "turn metrics")
        end_ns = round(max(turn["first_text_s"], turn["ttft_s"] + (0 if i else 3 / turn["decode_tps"])) * 1e9)
        if arm == "phase":
            result[("parent_ms", "warm_ms")[i]] = phase_times(turn, i)
            require(end_ns <= turn["phase"]["elapsed_ns"]["native_return"] + 1, "post-return ID")
            end_ns = turn["phase"]["elapsed_ns"]["native_return"]
        elapsed += end_ns
    if arm == "phase":
        delta = {k: row["warm"]["memory"][k] - row["memory"][k] for k in S.MEMORY}
        require(all(delta[k] >= 0 for k in S.MEMORY[:5]), "nonmonotone fault counter")
        result["post_turn_delta"] = delta
    return result | metrics(row), elapsed


def plan(binary, host):
    require(re.fullmatch("[0-9a-f]{64}", binary) and binary != S.STOCK_PIN, "diagnostic identity")
    return dict(schema=1, purpose="localization_only", schedule=ORDER, host=host,
                anchors=ANCHORS, source=S.SOURCE, native=S.NATIVE_PIN, objects=S.INPUTS_PIN,
                binaries={"stock": S.STOCK_PIN, "phase": binary}, checkpoint=C.MODEL,
                fixture=S.FIXTURE_PIN, args=[S.CLI[0], S.FIXTURE.name, *S.CLI[2:]],
                scripts={p.name: digest(p) for p in [HERE / "probe.py", HERE / "stage.py", *GUARDS]})


def load_plan(slot, pin, host):
    path = slot / "plan.json"
    require(not path.is_symlink() and digest(path) == pin, "external plan pin")
    frozen = json.loads(path.read_bytes())
    require(compact(frozen) == compact(plan(frozen["binaries"]["phase"], host)), "study drift")
    return frozen


def review(rows, frozen, pin, reference):
    require(len(rows) == len(ORDER), "incomplete sequence")
    summary = []
    last = 0
    swapouts = rows[0]["start"]["swapouts_pages"]
    for index, (row, arm) in enumerate(zip(rows, ORDER)):
        require(row["index"] == index and row["arm"] == arm and row["pin"] == pin and
                row["binary"] == frozen["binaries"][arm] and row["ac_observations"] >= 2 and
                row["stable"] is True, "sequence or custody")
        start, end = row["start"], row["end"]
        require(type(swapouts) is int and swapouts >= 0 and all(b["power"] == "AC Power" and
                b["swapouts_pages"] == swapouts for b in (start, end)), "power or swap")
        details, elapsed = validate(row["result"], reference, arm)
        require(last < start["monotonic_ns"] < end["monotonic_ns"] and
                elapsed <= end["monotonic_ns"] - start["monotonic_ns"] <= LIMIT_NS and
                0 < end["unix_ns"] - start["unix_ns"] <= LIMIT_NS, "child boundary")
        last = end["monotonic_ns"]
        summary.append(details)
    return dict(plan_sha256=pin, original_aligned_pass=False, purpose="localization_only", observations=summary)


def replay(slot, pin):
    _, ref, host = archives()
    frozen = load_plan(slot, pin, host)
    result = slot / "rows.jsonl"
    require(not result.is_symlink() and (slot / "seal.sha256").read_text().strip() == digest(result),
            "unsealed diagnostics")
    return review(list(map(json.loads, result.read_bytes().splitlines())), frozen, pin, ref)


def locked(host):
    owners = C.command("/usr/sbin/lsof", "-t", P.LOCK).splitlines()
    require(owners == [str(os.getppid())] and all(os.getenv(k) == "1" for k in FLAGS) and
            P.powered(), "require exclusive parent lock, queue flags and AC")
    require(host == dict(cpu=C.command("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"),
                         ram_bytes=int(C.command("/usr/sbin/sysctl", "-n", "hw.memsize")),
                         macos=C.command("/usr/bin/sw_vers", "-productVersion")), "host mismatch")


def child_row(slot, arm, model):
    exe = S.STOCK if arm == "stock" else slot / "follow-probe"
    env = {k: os.environ[k] for k in ["HOME", "TMPDIR", "PATH", "LANG", *FLAGS] if k in os.environ}
    env.update(OSCILLA_MODEL_DIR=str(model), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if arm == "phase":
        env.update(OS_FOLLOW_PHASE="1", OS_FOLLOW_FIXTURE=str(S.FIXTURE))
    with tempfile.TemporaryFile(dir=slot) as out, tempfile.TemporaryFile(dir=slot) as err:
        start = C.boundary()
        require(start["power"] == "AC Power" and P.powered(), "AC before launch")
        child = subprocess.Popen([exe, *S.CLI], cwd=S.NATIVE, env=env, stdin=subprocess.DEVNULL,
                                 stdout=out, stderr=err, start_new_session=True)
        try:
            checks = P.collect(child, ready=lambda: P.powered() and
                               time.monotonic_ns() - start["monotonic_ns"] <= LIMIT_NS,
                               label="follow-up localization")
        finally:
            P.finish(child)
        end = C.boundary()
        require(err.tell() == 0 and out.tell() < 1 << 20, "unexpected child output")
        out.seek(0)
        raw = json.load(out)
    result = C.select(raw, False)
    for full, item in [(raw, result), (raw["follow_up"], result["warm"])]:
        for k in ("phase", "memory"):
            if k in full:
                item[k] = full[k]
    return dict(start=start, end=end, ac_observations=checks + 1, result=result)


def exclusive(path, data):
    with path.open("xb") as handle:
        handle.write(data)


def collect(slot, pin, model, host, reference):
    frozen = load_plan(slot, pin, host)
    def stable():
        require(S.check(slot) == frozen["binaries"]["phase"], "staged binary")
        load_plan(slot, pin, host)
        return [(s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                for name in C.MODEL for s in [(model / name).stat()]]
    def checkpoint():
        require({k: digest(model / k) for k in C.MODEL} == frozen["checkpoint"], "aligned weights required")
    def interrupt(*_):
        raise RuntimeError("interrupted, do not resume this slot")
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    initial = stable()
    checkpoint()
    result = slot / "rows.jsonl"
    rows = []
    with result.open("xb") as stream:
        for index, arm in enumerate(ORDER):
            locked(host)
            require(stable() == initial, "changed assets")
            row = child_row(slot, arm, model)
            row.update(index=index, pin=pin, arm=arm, stable=stable() == initial,
                       binary=frozen["binaries"][arm])
            stream.write(compact(row) + b"\n")
            stream.flush()
            require(row["stable"] and row["start"]["swapouts_pages"] == row["end"]["swapouts_pages"]
                    == (rows or [row])[0]["start"]["swapouts_pages"], "changed assets or swap")
            validate(row["result"], reference, arm)
            rows.append(row)
    checkpoint()
    locked(host)
    require(stable() == initial, "final asset drift")
    review(rows, frozen, pin, reference)
    exclusive(slot / "seal.sha256", (digest(result) + "\n").encode())
    return replay(slot, pin)


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("archive")
    for cmd in ("build", "collect", "replay"):
        option = sub.add_parser(cmd)
        option.add_argument("slot")
        if cmd != "build":
            option.add_argument("--pin", required=True)
        if cmd == "collect":
            option.add_argument("--model", type=Path, required=True)
    a = parser.parse_args()
    summary, ref, host = archives()
    if a.action == "archive":
        return summary
    require(re.fullmatch("[a-zA-Z0-9_-]{1,64}", a.slot), "single slot basename")
    slot = S.ROOT / ".build" / a.slot
    require(not slot.is_symlink() and not slot.parent.is_symlink(), "physical scratch only")
    if a.action == "replay":
        return replay(slot, a.pin)
    os.umask(0o077)
    locked(host)
    if a.action == "build":
        binary = S.build(slot)
        locked(host)
        exclusive(slot / "plan.json", compact(plan(binary, host)) + b"\n")
        return dict(slot=a.slot, pin=digest(slot / "plan.json"), binary=binary)
    return collect(slot, a.pin, a.model.resolve(strict=True), host, ref)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True, allow_nan=False))
