"""Offline K32/V64 plane comparison of one matched stderr pair."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
LOGICAL = HERE.parent / "ProjectActiveKV" / "logical.py"
PIN = "107b2cc23f6428ba1fbc11c6656573b8eb814b6ac4d41fc2cef67a59d743d634"
if LOGICAL.resolve() != LOGICAL or sha256(LOGICAL.read_bytes()).hexdigest() != PIN:
    raise ValueError("unexpected logical cache verifier")
logic = runpy.run_path(str(LOGICAL))
check, same = logic["check"], logic["same"]
PROMPTS = {
    "agent_a": "52558da3ef355969ae5cbf86b9425cb0d6677e839a7cc6b01dd4362805ac1e23",
    "agent_b": "541d71c0db95154ad460e0c92db3fea2292990133c277c617d750829e731a3b7",
    "archive_logbook": "229f084a4246613c7c7df4507b2611fca60e984d61174e853deb91239f88b1b8",
    "archive_dictionary": "05cc91505cbdbc8eefd908023cd56bf20d99f31c1b14151d63fc11845f406d69",
}


def verify(record, prompt_sha256):
    """Verify the active_kv object against a separately supplied input hash."""
    check(prompt_sha256 in PROMPTS.values(), "unexpected prompt")
    check(type(record) is dict and all(type(record.get(k)) is dict and "planes" in record[k]
          for k in ("prefill", "final")), "missing physical audit")
    return logic["verify"](record, "k32", prompt_sha256, 32704)


def require_pair(first, second, prompt_sha256):
    summary = verify(first, prompt_sha256)
    verify(second, prompt_sha256)
    logic["compare"](first, second)
    return dict(summary, matched_digests=480, unchanged_prefix=True)


def marker(raw, prompt_sha256, arm, audit):
    def unique(pairs):
        check(len(pairs) == len(dict(pairs)), "duplicate field")
        return dict(pairs)

    check(arm in ("reference", "native") and type(audit) is bool and prompt_sha256 in PROMPTS.values(),
          "unregistered route")
    prefix = b"M5_K32 "
    check(type(raw) is bytes and len(raw) <= 65536 and raw.startswith(prefix)
          and raw.endswith(b"\n") and raw.count(b"\n") == 1, "missing or extra marker")
    parsed = json.loads(raw[len(prefix):], object_pairs_hook=unique)
    check(type(parsed) is dict and "active_kv" in parsed, "missing active_kv")
    proof = parsed.pop("active_kv")
    native = arm == "native"
    expected = dict(schema=1, arm=arm, audit=audit, prompt_sha256=prompt_sha256,
                    n=32704, reused=0, limit=64, width=2044, chunks=16,
                    pitch=33792, kg=32, vg=64, active=32767, appends=680,
                    projections=3120 if native else 0, tails=195 if native else 0,
                    histories=585 if native else 0, history_tails=39 if native else 0,
                    fused=624 if native else 0)
    check(same(parsed, expected), "wrong request, precision, route or kernel counts")
    check((type(proof) is dict) if audit else (proof is None), "audit mode differs from marker")
    return proof


def replay(case, reference, native, audit=True):
    check(case in PROMPTS, "unknown case")
    pin = PROMPTS[case]
    first = marker(reference, pin, "reference", audit)
    second = marker(native, pin, "native", audit)
    result = require_pair(first, second, pin) if audit else dict(matched_digests=0)
    return dict(result, case=case, profile="k32", audit=audit)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("case", choices=PROMPTS)
    p.add_argument("reference", type=Path)
    p.add_argument("native", type=Path)
    p.add_argument("--timed", action="store_true", help="require null audits and check only dispatch markers")
    args = p.parse_args()
    print(json.dumps(replay(args.case, args.reference.read_bytes(), args.native.read_bytes(),
                            audit=not args.timed), sort_keys=True))
