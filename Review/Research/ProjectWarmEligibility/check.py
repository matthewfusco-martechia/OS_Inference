"""Read-only eligibility check for one warm screen and one paired tail study."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import runpy
import sys


HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
STAGES = ("prompt", "generation")
PINS = {
    "ProjectPathCheck/warm.py": "720bd11690ce4979f7721440aec679bb0cb933f3916a2767bd413036504fb255",
    "ProjectPathCheck/sender_study.py": "8faf3413f1c24b88fafc4662a537143a577f87979b912149299d0b0b29149649",
    "ProjectLiveCheck/windows.py": "5ecd9185b34dc2e80fcacf13aa3152123bd0e5c3eca3e13aecbfd3cde627023e",
    "ProjectLiveCheck/interactive.py": "ec9c52ac38a0dd391f8d6a0fe98817febddfdbc2306c68f3e23de30a7dee321d",
    "ProjectLiveCheck/check_warm.py": "39112c576a3025dea325015d400de665ce0ebf75e93d152d199924d7a4d14411",
}
for name, expected in PINS.items():
    file = RESEARCH / name
    if file.resolve() != file or sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError("changed warm verifier dependency " + name)

W = runpy.run_path(str(RESEARCH / "ProjectPathCheck/warm.py"))
L, Warm = W["L"], W["Warm"]
check, encode, read = (L[key] for key in ("check", "encode", "read"))


def _replay(study, directory, pin, stamp):
    check(L["H"]["receipt"](stamp), "missing external evidence stamp")
    # The original replay reconstructs the plan and every observation. A
    # well-formed seal alone cannot choose its own external registration.
    plan = study.load(directory, pin)
    report = study.replay(directory, stamp)
    check(report["pin"] == pin and report["summary"]["complete"] is True, "wrong sealed study")
    return plan, report["summary"]


def _record(study, directory, stamp, name):
    registry = study.parse(read(directory, "registry.json", stamp))
    return study.parse(read(directory, name, registry["files"][name]))


def _match(screen, result, tail, stage):
    check(stage in STAGES and screen["study"] == "warm" and screen["profile"] == "screen",
          "expected a warm screen and a requested stage")
    check(result["profile"] == "screen" and result["n"] == screen["n"] and
          result["processes"] == 16 and result["complete"] is True and
          result["eligible"] is True and result["ordinary_delivered"] is True and
          result["advance_" + stage] is True, "screen did not advance the requested stage")
    pick = result["use_one_for_generation"]
    check(type(pick) is bool, "missing depth decision")
    profile = "original-generation" if stage == "generation" and not pick else stage
    commands, arms = Warm.schedule(screen["n"], profile)
    # Only these four fields may differ. This also binds the host, both
    # source identities, binary, all settings, checkpoint, controls and scores.
    expected = dict(screen, profile=profile, commands=commands, arms=arms, paired_p95_ceiling=1.10)
    check(encode(tail) == encode(expected), "tail differs from approved screen or expected " + profile)
    return profile


def _verify(study, mode, screen, tail, *, stage, screen_pin, screen_stamp, tail_pin, tail_stamp=None):
    check(mode in ("preflight", "replay"), "unknown eligibility mode")
    sp, gate = _replay(study, screen, screen_pin, screen_stamp)
    if mode == "preflight":
        check(tail_stamp is None and {x.name for x in tail.iterdir()} == {"plan.json"},
              "preflight requires an unstarted registration")
        tp = study.load(tail, tail_pin)
        result = None
    else:
        tp, result = _replay(study, tail, tail_pin, tail_stamp)
    profile = _match(sp, gate, tp, stage)
    out = dict(schema=1, stage=stage, profile=profile, n=tp["n"], host=tp["host"],
               binary=tp["binary"], ring=tp["arms"][0], screen_pin=screen_pin,
               screen_stamp=screen_stamp, tail_pin=tail_pin, tail_stamp=tail_stamp,
               registered_pairs=100, complete=result is not None, target_met=None,
               prior_32k_a_miss=tp["n"] == 32704, release_qualified=False)
    if result is not None:
        last = _record(study, screen, screen_stamp, "15.json")
        first = _record(study, tail, tail_stamp, "00.json")
        check(last["ended_ns"] < first["started_ns"], "tail preceded or overlapped the screen")
        check(result["profile"] == profile and result["n"] == tp["n"] and
              result["standalone"] == result["loaded"] == 100 and
              type(result["target_met"]) is bool, "incomplete paired decision")
        # paired_p95_established only indicates that a full panel was computed.
        out.update(target_met=result["target_met"],
                   scheduled_ratio=result["from_intended_arrival"]["ratio"],
                   submitted_ratio=result["from_submit"]["ratio"],
                   missed_target_arrivals=result["missed_target_arrivals"])
    return out


def verify(mode, screen, tail, *, tokenizer, stage, screen_pin, screen_stamp,
           tail_pin, tail_stamp=None):
    """Accept sealed data directories or an unstarted tail directory for preflight."""
    study = L["Study"](L["S"]["context"](L["ROOT"], Path(tokenizer)), Warm)
    return _verify(study, mode, Path(screen), Path(tail), stage=stage, screen_pin=screen_pin,
                   screen_stamp=screen_stamp, tail_pin=tail_pin, tail_stamp=tail_stamp)


def main():
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="mode", required=True)
    for mode in ("preflight", "replay"):
        cli = actions.add_parser(mode)
        cli.add_argument("screen", type=Path)
        cli.add_argument("tail", type=Path)
        cli.add_argument("--tokenizer", required=True, type=Path)
        cli.add_argument("--stage", required=True, choices=STAGES)
        for flag in ("screen-pin", "screen-stamp", "tail-pin"):
            cli.add_argument("--" + flag, required=True)
        if mode == "replay":
            cli.add_argument("--tail-stamp", required=True)
    try:
        result = verify(**vars(parser.parse_args()))
    except (ValueError, OSError, KeyError, IndexError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 1 if result["target_met"] is False else 0


if __name__ == "__main__":
    sys.exit(main())
