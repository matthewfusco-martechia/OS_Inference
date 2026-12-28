"""Dependency-free receipt replay for the B-only 32K resident-attention study."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
MARKER = b"PROJECT_PREFIX_ATTENTION "
CHECKER = "abd578f87e541e91cf0fad9fc5b2def22e068b735a9ed4884bfa058d9da0576b"
BASE = "qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-g64-v1"
ENV = "OS_PROJECT_PREFIX_ATTENTION"
WORDS = [39 * 32703 * 8 * 128, 39 * 32703 * 8 * 128, 39 * 2043 * 40 * 128]


def require(ok, message):
    if not ok:
        raise ValueError(message)


@lru_cache(maxsize=1)
def pilot():
    # Also allow this module to be copied verbatim into the offline replay packet.
    for folder in (HERE, HERE.parent / "ProjectLiveCheck", HERE.parents[1] / "tests/project"):
        path = folder / "check_interactive.py"
        if path.is_file():
            require(not path.is_symlink() and sha256(path.read_bytes()).hexdigest() == CHECKER,
                    "unexpected natural control verifier")
            return runpy.run_path(str(path))
    raise ValueError("missing natural control verifier")


def options(arm):
    require(arm in ("stock", "resident", "audit"), "unregistered prefix arm")
    return {} if arm == "stock" else {ENV: "1" if arm == "resident" else "audit"}


def schedule(n, profile):
    require(type(n) is int and n == 32704 and profile in ("audit", "screen"),
            "expected a 32704 audit or screen")
    commands, arms = [], []

    def register(value, arm):
        commands.append(["interactive", f"prefix-{profile}-{n}-{len(commands):02}", "decode", str(value)])
        arms.append(arm)

    if profile == "audit":
        register(1, "audit")
    else:
        # Reverse the packed pilot's clean order. Both ordinal strata balance
        # which arm runs first. Every pair consists of two fresh processes.
        for i, value in enumerate((1, 8, 1, 8, 1, 1)):
            order = ("resident", "stock") if i in (0, 1, 4) else ("stock", "resident")
            for arm in order:
                register(value, arm)
    return commands, arms


def registration(profile):
    commands, arms = schedule(32704, profile)
    return dict(schema=1, n=32704, profile=profile, commands=commands, arms=arms,
                env=[options(a) for a in arms], marker=MARKER.decode(), checker=CHECKER,
                expected_audit_words=WORDS if profile == "audit" else [0, 0, 0])


def verify(event, refs, label, marker, arm):
    """Return the frozen pilot's witness, also checking route and B prediction timing.

    refs must come from the frozen natural-stop controls or the pinned sender plan.
    The sender independently verifies the registered command, case and arm for each
    process. Keep a late pickup observable so it can fail the service gate.
    """
    options(arm)
    native = pilot()
    witness = native["verify"](event, refs, label)
    require(event["n"] == 32704 and event["mode"] == "decode" and
            event["value"] in ((1,) if arm == "audit" else (1, 8)), "unregistered prefix case")
    require(type(marker) is dict and type(marker.get("b")) is dict, "missing B receipt")
    prediction = marker["b"].get("prediction_ns")
    b = event["agent_b"]
    # B layers 1..39 are prompt polls. The prediction precedes the optional
    # prompt-ready and native drain polls. A ticket may end polling early.
    native["timeline"](b["opened_ns"], prediction, b["first_ns"])
    for poll in b["polls"]:
        t = poll["at_ns"]
        require(t <= prediction if 1 <= poll["layer"] <= 39 else t >= prediction,
                "B prediction outside layer sequence")
    active = arm != "stock"
    expected = dict(schema=1, run=label, n=32704, mode="decode", value=event["value"],
                    profile=BASE + ("-b-attnl-v1-32704" if active else ""),
                    arm=arm, route="resident" if active else "stock", fallback="none",
                    b=dict(slot=1, start=30660, live_rows=2043, public_pitch=30720,
                           private_pitch=2560, layers=list(range(39)) if active else [],
                           calls=[0, 39 if active else 0, 0],
                           audit_words=WORDS if arm == "audit" else [0, 0, 0],
                           prediction_ns=prediction))
    native["exact"](marker, expected, "prefix arm, geometry or coverage mismatch")
    return witness


def parse_streams(stdout, stderr, ack):
    lines = stdout.splitlines()
    if ack:
        require(lines and lines.pop() == b"ready", "missing held receipt")
    require(len(lines) == 1, "expected one interactive record")
    stamps = stderr.splitlines()
    require(len(stamps) == 1 and stamps[0].startswith(MARKER)
            and stderr == stamps[0] + b"\n", "expected exactly one prefix receipt")
    parse = lambda raw: json.loads(raw, object_pairs_hook=pilot()["unique"])
    return parse(lines[0]), parse(stamps[0][len(MARKER):])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=("audit", "screen"))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--trace", type=Path)
    parser.add_argument("--stderr", type=Path)
    parser.add_argument("--refs", type=Path, help="Pinned stop-32704 controls")
    parser.add_argument("--index", type=int)
    parser.add_argument("--ack", action="store_true")
    args = parser.parse_args()
    plan = registration(args.profile)
    if args.dry_run:
        require(args.stderr is args.refs is args.index is None and not args.ack, "unexpected trace fields")
        report = plan
    else:
        i = args.index
        require(args.stderr and args.refs and i is not None and 0 <= i < len(plan["arms"]),
                "expected --stderr, --refs and valid --index")
        raw, log = args.trace.read_bytes(), args.stderr.read_bytes()
        event, marker = parse_streams(raw, log, args.ack)
        _, label, mode, value = plan["commands"][i]
        require(event.get("mode") == mode and event.get("value") == int(value), "command drift")
        refs = pilot()["references"](args.refs, 32704)
        report = verify(event, refs, label, marker, plan["arms"][i])
        report.update(arm=plan["arms"][i], index=i, trace_sha256=sha256(raw).hexdigest(),
                      receipt_sha256=sha256(log).hexdigest(), release_qualified=False)
    print(json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
