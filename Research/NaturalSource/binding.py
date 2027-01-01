"""Disabled in-memory comparison. Run tests from the repository root."""
from hashlib import sha256
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
OBSERVER = HERE.parent / "NaturalEnd/observer.py"
OBSERVER_PIN = "c0dda620a506e775a80c36ea42dfefb880632917b9de18a5387191a3c5c80d06"
FIXTURE_PIN = "11ca2679bc50e066c45e479944547fa909b295af45b8e787478febf59d58d55f"
EXAMPLE = "6585c7bc7ec62f36a387b51d1d12fbe41c44f405b7efb15fbf2b81669766b705"
EXAMPLE_MAP = "56a270969e4dddf45f547fbeca3d6dfddcae199b43a89433b654f4bf71152882"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def pinned(path, digest):
    require(path.resolve(strict=True) == path, "source path")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, "source drift")
    return raw


pinned(OBSERVER, OBSERVER_PIN)
O = runpy.run_path(str(OBSERVER))
CLI = O["CLI"]
GUARD = O["DISABLED"].encode()
HOLD = b"            throw ActiveKV.Failure.history // FIT_END_TRANSPORT_DISABLED"
SWIFT = pinned(HERE / "FrameFixture.swift", FIXTURE_PIN)
FIXTURE = SWIFT.split(b"            // BEGIN FIXTURE\n")[1].split(b"            // END FIXTURE\n")[0]


def gate(evidence):
    require(type(evidence) is str and re.fullmatch("[a-f0-9]{64}", evidence)
            and int(evidence, 16) != 0, "evidence")
    return GUARD + b', env["OS_FIT_FORCED_EVIDENCE"] == "' + evidence.encode() + b'"'


def once(raw, old, new):
    require(raw.count(old) == 1, "source anchor")
    return raw.replace(old, new)


def undo(files, evidence):
    restored = files.copy()
    raw = once(restored[CLI], FIXTURE + HOLD, HOLD)
    restored[CLI] = once(raw, gate(evidence), GUARD)
    for key, before, after in reversed(tuple(O["_changes"]())):
        restored[key] = once(restored[key], after.encode(), before.encode())
    return restored


def _finish(template, observer, evidence):
    raw = observer[CLI]
    require(raw.count(GUARD) == raw.count(HOLD) == 1 and raw.index(GUARD) < raw.index(HOLD), "guards")
    out = observer.copy()
    out[CLI] = once(once(raw, GUARD, gate(evidence)), HOLD, FIXTURE + HOLD)
    require(undo(out, evidence) == template, "irreversible")
    return out


def derive(template, evidence):
    """Full input only. The pinned observer checks both complete source maps."""
    require(len(template) == 12 and all(type(v) is bytes for v in template.values()), "inventory")
    out = _finish(template, O["overlay"](template), evidence)
    if evidence == EXAMPLE:
        require(O["inventory"](out) == EXAMPLE_MAP, "example map")
    return out


def _compare(expected, evidence, collector, replay):
    pair = dict(evidence=evidence, source=O["inventory"](expected))
    for role, (files, binding) in (("collector", collector), ("replay", replay)):
        require(files == expected and all(type(v) is bytes for v in files.values())
                and binding == pair, role + " drift")
    return dict(pair, checked=len(expected), launch_allowed=False, credit=False)


def compare(template, *, expected_evidence, collector, replay):
    """Expected evidence must come from an independent reviewed source."""
    return _compare(derive(template, expected_evidence), expected_evidence, collector, replay)
