"""Invented host events. Optionally use pinned 03/04/05 synthetic token streams."""
import argparse
from copy import deepcopy
from pathlib import Path
import runpy


CHECK = runpy.run_path(str(Path(__file__).with_name("check_reliable.py")))


def example(refs):
    unit = 1 << 19
    tick = 10

    def now():
        nonlocal tick
        tick += 1
        return tick

    def plan(held, tail, candidate, shared, accepted):
        peak = held + candidate + tail
        return dict(held=held * unit, paused=0, tail=tail * unit, candidate=candidate * unit,
                    chunk=(180 if candidate else 0) * unit, extra=(tail + candidate) * unit,
                    required=(peak if tail == 45 else peak + 225) * unit, peak=peak * unit,
                    page=16384, limit=640 << 20, reserve=225 * unit, accepted=accepted, shared_rows=shared)

    final, controls = {}, []

    def success(i, admission):
        ref = refs[i]
        result = dict(**ref, slot=i, limit=64, status="served", reused=6144 if i == 1 else 0,
                      received_ns=now(), begin_ns=now(), token_times_ns=[now() for _ in ref["ids"]],
                      gate_ns=now(), end_ns=now(), return_ns=now(), admission=admission,
                      allocated_bytes=admission["peak"])
        controls.append(result)
        final[str(i)] = {k: ref[k] for k in ("active_tokens", "cache_sha256")}

    start = now()
    success(0, plan(0, 225, 540, 6144, 1))
    denials = [dict(mode=mode, start_ns=now(), end_ns=now(), return_ns=now(), joined_ns=now(),
                    status="deferred", admission=plan(765, 765, 0, 0, 0), opened=False, submitted=False,
                    idle=True, callbacks=0, after=deepcopy(final)) for mode in ("deadline", "decode")]
    interruptions = [
        dict(case=case, start_ns=now(), claimed_ns=now(), parent_end_ns=now(), child_end_ns=now(),
             return_ns=now(), layers=[1, 2], parent=parent, child=child, delivered=0,
             stale_denied=child == "denied", idle=True, after=deepcopy(final))
        for case, parent, child in [
            ("observer", "failed", "failed"), ("cancel_parent", "cancelled", "failed"),
            ("cancel_both", "cancelled", "cancelled"), ("revoke_chat", "failed", "denied")]]
    success(1, plan(765, 225, 0, 6144, 1))
    success(2, plan(990, 45, 0, 0, 1))
    return dict(schema=1, run="example", n=8192, ceiling_bytes=640 << 20, owner_denied=True,
                clock_ns=start, end_ns=now(), audited_ns=now(), denials=denials,
                interruptions=interruptions, controls=controls, final=final, peak_mlx_bytes=1000)


def test(refs):
    proof = example(refs)
    report = CHECK["verify"](proof, refs, "example")
    assert report["independent_matches"] == 3 and report["delivered_ids"] == 63
    mutations = [
        lambda r: r.update(ceiling_bytes=2560 << 20),
        lambda r: r["denials"][0].update(opened=True),
        lambda r: r["denials"][0].update(joined_ns=0),
        lambda r: r["denials"][1].update(submitted=True),
        lambda r: r["denials"][1]["admission"].update(required=0),
        lambda r: r["interruptions"][0].update(child="running"),
        lambda r: r["interruptions"][0].update(idle=False),
        lambda r: r["interruptions"][1].update(delivered=1),
        lambda r: r["interruptions"][2].update(parent="failed"),
        lambda r: r["interruptions"][3].update(stale_denied=False),
        lambda r: r["interruptions"][3]["after"].pop("0"),
        lambda r: r["controls"][1].update(reused=0),
        lambda r: r["controls"][1]["ids"].pop(),
        lambda r: r["controls"][2].update(cache_sha256="x" * 64),
        lambda r: r["final"].pop("2"),
    ]
    for alter in mutations:
        copy = deepcopy(proof)
        alter(copy)
        try:
            CHECK["verify"](copy, refs, "example")
        except ValueError:
            continue
        raise AssertionError(f"accepted corruption on line {alter.__code__.co_firstlineno}")
    print(f"PASS synthetic recovery replay and {len(mutations)} corruption rejections")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--refs", type=Path)
    args = p.parse_args()
    refs = CHECK["references"](args.refs, 8192) if args.refs else [
        dict(prompt_sha256=str(i) * 64, ids=[i + 1] * (k-1) + [151645], active_tokens=n+k-1,
             cache_sha256=str(i+3) * 64) for i, (n, k) in enumerate(((8192, 28), (8192, 28), (128, 7)))]
    test(refs)
