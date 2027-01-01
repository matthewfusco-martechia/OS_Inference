"""Validate redacted aggregate and arithmetic scope without starting inference."""
from hashlib import sha256
from pathlib import Path
import json
import runpy


D = Path(__file__).resolve().parent
S = runpy.run_path(str(D.parent / "SerialAttention/audit.py"))
P = S["P"]
need, same, whole = P["need"], S["same"], P["whole"]
DATA = "46a465e148ce440dac38df7ba53075e0f0b141c7e319c758b63e36e11824b3e0"
SOURCE = "98249a8cf91bcebe77d16af9b31985354d40461e0287626b61ca3526ea92b1ad"
BINARY = "bdf8f10501b7993fe0f03fe07fb7abc95ed72528c5c8567212f4e08cea6d6d2f"
FROZEN = "179ff6884d0a38614b8fed26d2f2a28c3143533824deb17667a00dd95aac63fe"
HOOK = "441bcce93f07aba0df780edc7046ed9694fcbe1f894beba296e03d870713bd20"
DOWN = "40cafe3892e67eda3837244454494bdb84caade9a0f1a293017c185d3e16b408"


def evidence():
    need(sha256((D / "peer.inc").read_bytes()).hexdigest() == HOOK, "overlay")
    prior = S["evidence"]()
    record = S["audit"](*prior)
    need(record["fresh_blocks"] == 48 and not record["promoted"], "serial gate")
    down = P["load"](D.parent / "CorrectedDown/observed.json", DOWN)
    return P["load"](D / "observed.json", DATA), prior[0], down


def sizes(nodes=4, rows=2048, width=17408, lanes=128, elements=8, guard=256):
    need(same([nodes, rows, width, lanes, elements, guard],
              [4, 2048, 17408, 128, 8, 256]), "grid")
    words = rows * width
    groups, tail = divmod(words, lanes * elements)
    need(tail == 0, "tail")
    extra = 2 * (2 * words + 2 * guard)
    return dict(nodes=nodes, dispatches=2 * nodes, groups_per_dispatch=groups,
                silu_words=words * nodes, product_words=words * nodes, extra_bytes=extra,
                guarded_bytes=2604075264 + extra)


def audit(d, prior, down):
    need(same(d["schema"], 1) and d["decision"] == "activation_fixture_only"
         and d["device"] == prior["device"] == "M5 Pro 48 GiB"
         and d["power"] == prior["power"] == "AC", "subject")
    need(same(d["claims"], dict.fromkeys(["model", "timing", "promotion", "independent_hidden",
         "overlap", "internal_register_capture", "general_activation_proof"], False)), "claims")
    h = d["stopped"]
    need(h["decision"] == "hold_sample_age" and h["arithmetic"] is None and
         h["host"] == "81aec2767163940c1e587702a58fb798cb13cdc1a3e22cb9abf414f45192b29e" != SOURCE
         and h["binary"] == "1da49e1c9d02a30022ba6a445fb785a87fb9c3536a3f48afaa215e0e22a3ff89" != BINARY, "refused identity")
    need(same([h[k] for k in ("child", "wrapper", "supervisor", "failure_replay", "output_bytes")],
              [-15, 1, 1, 0, 0]) and h["acceptance_exit"] is None and h["contained"] is True
         and h["full_swap_coverage"] is False and h["phases"] == ["R", "startup", "G"], "refused outcome")
    need(same([h[k] for k in ("first_s", "last_valid_s", "refusal_s", "limit_s", "valid_samples", "polls")],
              [0.458735, 19.588858, 20.096086, 20, 38, 37]) and
         h["first_s"] < h["last_valid_s"] < h["limit_s"] <= h["refusal_s"] and
         same(h["valid_peak_bytes"], 2824636912) and whole(h["observed_idle_min_pct"], 65, 100)
         and whole(h["observed_gpu_max_pct"], 0, 15), "sample refusal")
    rows, hidden, kv, ff = 2048, 5120, 1024, 17408
    words = 4 * rows * (9 * hidden + 6 * kv + kv // 16 + 4 * ff)
    coeff = 2 * hidden * (2 * hidden + 2 * kv + 3 * ff)
    init = coeff // 8 + 2 * (coeff // 64)
    targeted = init + 2 * (2 * words + 80)
    remaining = 14 * 3 + 2 * 160
    need(same(d["source_counts"], dict(words_per_audit=words, audits=2, weight_init=init,
              targeted_property_expressions=targeted, remaining=remaining,
              avoided=targeted - remaining)), "source accounting")
    need(all(whole(t, 1, 19_999_999_999) for t in d["sample_age_ns"])
         and len(d["observer"]["sample_bytes"]) == len(d["sample_age_ns"])
         and all(0 < b - a <= 1_500_000_000 for a, b in
                 zip([0] + d["sample_age_ns"], d["sample_age_ns"])), "same age limit")
    b = d["build"]
    need(same(b["commands"], 3) and whole(b["guards"], 11, 200)
         and same(b["log_bytes"], [0, 0, 0]) and same(b["exits"], [0, 0, 0]), "build")
    P["admission"](b)
    base = prior["native"]
    r = d["observer"]
    peak = S["clock"](r, False)
    need(down["decision"] == "pass_bounded" and
         down["build"]["frozen_sha256"] == FROZEN and
         down["build"]["cast_sha256"] == base["libraries"][1], "frozen")
    need(r["libraries"] == base["libraries"] + [FROZEN] and
         r["binary"] == BINARY != base["binary"] and r["host"] == SOURCE != base["host"]
         and r["decision"] == d["decision"], "build identity")
    need(d["direct_bytes_equal"] is True and all(same(base[k], r[k]) for k in
         ["inputs", "targets", "parameters", "outputs", "bytes", "wire"])
         and r["wire"] == S["SOURCE"], "full replay")
    facts = sizes()
    need(same(facts, d["coverage"]) and facts["guarded_bytes"] <= 3 * (1 << 30), "coverage")
    return dict(decision=d["decision"], peak_bytes=peak, **facts,
                timing=False, model=False, promotion=False)


if __name__ == "__main__":
    print(json.dumps(audit(*evidence()), sort_keys=True))
