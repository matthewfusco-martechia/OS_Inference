"""Verify the two redacted records and recompute all coverage counts."""

from pathlib import Path
import json
import runpy


D = Path(__file__).resolve().parent
P = runpy.run_path(str(D.parent / "OriginalAttention/audit.py"))
R = runpy.run_path(str(D / "compare.py"))
need = P["need"]
same = P["identical"]
whole = P["whole"]
DIGEST = "481bfd8d1e0b1dc361b6dcf3d17ae8af6f8ab0a29b8680906e86150848c60b64"


def evidence():
    current = P["load"](D / "observed.json", DIGEST)
    prior, earlier = P["evidence"]()
    checked = P["audit"](prior, earlier)
    need(checked["unexplained"] == 4 and not checked["eligible"], "prior scope")
    return current, prior


def coverage():
    result = R["counters"]()
    for i in range(R["SLOTS"]):
        c, row, head, slot, k = R["coordinate"](i)
        if k < 0:
            continue
        result["occupied"] += 1
        begin = 0
        for name, end in R["FIELD"]:
            if begin < 624 or (slot == 2 and begin == 624):
                result["active_fields"][name] += end - begin - int(begin == 0 and slot < 2)
            begin = end
    return result


def clock(d):
    sequence = d["events_ns"]
    n = d["samples"]
    need(whole(n, 2, 200) and [k for k, t in sequence] ==
         ["R", "startup", "G"] + ["poll"] * (n - 2) + ["D", "final", "E", "eof", "reap", "outer"],
         "events")
    prev = sample = 0
    for k, t in sequence[:-1]:
        need(whole(t, prev, 60_000_000_000) and t - sample <= 1_500_000_000, "sample gap")
        if k in ("startup", "poll", "final"):
            sample = t
        prev = t
    t = dict(sequence)
    need(t["R"] <= 10**9 and t["reap"] - t["E"] <= 10**9 and
         whole(t["outer"], prev + 1, 2**63), "startup or terminal")
    need(whole(d["peak_bytes"], 1, (12 << 30) - 1), "sampled peak")


def audit(d, prior):
    need(same(d["schema"], 1) and d["device"] == prior["device"] == "M5 Pro"
         and d["power"] == prior["power"] == "AC" and d["decision"] == "agree_sample_only"
         and prior["decision"] == "pass_frozen_context_only", "scope")
    need(all(d[k] is False for k in ("model", "service", "timing", "qualified", "internal_mlx_trace",
         "intermediate_approval", "independent_arithmetic_proof")), "unsupported claim")
    need(d["input"] == prior["input"] == "8591440d593bafbecab004179006a3e1eb574ab5726704cdddf27eb6472fe111" and
         d["stock_source"] == "b5a42464ae2b2442914e29dd5ff5b347f74fe11718d6108db18b3c36a662f0d3" and
         d["host"] == "6356cd0027a32d98bc225229dac97b7d7c836b93e5c7a37bfee1cf58a9f65e20" != prior["host"] and
         d["shader"] == "b25499fb8795f68608db68f239d7e3c58e06a05f20ca05f3364593dada3abb93" != prior["shader"], "identity")
    need(same(d["specialization"], [[200, True], [201, True], [300, False], [301, True],
                                   [302, False], [303, False]]) and
         same(d["heads"], list(R["HEADS"])) and same(d["params_bytes"], 152), "configuration")
    b = d["build"]
    P["admission"](d)
    P["admission"](b)
    need(same({k: v for k, v in b.items() if k not in ("cpu", "gpu", "swaps_delta")},
         dict(commands=3, guards=17, supervisor=0, wrapper=0, verifier=0,
              first_empty_log_check=1, reviewed_unused_constants=7, other_log_bytes=[0, 0])), "build")
    need(same(d["exits"], dict(child=0, reap=0, supervisor=0, wrapper=0, review=0, queue_check=0,
                              arithmetic=0, recount=0, direct=0)), "exits")
    clock(d)
    need(same(d["contexts"], prior["plain"]) and same(prior["plain"], prior["observer"]) and
         same(d["different"], [[0, 0], [0, 0]]) and same(d["words"], 2 * R["CONTEXT"] // 2)
         and same(d["output_bytes"], 4 * R["CONTEXT"] + R["BYTES"])
         and d["direct_equal"] is True and d["same_sites"] is True, "context")
    need(same(d["wire"], ["5158dd2a57aab36704280d53e4cade76f25e9259bd2d622573054543f7daa71d"] * 2), "total output")
    fields = coverage()
    t = d["trace"]
    need(same(t["active_fields"], fields["active_fields"]) and same(t["occupied"], fields["occupied"])
         and same(t["different"], fields["different"]) and t["same"] is True and t["first"] is None
         and same(t["total_words"], R["SLOTS"] * R["WORDS"]) and
         same(t["digests"], ["fcd86134f06c416c5c083ef66a0a3f0219ad4f836b5f7570ddbd2f6bc4108e64"] * 2), "trace")
    need(same(d["unexplained_panels"], 4) and same(d["active_panels"], 8)
         and same(d["linked_stores"], prior["trace"]["bf16_stores"]), "panel limits")
    return dict(decision=d["decision"], context_words=d["words"], records=t["occupied"],
                active_words=sum(t["active_fields"].values()), unexplained_panels=4,
                model=False, timing=False, qualified=False)


if __name__ == "__main__":
    print(json.dumps(audit(*evidence()), sort_keys=True))
