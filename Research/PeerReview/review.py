"""Offline paired-worker replay. Does not certify native isolation or admit work."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PINS = {
    "Research/PrefixWorker/review.py": "977b81b97dc33a73626c6a659220d975a18b233ca31a856930db0efbbd8c23ae",
    "Research/PrefixComparison/plan.py": "5f3de4111442a4497c0087ac53963b9e2ac46da6700f96698be904732f0f97c9",
    "Research/PrefixComparison/collect.py": "53b636508a87768cff245ca1b80a339d472a9d6123cc091082d121630714ffc5",
    "Research/StartupDiagnostics/gate.py": "3f8419606f3a158414a008298a7af4a912a6169fc3872c547daeb064e01eb8d8",
    "Research/StartupFootprint/check.py": "cdda91d7af0939ba3015531df64fdeb608aa2e072cb23f624b1a6a484386187f",
    "scripts/project/verify.py": "f9bc231eddc25c3961ede3b296646b96e2eeaf078a12aabd38272bfe3257c64b",
    "scripts/project/workload.py": "b13f8c72861114dcdb6981be78320d0639d35be4460ed08f3558431a69b90841",
    "scripts/project/support.py": "44577168cb5936ff7b20f0a2dfa3c9f86338138e5ee9a9b8814b8d4ceb89dc51",
    "scripts/project/report.py": "f7dddd78d02c1e6f4f833052a5054fdb8159423aedfbdf4d68bff75f113cdc93",
    "Research/ProjectSession/AppleArchive.swift": "5686283f89aecf5d484c731b7c82386de571d72a2112dc072e040d3ff00026a1",
}
for name, pin in PINS.items():
    if sha256((ROOT/name).read_bytes()).hexdigest() != pin:
        raise ValueError("dependency")
R = runpy.run_path(str(ROOT/"Research/PrefixWorker/review.py"))
need, C, V = R["need"], R["C"], R["V"]
SPEC = C["P"]["plan"](8192)
CASES = V["parse"](C["P"]["checked"](R["W"]["FROZEN"], V["MANIFEST_PIN"]))["cases"]
PROFILE = b"qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-g64-v1"
ROW, NS = 46080, 10**9


def identity(project):
    def framed(*fields):
        return sha256(b"".join(len(x).to_bytes(4,"big")+x for x in fields)).digest()
    owner = framed(b"synthetic", project.encode())
    binding = framed(b"oscilla-research-prefix-v1", owner, bytes.fromhex(SPEC["checkpoint"]), PROFILE)
    return owner.hex(), binding.hex()


def ints(*items):
    need(all(type(x) is int and x >= 0 for x in items), "integer")


def access(raw):
    d, g = raw["donor"], raw["guest"]
    roles = [("agent_b","orchard","agent_b",6144,raw["setup_begin_ns"],raw["setup_end_ns"]),
             ("baseline","orchard","owner",6144,raw["setup_end_ns"],d["begin_ns"]),
             ("chat_short","willow","chat",0,g["authorized_ns"],raw["events"][1]["first_ns"])]
    if "access" in raw:
        need(type(raw["access"]) is dict and set(raw["access"]) == {r[0] for r in roles}, "roles")
    for name, project, session, grant, lo, hi in roles:
        case, = [r for r in CASES if r["size"] == 8192 and r["name"] == name]
        need((case["project"], case["session"], case["project_tokens"], case["path"]) ==
             (project, session, grant, f"8192/{name}.json"), "registry")
        if "access" in raw:
            receipt = raw["access"][name]
            need(set(receipt) == {"scope","binding","authorized_ns","read_ns"} and
                 (receipt["scope"], receipt["binding"]) == identity(project), "lease")
            a, b = receipt["authorized_ns"], receipt["read_ns"]
            ints(a,b)
            need(lo <= a <= b < hi, "access order")
    return "access" in raw


def event(e, tok, ref, used):
    case, = [c for c in CASES if c["size"] == 8192 and c["name"] == ref["case"]]
    need(set(e) == set(("case prompt_sha256 length ids active_tokens cache_sha256 forced arrival_ns "
                        "first_ns visible_ns last_ns end_ns token_times_ns reuse_enabled reused "
                        "selected_bytes processed tail_bytes").split()), "event schema")
    for k in ("reused","processed","selected_bytes","tail_bytes","first_ns","last_ns","length","active_tokens"):
        ints(e[k])
    need(e["reused"] == used and e["reuse_enabled"] is (used > 0) and
         e["processed"] == case["length"]-used and
         e["tail_bytes"] == ROW*((case["length"] + 64 + 511)//512*512-used), "usage")
    scored = R["assess"](e, case, tok)
    times = C["clocks"](scored, ref)
    for i in range(1,len(e["ids"])):
        text = tok.decode(e["ids"][:i], skip_special_tokens=True)
        if text.strip() and not text.endswith("\ufffd"):
            need(e["token_times_ns"][i-1] <= e["visible_ns"] <= e["token_times_ns"][i], "visibility")
            return times
    raise ValueError("no visible answer")


def review(slot, raw, tok, samples, origin, elapsed_ns):
    """Review absolute-clock wire data and process coverage. Keep missing authorization pending."""
    ints(slot, raw["index"], origin, elapsed_ns, raw["grant"], raw["boundary"], raw["reserved"])
    need(slot in (0,1,2,3,7) and slot == raw["index"] and raw["checkpoint"] == SPEC["checkpoint"]
         and raw["grant"] == 6144 and "isolated" not in raw, "registration")
    auto = slot in (1,2,7)
    need(raw["mode"] == ("auto" if auto else "fresh") and
         raw["boundary"] in ([8191] if auto else [2048,4096,6144,8191]), "mode")
    b,c = raw["events"]
    bt = event(b,tok,C["control"](6),6144 if auto else 0)
    ct = event(c,tok,C["control"](7),0)
    need((slot == 7 and raw.get("cancelled") == b["ids"][:4] and len(b["ids"]) > 4
          and all(type(x) is int for x in raw["cancelled"]))
         or (slot != 7 and "cancelled" not in raw), "cancel trace")
    d,g,m = raw["donor"], raw["guest"], raw["memory"]
    start,ready,done = raw["setup_begin_ns"],raw["setup_end_ns"],raw["done_ns"]
    ints(start,ready,done,d["bytes"],d["begin_ns"],d["end_ns"],d["checked_ns"],
         *(g[k] for k in ("setup_ns","ready_ns","selected_ns","authorized_ns","selection_elapsed_ns",
                          "retired_ns","held_bytes","paused_bytes","child_bytes","mapped_and_reserved_bytes")))
    need(d["prompt"] == SPEC["donor"] and R["digest"](d["digest"]) and
         d["bytes"] == g["held_bytes"] == C["DONOR"], "donor")
    need(origin < start < ready <= d["begin_ns"] < d["end_ns"] < d["checked_ns"]
         <= g["setup_ns"] < g["ready_ns"] <= b["arrival_ns"]
         and c["arrival_ns"] == b["arrival_ns"]+250000000
         and c["arrival_ns"] <= g["selected_ns"] < g["authorized_ns"] < c["first_ns"]
         and g["selection_elapsed_ns"] == g["authorized_ns"]-g["selected_ns"]
         and c["end_ns"] <= g["retired_ns"] <= b["first_ns"]
         and b["end_ns"] <= m["at_ns"] <= done, "timeline")
    verified = access(raw)
    reserve = d["bytes"] + b["tail_bytes"] + SPEC["reserve"]
    need(g["peer_verified"] is True and g["paused_bytes"] == b["tail_bytes"]
         and g["child_bytes"] == c["tail_bytes"] <= SPEC["reserve"]
         and raw["reserved"] == reserve <= SPEC["limit"]
         and g["mapped_and_reserved_bytes"] == 8307916800 + reserve < SPEC["ceiling"], "peer charge")
    ints(*m.values())
    for kind, key in (("footprint","footprint"),("resident","resident"),("active_mlx","mlx")):
        need(0 < m[kind+"_bytes"] <= m["peak_"+key+"_bytes"] < SPEC["ceiling"], "watermark")
    need(m["cache_mlx_bytes"] < SPEC["ceiling"], "cache")
    peaks = [C["G"]["observe"](s,C["G"]["independent"]) for s in samples]
    ts = [round(s["seconds"]*NS) for s in samples]
    need(len(ts) >= 2 and origin > 0 and elapsed_ns <= 120*NS
         and ts[0] <= start-origin and ts[-1] >= done-origin
         and all(0 < y-x <= 1500000000 for x,y in zip([0]+ts,ts+[elapsed_ns]))
         and all(s["rows"]["TOTAL"]["swapped_or_compressed_bytes"] == 0 for s in samples), "coverage")
    return dict(slot=slot, mode=raw["mode"], access_verified=verified, donor_digest=d["digest"],
                setup_ns=ready-start, donor_ns=d["end_ns"]-d["begin_ns"],
                donor_audit_ns=d["checked_ns"]-d["end_ns"], guest_setup_ns=g["ready_ns"]-g["setup_ns"],
                selection_ns=g["selection_elapsed_ns"], agent_ns=bt, chat_ns=ct,
                through_done_ns=done-start, post_service_ns=done-b["end_ns"], process_ns=elapsed_ns,
                donor_bytes=d["bytes"], selected_bytes=b["selected_bytes"], reserved_bytes=reserve,
                mapped_and_reserved_bytes=g["mapped_and_reserved_bytes"], startup_bytes=peaks[0],
                sampled_peak_bytes=max(peaks), footprint_peak_bytes=m["peak_footprint_bytes"],
                resident_peak_bytes=m["peak_resident_bytes"], mlx_peak_bytes=m["peak_mlx_bytes"])


def summary(terminals, build_pin, tok):
    """Caller authenticates the supervisor, build and guards first. Never infer a missing arm."""
    need(R["digest"](build_pin) and len(terminals) == 4, "batch")
    rows, chain, failed = [], [], []
    for slot,(blob,pin,status) in enumerate(terminals):
        if blob is None:
            need(pin is None, "missing pin")
            failed.append(dict(slot=slot, reason="missing terminal", outer=status))
            continue
        need(not failed and type(blob) is bytes and sha256(blob).hexdigest() == pin, "chain")
        r = V["parse"](blob)
        need(type(r["slot"]) is int and r["slot"] == slot and r["build"] == build_pin
             and r["history"] == chain, "order")
        chain.append(pin)
        if r["accepted"] is not True or type(status) is not int or status != 0:
            failed.append(dict(slot=slot, reason=r.get("failure","closure"), outer=status))
            continue
        ints(r["ready_ns"], r["wall_ns"], r["exit"])
        samples = r["samples"]
        need(samples and r["phase"] == "checked" and r["exit"] == 0 and r["contained"] is True
             and r["reaped"] is True and not {"error","cleanup_error","miss_ns","partial_hex",
                                                "failure","empty_snapshots"}.intersection(r)
             and 0 < r["ready_ns"] <= samples[0]["seconds"]*NS+500
             and len(r["supply_pct"]) == len(samples)
             and all(type(v) is int and 32 <= v <= 100 for v in r["supply_pct"])
             and r["load"]["window"]["swaps_unchanged"] is True
             and C["G"]["pair"](r["swap"]) == C["G"]["pair"](r["load"]["swaps"]), "closure")
        elapsed = round(r["elapsed"]*NS)
        need(0 < elapsed <= r["wall_ns"] <= 120*NS, "deadline")
        row = review(slot,r["raw"],tok,samples,r["origin"],elapsed)
        need(row["access_verified"] and (not rows or row["donor_digest"] == rows[0]["donor_digest"]),
             "unproven access or different donor")
        rows.append(row)
    pairs = None
    if not failed:
        pairs = []
        for auto,fresh in ((1,0),(2,3)):
            a,b = rows[auto],rows[fresh]
            delta = {role:{k:a[role][k]-b[role][k] for k in ("visible","stop","complete")}
                     for role in ("agent_ns","chat_ns")}
            delta.update({k:a[k]-b[k] for k in ("through_done_ns","process_ns","sampled_peak_bytes",
                                                   "footprint_peak_bytes","resident_peak_bytes","reserved_bytes")})
            pairs.append(dict(auto=auto,fresh=fresh,auto_minus_fresh=delta))
    return dict(rows=rows, failures=failed, comparisons=pairs, launch=False)
