"""Offline value-route attribution. No launcher, external input paths or score overrides."""
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PUBLIC = ROOT / "Review/docs/prefill"
PINS = {
    "digit-01": "bfec8b873a963b3f7459c0f5ee068b81fbf4c7f41c85350bfcdf2d596fd7bfea",
    "choice-01": "81c781c13d61c96bbfbef221cc101d14ccc3cd4a716855fc749d956420a4dcc3",
    "order-01": "435204c687c9fe3b87193452433836ea941a341de5072dbee9ba53e831eedd04",
    "k32-02": "dc6b05ce96b42ef14dead9a7ea8bcf234dc64442cfb2c2860052a71713058f6b",
    "groups-comparison": "33b6047a9efb96d4a1f2225f56a019363f799b53070821c28c13e8ad425fbf2e",
    "lh-01": "8d5b8b24cc069312eb7d6b3e05864c546df85df9466dc82d00f85928ee0e9eda",
    "hsk-01": "4cb5ff2ea9233e8a046a54c135da5d5b5b90d6ce172010d924560813507c6806",
    "hsv-01": "09cdf8b1a576d12ca82f1d23fc669d2d35db02412e1018d1a0267606763c343e",
}
N, PITCH, CAP, LIMIT = 32704, 33792, 2560 << 20, 12 << 30
CELLS = ((64, 64), (32, 32), (32, 64), (64, 32))
STOPS = (151643, 151645)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def same(a, b):
    def encode(v):
        return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return encode(a) == encode(b)


def valid_digest(h):
    return type(h) is str and h != "0"*64 and re.fullmatch("[0-9a-f]{64}", h)


def digest_ids(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def published(name):
    cycle = "project-cycle" if name == "groups-comparison" else "project-cycle2"
    path = PUBLIC / cycle / "evidence" / name / "verified.json"
    require(path.resolve(strict=True) == path and path.is_file(), "report path")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == PINS[name], "report digest")
    return json.loads(raw)


def row_bytes(width):
    require(type(width) is int and width in (32, 64), "V width")
    return (640 + 512 + 4096 // width) * 40


def budget(d):
    row = row_bytes(d)
    # Priced at the larger value plane and packed update widths in every arm.
    parts = dict(prompt=PITCH*row, tail=512*row, future_reserve=2560*row,
                 layer_workspace=PITCH*(8*2048 + 2*1280), temporary_value=PITCH*640,
                 guards=2*(240+240+3)*16384, observer=311296, counters=1 << 20)
    require(all(v % 16384 == 0 for v in parts.values()), "page rounding")
    return dict(parts=parts, required=sum(parts.values()), slack=CAP-sum(parts.values()))


def shape(p, d):
    """Logical KV head-row visits. Physical memory traffic is unobserved."""
    row_bytes(p)
    row_bytes(d)
    # 39 multirow attention layers. Layer 39 still writes prompt state.
    return dict(multirow_appends=16*40, first_spans=39,
                earlier_chunks=[p, 39*15, 39*sum(range(16))*2044*8],
                singleton=[p, 40, 40*(N-1)*8], singleton_rows=40,
                singleton_position=N-1, first_native_position=N,
                native_prompt=[d, 40*63, 40*63*N*8],
                native_prior=[d, 40*62, 40*sum(range(63))*8],
                native_current=[d, 40*63, 40*63*8],
                native_appends=40*63, decision_43_position=N+42, final_rows=N+63)


def stop(ids):
    return next((i for i,v in enumerate(ids) if v in STOPS), len(ids))


def roots(case):
    s = case["state"]
    require((s["prompt_rows"], s["final_rows"]) == (N, N+63), "cursor")
    return s["prefill_sha256"], s["final_sha256"]


def checked_controls(bank):
    digit, choice, order = (bank[k] for k in ("digit-01", "choice-01", "order-01"))
    def links(x, parent, key="parent"):
        require((x[key+"_pin"], x[key+"_evidence"]) ==
                (parent["plan_sha256"], parent["evidence_sha256"]), "upstream link")
    links(choice, order)
    links(order, bank["k32-02"])
    require(all(v["complete"] and not v["failures"] for v in (digit,choice,order))
            and not digit["assisted"] and not choice["assisted"], "control eligibility")
    for name, binding in digit["parents"].items():
        require((binding["plan"],binding["evidence"]) ==
                (bank[name]["plan_sha256"],bank[name]["evidence_sha256"]), "digit parent")
    require(set(digit["parents"]) == {"k32-02","groups-comparison","choice-01"},
            "missing parent")
    require([r["name"] for r in bank["groups-comparison"]["pairs"] if r["strict_loss"]]
            == ["baseline","agent_b"], "missing G32 regressions")
    anchors = {}
    for w, arm, name, misses, nstop in ((64,"k32","k32-02",["Elm"],48),
                                        (32,"g32","groups-comparison",["Birch"],55)):
        off, on = [r for r in digit["cases"] if r["arm"] == arm]
        pair, = [r for r in bank[name]["pairs"] if r["name"] == "archive_logbook"]
        old = pair["candidate"]
        require(on["mode"] == "on" and off["mode"] == "off" and on["off_index"] == off["index"]
                and on["matched_planes_per_snapshot"] == 240 and roots(off) == roots(on)
                and off["token_ids"] == on["token_ids"], "observer disagreement")
        require(pair["control"]["predictions_sha256"] == order["cases"][0]["predictions_sha256"]
                and old["predictions_sha256"] == digest_ids(on["token_ids"])
                and old["correct_positions"] == 7 and old["exact"] is False
                and old["visible_ids"] == nstop and old["stop_id"] == 151645, "historical answer")
        for r in (off,on):
            ids = r["token_ids"]
            require(len(ids) == 64 and digest_ids(ids) == r["predictions_sha256"]
                    and stop(ids) == nstop == r["visible_ids"] and ids[nstop] == 151645
                    and r["correct_positions"] == 7 and r["exact"] is False
                    and r["state"]["active_bytes"] == row_bytes(w)*(N+63)
                    and [s for s,v in r["slots"].items() if not v["official"]] == misses
                    and r["earlier_active_match"] is (True if w == 64 else None), "control drift")
        anchors[w] = on
    a,b = anchors[64],anchors[32]
    require(order["cases"][1]["name"] == "original" and order["cases"][1]["arm"] == "k32"
            and order["cases"][1]["predictions_sha256"] == a["predictions_sha256"],
            "order anchor")
    require(a["token_ids"][:43] == b["token_ids"][:43]
            and a["token_ids"][43] != b["token_ids"][43]
            and digest_ids(a["token_ids"][:43]) == digit["contrast"]["common_prefix_sha256"],
            "free prefix")
    for c in choice["cases"][2:4]:
        require(c["name"] == "original" and c["arm"] == "k32" and roots(c) == roots(a)
                and c["token_ids"] == a["token_ids"] and valid_digest(c["state"]["prompt_sha256"])
                and c["state"]["prompt_sha256"] == choice["cases"][2]["state"]["prompt_sha256"],
                "choice state")
    expected = [(64,5.25),(32,-4.)]
    for w,m in expected:
        x = anchors[w]["decision"]
        require(x["index"] == 43 and x["emitted"] == anchors[w]["token_ids"][43]
                and x["birch"]["score"] - x["cedar"]["score"] == m == x["birch_minus_cedar"]["raw"]
                and sorted([x["birch"]["rank"], x["cedar"]["rank"]]) == [1,2]
                and x["birch"]["tied"] == x["cedar"]["tied"] == 1, "decision 43")
    q = choice["cases"][3]["decisions"][-1]
    require(q["index"] == 48 and q["first_error_here"] and q["prefix"] == "correct"
            and q["space_minus_best_stop"]["raw"] == -3.375, "decision 48")

    # This is a different document. Its control justifies testing traversal
    # parity. It supplies no state anchor for either new logbook diagonal.
    lh = bank["lh-01"]
    links(lh, order)
    base = lh["cases"][0]
    for name, mode, count in (("lh-01","bf16",6),("hsk-01","key",6),("hsv-01","value",8)):
        x = bank[name]
        if name != "lh-01":
            links(x,lh)
        links(x,bank["k32-02"],"k32")
        ref, rounded, change = x["cases"]
        require([r["mode"] for r in x["cases"]] == ["reference","rounded",mode]
                and all(r["name"] == "held_out_dictionary" and not r["failures"]
                        for r in (ref,rounded))
                and all(r["token_ids"] == base["token_ids"] and roots(r) == roots(base)
                        and len(r["token_ids"]) == 64 and digest_ids(r["token_ids"])==r["predictions_sha256"]
                        and r["exact"] and r["correct_positions"] == 8
                        and stop(r["token_ids"]) == 55 for r in (ref,rounded)), "rounded diagonal")
        state = rounded["state"]
        require([state[k] for k in ("layer_appends","historical_attention_calls",
                    "historical_words_per_operand","changed_key_words","changed_value_words")]
                == [640,585,shape(64,64)["earlier_chunks"][2]*128,0,0]
                and state["ledger"]["required_bytes"] == 2403991552, "rounded geometry")
        require(all(s != t for s,t in zip(roots(base),roots(change)))
                and len(change["token_ids"])==64 and stop(change["token_ids"])==55
                and digest_ids(change["token_ids"])==change["predictions_sha256"]
                and change["correct_positions"] == count and change["exact"] is (count == 8)
                and (change["token_ids"] == base["token_ids"]) is (count == 8),
                "dictionary outcome")
    return anchors


def baseline():
    bank = {k:published(k) for k in PINS}
    anchors = checked_controls(bank)
    return bank, anchors


def public():
    bank, anchors = baseline()
    orders = [dict(order=c["name"],profile=c["arm"],fields=c["correct_positions"],
                   stop=c["visible_ids"] if c["stop"] is not None else None,strict=c["exact"])
              for c in bank["order-01"]["cases"]]
    return dict(controls=orders, original_common_ids=43, decision_index=43,
                observed_digit_margins={str(w):r["decision"]["birch_minus_cedar"]["raw"]
                                        for w,r in anchors.items()},
                v32=dict(fields=7,strict=False,stop=55,diagnostic_only=True,
                         prior_strict_losses=["baseline","agent_b"],pre_digit_state_anchor=False),
                v64_space_minus_stop_at_48=-3.375, common_history_at_48=False,
                prior_dictionary=dict(reference=8,rounded=8,joint=6,key=6,value=8,
                                value_state_changed=True,rounded_control_documents=1),
                prompt_only_effect=None,decoder_only_effect=None,
                possible_digit_patterns=["prompt","decoder","both_singles","requires_joint"],
                modeled_bytes={str(d):budget(d) for d in (64,32)},
                crossed_runs_observed=0, device_authorized=False, release_qualified=False)


if __name__ == "__main__":
    print(json.dumps(public(), sort_keys=True, indent=2))
