"""Secondary checks for two catalogued reports. The catalog must replay the pinned inputs first."""
from functools import lru_cache
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
SOURCES = {
    "current-row": ("ProjectCurrentRow", "d53c18ab69f26cf42c462f0ea747472f38406b5bc42519dc6fe725f7b8d2ed31"),
    "fit-trial": ("ProjectFitTrial", "a08adc512425fab1eb92d52d6c04a2ce37bfd16a9b2a32bc52de7d932b994d7e"),
}
NO_CREDIT = dict(timing_eligible=False, eligible_for_unseen=False, release_qualified=False)
ROOTS = ("prefill_sha256", "final_sha256")
LIMIT = 12 << 30


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def expect(obj, **expected):
    for key, value in expected.items():
        require(encode(obj[key]) == encode(value), "Mismatch in " + key)


def integer(x, low=1, high=2**63-1):
    return type(x) is int and low <= x <= high


def stamp(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) and x != "0"*64


@lru_cache(maxsize=2)
def source(kind):
    folder, pin = SOURCES[kind]
    path = HERE.parent / folder / "study.py"
    require(path.resolve() == path and sha256(path.read_bytes()).hexdigest() == pin, "Study source changed")
    s = runpy.run_path(str(path))
    if kind == "fit-trial":
        return s, s["A"]["history"]()[0], None
    bank = s["D"]["evidence"]()
    anchor = dict(gold=s["D"]["GOLD"], ids=bank["anchors"]["k32"],
                  state=[bank["earlier"][k]["sha256"] for k in ("prefill", "final")])
    return s, {"original": anchor}, (bank["parents"], s["V"]["historical"](bank))


class Numbers:
    """Only the observed one-token digits and space are decoded for scoring."""
    @staticmethod
    def decode(ids, skip_special_tokens=True):
        return "".join(str(t-15) if 15 <= t <= 24 else " " if t == 220 else "#" for t in ids)


def answer(s, r, gold):
    ids = r["token_ids"]
    require(type(ids) is list and len(ids) == 64 and all(integer(x, 0, 151935) for x in ids), "Predictions")
    end = next((i for i,t in enumerate(ids) if t in (151643, 151645)), 64)
    expect(r, predictions_sha256=s["O"]["stamp"](ids), stop=ids[end] if end < 64 else None, visible_ids=end)
    names = s["O"]["prior"]["NAMES"]
    if all(15 <= t <= 24 or t == 220 for t in ids[:end]):
        expect(r, **s["O"]["grade"](Numbers(), ids, [gold[n] for n in names], [names.index(n) for n in gold]))
    else:
        # Unfamiliar text remains a primary tokenizer observation. Never authorize it as a repair.
        cells = r["slots"]
        require(r["failures"] and set(cells) == set(gold), "Unverified visible alphabet")
        for i, n in enumerate(gold):
            expect(cells[n], slot=i+1)
            require(all(type(cells[n][k]) is bool for k in ("official","raw_slot","anywhere")), "Field flags")
        expect(r, correct_positions=sum(c["official"] for c in cells.values()))
    return end if end < 64 else None


def resources(s, r, stop, fit):
    st = r["state"]
    expect(r, power="AC Power", swapouts=0)
    (s["L"] if fit else s["C"])["idle"](r["before"])
    expect(st, prompt_rows=32704, final_rows=32767, active_bytes=32767*48640, stop_index=stop)
    require(all(stamp(st[k]) for k in ROOTS) and st[ROOTS[0]] != st[ROOTS[1]], "Invalid cache roots")
    a, b, t = (st[k] for k in ("first_callback_ns","last_callback_ns","stop_callback_ns"))
    require(integer(a) and integer(b,a+63,360*10**9) and
            (t is None if stop is None else integer(t,a+stop,b-63+stop)
             and (t == a) == (stop == 0) and (t == b) == (stop == 63)), "Callback bounds")
    peaks = [r["peak_bytes"], r["resident_bytes"], r["phys_footprint_peak_bytes"],
             st["mlx_peak_bytes" if fit else "mlx_prefill_peak_bytes"]]
    require(all(integer(x) for x in peaks) and max(peaks[1:]) <= 48 << 30 and
            integer(r["samples"],2) and integer(r["exit_misses"],0,1), "Process samples")
    codes = []
    if peaks[0] >= LIMIT:
        codes.append("memory" if fit else "sampled_memory")
    if max(peaks[1:]) >= LIMIT:
        codes.append("high_water")
    return codes


def margin(s, ids, d):
    """Cross-check published ranks and BF16 gaps. The outside histogram is only in primary evidence."""
    api = s["R"]
    if not any(t in api["STOPS"] for t in ids[:48]):
        items = d["selected"]
        require([v["id"] for v in items] == list(api["CHOICES"]) and stamp(d["payload_sha256"]),
                "Alternatives")
        entry = {v["id"]:v for v in items}
        for v in items:
            x, rank, tied = api["score"](v["bf16"]), v["rank"], v["tied"]
            expect(v, score=x)
            require(integer(rank) and integer(tied) and rank+tied <= api["VOCAB"]+1
                    and sum(t["score"] == x for t in items) <= tied, "Invalid rank")
            for t in items:
                if t["score"] == x:
                    require((t["rank"], t["tied"]) == (rank,tied), "Inconsistent tie")
                if t["score"] > x:
                    require(rank >= t["rank"] + t["tied"], "Inverted ranks")
        vote = ids[48]
        top = entry[vote]
        runner = api["score"](d["runner_up_bf16"])
        require(top["rank"] == 1 and vote == min(t["id"] for t in items if t["rank"] == 1)
                and max(v["score"] for v in items if v["id"] != vote) <= runner <= top["score"]
                and (top["tied"] > 1) == (runner == top["score"])
                and all(v["score"] == runner for v in items if v["rank"] == 2), "Greedy choice")
    decision = s["bind"](api["decision"], ranks=lambda *_:(entry,d["runner_up_bf16"]))
    require(encode(d) == encode(decision(d, ids, 48, s["V"]["EXPECTED"])), "Decision 48")


def current(s, r, off, anchor, prior, holds):
    st, ids, mode = r["state"], r["token_ids"], r["mode"]
    bf = mode == "bf16"
    margin(s, ids, st["decision"])
    blocks, count, diff = st["blocks"], st["changed_slots"], st["distinct_live_from_affine"]
    require(type(blocks) is int and blocks in (64,128,256) and integer(count,0,1600 if bf else 0)
            and type(diff) is list and len(diff)==2 and all(integer(x,0,40960) for x in diff)
            and stamp(st["prior_sha256"]) and all(st["prior_sha256"] != st[k] for k in ROOTS), "Witness")
    expect(st, prior_rows=32751, checked_slots=0 if mode=="off" else 1600*blocks,
           changed_reads=diff if bf else [0,0], scratch_bytes=4259840)
    faults = []
    def fault(code, failed):
        if failed:
            faults.append(code)
    if not bf:
        fault("archived_ids", ids != anchor["ids"])
        fault("archived_k32_state", [st[k] for k in ROOTS] != anchor["state"])
        # The payload may be identical even if the earlier trajectory drifted.
        if ids == anchor["ids"]:
            fault("archived_logits", encode(st["decision"]) != encode(prior["decision"]))
        else:
            fault("archived_logits", "archived_logits" in r["failures"])
    if mode != "off":
        other = off["state"]
        fault("earlier_id_change", ids[:48] != off["token_ids"][:48])
        fault("prefill", st["prefill_sha256"] != other["prefill_sha256"])
        fault("earlier_rows", blocks != other["blocks"] or st["prior_sha256"] != other["prior_sha256"])
        # Only primary traces retain per-layer input, slot and attention digests.
        for code in ("changed_input_before_effect", "shadow_output", "off_column_effect"):
            if code in r["failures"]:
                require(code != "shadow_output" or not bf, "Shadow scope")
                faults.append(code)
        if bf:
            fault("operand_not_exercised", 0 in diff)
            fault("different_input_same_state", ids[:63] != off["token_ids"][:63] and
                  all(st[k] == other[k] for k in ROOTS))
            fault("effect_without_attention_change", "effect_without_attention_change" in r["failures"])
        elif not faults:
            expect(st, distinct_live_from_affine=other["distinct_live_from_affine"])
    faults.extend(holds)
    if bf and not faults:
        result = r["result"]
        first = result["first_changed_attention"]
        if first is None:
            expect(st, decision=other["decision"], final_sha256=other["final_sha256"],
                   distinct_live_from_affine=other["distinct_live_from_affine"])
            require(ids == off["token_ids"], "Unexplained change")
        else:
            require(integer(first,0,39) and count > 0, "Unwitnessed effect")
        actual = s["V"]["outcome"](off,r,ids,st,prior,first)
        expect(r, result=actual)
        faults.extend(actual["quality_holds"])
    else:
        require("result" not in r, "Spurious recovery")
    expect(r, failures=faults)
    require("phase" not in r, "Unexpected phase")


def fit_comparison(s, r, off):
    cmp = r["comparison"]
    same_input = r["token_ids"][:63] == off["token_ids"][:63]
    roles = s["R"]["kv"]["ROLES"]
    holds = []
    for phase in ("prefill","final"):
        part = cmp[phase]
        n, layers, zero = (part[k] for k in ("different_planes","layers","layer_zero"))
        others = len(layers) - int(0 in layers)
        changed = r["state"][phase+"_sha256"] != off["state"][phase+"_sha256"]
        require(integer(n,0,240) and (n > 0) == changed and layers == sorted(set(layers))
                and all(integer(i,0,39) for i in layers) and bool(zero) == (0 in layers)
                and [k for k in roles if k in zero] == zero and others <= n-len(zero) <= 6*others,
                "Plane differences")
        if r["mode"] == "shadow":
            if changed and not holds:
                holds.append("shadow_active_drift")
        elif not changed:
            holds.append("unchanged_"+phase)
        elif (phase=="prefill" or same_input) and set(zero)-{"KS","KB"}:
            holds.append("layer_zero_"+phase)
    expect(cmp, same_64_ids=r["token_ids"]==off["token_ids"], same_63_consumed=same_input, state_holds=holds)
    return holds


def fit_row(s, r, off, anchor, order, stop, issues):
    a, c = s["A"], s["C"]
    ids, name, mode, st = (r[k] for k in ("token_ids","name","mode","state"))
    fields = ("outcomes proposals selected checked_prefill checked_decode changed_history changed_decode "
              "guards metal_high witness_bytes mlx_peak_bytes order").split()
    marker = {k:st[k] for k in fields}
    # The report omits the source dispatch vectors. Check the surviving receipt fields.
    a["marker"](dict(marker, mode=mode, prompt_sha256=anchor["prompt"], steps=[17]*40, end=[32704]*40),
                name,mode,order)
    diff = [i for i,x in enumerate(ids) if x != anchor["ids"][i]]
    first = diff[0] if diff else None
    prior = anchor["grade"]["visible_ids"]
    expect(st, first_difference=first, differences_vs_anchor=diff, prior_ids_sha256=s["O"]["stamp"](anchor["ids"]),
           stop_id=r["stop"], predictions_sha256=r["predictions_sha256"])
    expect(r, prior_stop_index=prior, first_difference_through_stop=(
        first if first is not None and first <= min(prior,r["visible_ids"]) else None))
    ticks = r["callback_ns"]
    require(type(ticks) is list and len(ticks)==64 and all(integer(t,1,360*10**9) for t in ticks)
            and all(i < j for i,j in zip(ticks,ticks[1:])) and integer(r["max_gap_ns"],1,1500000000)
            and type(r["elapsed_s"]) in (int,float) and r["elapsed_s"] <= s["g"]["TTL"]
            and type(r["ttft_s"]) in (int,float)
            and abs(ticks[0]-1e9*r["ttft_s"])<1 and ticks[-1] <= 1e9*r["elapsed_s"], "Trial clocks")
    expect(st, first_callback_ns=ticks[0], last_callback_ns=ticks[-1],
           stop_callback_ns=None if stop is None else ticks[stop])
    expect(r, forced_completion_s=ticks[-1]/1e9)
    if mode != "fit":
        if diff:
            issues.append("control_id_drift")
        if anchor["state"] and anchor["state"] != [st[k] for k in ROOTS]:
            issues.append("historical_state_drift")
    if mode != "off":
        issues.extend(fit_comparison(s,r,off))
    else:
        require("comparison" not in r, "No prior off state")
    if mode == "fit":
        expect(r, quality=a["quality"](name,r,anchor,ids))
    else:
        require("quality" not in r, "Control credit")

    reason = None
    if issues:
        phase = "resource_hold" if issues[0] in ("memory","high_water") else "implementation_failure"
        reason = "prior replay failed"
    else:
        text = r["first_text_s"]
        if type(text) not in (int,float) or not r["ttft_s"] <= text <= r["forced_completion_s"]:
            reason = "clocks"
        else:
            require(not 15 <= ids[0] <= 24 or text <= ticks[1]/1e9, "First visible digit")
            try:
                answer_score = c["score"](ids, anchor["gold"])
            except ValueError as exc:
                require(str(exc) in a["NEGATIVES"], "Unknown scorer failure")
                reason = str(exc)
            else:
                require(encode(answer_score) == encode(a["original"](r)), "Grade disagreement")
                if mode == "fit":
                    cut = {"sham":42, "original":48}.get(name)
                    if any(group["lost"] for group in r["quality"]["changes"].values()):
                        reason = "lost field"
                    elif not (r["exact"] and r["format_ok"] and stop==55 and r["stop"]==anchor["grade"]["stop_id"]):
                        reason = "not exactly eight with the original stop"
                    elif cut is None and first is not None and first < 56:
                        reason = "retention"
                    elif cut is not None and first != cut:
                        reason = "wrong first repair"
        if reason:
            scored = mode=="fit" and reason in a["NEGATIVES"]
            issues.append(a["NEGATIVES"][reason] if scored else "criterion_mismatch")
            phase = "scored_negative" if scored else "implementation_failure"
    expect(r, failures=issues)
    if issues:
        expect(r, phase=phase)
    else:
        require("phase" not in r, "Failure phase on passed row")
    return reason


def fit_header(s, doc):
    p = doc["operand"]
    require(all(stamp(p[k]) for k in ("pin","evidence","binary"))
            and p["prefill_order"] in s["C"]["F"]["PATHS"][1:], "Operand identity")
    expect(p, stage=s["P"]["STAGE"], verified_synthetic_operands=True, model_executed=False,
           timing_eligible=False, release_qualified=False, modes=list(s["MODES"]), groups_per_mode=64,
           accepted_groups=31, changed_shadow_coefficients=0, changed_nibbles=0,
           compared_native_key_words=12288, compared_mlx_key_words=6144)
    expect(doc, stage=s["STAGE"], parent_pin=s["E"]["PIN"], parent_evidence=s["E"]["EVIDENCE"],
           k32_pin=s["O"]["OLD"], k32_evidence=s["O"]["EVIDENCE"], documents_planned=2,
           questions_planned=4, supplied_history=False, clock="instrumented runTurn callbacks, ns, 64-ID audit")


def terminal(s, r, fit):
    codes = s["CODES"] if fit else s["C"]["CODES"]
    allowed = {"index","arm","mode","name","failures"}
    if "phase" in r:
        phase = r["phase"]
        require(set(r)==allowed|{"phase"} and phase in ("collect","identity","verify")
                and len(r["failures"])==1 and r["failures"][0] in {phase,*codes.values()}, "Failure receipt")
    else:
        require(set(r)==allowed and r["failures"]==["interrupted"], "Incomplete attempt")


def validate(kind, doc, pin, evidence, stopped):
    """Require one completed study or a terminal first failure on its own pinned prefix."""
    try:
        require(kind in SOURCES and stamp(pin) and stamp(evidence) and pin != evidence and
                type(stopped) is bool and type(doc) is dict, "Study identity")
        encode(doc)
        s, anchors, current_parent = source(kind)
        fit = kind == "fit-trial"
        rows, jobs = doc["cases"], s["SCHEDULE"]
        require(type(rows) is list and 1 <= len(rows) <= len(jobs) and
                (stopped or len(rows) == len(jobs)), "Unsealed prefix")
        pending = list(range(len(rows),len(jobs)))
        expect(doc, plan_sha256=pin, evidence_sha256=evidence, complete=not stopped, pending=pending,
               original_gate_unchanged=True, assisted=False, **NO_CREDIT)
        if fit:
            fit_header(s,doc)
        else:
            expect(doc, parents=current_parent[0], documents=1, questions=1)
        failures, verified, missed = [], [], None
        for i,r in enumerate(rows):
            name,mode = jobs[i]
            base = dict(index=i,name=name,mode=mode)
            expect(r, arm="k32", **base)
            bad = stopped and i == len(rows)-1
            require(type(r["failures"]) is list and bool(r["failures"]) == bad, "Failure boundary")
            if "token_ids" not in r:
                terminal(s,r,fit)
                reason = "prior replay failed"
            else:
                anchor = anchors[name]
                end = answer(s,r,anchor["gold"])
                holds = resources(s,r,end,fit)
                off = rows[i-i%3]
                if fit:
                    reason = fit_row(s,r,off,anchor,doc["operand"]["prefill_order"],end,holds)
                else:
                    current(s,r,off,anchor,current_parent[1],holds)
            if fit:
                if bad:
                    failures.append(dict(**base,codes=r["failures"],phase=r.get("phase","interrupted")))
                    missed = dict(**base,reason=reason)
                else:
                    verified.append(dict(**base,fields=r["correct_positions"],exact_stop=r["exact"]
                                         and r["stop"] is not None,stop_index=r["visible_ids"]))
            elif bad:
                failures.append(dict(index=i,codes=r["failures"]))
        expect(doc,failures=failures)
        if fit:
            fail = failures[0] if failures else None
            status = ("complete" if not fail else "scored_negative" if fail["phase"]=="scored_negative"
                      else "resource_hold" if set(fail["codes"]) & s["RESOURCE"] else "implementation_failure")
            groups = []
            for i in range(0,len(rows),3):
                batch = rows[i:i+3]
                groups.append(dict(name=batch[0]["name"], indices=list(range(i,i+len(batch))),
                    accepted=len(batch)==3 and not batch[-1]["failures"], quality=batch[-1].get("quality"),
                    controls_match=len(batch)>=2 and not any(r["failures"] for r in batch[:2])))
            gate = dict(status="failed" if fail else "complete", verified=verified, first_failure=missed,
                        pending=pending, **NO_CREDIT)
            expect(doc, first_failure=fail, verdict=status, triplets=groups, strict_gate=gate)
        else:
            scored = "result" in rows[-1]
            status = "recovery" if not stopped else "scored_negative" if scored else "invalid"
            expect(doc,status=status,scored=scored)
        return dict(status=status, attempted=len(rows), planned=len(jobs), skipped=len(pending))
    except (IndexError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed recovery panel") from exc


STATUS = {"complete":"All four questions passed", "recovery":"Recovered the original logbook answer",
          "scored_negative":"Scored answer failed the recovery rule", "resource_hold":"Resource limit reached",
          "implementation_failure":"Verification failed", "invalid":"Invalid comparison"}
LABELS = {"original":"Original logbook", "sham":"Cedar and Oak swapped",
          "exchange":"Cedar and Elm swapped", "dictionary":"Dictionary"}
REASONS = {"archived_ids":"Archived IDs changed", "incomplete_answer":"Incomplete answer or changed stop",
           "no_space":"Missing space", "not_exact_through_stop":"Mismatch through stop",
           "no_positional_gain":"No field gain", "unchanged_attention":"Attention unchanged",
           "interrupted":"Interrupted", "wrong_first_repair":"Wrong first change",
           "control_id_drift":"Changed control IDs", "supplemental_retention_hold":"Missing prior code"}


def score_text(row):
    if row is None:
        return "Skipped"
    if "token_ids" not in row:
        return "No score"
    stopped = row["stop"] is not None
    ending = "stop " + str(row["visible_ids"]) if stopped else "cap reached"
    exact = " · exact" if row["exact"] and stopped else ""
    if row["failures"] and any(t!=220 and not 15<=t<=24 for t in row["token_ids"][:row["visible_ids"]]):
        exact = " · original grader"
    return f'{row["correct_positions"]}/8 · {ending}{exact}'


def finding(r):
    if r["failures"]:
        return ", ".join(REASONS.get(x,x.replace("_"," ").capitalize()) for x in r["failures"])
    return "Passed"


def view(kind, name, doc, link, table):
    """Render after catalog validation. Only trusted callbacks return markup."""
    require(type(name) is str and re.fullmatch("[a-z0-9][a-z0-9-]{0,62}",name), "Unsafe evidence name")
    info = validate(kind, doc, doc["plan_sha256"], doc["evidence_sha256"], not doc["complete"])
    rows = doc["cases"]
    total = f'{info["attempted"]} of {info["planned"]} attempted · {info["skipped"]} skipped'
    body = []
    if kind == "fit-trial":
        title = "Fitted key coefficients"
        head = ["Question","Off","Shadow","Fitted","Check"]
        caption = "Two documents and four questions. A gain must retain every prior field and the required answer prefix."
        for i in range(0,12,3):
            batch = rows[i:i+3]
            data = [score_text(r) for r in batch+[None]*(3-len(batch))]
            detail = finding(batch[-1]) if batch else "Skipped"
            if len(batch)==3:
                changes = batch[-1].get("quality",{}).get("changes",{}).get("fields",{})
                for group in ("gained","lost"):
                    if changes.get(group):
                        detail += " · "+group+" "+", ".join(changes[group])
            body.append([LABELS[source(kind)[0]["SCHEDULE"][i][0]],*data,detail])
    else:
        title = "BF16 for the current row"
        head = ["Original logbook","Fields and stop","Space minus best stop","Check"]
        caption = "Only the current row changes at prediction 48. A positive raw score gap favors a space over stopping."
        for i,mode in enumerate(("Off","Shadow","BF16")):
            row = rows[i] if i<len(rows) else None
            if row is None:
                body.append([mode,"Skipped","—","Skipped"])
                continue
            d = row.get("state",{}).get("decision",{})
            gap = format(d["space_minus_best_stop"]["raw"],"+.6g") if d.get("eligible") else "—"
            detail = finding(row)
            if row.get("result",{}).get("unchanged_stop_falsifies_local_sufficiency"):
                detail = "Attention changed. The same stop remained. " + detail
            if i<2 and not row["failures"]:
                detail = "Matched control"
            body.append([mode,score_text(row),gap,detail])
    safe = [[escape(cell) for cell in row] for row in body]
    return (f'<h3>{title}</h3><p><strong>{STATUS[info["status"]]}</strong> · {total}</p>'
            + table(head,safe,caption)
            + '<p>Stop indices start at zero. Only answers before the first stop count. '
              'All 64 predictions count for control identity. These seen cases grant no release or timing credit. '
            + link(name,"View the replay") + '</p>')
