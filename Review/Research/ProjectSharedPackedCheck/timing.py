"""Relative monotonic clocks. A positive delta is a longer wait or a larger peak."""
ARMS = ("stock", "packed")
ORDER = [(0,"stock"), (0,"packed"), (1,"packed"), (1,"stock"), (2,"stock"),
         (2,"packed"), (3,"stock"), (3,"packed"), (4,"packed"), (4,"stock")]
RULES = dict(
    fresh="Sum request-arrival to first-ID callback for standalone A and B. Require both wins and at least 3% saved.",
    loaded="Sum common arrival to last return for both directions. Require both wins and at least 3% saved.",
    stop="No regression in either sum of times to the last correct stop (fresh A+B, loaded direction totals).",
    ticket="Per direction from intended 250 ms arrival to first visible and stop. Neither may increase.",
    pressure="Every sampled peak below 12 GiB. Loaded packed maximum no larger than loaded stock maximum.",
    clock="Relative monotonic ns. Serial includes the cancelled attempt through retry. Process startup, final audit, revocation and ACK separately.",
    cadence="0.75 s polls through ACK. No misses, no swap-outs, AC only. Max gap 1.5 s. Read timeout 630 s, ACK exit 9 s, elapsed ceiling 640 s.",
    scope="One seen project, both roles. Follow-up hypothesis only. No timing credit or formal tail decision.")


def intervals(events):
    # Called only after the inherited service, natural-stop and transaction checks.
    a = events[0]
    t = a["clock_ns"]
    result = dict(setup_ns=t, service_ns=a["done_ns"]-t, correct_stop_ns=max(e["last_ns"] for e in events)-t,
                  spawn_to_correct_stop_ns=max(e["last_ns"] for e in events),
                  spawn_to_done_ns=a["done_ns"], final_audit_ns=a["final_audit_ns"],
                  turns={e["case"]:dict(ttft_ns=e["first_ns"]-e["arrival_ns"],
                         visible_ns=e["visible_ns"]-e["arrival_ns"], correct_stop_ns=e["last_ns"]-e["arrival_ns"],
                         returned_ns=e["end_ns"]-e["arrival_ns"], queue_ns=e["start_ns"]-e["arrival_ns"],
                         post_stop_ns=e["end_ns"]-e["last_ns"]) for e in events})
    if len(events)==1:
        result.update(ttft_ns=a["first_ns"]-t, visible_ns=a["visible_ns"]-t, spawn_to_first_ns=a["first_ns"])
    else:
        tx = a["contract"]
        chat = result["turns"]["chat_short"]
        result.update(chat_visible_ns=chat["visible_ns"],chat_stop_ns=chat["correct_stop_ns"],
                      pause_layer=len(a["layer_events_ns"]),cancel_ns=tx["end_ns"]-tx["start_ns"],
                      revoke_ns=tx["revoked_ns"]-tx["revoke_ns"])
    return result


def pair(a,b):
    return dict(stock=a, packed=b, delta=b-a)


def compare(runs, complete):
    # Physical indexes stay visible even in pairs run packed first.
    lookup = {(r["case_index"],r["arm"]):r for r in runs}
    pairs = []
    for j in range(5):
        if not all((j,k) in lookup for k in ARMS):
            continue
        s,p = [lookup[j,k] for k in ARMS]
        fields = ("service_ns","correct_stop_ns","spawn_to_done_ns","spawn_to_correct_stop_ns")
        fields += ("ttft_ns","visible_ns","spawn_to_first_ns") if j<3 else ("chat_visible_ns","chat_stop_ns","cancel_ns")
        first,last = sorted((s,p),key=lambda x:x["index"])
        pairs.append(dict(case_index=j,stock_index=s["index"],packed_index=p["index"],
                          gap_ns=last["started_ns"]-first["ended_ns"],
                          sampled_peak_bytes=pair(s["sampled_peak_bytes"],p["sampled_peak_bytes"]),
                          **{k:pair(s["clocks"][k],p["clocks"][k]) for k in fields}))
    out=dict(pairs=pairs,evaluated=False,followup_warranted=False,misses=[],totals={})
    if not complete:
        return out
    if len(pairs)!=5 or [(r["case_index"],r["arm"]) for r in runs]!=ORDER:
        raise ValueError("wrong comparison order")
    misses,totals = out["misses"],out["totals"]
    for group,ids,metric in (("fresh",(0,1),"ttft_ns"),("loaded",(3,4),"service_ns")):
        for key in (metric,"correct_stop_ns"):
            amount = pair(*(sum(pairs[j][key][arm] for j in ids) for arm in ARMS))
            totals[group+"_"+key] = amount
            if key==metric:
                if 100*amount["packed"] > 97*amount["stock"]:
                    misses.append(group+" aggregate below 3%")
                for j in ids:
                    if pairs[j][key]["delta"]>=0:
                        misses.append(f"{group} {j} did not win")
            elif amount["delta"]>0:
                misses.append(group+" correct stops regressed")
    for j in (3,4):
        for key in ("chat_visible_ns","chat_stop_ns"):
            if pairs[j][key]["delta"]>0:
                misses.append(f"loaded {j} {key} regressed")
    peak = pair(*(max(pairs[j]["sampled_peak_bytes"][arm] for j in (3,4)) for arm in ARMS))
    totals["loaded_max_peak_bytes"] = peak
    if peak["delta"]>0:
        misses.append("loaded maximum sampled peak increased")
    out.update(evaluated=True,followup_warranted=not misses)
    return out
