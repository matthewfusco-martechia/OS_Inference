"""Locate the necessary overlap in the published controls only. No new measurements."""
from pathlib import Path
import json
import runpy


S = runpy.run_path(str(Path(__file__).resolve().with_name("stage.py")))
require = S["require"]


def span(values):
    v = sorted(values)
    require(len(v) == 100 and type(v[0]) is int and v[0] >= 0, "whole warm panel")
    return {"min": v[0], "rank_95": v[94], "max": v[-1]}


def cohort(rows, items):
    require(len(rows) == len(items) == 200, "missing pair")
    by_mode = {"alone": [], "decode": []}
    spans = []
    per_trigger = {8: [], 16: []}
    for i, (row, item) in enumerate(zip(rows, items, strict=True)):
        e, = item["events"]
        c = e["chat"]
        begin, callback, visible = c["begin_ns"], c["first_callback_ns"], c["visible_ns"]
        require(item["index"] == i and row["mode"] == e["mode"] and
                begin <= callback <= visible <= c["token_times_ns"][1] and
                visible - begin == row["submit_ns"] - row["queue_ns"], "service clocks")
        by_mode[e["mode"]].append((callback - begin, visible - callback, visible - begin))
        if e["mode"] == "alone":
            continue
        a, k = e["agent_a"], e["value"]
        call, signal = a["callback_times_ns"][k-1], e["signal_ns"]
        submit, received, reply = e["submit_ns"], e["received_ns"], e["reply_ns"]
        requested = a["requested_ns"]
        require(call <= signal <= submit <= received <= reply <
                a["token_times_ns"][k] <= requested <= a["drained_ns"] <= begin and
                a["requested_ordinal"] == a["drained_ordinal"] == k+1 and
                e["trigger"] == "token" and e["due_ns"] is None and
                visible - signal == row["intended_ns"], "sender order")
        spans.append((submit-signal, received-signal, reply-signal, reply-submit,
                      a["token_times_ns"][k]-reply))
        per_trigger[k].append(reply-signal)
    require(all(len(v) == 50 for v in per_trigger.values()), "trigger balance")
    names = ("signal_to_submit", "signal_to_receipt", "signal_to_reply", "submit_to_reply",
             "reply_to_next_token")
    return dict(sender_ns={key: span([x[i] for x in spans]) for i, key in enumerate(names)},
                trigger_reply_ranges_ns={str(k): [min(v), max(v)] for k, v in per_trigger.items()},
                chat_ns={mode: {key: span([x[i] for x in group])
                                for i, key in enumerate(("begin_to_callback", "callback_to_visible",
                                                        "begin_to_visible"))}
                         for mode, group in by_mode.items()})


def review():
    service = S["pinned"]("Research/ServiceBudget/audit.py",
                          "5f5a3ee8cd623d50f121ef75a18d8379440ea8345026b72069868ed0e9a8b4f1")
    poll = S["pinned"]("Research/PollingWindow/audit.py",
                       "b4d6f885ac90cc83f0d75e655708ee81f58692cd7eefcbf7de7a8e3c6d5d43f9")
    rejection = poll["analyze"](service["EVIDENCE"] / "p-poll-8192-01")
    prior = service["audit"]()
    pins, report, items = service["warm"]()
    require(not prior["historical_target_met"] and not prior["veto_advanced"] and
            not rejection["advance"] and prior["a_wrong_loaded"] == 108 and
            all(x["observed_over"] == 100 for x in prior["sensitivity_only"].values()),
            "unexpected historical result")
    return dict(schema=1, native_input=S["PARENT"], native_output=S["inventory"](S["render"]()),
                warm=pins, veto=[prior["veto_plan"],prior["veto_stamp"]],
                poll=rejection["source"], poll_completion_over_ns=rejection["progress_over_gate_ns"],
                poll_peaks_bytes=rejection["peak_change_bytes"],
                veto_peak_changes_bytes={k:v["peak_delta_bytes"] for k,v in prior["recheck_minus_old"].items()},
                clocks=prior["sensitivity_only"], wrong_loaded_a=prior["a_wrong_loaded"],
                evidence=cohort(report["runs"], items),
                measured_release_window=False, authorized=False, target_met=False)


if __name__ == "__main__":
    print(json.dumps(review(), sort_keys=True, indent=2, allow_nan=False))
