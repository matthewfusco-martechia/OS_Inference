"""Offline, narrow adapter to the original sender verifier. No launch APIs."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
STAGE = runpy.run_path(str(HERE / "stage.py"))
need = STAGE["require"]
PREVIOUS = STAGE["pinned"]("Research/ChatTailControl/policy.py",
                           "cc3c9468857bc2c248cbd8a47b1eae3345e40f3831f97446fc143c4181a67614")
VISIBLE, WARM = PREVIOUS["VISIBLE"], PREVIOUS["Warm"]
ARMS = ("before", "after")
PEAKS = PREVIOUS["PEAKS"]
LOCAL = ("stage.py", "Retire.mm.in", "Retire.swift.in", "policy.py", "audit.py")


def stamp(x):
    return type(x) is int and 0 < x < (1 << 63)


def trace(event, arm, decoders, records):
    """Checks the extra fields only, AFTER unmodified ACK, Warm and first-digit checks."""
    need(arm in ARMS, "arm")
    if event["mode"] == "alone":
        need(records == decoders == [], "idle had a completion hook")
        return dict(overlap=False)
    need(event["mode"] == "decode" and event["trigger"] == "token" and event["due_ns"] is None and
         [d["slot"] for d in decoders] == [0, 1] and len(records) == 2 and records[1] == [] and
         decoders[0]["depth"] == 1 and decoders[0]["accepting"] is True, "wrong scope")
    a, chat, k = event["agent_a"], event["chat"], event["value"]
    vals = [event[key] for key in ("signal_ns", "submit_ns", "received_ns", "reply_ns")]
    need(all(map(stamp, vals)) and vals == sorted(vals) and type(k) is int and k in (8,16),
         "sender clocks")
    signal, submit, received, reply = vals
    calls, tokens, requested = a["callback_times_ns"], a["token_times_ns"], a["requested_ordinal"]
    limit = len(tokens)
    through = limit if requested is None else requested
    init = decoders[0]["initial"]
    need(type(through) is int and k <= through <= limit and
         (requested is None or requested == a["drained_ordinal"] < limit) and
         (requested is None or event["route"] == "agent_a" and
          event["disposition"] == "served" and stamp(a["native_resume_ns"])) and
         len(calls) == limit == len(a["ids"]) and type(records[0]) is list and
         len(records[0]) == through-1 == init["submitted"] == init["waited"] and
         init["max_inflight"] == 1, "retirement count")
    last = calls[0]
    credited = False
    for ordinal, mark in enumerate(records[0], 2):
        keys = {"ordinal", "ready_ns", "drop_ns", "dropped_ns"}
        # A natural stop ends the segment without another inbox hint.
        if ordinal < limit:
            keys.add("hint_ns")
        need(type(mark) is dict and set(mark) == keys and all(map(stamp, mark.values())) and
             mark["ordinal"] == ordinal, "bad mark")
        begin, stop = mark["drop_ns"], mark["dropped_ns"]
        ready, delivery, callback = mark["ready_ns"], tokens[ordinal-1], calls[ordinal-1]
        order = [last, ready] + ([begin, stop, delivery, callback] if arm == "before" else
                                 [delivery, callback, begin, stop])
        if ordinal < limit:
            order.append(mark["hint_ns"])
        need(order == sorted(order) and last < ready, "callback moved across retirement")
        last = order[-1]
        if requested == ordinal:
            need(last <= a["requested_ns"] <= a["drained_ns"] <= chat["begin_ns"] <=
                 chat["visible_ns"] <= chat["return_ns"] <= a["native_resume_ns"] <= tokens[ordinal],
                 "release after detection or native resume before child")
        elif ordinal < limit:
            need(reply >= last, "missed an already returned queued ticket")
        if ordinal == k:
            need(callback <= signal <= mark["hint_ns"] and
                 (arm == "before" or signal <= begin), "changed signal")
            ready_to_visible = chat["visible_ns"] - ready
            span = stop-begin
            # LiveInbox timestamps received before assigning waiting under its mutex.
            # A completed submit inside the drop is stronger than an overlapping receipt.
            credited = (arm == "after" and requested == k and
                        begin < submit <= received <= reply < stop)
    need(last <= a["native_end_ns"], "out-of-call retirement")
    return dict(overlap=credited, detection=requested,
                ready_to_visible_ns=ready_to_visible, trigger_release_duration_ns=span,
                signal_to_reply_ns=reply-signal)


class ReleaseOrder:
    name = "completed-release"
    source = STAGE["STAGED"]
    revision = STAGE["PARENT"]
    repo = "unavailable-without-independent-staging"
    profiles = ("screen",)
    marker = b"PROJECT_COMPLETED_RELEASE "
    purpose = "Completed command reference release order only. G64 A remains wrong. No p95."

    @staticmethod
    def files():
        STAGE["render"]()
        return dict(warm=WARM.files(), prior_policy="cc3c9468857bc2c248cbd8a47b1eae3345e40f3831f97446fc143c4181a67614",
                    local={f:sha256((HERE/f).read_bytes()).hexdigest() for f in LOCAL})

    @staticmethod
    def schedule(n, profile):
        need(n == 32704 and profile == "screen", "only 32K functional screen")
        jobs, arms = [], []
        for block, trigger in enumerate((8,16,16,8)):
            modes = [("alone", 0), ("decode", trigger)]
            for mode, k in (modes[::-1] if block % 2 else modes):
                for arm in (ARMS if block < 2 else ARMS[::-1]):
                    jobs.append(["interactive", f"drop-32704-{len(jobs):02}", mode, str(k)])
                    arms.append(arm)
        return jobs, arms

    @staticmethod
    def options(arm):
        need(arm in ARMS, "arm")
        return dict(WARM.options("one"), OS_COMPLETED_RELEASE=arm)

    @staticmethod
    def verify(ctx, p, event, marker, command, arm, ack):
        jobs,arms = ReleaseOrder.schedule(p["n"],p["profile"])
        need(p["study"] == ReleaseOrder.name and p["sources"] == ReleaseOrder.source and
             p["revision"] == ReleaseOrder.revision and p["commands"] == jobs and p["arms"] == arms and
             command in jobs and arms[jobs.index(command)] == arm, "unregistered arm or previous plan")
        data = deepcopy(marker)
        need(arm in ARMS and data.pop("release_order") == arm and
             p["n"] == event["n"] == 32704 and
             sha256(VISIBLE["canonical"](p["controls"])).hexdigest() == VISIBLE["CONTROLS"][32704],
             "unmatched controls or arm")
        records = [d.pop("releases") for d in data["decoders"]]
        result = WARM.verify(ctx,p,event,data,command,"one",ack)
        for i, name in enumerate(VISIBLE["SLOTS"]):
            if event[name] is not None:
                VISIBLE["first_digit"](event[name],i,p["controls"][i],False)
        VISIBLE["chat_clocks"](event["chat"],event,result,False)
        expected = {"chat":True}
        if event["mode"] == "decode":
            expected.update(agent_a=False,agent_b=True)
        need(result["task_exact"] == expected, "quality classification differs")
        a, b = event["agent_a"], event["agent_b"]
        return dict(result, **trace(event,arm,data["decoders"],records),
                    agent_a_ns=a["return_ns"]-a["enqueued_ns"] if a else None,
                    agent_b_ns=b["return_ns"]-b["begin_ns"] if b else None)

    @staticmethod
    def outcome(rows,p):
        jobs, arms = ReleaseOrder.schedule(p["n"],p["profile"])
        size = len(rows)
        need(0 < size <= 16 and p["commands"] == jobs and p["arms"] == arms and
             [r["command"] for r in rows] == jobs[:size] and [r["arm"] for r in rows] == arms[:size] and
             all((r["mode"], r["value"]) == (j[2], int(j[3])) for j,r in zip(jobs,rows)),
             "unmatched inventory")
        out = PREVIOUS["L"]["summary_common"](rows,32704,"screen")
        out.update(complete=size==16, measured_screen_gate=False, paired_p95_established=False,
                   target_met=None, release_qualified=False, cancellation_exercised=False)
        need(out["eligible"] and all(all(stamp(r[k]) and r[k] < (12 << 30) for k in PEAKS)
                                     for r in rows), "coverage, swap or peak")
        if size != 16:
            return out
        need((out["matched_active_states"],out["delivered_ids"],out["correct_chats"],out["all_correct"]) ==
             (32,504,16,24), "incorrect inventory or quality")
        grouped = {(m,a): [r for r in rows if (r["mode"],r["arm"]) == (m,a)]
                   for m in ("alone","decode") for a in ARMS}
        old, new = (grouped["decode",a] for a in ARMS)
        idle, solo = (grouped["alone",a] for a in ARMS)
        pairs = list(zip(old,new,strict=True))
        clocks = ("intended_ns","submit_ns","queue_ns","ready_to_visible_ns")
        progress = ("agent_a_ns","agent_b_ns","background_ns","finish_ns","service_ns")
        wins = [i for i,(a,b) in enumerate(pairs) if b["overlap"] is True and
                a["detection"] is not None and a["detection"] > a["value"] and
                all(b[k] < a[k] for k in clocks)]
        for seq in (old,new):
            need([r["value"] for r in seq] == [8,16,16,8], "unequal trigger")
        deltas = {mode:{k:max(r[k] for r in grouped[mode,"after"]) -
                        max(r[k] for r in grouped[mode,"before"]) for k in PEAKS}
                  for mode in ("alone","decode")}
        totals = {k:sum(a[k]-b[k] for a,b in pairs) for k in clocks}
        background = all(100*b[k] <= 103*a[k] for a,b in pairs for k in progress)
        solo_ok = all(100*sum(r[k] for r in solo) <= 101*sum(r[k] for r in idle)
                      for k in ("intended_ns","submit_ns","finish_ns","service_ns"))
        resume = all(r["on_time_service"] and r["native_resumed"] for r in old+new)
        # Require direct attribution against the corresponding late control in all four blocks.
        screen = (len(wins)==4 and min(totals.values()) >= 4*20_000_000 and
                  max(r["queue_ns"] for r in new) <= 20_000_000 and background and solo_ok and
                  resume and all(x<=0 for d in deltas.values() for x in d.values()))
        out.update(measured_screen_gate=screen, ready_and_user_win_blocks=wins, paired_total_saving_ns=totals,
                   peaks_delta_bytes=deltas, progress_ok=background, idle_ok=solo_ok, all_resumed=resume,
                   wrong_agent_a=8)
        return out
