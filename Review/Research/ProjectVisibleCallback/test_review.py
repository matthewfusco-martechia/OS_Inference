"""Only sealed warm screens and in-memory fixtures for one otherwise missing clock invariant."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
V = runpy.run_path(str(HERE/"review.py"))
review, canonical = V["review"], V["canonical"]
PUBLIC = HERE.parents[1]/"docs/prefill/project-cycle2/evidence"
PINS = {
    8192: ("w-screen-8192-02", "26719f9bed368621de5cae62b1a763bf8c4433cd163da7ce1202735cdfa10016"),
    32704: ("w-screen-32704-01", "681290a37af501cf0627142fbaf3c021f048c5af0ad0b0c1cf992efbed27a3d9"),
}


def screen(n=8192):
    name, stamp = PINS[n]
    folder = PUBLIC/name/"data"

    def read(file, pin):
        raw = (folder/file).read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError("changed published evidence")
        return json.loads(raw)

    reg = read("registry.json", stamp)
    return (read("plan.json", reg["pin"]), read("verified.json", reg["report_sha256"]),
            [read(k, reg["files"][k]) for k in (f"{i:02}.json" for i in range(16))])


def fixture(plan, summary, runs, events):
    pin = sha256(canonical(plan)+b"\n").hexdigest()
    records = [dict(index=i, pin=pin, arm=r["arm"], events=[e])
               for i, (r, e) in enumerate(zip(runs, events, strict=True))]
    return plan, dict(pin=pin, runs=runs, summary=summary), records


def generation():
    # Synthetic clock-only 100-pair panel using the existing short natural IDs.
    p, r, records = screen()
    pairs = []
    for j in range(100):
        k = (37*j+11)%100
        mode = ("decode", "8" if (k//2)%2 == 0 else "16")
        direct = ("alone", "0")
        pairs.extend([direct, mode] if j%2 == 0 else [mode, direct])
    commands, rows, events = [], [], []
    for i, (mode, value) in enumerate(pairs):
        index = next(x for x, c in enumerate(p["commands"]) if
                     c[2:] == [mode, value] and p["arms"][x] == "one")
        label = f"sender-8192-generation-{i:03}"
        command = ["interactive", label, mode, value]
        commands.append(command)
        rows.append(dict(r["runs"][index], command=command))
        events.append(dict(deepcopy(records[index]["events"][0]), run=label))
    return fixture(dict(p, profile="generation", commands=commands, arms=["one"]*200),
                   dict(complete=True, target_met=True, paired_p95_established=True,
                        observations_complete=True), rows, events)


def sustained():
    # Minimal receipt fields only. No device, real claims or simulated timing result.
    p = screen()[0]
    arms = ["cancel", "idle", "loaded"]
    commands, rows, events = [], [], []
    for arm in arms:
        idle = arm == "idle"
        label = "sustained-8192-"+arm
        mode = "alone" if idle else "decode"
        command = ["interactive", label, mode, "0" if idle else "8"]
        commands.append(command)
        windows, scores = [], []
        for w in range(4):
            def job(slot, cancel=False):
                ref = p["controls"][slot]
                ids = ref["ids"][:4] if cancel else ref["ids"]
                begin = 10000*w + (201 if slot == 2 else 1)
                times = [begin+10*i+10 for i in range(len(ids))]
                return dict(slot=slot, prompt_sha256=ref["prompt_sha256"], ids=ids,
                            status="cancelled" if cancel else "served",
                            received_ns=begin-1, begin_ns=begin, end_ns=times[-1]+3,
                            token_times_ns=times, callback_times_ns=[t+1 for t in times],
                            visible_ns=times[0]+2)
            t = job(2, arm == "cancel" and w == 1)
            submit = t["begin_ns"]-2
            signal = None if idle else submit-3
            windows.append(dict(index=w, chat=t, agent=None if idle else job(w%2),
                                signal_ns=signal, submit_ns=submit, separate=not idle))
            lag = 0 if idle else 3
            scores.append(dict(index=w, visible_ns=14+lag, first_callback_ns=13+lag,
                               private_ns=12, sender_ns=lag, queue_ns=2))
        events.append(dict(n=8192, arm=arm, mode=mode, run=label, windows=windows))
        rows.append(dict(arm=arm, command=command, windows=scores))
    return fixture(dict(p, study="sustained-chat", commands=commands, arms=arms),
                   dict(complete=True, functional_screen=True), rows, events)


class Guard(unittest.TestCase):
    def test_published(self):
        for n in PINS:
            d = review(*screen(n))
            self.assertTrue(d["latency_usable"])
            self.assertEqual((d["checked_jobs"], d["issues"]), (40, []))
            self.assertIsNone(d["original_target_met"])
            self.assertFalse(d["release_qualified"])

    def test_previously_accepted_late_visibility(self):
        old = runpy.run_path(str(HERE.parent/"ProjectLiveCheck/check_warm.py"))["verify"]
        p, r, records = screen()
        for i in (0, 4, 5):
            rec = records[i]
            event = rec["events"][0]
            chat = event["chat"]
            chat["visible_ns"] = chat["callback_times_ns"][-1]
            self.assertEqual(old(event, p["controls"], event["run"], rec["marker"],
                                 rec["arm"])["status"], "verified")
        d = review(p, r, records)
        self.assertEqual([e["index"] for e in d["issues"]], [0, 4, 5])
        self.assertTrue(all(e["reason"] == "outside_first_callback" for e in d["issues"]))
        self.assertFalse(d["latency_usable"])

    def test_bounds_and_nonchat(self):
        p, r, records = screen(32704)
        j = records[4]["events"][0]["agent_a"]
        lo, hi = j["callback_times_ns"][0], j["token_times_ns"][1]
        for when in (lo, hi):
            j["visible_ns"] = when
            self.assertTrue(review(p, r, records)["visibility_valid"])
        for when in (lo-1, hi+1, None, True, float(lo)):
            j["visible_ns"] = when
            d = review(p, r, records)
            self.assertFalse(d["latency_usable"])
            self.assertEqual(d["issues"][0]["role"], "agent_a")

    def test_tail_preserves_pass_and_miss(self):
        p, r, records = generation()
        self.assertEqual(review(p, r, records)["checked_jobs"], 400)
        for prior in (True, False):
            r["summary"]["target_met"] = prior
            self.assertTrue(review(p, r, records)["latency_usable"])
            fault = deepcopy(r)
            fault["runs"][-1]["intended_ns"] += 1
            saved = deepcopy(fault)
            d = review(p, fault, records)
            self.assertFalse(d["latency_usable"])
            self.assertEqual(d["issues"][-1]["index"], 199)
            self.assertIs(d["original_target_met"], prior)
            self.assertEqual(fault, saved)

    def test_partial_and_missing(self):
        p, r, records = screen()
        d = review(p, r, records[:14])
        self.assertEqual(d["pending_indices"], [14, 15])
        self.assertEqual(d["missing_jobs"], 2)
        self.assertFalse(d["latency_usable"])
        records[5]["events"][0]["agent_b"] = None
        d = review(p, r, records)
        self.assertEqual((d["missing_jobs"], d["complete"]), (1, False))

    def test_unsettled_tail(self):
        p, r, records = generation()
        r["summary"]["paired_p95_established"] = False
        self.assertFalse(review(p, r, records)["latency_usable"])
        r["summary"]["paired_p95_established"] = True
        del r["summary"]["target_met"]
        self.assertFalse(review(p, r, records)["latency_usable"])
        r["summary"]["complete"] = False
        d = review(p, r, records[:198])
        self.assertEqual((d["pending_indices"], d["missing_jobs"]), ([198, 199], 4))
        self.assertIsNone(d["original_target_met"])

    def test_stale_and_unknown(self):
        p, r, records = screen()
        with self.assertRaises(ValueError):
            review(p, r, records[::-1])
        p["controls"][1]["ids"][0] = 220
        r["pin"] = sha256(canonical(p)+b"\n").hexdigest()
        with self.assertRaisesRegex(ValueError, "unreviewed"):
            review(p, r, records)

    def test_sustained_including_cancellation(self):
        p, r, records = sustained()
        d = review(p, r, records)
        self.assertEqual((d["checked_jobs"], d["cancelled_jobs"], d["issues"]), (20, 1, []))
        self.assertTrue(d["latency_usable"])
        j = records[0]["events"][0]["windows"][1]["chat"]
        j["visible_ns"] = j["token_times_ns"][1]+1
        d = review(p, r, records)
        self.assertTrue(d["original_functional_screen"])
        self.assertFalse(d["latency_usable"])
        self.assertEqual(d["issues"][0]["window"], 1)

    def test_sustained_receiver_and_idle(self):
        p, r, records = sustained()
        records[2]["events"][0]["windows"][3]["agent"]["callback_times_ns"].pop()
        r["runs"][1]["windows"][2]["private_ns"] += 1
        d = review(p, r, records)
        self.assertFalse(d["latency_usable"])
        self.assertEqual([x["role"] for x in d["issues"]], ["chat", "agent_b"])

    def test_no_credit_when_deferred_or_unqualified(self):
        p, r, records = sustained()
        r["summary"]["functional_screen"] = False
        self.assertFalse(review(p, r, records)["latency_usable"])
        records[2]["events"][0]["windows"][1]["chat"] = dict(status="deferred", ids=[])
        d = review(p, r, records)
        self.assertFalse(d["latency_usable"])
        self.assertEqual((d["checked_jobs"], d["deferred_jobs"]), (19, 1))


if __name__ == "__main__":
    unittest.main()
