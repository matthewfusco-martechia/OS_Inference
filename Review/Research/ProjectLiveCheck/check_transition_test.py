"""Model-free crossing, grant and timing tests. No prompts or device access."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE/"check_transition.py"))
example = runpy.run_path(str(HERE/"check_interactive_test.py"))["example"]


def crossed(n):
    r,refs = example(n,"agent_b","prefill","missed")
    a,b,c = (r[k] for k in ("agent_a","agent_b","chat"))
    t = r["signal_ns"]
    r.update(submit_ns=t+1,received_ns=t+2,reply_ns=t+3)
    c.update(enqueued_ns=t+1,received_ns=t+2)
    b["polls"] = b["polls"][:1]
    b["polls"][0]["at_ns"] = c["begin_ns"]
    r["between"] = dict(start_ns=a["polls"][-1]["at_ns"],received_ns=t+2,admitted_ns=b["opened_ns"]+1)
    return r,refs


class Handoff(unittest.TestCase):
    def test_crossing(self):
        for n in (8192,32704):
            r,refs = crossed(n)
            verified = M["verify"](r,refs,"p")
            self.assertEqual(verified["phase"],"prefill")
            self.assertEqual(verified["delivered_ids"],63 if n==8192 else 56)
            with self.assertRaises(ValueError):
                M["I"]["verify"]({k:v for k,v in r.items() if k!="between"},refs,"p")
            for change in (lambda x:x.update(between=None),lambda x:x["between"].update(admitted_ns=1),
                           lambda x:x["between"].update(start_ns=1),lambda x:x["between"].update(received_ns=0),
                           lambda x:x["agent_b"]["polls"][0].update(layer=2),
                           lambda x:x["agent_b"]["polls"].append(x["agent_b"]["polls"][0]),
                           lambda x:x["chat"].update(reused=1),lambda x:x["chat"]["ids"].pop(),
                           lambda x:x["agent_b"].update(native_resume_ns=10),
                           lambda x:x["agent_b"].update(drained_ordinal=0),
                           lambda x:x["agent_a"].update(cache_sha256="0"*64),
                           lambda x:x["agent_b"].update(reused=0),lambda x:x.update(disposition="deferred"),
                           lambda x:x["final"].pop("0")):
                bad = deepcopy(r)
                change(bad)
                with self.assertRaises((ValueError,TypeError)):
                    M["verify"](bad,refs,"p")

    def test_no_crossing(self):
        for n in (8192,32704):
            for case in (("agent_a","prefill","deadline"),("agent_b","prefill","missed"),
                         ("agent_a","decode","token"),("after_b","deferred","missed")):
                r,refs = example(n,*case)
                self.assertEqual(M["I"]["verify"](r,refs,"p"),M["verify"](dict(r,between=None),refs,"p"))

    def test_gap_cannot_disappear(self):
        for n in (8192, 32704):
            for route in ("before_b", "after_b"):
                with self.subTest(n=n, route=route):
                    # Keep the original delayed ticket clocks. The replacement
                    # chat was dispatched separately on the other receipt.
                    r, refs = example(n, route, "deferred", "missed")
                    t = r["signal_ns"]
                    r.update(submit_ns=t+1, received_ns=t+2, outcome_ns=t+3, reply_ns=t+4)
                    r["chat"]["enqueued_ns"] = t+1
                    self.assertLess(r["received_ns"], r["agent_b"]["opened_ns"])
                    self.assertEqual(M["I"]["verify"](r, refs, "p")["phase"], "deferred")
                    with self.assertRaises(ValueError):
                        M["verify"](dict(r, between=None), refs, "p")
            r, refs = example(n, "after_b", "deferred", "missed")
            t = r["agent_b"]["opened_ns"]
            r.update(submit_ns=t-1, received_ns=t, outcome_ns=t+1, reply_ns=t+2)
            r["chat"]["enqueued_ns"] = t-1
            with self.assertRaises(ValueError):
                M["verify"](dict(r, between=None), refs, "p")


if __name__=="__main__":
    unittest.main()
