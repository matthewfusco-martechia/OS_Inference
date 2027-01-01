"""Regression checks for explicitly scheduled withdrawal and queued visibility."""
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE / "rehearsal.py"))
Trial, Denied = api["Trial"], api["Denied"]


def setup_chat(t):
    t.complete("agent")
    t.complete("donor")
    return [lambda: t.advance("chat", "request"), lambda: t.advance("chat", "check"),
            lambda: t.advance("chat", "consume"), *([t.send, t.receive] * 3), t.finish]


class Rehearsal(unittest.TestCase):
    def test_evidence(self):
        actual = api["report"]()
        stored = json.loads((HERE / "evidence.json").read_text())
        self.assertEqual(json.dumps(actual, sort_keys=True), json.dumps(stored, sort_keys=True))
        self.assertEqual(actual["chat_trace"], [
            "request", "check", "consume", "validated", "request_observed",
            "committed", "effective", "dequeued"])
        self.assertEqual(actual["writes_after_request"], 1)
        self.assertEqual(actual["writes_after_effective"], 0)
        self.assertEqual(actual["bytes_visible_after_effective"], 1)
        self.assertEqual(actual["reads_accepted_after_effective"], 0)
        self.assertFalse(actual["launch"])

    def test_order_and_one_use(self):
        with Trial() as t:
            for role in api["ROLES"]:
                t.complete(role)
            t.finish()
            self.assertEqual(t.trace.count("committed"), 9)
            self.assertEqual(t.trace.count("accepted"), 3)
            self.assertRaises(Denied, t.finish)
            self.assertRaises(Denied, t.complete, "agent")
        with Trial() as t:
            setup_chat(t)
            self.assertRaises(Denied, t.complete, "donor")
            self.assertRaises(Denied, t.complete, "chat")
            self.assertEqual(t.trace.count("committed"), 6)

    def test_out_of_order_or_duplicate_consumption(self):
        with Trial() as t:
            self.assertRaises(Denied, t.complete, "chat")
            self.assertRaises(Denied, t.complete, "agent")
        with Trial() as t:
            for op in setup_chat(t)[:3]:
                op()
            self.assertRaises(Denied, t.advance, "chat", "consume")
            self.assertRaises(Denied, t.send)

    def test_each_boundary(self):
        for scope in api["SCOPES"]:
            for edge in range(10):
                with self.subTest(scope=scope, edge=edge), Trial() as t:
                    ops = setup_chat(t)
                    for op in ops[:edge]:
                        op()
                    queued = t.sent - t.taken
                    t.withdraw(scope)
                    self.assertRaises(Denied, ops[edge])
                    self.assertRaises(Denied, t.send)
                    self.assertEqual(t.trace[t.trace.index("effective") + 1:],
                                     ["dequeued"] if queued else [])
                    self.assertEqual(t.trace.count("accepted"), 2 + int(edge == 9))
                    self.assertNotIn("checked", t.trace)
                    if edge <= 3:
                        self.assertEqual(t.trace.count("committed"), 6)

    def test_withdrawal_inside_each_write(self):
        for scope in api["SCOPES"]:
            for byte in range(3):
                with self.subTest(scope=scope, byte=byte), Trial() as t:
                    for op in setup_chat(t)[:3 + 2 * byte]:
                        op()
                    t.send(race=scope)
                    self.assertRaises(Denied, t.receive)
                    self.assertRaises(Denied, t.send)
                    self.assertEqual(t.trace[-5:], ["validated", "request_observed",
                                                    "committed", "effective", "dequeued"])
                    self.assertEqual(t.trace.count("accepted"), 2)

    def test_single_byte_buffer_is_an_enforced_assumption(self):
        with Trial() as t:
            for op in setup_chat(t)[:4]:
                op()
            self.assertRaises(Denied, t.send)
            self.assertRaises(Denied, t.receive)
            self.assertEqual(t.trace.count("committed"), 7)


if __name__ == "__main__":
    unittest.main()
