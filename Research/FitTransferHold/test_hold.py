"""Check the control against the published earlier run and keep failures in the denominator."""
import hashlib
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
PARENT = HERE.parents[1]/"Review/docs/prefill/project-cycle2/evidence/fit-trial-01/data/00.result.json"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class TransferHold(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads((HERE/"summary.json").read_bytes())
        data = PARENT.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "d7c9e504d926835be160df8c80c1b5219f9383605b4e24e78df55bbd46cbe2ef")
        self.base = json.loads(data)

    def test_control(self):
        control = self.doc["control"]
        self.assertEqual(control["count"], 64)
        self.assertEqual(len(self.base["token_ids"]), 64)
        self.assertEqual(control["ids"], digest(self.base["token_ids"]))
        self.assertEqual(control["reuse"], 0)

    def test_state(self):
        state = self.base["active_kv"]
        self.assertEqual(state["prefill"]["active_tokens"], 32704)
        self.assertEqual(state["final"]["active_tokens"], 32767)
        self.assertEqual(self.doc["control"]["state"], digest(state))

    def test_failure(self):
        self.assertEqual(self.doc["failure"], {"index":1, "codes":["load"]})
        self.assertEqual(self.doc["order"], ["off","shadow","fit"])
        self.assertEqual(self.doc["spent"], 2)
        self.assertEqual(self.doc["pending"], list(range(2,21)))
        self.assertEqual(self.doc["positions"], self.doc["spent"]+len(self.doc["pending"]))

    def test_exclusion(self):
        self.assertEqual(self.doc["verdict"], "resource_hold")
        self.assertIs(self.doc["complete"], False)
        self.assertEqual(self.doc["transfer_questions"], 0)
        self.assertEqual(self.doc["sentinel_denominator"], 0)


if __name__ == "__main__":
    unittest.main()
