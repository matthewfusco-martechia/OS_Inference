"""Invented observations only. No launch, tokenization or device calls."""
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE / "review.py"))
plan = runpy.run_path(str(HERE.parent / "PrefixComparison/plan.py"))["plan"]
review, reference, binding = R["review"], R["reference"], R["binding"]


class Decoder:
    def __init__(self, answer, hidden="", leading=""):
        self.answer, self.hidden, self.leading = answer, hidden, leading

    def decode(self, ids, *, skip_special_tokens):
        if skip_special_tokens:
            return self.leading if len(ids) < 2 else self.answer
        return self.answer + self.hidden


def encode(row):
    return json.dumps(row, separators=(",", ":")).encode()


def example(name="edit8192"):
    case = reference(name)
    scope, owner = binding(case["project"])
    n = case["length"]
    row = dict(arm=name, role=case["name"], length=n, project=case["project"],
               scope=scope, binding=owner, prompt=case["sha256"],
               grant=0, reused=0, selectedBytes=0, processed=n,
               allocatedBytes=(8704 if n == 8192 else 32768)*46080,
               width=2048 if n == 8192 else 2044, generated=3, prefixUsed=0,
               sharedTokens=0, sharedBytes=0, privateTokens=n+2, activeBytes=(n+2)*46080,
               agentPrivateBytes=(n+2)*46080, privateBytes=(n+2)*46080,
               active=n+2, audited=n+2, state="b"*64, auditedState="b"*64,
               ids=[23, 27, 151645], predicted=[30, 40, 50], visible=43,
               start=10, arrival=20, completed=60, checked=70, retired=80)
    return row, Decoder(" ".join(case["expected"]))


class Controls(unittest.TestCase):
    def test_historical_inventory_unchanged(self):
        missing, failed = set(), set()
        for n in (8192, 32704):
            spec = plan(n)
            self.assertEqual(spec["checkpoint"], R["CHECKPOINT"])
            for item in spec["cases"]:
                if item["reference"] is None:
                    missing.add((n, item["role"]))
                elif not item["reference"]["exact"]:
                    failed.add((n, item["role"]))
        self.assertEqual(missing, {(8192, "edit_before"), (8192, "foreign_scope"),
                                   (32704, "foreign_scope")})
        self.assertEqual(failed, {(32704, "edit_before"), (32704, "agent_a")})
        self.assertEqual(missing, {(n, role) for n, role, _ in R["ARMS"].values()})

    def test_verified_inputs_match_plan_and_swift(self):
        swift = (HERE / "FreshReference.swift.in").read_text()
        for arm, (n, role, _) in R["ARMS"].items():
            item, spec = reference(arm), plan(n)
            registered, = [c for c in spec["cases"] if c["role"] == role]
            self.assertEqual(registered["prompt"], item["sha256"])
            self.assertIn(f'case .{arm}: return "{item["sha256"]}"', swift)
            self.assertEqual(registered["prompt"] == spec["donor"], role == "foreign_scope")
            self.assertLessEqual(example(arm)[0]["allocatedBytes"] + spec["reserve"], spec["limit"])
        self.assertIn(R["CHECKPOINT"], swift)
        self.assertIn(R["PROFILE"].decode(), swift)

    def test_independent_calls_never_qualify(self):
        for arm in R["ARMS"]:
            row, tok = example(arm)
            for stop in R["STOPS"]:
                row["ids"][-1] = stop
                result = review(arm, encode(row), tok)
                self.assertTrue(result["exact"] and result["stopped"])
                self.assertFalse(result["qualified"] or result["launch"])
                self.assertFalse({"ids", "prompt", "state", "isolated"}.intersection(result))

    def test_same_prompt_wrong_owner(self):
        for arm in ("foreign8192", "foreign32704"):
            row, tok = example(arm)
            scope, tag = binding("orchard")
            for change in (dict(project="orchard"), dict(scope=scope), dict(binding=tag),
                           dict(scope=scope, binding=tag)):
                with self.assertRaises(ValueError):
                    review(arm, encode(dict(row, **change)), tok)

    def test_slot_drift(self):
        row, tok = example()
        for other in ("foreign8192", "foreign32704", "agent_b", None, []):
            with self.assertRaises(ValueError):
                review(other, encode(row), tok)
        for key, value in (("length", 32704), ("role", "agent_a"), ("arm", "foreign8192"),
                           ("prompt", reference("foreign8192")["sha256"])):
            with self.assertRaises(ValueError):
                review("edit8192", encode(dict(row, **{key: value})), tok)

    def test_fresh_accounting(self):
        row, tok = example()
        for key, value in (("grant", 6144), ("reused", 2048), ("reused", False),
                           ("selectedBytes", 1), ("processed", 6144), ("processed", 8192.0),
                           ("allocatedBytes", 8194*46080)):
            with self.assertRaises(ValueError):
                review("edit8192", encode(dict(row, **{key: value})), tok)

    def test_active_cache(self):
        row, tok = example()
        for change in (dict(active=8195), dict(audited=8193), dict(active=8195, audited=8195),
                       dict(auditedState="c"*64), dict(state="0"*64, auditedState="0"*64)):
            with self.assertRaises(ValueError):
                review("edit8192", encode(dict(row, **change)), tok)

    def test_wrong_truncated_and_multiple_stops(self):
        row, tok = example()
        wrong = review("edit8192", encode(row), Decoder(tok.answer + " extra"))
        self.assertTrue(wrong["stopped"])
        self.assertFalse(wrong["exact"])
        for ids in ([23, 27, 28], [23, 151643, 151645]):
            result = review("edit8192", encode(dict(row, ids=ids)), tok)
            self.assertFalse(result["exact"] or result["stopped"])
            self.assertFalse(result["callback_shape_consistent"])

    def test_visibility_on_incorrect_answer(self):
        row, tok = example()
        wrong = review("edit8192", encode(dict(row, visible=51)), Decoder("incorrect"))
        self.assertTrue(wrong["callback_shape_consistent"])
        self.assertFalse(wrong["exact"] or wrong["visibility_consistent"])

    def test_usage_witness(self):
        row, tok = example()
        for key in R["USAGE"]:
            for bad in (row[key]+1, False, float(row[key])):
                with self.assertRaises(ValueError):
                    review("edit8192", encode(dict(row, **{key:bad})), tok)
            with self.assertRaises(ValueError):
                review("edit8192", encode({k:v for k,v in row.items() if k!=key}), tok)

    def test_exhaustion_and_blank_stop(self):
        for arm in R["ARMS"]:
            row, tok = example(arm)
            n = row["length"]
            row.update(ids=[23]*64, predicted=list(range(30, 94)), visible=31,
                       completed=100, checked=110, retired=120, generated=64,
                       active=n+63, audited=n+63, privateTokens=n+63,
                       activeBytes=(n+63)*46080, agentPrivateBytes=(n+63)*46080,
                       privateBytes=(n+63)*46080)
            exhausted = review(arm, encode(row), tok)
            self.assertTrue(exhausted["callback_shape_consistent"] and
                            exhausted["visibility_consistent"])
            self.assertFalse(exhausted["stopped"] or exhausted["exact"])
            row["ids"][-1] = 151645
            last = review(arm, encode(row), tok)
            self.assertTrue(last["exact"] and last["visibility_consistent"])
            del row["visible"]
            empty = review(arm, encode(row), Decoder(""))
            self.assertTrue(empty["stopped"] and empty["visibility_consistent"])
            self.assertFalse(empty["exact"])

    def test_swift_retains_actual_usage(self):
        swift = (HERE / "FreshReference.swift.in").read_text()
        frame = swift.split("return FreshObservation(", 1)[1]
        for field in R["USAGE"]:
            self.assertIn(f"{field}: usage.{field}", frame)

    def test_hidden_or_visible_foreign_value(self):
        row, tok = example("foreign8192")
        other = R["V"]["workload"]["SECRETS"]["agent_a"]
        for decoder in (Decoder(tok.answer, hidden=other), Decoder(tok.answer+" "+other)):
            result = review("foreign8192", encode(row), decoder)
            self.assertTrue(result["foreign_field"])
            self.assertFalse(result["exact"])

    def test_prediction_bounds(self):
        row, tok = example()
        for ids in ([], [23, False, 151643], [23, 151936, 151645], [-1, 27, 151645], [0]*65):
            with self.assertRaises(ValueError):
                review("edit8192", encode(dict(row, ids=ids)), tok)

    def test_timing_and_first_text(self):
        row, tok = example()
        for change in (dict(checked=81), dict(completed=50), dict(start=True),
                       dict(predicted=[30, 29, 50]), dict(predicted=[30, 40]),
                       dict(visible=39), dict(visible=50), dict(visible=None)):
            with self.assertRaises(ValueError):
                review("edit8192", encode(dict(row, **change)), tok)
        del row["visible"]
        with self.assertRaises(ValueError):
            review("edit8192", encode(row), tok)
        for leading in ("  ", "\ufffd"):
            self.assertTrue(review("edit8192", encode(dict(row, visible=42)),
                                   Decoder(tok.answer, leading=leading))["exact"])

    def test_frame(self):
        row, tok = example()
        for raw in (b'{"grant":0,'+encode(row)[1:], encode(dict(row, success=True)),
                    b"{}", encode(row)[:-1], b" "*16385, bytearray(encode(row))):
            with self.assertRaises(ValueError):
                review("edit8192", raw, tok)

    def test_source_order_and_absence_of_launcher(self):
        swift = (HERE / "FreshReference.swift.in").read_text()
        cursor = 0
        for part in ("try owner.consume", "try owner.bytes", "SHA256.hash(data: raw)",
                     "try CheckpointLease", "try lease.archiveBinding()", "try await ProjectReader",
                     "try reader.generate", "shareable: 0", "reuse: false, audit: true",
                     "owner.withdrawn(arm)", "try reader.auditBranch", "usage.allocatedBytes",
                     "try lease.validate()", "try reader.forget", "guard !lease.active",
                     "try check()", "return FreshObservation"):
            cursor = swift.index(part, cursor) + len(part)
        for forbidden in ("@main", "PrefixWorker", "ProcessInfo", "print(", "try reader.restore"):
            self.assertNotIn(forbidden, swift)
