"""Check the generated sources and planning controls in memory. No native calls."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import re
import runpy
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE / "stage.py"))
D = runpy.run_path(str(HERE.with_name("ProjectCombinedCheck") / "design.py"))
PIN = "686140e46a7ef37cada2e0fcff9e18d6ff7906c880733abd1a20150ea343c422"
ROW = 46080


def unguarded(swift):
    return re.sub(r"(?ms)^[ \t]*#if OS_PROJECT_DISTINCT_CHAT\n.*?^[ \t]*#endif\n", "", swift)


class Distinct(unittest.TestCase):
    combined = HERE.parents[2] / "project-combined"

    @classmethod
    def setUpClass(cls):
        with patch("subprocess.run", side_effect=AssertionError("unexpected launch")):
            cls.parent, prior = S["R"]["compose"](cls.combined)
            cls.files, cls.manifest = S["compose"](cls.combined)
        cls.host = cls.files[S["CONTRACT"]].decode()
        cls.extra = cls.host[len(cls.parent[S["CONTRACT"]].decode()):]
        cls.reader = cls.files[S["READER"]].decode()
        cls.inputs = S["inputs"](S["read"](S["INPUT"]))
        cls.previous = S["digest"](S["encode"](prior))

    def test_staged_inventory_and_original_route(self):
        self.assertEqual(S["digest"](S["encode"](self.manifest)), PIN)
        self.assertEqual(self.previous, S["PARENT"])
        self.assertEqual(self.manifest["parent_stage"], self.previous)
        self.assertEqual(set(self.parent), set(self.files))
        self.assertEqual({k for k in self.files if self.parent[k] != self.files[k]},
                         {S["CONTRACT"],S["READER"],S["ENTRY"],"build.sh"})
        self.assertEqual(self.files["build.sh"].replace(b"-DOS_PROJECT_DISTINCT_CHAT ",b""),
                         self.parent["build.sh"])
        self.assertTrue(self.files[S["CONTRACT"]].startswith(self.parent[S["CONTRACT"]]))
        self.assertIn("&& OS_PROJECT_DISTINCT_CHAT", self.extra.splitlines()[1])
        for name in (S["ENTRY"], S["READER"]):
            self.assertEqual(unguarded(self.files[name].decode()).replace("\n\n\nextension ProjectReader {",
                             "\n\nextension ProjectReader {"),
                             self.parent[name].decode().replace("\n\n\nextension ProjectReader {",
                             "\n\nextension ProjectReader {"))

    def test_no_unauthorized_change_to_reader(self):
        for token in ("chat.privateRows == 128 + 64 - 1", "chat.privateRows == 128 + 7 - 1",
                      "chat.history == grant.expectedPrivateHistory",
                      "if let grant = authorization as? any DistinctChatAuthorization",
                      "if let grant = authority as? any DistinctChatAuthorization",
                      "try checkReplacement(chat)", "issued.epoch === permit.epoch",
                      "retainedActive = (permit, next)", "cacheBudget == 2560 << 20"):
            self.assertIn(token, self.reader)
        old = self.parent[S["READER"]].decode()
        end = "    func retainedInventory("
        start = "    func generateRetained("
        self.assertEqual(old[old.index(start):old.index(end)], self.reader[self.reader.index(start):self.reader.index(end)])
        with self.assertRaises(ValueError):
            S["reader"](old.replace("private var independentChat", "private var moved"))
        with self.assertRaises(ValueError):
            S["trial"](self.parent[S["CONTRACT"]].decode().replace("try interrupted(permit)", ""))

    def test_input_names_differences_and_pins(self):
        x, y = self.inputs
        self.assertEqual([x["case"],y["case"]], ["chat_t0","chat_t1"])
        self.assertEqual([i for i,(a,b) in enumerate(zip(x["prompt_ids"],y["prompt_ids"])) if a!=b],
                         list(range(3,9)))
        for row in self.inputs:
            self.assertEqual(len(row["prompt_ids"]), 128)
            self.assertEqual(row["digits"], [15+int(c) for c in row["answer"]])
            self.assertIn(str(row["prompt_ids"]), self.extra)
            self.assertIn(row["prompt_sha256"], self.extra)
            self.assertIn(row["answer"], self.extra)
        with self.assertRaises(ValueError):
            S["inputs"](S["read"](S["INPUT"]).rstrip())

    def test_even_repinned_invalid_synthetic_layout_is_rejected(self):
        import json
        for i in (0, 3, 9, 127):
            x = deepcopy(json.loads(S["read"](S["INPUT"])))
            row = x["rows"][0]
            row["prompt_ids"][i] += 1
            row["prompt_sha256"] = S["digest"](S["encode"](row["prompt_ids"]))
            raw = S["encode"](x)
            with self.subTest(position=i), patch.dict(S["inputs"].__globals__, INPUT_SHA=S["digest"](raw)):
                with self.assertRaises(ValueError):
                    S["inputs"](raw)

    def test_grants_output_and_cancellation_guards(self):
        for token in ("!directIssued", "guard !fresh, released, consent", "pending == nil",
                      "prompt == privateTests[1].fixture.prompt", "oldDigest == seedDigest",
                      "try !grant.allowReplacement(grant.next, prompt: grant.direct.fixture.prompt)",
                      "t.ids.count == 7", "t.ids[6] == 151643 || t.ids[6] == 151645",
                      "reader.decode(ticket.digits) == ticket.answer", "t.visible != nil",
                      "t.ids == Array(ticket.digits.prefix(4))", "u.activeTokens == 134",
                      "let old = seedDigest, old != hash", "t.fixture.prompt + t.ids",
                      "grant.replacements == 1", "try withExtendedLifetime(trial) { try acknowledge() }"):
            self.assertIn(token,self.extra)
        self.assertNotIn("forced: true",self.extra)
        self.assertNotIn("previousChat",self.extra)
        old = self.parent[S["CONTRACT"]].decode()
        start, end = "        let a = Turn(inputs[0], plan, reuse: true)", "    func execute() throws -> CombinedRecord"
        self.assertEqual(self.extra.split(start)[1].split(end)[0], old.split(start)[1].split(end)[0])

    def test_combined_ledger_includes_old_and_new(self):
        def admit(slot, held, paused=0):
            item = dict(name=(D["A"],D["B"],D["T"])[slot], length=128 if slot==2 else 8192)
            return D["reservation"](item, 0 if slot==2 else 6144, slot==0, held, paused)
        clean = admit(2,0)
        old = clean["tail"]
        self.assertEqual(old,512*ROW)
        a = admit(0,old)
        child = admit(2,old,a["extra"])
        self.assertEqual(child["held"],old+a["extra"])
        self.assertEqual(child["required"],old*2+a["extra"])
        b = admit(1,a["extra"]+child["tail"])
        self.assertEqual([x["required"] for x in (a,child,b)],[542638080,448266240,660602880])
        self.assertLessEqual(b["required"],2560 << 20)
        self.assertIn("nested.budget.required_bytes == 2 * small + plan.budget.extra_bytes", self.extra)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--combined", type=Path, default=Distinct.combined)
    args, remaining = p.parse_known_args()
    Distinct.combined = args.combined
    unittest.main(argv=["test_stage.py", *remaining])
