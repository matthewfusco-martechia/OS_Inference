"""Only synthetic CPU unit cases, in-memory source composition and archived replay."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
D = runpy.run_path(str(HERE / "check.py"))
ROOT = HERE.parents[1]
L, G, V, S, Study, Check = [D[k] for k in ("L", "G", "V", "S", "Study", "Check")]
OLD = ROOT / "docs/prefill/project-cycle2/evidence/b-screen-32704-01"
AUDIT = OLD.with_name("b-audit-32704-01")


def example(j):
    case = PLAN["suffixes"][j]
    command = PLAN["commands"][j]
    ids = CTX[1].encode(" ".join(case["expected"]), add_special_tokens=False).ids + [151645]
    pin = L["digest"](bytes([j]))
    reserve, size = S["ledger"](S["cases"](CTX, 32704), S["NATURAL"], "agent_b")
    times = [100 + 10*i for i in range(len(ids))]
    active = len(ids) + 32703
    event = dict(schema=1, run=command[1], n=32704, mode="direct", slot=1, owner_denied=True,
                 prompt_sha256=case["sha256"], cache_sha256=pin, limit=64, ids=ids, active_tokens=active,
                 reused=0, shared=0, admission=reserve, allocated_bytes=size, clock_ns=10, begin_ns=20,
                 first_ns=times[0], visible_ns=105, token_times_ns=times, last_ns=times[-1],
                 end_ns=1000, peak_mlx_bytes=10**8, audited_ns=1200,
                 final={"1": dict(active_tokens=active, cache_sha256=pin)})
    marker = dict(schema=1, run=command[1], arm="direct", profile=V["BASE"], route="unshared",
                  revoked=True, fallback="none")
    return event, marker


def mock_rows():
    rows = []
    for job in D["jobs"]:
        cmd, arm = job["command"], job["arm"]
        b = (95 if arm == "resident" else 100) * 10**6
        rows.append(dict(command=cmd, arm=arm, suffix=job["index"], mode=cmd[2], value=int(cmd[3]),
                    native_resumed=True, phase="decode", on_time_service=True, a_ns=1000*10**6,
                    b_ns=b, visible_ns=b+5, completion_ns=b+7, enqueued_ns=b+1000*10**6, predicted_ns=b-1,
                    queue_ns=1, finish_ns=b+1500*10**6, intended_ns=220*10**6,
                    words=V["WORDS"] if arm=="audit" else [0]*3, tokens=56, jobs=3,
                    exact=1 if arm=="direct" else 2, ticket_correct=True, missed_polls=0, swapouts=0,
                    sampled_peak_bytes=11<<30, peak_mlx_bytes=9<<30, sampled_below_12_gib=True,
                    all_visible=True))
    return rows


class Test(unittest.TestCase):
    def test_stage(self):
        if not OPT.native or not OPT.pbench:
            self.skipTest("pass --native and --pbench to verify the generated source")
        _, files = G["compose"](OPT.native.resolve(), OPT.pbench)
        self.assertEqual(G["digest"](files["manifest.json"]), D["MANIFEST"])
        text = files["InteractiveContract.swift"].decode()
        self.assertEqual(text.count(": PrefixInput(cut:"), 18)
        self.assertIn("prefixTrial: input.direct ? nil : transfer", text)
        self.assertIn("input.alternate(cases)", text)
        self.assertIn("reader.connectLive", text)
        self.assertIn("reuse, !creating", files["ProjectReader.swift"].decode())
        self.assertIn("try reader.forget(scope: lease.scope)", text)
        self.assertEqual(files["build.sh"].count(b'"$CHECK/stage.py"'), 1)
        for job in D["jobs"]:
            self.assertEqual(text.count('"' + job["command"][1] + '"'), 1)

    def test_registration(self):
        self.assertEqual(len(PLAN["commands"]), 18)
        self.assertEqual(PLAN["controls"][1], None)
        self.assertEqual(len({x["public_sha256"] for x in PLAN["suffixes"]}), 1)
        self.assertEqual(len({x["sha256"] for x in PLAN["suffixes"]}), 3)
        self.assertEqual(PLAN["arms"][:6], ["direct"]*3+["audit"]*3)
        self.assertEqual("".join(a[0] for a in PLAN["arms"][6:]), "srrsrssrsrrs")
        self.assertEqual([r["changed_ids"] for r in PLAN["suffixes"]], [1901, 1861, 1843])
        for n, profile in ((8192, "cross"), (32704, "screen")):
            with self.assertRaises(ValueError):
                Check.schedule(n, profile)
        with self.assertRaises(ValueError):
            Check.options("unchecked")
        bad = list(CTX)
        bad[3] = dict(bad[3], **{"32704/agent_b.json": b"[]"})
        with self.assertRaises(ValueError):
            D["inputs"](bad)

    def test_unshared(self):
        e, m = example(0)
        def verify(event=e, marker=m):
            return Check().verify(CTX, PLAN, event, marker, PLAN["commands"][0], "direct", 2000)
        self.assertEqual(verify()["route"], "unshared")
        for change in [dict(reused=30660), dict(visible_ns=1), dict(cache_sha256="a"*64),
                       dict(prompt_sha256=G["OLD"]), dict(active_tokens=32704), dict(slot=0),
                       dict(shared=30660), dict(final={}), dict(ids=example(1)[0]["ids"]),
                       dict(allocated_bytes=0), dict(owner_denied=False), dict(admission={})]:
            with self.assertRaises(ValueError):
                verify(dict(e, **change))
        with self.assertRaises(ValueError):
            verify(marker=dict(m, revoked=False))
        with self.assertRaises(ValueError):
            D["privacy"](CTX, e["ids"], PLAN["suffixes"][1]["expected"][-1])

    def test_gate(self):
        rows = mock_rows()
        outcome = D["outcome"]
        self.assertTrue(outcome(rows, PLAN)["advance"])
        self.assertFalse(outcome(rows[:-1], PLAN)["advance"])
        self.assertEqual(outcome(rows, PLAN)["matched_words"], 3 * sum(V["WORDS"]))
        for i, change in ((3, dict(words=[0,0,0])), (0, dict(missed_polls=1)),
                          (6, dict(words=V["WORDS"])), (8, dict(arm="stock")),
                          (11, dict(suffix=0)), (6, dict(a_ns=0))):
            modified = deepcopy(rows)
            modified[i].update(change)
            with self.assertRaises(ValueError):
                outcome(modified, PLAN)
        for change in [dict(sampled_below_12_gib=False), dict(missed_polls=1),
                       dict(native_resumed=False), dict(on_time_service=False), dict(phase="terminal"),
                       dict(intended_ns=500_000_000), dict(visible_ns=1100_000_000)]:
            modified = deepcopy(rows)
            modified[7].update(change)
            self.assertFalse(outcome(modified, PLAN)["advance"])
        # No independent B signal when unchanged A and B both get 5% faster.
        for r in rows:
            if r["arm"] == "resident":
                r["a_ns"] = 950*10**6
        result = outcome(rows, PLAN)
        self.assertTrue(result["screen"]["advance"])
        self.assertFalse(result["advance"])
        self.assertEqual(result["scaled"]["saved_pct"], 0)

    def test_original_evidence(self):
        report = json.loads(L["read"](OLD, "verified.json",
                   "ef9c1198a79fbe32266444b14cbd63d5cc6994b3604d13bef78d945165ac243a"))
        scaled = D["scaled"]([dict(r, suffix=0) for r in report["runs"]])
        self.assertTrue(report["summary"]["advance"])
        self.assertEqual(scaled["wins"], 5)
        self.assertAlmostEqual(scaled["saved_pct"], .014091483)
        self.assertLess(scaled["by_first"]["resident"], 0)
        self.assertGreater(scaled["by_first"]["stock"], 0)
        self.assertFalse(scaled["passes"])
        if OPT.sensitivity:
            D["require"](OPT.sensitivity, "f8060ea729d933a68cf4680576725c78a5d66545a60fb7e73ada3f951674c547")
            result = runpy.run_path(str(OPT.sensitivity))["review"](OLD)
            self.assertAlmostEqual(scaled["saved_pct"], result["overall"]["scaled_pct"])
            for k, v in scaled["by_first"].items():
                self.assertAlmostEqual(v, result["by_first"][k]["scaled_pct"])
            for k, v in enumerate(scaled["leave_one_out"], 1):
                self.assertAlmostEqual(v, result["omitted"][str(k)]["scaled_pct"])

    def test_collector_without_device(self):
        # Check real collector field names and hold timing using an archived
        # process trace as a container for a synthetic standalone event.
        study = Study(CTX, Check)
        mock = json.loads((OLD / "data/00.json").read_bytes())
        event, marker = example(0)
        original = mock["events"][0]
        delta = original["clock_ns"]
        for key in list(event):
            if key.endswith("_ns"):
                event[key] = [x + delta for x in event[key]] if isinstance(event[key], list) else event[key] + delta
        event["end_ns"], event["audited_ns"] = original["end_ns"], original["audited_ns"]
        mock.update(arm="direct", events=[event], marker=marker, pin="c"*64)
        mock["trace"].update(command=PLAN["commands"][0], binary_sha256=PLAN["binary"])
        result = study.summarize(PLAN, "c"*64, [mock])
        self.assertEqual(result["runs"][0]["route"], "unshared")
        self.assertFalse(result["summary"]["complete"])
        self.assertFalse(result["summary"]["advance"])
        mock["events"][0]["ids"] = example(1)[0]["ids"]
        with self.assertRaises(ValueError):
            study.summarize(PLAN, "c"*64, [mock])

    def test_ticket_binding(self):
        # Replay real *clock shapes* with mock B digests and predictions only in
        # memory. The original screen has no eligible replacement B references.
        policy = Check()
        for i in range(3):
            cmd = PLAN["commands"][i]
            policy.verify(CTX, PLAN, *example(i), cmd, "direct", 2000)
        for index, source in ((3, AUDIT / "data/00.json"), (6, OLD / "data/01.json"),
                              (7, OLD / "data/00.json")):
            old = json.loads(source.read_bytes())
            event, marker = old["events"][0], old["marker"]
            command, arm = PLAN["commands"][index], PLAN["arms"][index]
            marker["run"] = event["run"] = command[1]
            event["agent_b"].update(policy.references[0])
            event["final"]["1"]["cache_sha256"] = policy.references[0]["cache_sha256"]
            verify = lambda: policy.verify(CTX, PLAN, event, marker, command, arm, old["ack_ns"])
            self.assertEqual(verify()["words"], V["WORDS"] if arm == "audit" else [0]*3)
            event["agent_b"].update(policy.references[1])
            event["final"]["1"]["cache_sha256"] = policy.references[1]["cache_sha256"]
            with self.assertRaises(ValueError):
                verify()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, type=Path)
    for name in ("pbench", "native", "sensitivity"):
        parser.add_argument("--" + name, type=Path)
    OPT = parser.parse_args()
    CTX = S["context"](ROOT, OPT.tokenizer)
    PLAN = Study(CTX, Check).plan("3"*64, 32704, "cross")
    unittest.main(argv=["test_check.py", "-v"])
