"""Synthetic reversals, no executable or model."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
r = runpy.run_path(str(HERE/"repeat.py"))
t = runpy.run_path(str(HERE/"screen_test.py"))
s = r["s"]
g,enc,sha = s["g"],s["encode"],s["digest"]


def simulate(root,first,study,change=None):
    plan = study.plan({k:study.registration["registered_cli"][str(k)] for k in study.groups},
                      study.registration["objects"])
    raw = enc(plan)
    previous = pin = sha(raw)
    root.mkdir()
    (root/"plan.json").write_bytes(raw)
    for j in plan["jobs"]:
        i = j["index"]
        old = i^1
        marker = dict(plan=pin,index=i,previous=previous)
        kept = (first/f"{old:02}.result.json").read_bytes()
        trace = study.lib["parse"]((first/f"{old:02}.trace.json").read_bytes())
        trace.update(index=i,spawn_ns=((i+1)*100+(0 if change=="overlap" else 2000))*10**9,
                     previous_sha256=previous)
        if i==0 and change=="tail":
            prompt = study.lib["parse"](study.data[j["n"],j["name"]][0])
            row,_ = g["inflate"](study.lib,study.tok,kept,prompt,trace["result_sha256"])
            row["token_ids"][-1] = 13
            row["text"] = study.tok.decode(row["token_ids"])
            raw = g["swift"](row)+b"\n"
            trace["result_sha256"] = sha(raw)
            kept = g["substitute"](raw,row,g["EMPTY"])
        (root/f"{i:02}.attempt.json").write_bytes(enc(marker))
        (root/f"{i:02}.result.json").write_bytes(kept)
        (root/f"{i:02}.trace.json").write_bytes(enc(trace))
        previous = sha(enc(trace))
    return pin


class Reversal(unittest.TestCase):
    def test_reverse(self):
        primary = s["Screen"](TOKENIZER,"k32")
        with TemporaryDirectory() as tmp:
            first = Path(tmp)
            pin = t["synthetic"](first,primary)
            report = primary.replay(first,pin)
            repeat = r["Repeat"](TOKENIZER,first,pin,report["evidence_sha256"])
            # Make sibling studies to preserve strict unknown-file handling.
            with TemporaryDirectory() as other:
                second = Path(other)/"ok"
                tag = simulate(second,first,repeat)
                reg = repeat.registered(second,tag)
                self.assertEqual([j["group"] for j in reg["jobs"][:6]],["k32",64,"k32",64,64,"k32"])
                outcome = repeat.replay(second,tag)
                self.assertTrue(outcome["repeat_screen_passed"])
                self.assertFalse(outcome["release_qualified"])
                self.assertEqual(outcome["forced_ids_checked_against_first"],1152)
                self.assertEqual(outcome["both_orders"]["32704"]["ttft_s"]["pairs"],16)
                self.assertFalse(repeat.replay(second,tag,True)["repeat_screen_passed"])
                for issue in ("overlap","tail"):
                    bad = Path(other)/issue
                    tag = simulate(bad,first,repeat,issue)
                    with self.assertRaises(ValueError):
                        repeat.replay(bad,tag)

    def test_no_failed_or_partial_admission(self):
        primary = s["Screen"](TOKENIZER,"v32")
        for count in (6,18):
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)
                pin = t["synthetic"](folder,primary,{3:"labels"},count)
                report = primary.replay(folder,pin,True)
                with self.assertRaises(ValueError):
                    r["Repeat"](TOKENIZER,folder,pin,report["evidence_sha256"])


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path,required=True)
    TOKENIZER = p.parse_args().tokenizer
    unittest.main(argv=["repeat_test"])
