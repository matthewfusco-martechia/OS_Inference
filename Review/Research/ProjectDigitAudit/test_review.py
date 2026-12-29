"""No device, tokenizer, on-disk fixtures or driver invocations."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import runpy
import unittest

HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE/"review.py"))
T = M["O"]["trusted"](HERE.parent/"ProjectDigitChoice/test_study.py",
                      "cede562c2c19f02fda1eeea0fa03c5aa1633da2e8dd30a5f68cfd2a82e6a26ca")
D,margin,encode,digest = (M[k] for k in ("D","margin","encode","digest"))
BANK = T["BANK"]
K,G = (BANK["anchors"][p] for p in ("k32","g32"))


def receipt(ids, bits, outside=0x3e00, first=0):
    """All but one unlisted token sit below the lowest listed BF16 value."""
    selected = {t:bits.get(t,0x3f00) for t in M["R"]["CHOICES"]}
    cuts = sorted(set(selected.values()),reverse=True)
    bands = [0]*(2*len(cuts)+1)
    bands[-1] = 151936-len(selected)-1
    bands[2*sum(v>outside for v in cuts)+int(outside in cuts)] += 1
    values = list(selected.values())+[outside]
    votes = [[t,v,sum(x>v for x in values),values.count(v)] for t,v in selected.items()]
    return dict(T["witness"](ids),selected=votes,bands=bands,outside_max=outside,outside_first=first)


def fixture(mutator=None,count=4,interrupted=False):
    """The pinned synthetic driver's actual collection replay over virtual bytes."""
    records = {}
    class MemoryRoot:
        def is_dir(self): return True
        def is_symlink(self): return False
        def iterdir(self): return map(Path,records)
        def __truediv__(self,key): return Path(key)

    def read(path,pin=None):
        raw = records[path.name]
        if pin is not None and digest(raw)!=pin:
            raise ValueError("memory pin")
        return raw

    def write(path,raw):
        if path.name in records:
            raise ValueError("duplicate")
        records[path.name] = raw

    study = T["Fixture"]()
    study.earlier = deepcopy(BANK["earlier"])
    plan = study.plan(T["BINS"])
    records["plan.json"] = encode(plan)
    pin = digest(records["plan.json"])
    root = MemoryRoot()
    test = SimpleNamespace(root=root,plan=plan,pin=pin,previous=pin,study=study)
    with patch.dict(T["G"],write=write):
        for i in range(count):
            def edit(row,trace):
                if i<2:
                    row["active_kv"] = deepcopy(study.earlier)
                if mutator:
                    mutator(i,row)
            T["Test"].add(test,i,edit)
    if interrupted:
        records[f"{count:02}.attempt.json"] = encode(dict(index=count,plan=pin,previous=test.previous))
    with patch.dict(study.collect.__func__.__globals__["scan"].__globals__,read=read):
        report = study.replay(root,pin,partial=True)
    return records,report


def stamp(records):
    return digest(encode({k:digest(v) for k,v in records.items()}))


def audit(records,report):
    return M["_audit"](BANK,report["plan_sha256"],report["evidence_sha256"],report,
                       set(records),records.__getitem__)


class Test(unittest.TestCase):
    def test_prior_stop_and_conditional_elm(self):
        v = M["published"]()
        self.assertIsNone(v["margin_43"])
        self.assertEqual(v["free"]["exact_answers"],0)
        self.assertEqual(v["stop_48"]["preceding_differences"],[43,44,45,46])
        self.assertTrue(v["stop_48"]["last_consumed_id_equal"])
        self.assertIsNone(v["stop_48"]["g32_margin"])
        self.assertEqual(v["stop_48"]["k32"]["raw_gap"],3.375)
        self.assertEqual(v["stop_48"]["k32"]["lower_winner_steps"],18)
        self.assertTrue(v["assisted_only"]["result"]["strict"])
        self.assertEqual(v["separate_free_bf16"]["differing_assisted_post_stop"],[60,61,62,63])
        self.assertTrue(v["separate_free_bf16"]["result"]["strict"])
        self.assertEqual([x["last_two_sources"] for x in v["anchors"].values()],
                         [["Birch",None],["Cedar","Elm"]])

    def test_shared_prefix_tie_and_asymmetry(self):
        m = audit(*fixture())["margin_43"]
        self.assertEqual(m["comparison"],"strict_margin_reversal")
        self.assertEqual(m["proximity"],"both")
        self.assertEqual([r["raise_alternative_steps"] for r in m["profiles"].values()],[1,2])
        def edit(i,row):
            if i in (1,3):
                row["choice"]["records"] = [T["witness"](row["token_ids"],0x3ffc if i==1 else 0x4000)]
        m = audit(*fixture(edit))["margin_43"]
        self.assertEqual(m["comparison"],"g32_target_tie")
        self.assertEqual(m["proximity"],"mixed")
        self.assertTrue(m["both_close_hypothesis_rejected"])
        self.assertFalse(m["neither_close"])
        self.assertEqual(m["profiles"]["g32"]["raise_alternative_steps"],1)
        with self.assertRaisesRegex(ValueError,"argmax"):
            margin(T["witness"](K,0x4000),K,43,19)

    def test_third_token_and_outside_tie(self):
        bits = {23:0x4000,19:0x3ffc}
        r = margin(receipt(K,bits | {18:0x3fff}),K,43,19)
        self.assertEqual((r["runner_gap_steps"],r["bf16_steps"]),(1,4))
        self.assertIsNone(r["lower_winner_steps"])
        self.assertIsNone(margin(receipt(K,bits,0x3ffc,0),K,43,19)["lower_winner_steps"])
        self.assertEqual(margin(receipt(K,bits,0x3ffc,10),K,43,19)["lower_winner_steps"],4)
        self.assertIsNone(margin(receipt(G,{19:0x7f7f,23:0x7f7e}),G,43,23)["raise_alternative_steps"])

    def test_bidirectional_large_gaps(self):
        def change(i,row):
            if i in (1,3):
                row["choice"]["records"] = [T["witness"](row["token_ids"],0x3ffd)]
        r = audit(*fixture(change))["margin_43"]
        self.assertTrue(r["neither_close"])
        self.assertTrue(r["both_close_hypothesis_rejected"])

    def test_post_stop_rejected(self):
        with self.assertRaisesRegex(ValueError,"post-stop"):
            margin(T["witness"](K),K[:41]+[151645]+K[42:],43,19)

    def test_failed_anchor_withheld(self):
        records,r = fixture(lambda i,row:row["token_ids"].__setitem__(63,19) if i==1 else None,count=2)
        v = audit(records,r)
        self.assertEqual(v["digit_status"],"failed")
        self.assertEqual(v["pending"],[2,3])
        self.assertIsNone(v["margin_43"])

    def test_half_pair_or_terminal_interruption(self):
        for interrupted in (True,False):
            result = audit(*fixture(count=3,interrupted=interrupted))
            self.assertEqual(result["digit_status"],"failed" if interrupted else "incomplete")
            self.assertIsNone(result["margin_43"])
            self.assertEqual(result["pending"],[] if interrupted else [3])

    def test_resealed_wrong_inputs_controls_or_state(self):
        for i,changes in (
            (0,dict(active_kv=T["cache"]("k32"))),
            (1,dict(token_ids=K[:-1]+[19])),
            (2,dict(active_kv=T["cache"]("k32"))),
            (3,dict(active_kv=T["cache"]("g32",32767))),
            (3,dict(choice=dict(T["synthetic"](3)["choice"],prompt_sha256="f"*64)))):
            files,report = fixture()
            key = f"{i:02}.result.json"
            files[key] = encode(dict(M["parse"](files[key]),**changes))
            report["evidence_sha256"] = stamp(files)
            with self.assertRaises(ValueError):
                audit(files,report)

    def test_report_drift(self):
        files,r = fixture()
        for mutation in (lambda q:q["cases"][1]["slots"]["Birch"].update(official=False),
                         lambda q:q["cases"][3]["decision"]["birch_minus_cedar"].update(steps=2),
                         lambda q:q["cases"][2].update(earlier_active_match=True),
                         lambda q:q["cases"][0].update(visible_ids=55),
                         lambda q:q["contrast"].update(both_near_tie=False),
                         lambda q:q.update(assisted=True),
                         lambda q:q.update(evidence_sha256="0"*64)):
            bad = deepcopy(r)
            mutation(bad)
            with self.assertRaises(ValueError):
                audit(files,bad)
        with self.assertRaises(ValueError):
            audit(dict(files,extra=b"{}"),r)


if __name__=="__main__":
    unittest.main()
