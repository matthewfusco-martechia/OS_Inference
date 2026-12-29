"""Offline registered references and synthetic adjuncts. Never run a model."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE/"review.py"))
REFERENCES = HERE.parent/"ProjectSharedAnswers/test_review.py"
if sha256(REFERENCES.read_bytes()).hexdigest() != "7f1ad3a726800a7f3fc7cf57ec29bccc40ad6421430b02de00be11db09133e48":
    raise ValueError("unexpected synthetic fixture source")
F = runpy.run_path(str(REFERENCES))
A,B,T = M["TASKS"]
dump,load = M["encode"],M["read"]


def save(path,x):
    data = dump(x)+b"\n"
    path.write_bytes(data)
    return sha256(data).hexdigest()


def mock_catalog(root, change=None, evaluator=False):
    """Model only the public catalog surfaces consumed by this supplemental audit."""
    bundles = F["fake_chain"](root,change)
    studies = {k:dict(stamp=v,stopped=False,kind="base") for k,v in M["INDEX"].items()}
    cases = F["M"]["references"](M["ROOT"])[0]
    for kind,(key,profile,total) in M["STUDIES"].items():
        folder,pin,stamp = bundles[key]
        target = root/"project-cycle2/evidence"/profile
        target.mkdir(parents=True)
        folder.rename(target/"data")
        folder = target/"data"
        hashes = {p.name:sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
        report = dict(n=32704,profile=profile,complete=True,controls_verified=True,contract_verified=True,
                      verified=total,release_qualified=False,timing_eligible=False,pending=[],failures=[],
                      pin=pin,stamp=stamp,runs=[])
        for i in range(total):
            row = load(folder/f"{i:02}.json")
            tasks = {}
            for e in row["events"]:
                n = e["case"]
                q = F["M"]["score"](e["ids"],cases[n],e["forced"])
                tasks[n] = dict(emitted=len(e["ids"]),processed=e["length"]-e["reused"],
                                reused=e["reused"],active_bytes=e["active_tokens"]*48640,
                                score=dict(correct=q["fields"],exact=q["exact"],stopped=True,
                                           foreign_visible=[],foreign_anywhere=[],malformed_runs=0))
            if evaluator and key=="shared" and i==8:
                tasks[A]["score"]["correct"]["middle"] = False
            result = dict(index=i,failures=[],tasks=tasks,count=len(tasks),exact=len(tasks))
            if key == "packed":
                j,arm=F["M"]["PAIRS"][i]
                result.update(arm=arm,case_index=j,projection=row["projection"])
            report["runs"].append(result)
        meta = dict(kind=kind,pin=pin,evidence=stamp,stopped=False)
        idx = dict(study=meta,files=hashes,report_sha256=save(target/"verified.json",report))
        studies[profile] = dict(kind=kind,registration=pin,stopped=False,stamp=save(target/"index.json",idx))
    return save(root/"project-cycle2/catalog.json",dict(studies=studies))


def simulated(root,pin):
    bank = M["catalog"](root,pin)
    def use_private_fixtures(incoming,_):
        return M["supplements"](incoming, root/"project-cycle2/evidence")
    with patch.dict(M["review"].__globals__,supplements=use_private_fixtures):
        return M["review"](bank)


class Test(unittest.TestCase):
    def test_public_controls(self):
        result=M["review"]()
        self.assertIsNone(result["same_command_pairs"])
        self.assertIsNone(result["natural_both_correct_forward"])
        self.assertTrue(all(x["status"]=="not_supplied" for x in result["sealed"].values()))
        q=result["standalone_forced"]
        self.assertEqual([q["per_profile"][k]["distinct_facts_present"] for k in ("g64","k32")],[5,5])
        self.assertEqual(q["per_profile"]["g64"]["role_fields_present"],6)
        self.assertEqual(q["per_profile"]["g64"]["role_fields_positional"],4)
        self.assertEqual(q["per_profile"]["k32"]["role_fields_positional"],8)
        a,b=q["by_role"][A],q["by_role"][B]
        self.assertEqual(a["fields"]["middle"]["presence"],"recovered")
        self.assertTrue(a["fields"]["middle"]["crosses_chunk"])
        self.assertEqual(a["g64"]["slots"]["private"],[3])
        self.assertEqual(a["fields"]["private"]["ordered"],"recovered")
        self.assertEqual(a["fields"]["private"]["presence"],"kept")
        self.assertEqual(b["first_64_difference"],31)
        self.assertIsNone(b["first_visible_or_stop_difference"])
        self.assertEqual(result["g64_optimizer"]["exact_by_role_both"],{A:False,B:True,"chat":True})
        self.assertEqual(sum(result["g64_optimizer"]["loaded_pairs"].values()),8)
        a,b=(result["cancellation"][x] for x in ("g64","k32"))
        self.assertEqual((a["first_difference_index"],a["first_callback_after_feedback"]),(4,None))
        self.assertEqual((b["first_difference_index"],b["first_distinguishing_delivery"],
                          b["first_callback_after_feedback"],b["logical_rows_after_feedback"]),(21,22,23,32726))

    def test_feedback_before_stop_only(self):
        # A distinguishing last digit followed immediately by EOS has no safe later callback.
        cases={A:dict(field_names=["private"],expected=["111111"]),
               B:dict(field_names=["private"],expected=["111112"])}
        answers={A:[16]*6,B:[16]*5+[17]}
        def run():
            anchor={k:v+[151645]+[220]*(63-len(v)) for k,v in answers.items()}
            return M["cancellation"](cases,{"sim":anchor})["sim"]
        self.assertEqual(run()["first_distinguishing_delivery"],6)
        self.assertIsNone(run()["first_callback_after_feedback"])
        answers[B][0]=17
        self.assertFalse(run()["both_canonical"])
        self.assertIsNone(run()["first_callback_after_feedback"])

    def test_no_assisted_or_missing_stop_credit(self):
        c=dict(field_names=["private"],expected=["111111"])
        score=M["score"]
        self.assertFalse(score(c,[151645]+[16]*6+[220]*57,True)["exact"])
        q=score(c,[16]*6+[220]*58,False)
        self.assertTrue(q["exact"])
        self.assertFalse(q["correct_stop"] or q["literal"])
        self.assertEqual(score(c,[16]*6+[220]+[16]*6+[151645],False)["slots"]["private"],[1,2])
        for invalid in ([16]*6+[151645,21], [True,151645], [0,151645]):
            with self.assertRaises(ValueError):
                score(c,invalid,False)

    def test_forward_retry_reversal_and_optimizer(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)
            pin=mock_catalog(root)
            result=simulated(root,pin)
            self.assertTrue(result["natural_both_correct_both_directions"])
            self.assertIsNone(result["reversed_g64_pair"])
            self.assertTrue(result["within_k32"]["identical_stock_and_packed"])
            self.assertEqual(result["within_k32"]["retried"][1]["receiver"],A)
            self.assertEqual(result["role_indices"][A]["natural_donor"],[8,10,11,13])
            self.assertEqual(result["role_indices"][B]["receiver_cancel_retry"],[8])
            self.assertEqual(result["same_command_pairs"][8]["recovered"],[A])
            self.assertEqual(result["same_command_pairs"][9]["retry"],"deferred_zero")
            self.assertFalse(result["release_qualified"])
            with self.assertRaises(ValueError):
                simulated(root,"0"*64)

    def test_mismatched_role_order_or_task(self):
        row=dict(order=[A,B,T],correct_through_stop={A:False,B:True,T:True},policy="natural")
        for edit in [dict(order=[B,A,T]),dict(policy="forced")]:
            with self.assertRaises(ValueError):
                M["compare_cases"](row,dict(row,**edit))
        self.assertEqual(M["compare_cases"](row,dict(row,correct_through_stop={A:True,B:False,T:True}))["lost"],[B])

    def test_unmatched_failure_preserved(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            base=Path(tmp)
            reg=base/"fixture"
            reg.mkdir()
            files={"plan.json":"a"*64,"00.started":"b"*64}
            h=sha256(dump(files)+b"\n").hexdigest()
            doc=dict(pin=files["plan.json"],n=32704,stamp=h,verified=0,runs=[],contract_verified=False,
                     complete=False,failures=[dict(index=0,reason="interrupted")],pending=list(range(1,14)),
                     profile="sharedk32",release_qualified=False,timing_eligible=False)
            bank={"fixture":("shared-k32",{},doc)}
            def classify():
                save(reg/"index.json",dict(study=dict(pin=doc["pin"],evidence=h,kind="shared-k32",stopped=True),
                     files=files,report_sha256=save(reg/"verified.json",doc)))
                return M["supplements"](bank,base)
            states,links,_,_=classify()
            self.assertFalse(links)
            self.assertEqual(states["shared"]["terminal"][0]["failed_index"],0)
            doc["pending"]=[]
            with self.assertRaises(ValueError):
                classify()

    def test_false_positive_evaluator_or_active_state(self):
        for edit in ("grade","post_stop","cancelled","cache","projection"):
            with self.subTest(edit=edit),TemporaryDirectory(dir=HERE) as tmp:
                def change(key,i,row):
                    events=row["events"]
                    if edit=="post_stop" and (key,i)==("shared",6):
                        events[0]["ids"][-1]=220
                    if edit=="cancelled" and (key,i)==("receiver",4):
                        events[1]["contract"]["after"]["0"]={"active_tokens":32707}
                    if edit=="cache" and (key,i)==("shared",8):
                        events[1]["cache_sha256"]="b"*64
                    if edit=="projection" and (key,i)==("packed",8):
                        row["projection"]["attempts"][-1]["fused"]=0
                root=Path(tmp)
                pin=mock_catalog(root,change,edit=="grade")
                with self.assertRaises(ValueError):
                    simulated(root,pin)


if __name__=="__main__":
    unittest.main()
