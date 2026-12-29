"""The follow-up clock and both merge screens are separate from stock acceptance."""
from hashlib import sha256
from pathlib import Path
import runpy
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent
REPORT = runpy.run_path(str(ROOT / "report.py"))
ARCHIVE = REPORT["B"]
FIX = runpy.run_path(str(ROOT.parent / "ProjectFollowUpReview/test_probe.py"))
WRAP = runpy.run_path(str(ROOT.parent / "ProjectFollowUpReview/replay.py"))
pack = FIX["P"]["compact"]


class Diagnostics(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name).resolve()
        rows, plan, _, _ = FIX["fixture"]()
        raw = pack(plan) + b"\n"
        self.pin = sha256(raw).hexdigest()
        for r in rows:
            r["pin"] = self.pin
        self.data = b"".join(pack(x) + b"\n" for x in rows)
        self.ev = sha256(self.data).hexdigest()
        self.meta = dict(kind="follow-up", pin=self.pin, evidence=self.ev, stopped=False)
        (self.d/"plan.json").write_bytes(raw)
        (self.d/"rows.jsonl").write_bytes(self.data)
        (self.d/"seal.sha256").write_text(self.ev+"\n")

    def test_export(self):
        out = WRAP["replay"](self.d, self.pin, self.ev)
        self.assertFalse(out["original_gate_replaced"])
        self.assertAlmostEqual(out["stock_visible_ms"], 424.070541)
        block = REPORT["follow_up_details"]("example", out)
        self.assertIn("424.1 ms", block)
        self.assertIn("original 424 ms miss", block)
        self.assertNotIn("native_return", block)
        with self.assertRaises(ValueError):
            REPORT["follow_up_details"]("example", dict(out, original_gate_replaced=True))
        data = ARCHIVE["generate"](self.d, self.meta, self.d/"absent")
        self.assertEqual(len(data), 3)
        rows = [ARCHIVE["parse"](v) for v in self.data.splitlines()]
        clocks = REPORT["ACCOUNT"]["summarize"]("follow-up", ["rows.jsonl"], lambda _: rows)
        self.assertEqual(len(clocks["windows"]), 3)
        self.assertEqual(sum(x[2] for x in clocks["windows"]), 96*10**9)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            REPORT["ACCOUNT"]["summarize"]("follow-up", ["rows.jsonl"], lambda _: rows[:1])

    def test_evidence(self):
        for p, e in [(self.pin, "a"*64), ("b"*64, self.ev)]:
            with self.assertRaises(ValueError):
                WRAP["replay"](self.d, p, e)
        path = self.d/"notes.log"
        path.write_bytes(b"forbidden")
        with self.assertRaises(ValueError):
            ARCHIVE["entries"](self.d, "follow-up", True)
        with self.assertRaises(ValueError):
            WRAP["replay"](self.d, self.pin, self.ev)
        path.unlink()
        seal = self.d/"seal.sha256"
        seal.write_text(self.ev)
        with self.assertRaises(ValueError):
            WRAP["replay"](self.d, self.pin, self.ev)
        with self.assertRaises(ValueError):
            ARCHIVE["entries"](self.d, "follow-up", True)
        seal.unlink()
        seal.symlink_to(self.d/"plan.json")
        with self.assertRaises(ValueError):
            WRAP["replay"](self.d, self.pin, self.ev)

    def test_instrumented_trial_keeps_the_control_and_overlapping_intervals(self):
        spec=runpy.run_path(str(ROOT.parent/"ProjectFollowUpCompile/test_follow.py"))
        rows,frozen,pin,_=spec["fixture"]()
        data=b"".join(pack(row)+b"\n" for row in rows)
        seal=sha256(data).hexdigest()
        (self.d/"plan.json").write_bytes(pack(frozen)+b"\n")
        (self.d/"rows.jsonl").write_bytes(data)
        (self.d/"seal.sha256").write_text(seal+"\n")
        kind="follow-compile"
        meta=dict(kind=kind,pin=pin,evidence=seal,stopped=False)
        ARCHIVE["generate"](self.d,meta,self.d/"absent")
        result=ARCHIVE["replay"](self.d,meta,self.d/"absent")
        html=REPORT["decode_probe"]({"sample":(kind,{},result)})
        for term in ("124.070542 ms","422.000 ms","202.251 ms","Test a separate preparation step",
                     "original 424.071 ms miss"):
            self.assertIn(term,html)
        clocks=REPORT["ACCOUNT"]["summarize"](kind,["rows.jsonl"],lambda _: rows)
        self.assertEqual(len(clocks["windows"]),3)
        for change in (dict(threshold_crossed=False),dict(promotion=True),dict(missing_gate_ns=124070541),
                       dict(first=dict(result["first"],incomplete_gpu=1))):
            with self.assertRaises(ValueError):
                REPORT["follow_compile"]("sample",dict(result,**change))
        rows[0]["trace"]["commands"][0]=[0]*6
        raw=spec["D"]["review"](rows,frozen,pin,spec["fixture"]()[-1])
        self.assertIn("Incomplete attribution",REPORT["follow_compile"]("sample",dict(raw,evidence_sha256=seal)))

    def test_layout_lifetime_is_neither_a_budget_grant_nor_a_timing(self):
        harness=runpy.run_path(str(ROOT.parent/"ProjectPrefixDevice/test_probe.py"))
        frozen,pin,_,rows=harness["cases"]()
        for f in self.d.iterdir():
            f.unlink()
        dump=harness["dump"]
        data=dump(rows)
        seal=sha256(data).hexdigest()
        (self.d/"plan.json").write_bytes(dump(frozen))
        (self.d/"steps.json").write_bytes(data)
        (self.d/"seal.sha256").write_text(seal+"\n")
        kind="prefix-device"
        meta=dict(kind=kind,pin=pin,evidence=seal,stopped=False)
        artifacts=ARCHIVE["generate"](self.d,meta,self.d/"absent")
        result=ARCHIVE["parse"](artifacts["verified.json"])
        page=lambda r: REPORT["warmed"]({"sample":(kind,{},r)})
        for term in ("rejected","960 finalizers","92.5 MiB","zero live bytes"):
            self.assertIn(term,page(result))
        timeline=REPORT["ACCOUNT"]["summarize"](kind,["steps.json"],lambda _: rows)
        self.assertEqual(timeline["windows"],[(101,102,1),(103,104,1)])
        for change in (dict(timing_eligible=True),dict(grant_bytes=1),dict(model=0),
                       dict(mlx_finalizers=959),dict(successful_unmaps=3)):
            with self.assertRaises(ValueError):
                page(dict(result,**change))
        (self.d/"rows.jsonl").write_bytes(data)
        with self.assertRaises(ValueError):
            ARCHIVE["entries"](self.d,kind,True)

    def test_matched_decoder_series(self):
        base=ROOT.parent
        verify=runpy.run_path(str(base/"ProjectShuffleReview/test_review.py"))
        collect=runpy.run_path(str(base/"ProjectShuffleRun/probe.py"))
        plan,rows=verify["synthetic"]()
        opened,closed=dict(rows[0]["start"]),dict(rows[-1]["end"])
        for key in ("monotonic_ns","unix_ns"):
            opened[key]-=1000
            closed[key]+=1000
        folder=self.d/"decoder"
        folder.mkdir()
        data=b"".join(map(collect["encode"],rows))
        _,seal=collect["seal"](plan,rows[0]["pin"],data,opened,closed)
        for key,record in (("plan.json",collect["encode"](plan)),("rows.jsonl",data),("seal.json",seal)):
            (folder/key).write_bytes(record)
        meta=dict(kind="shuffle-run",pin=rows[0]["pin"],evidence=sha256(seal).hexdigest(),stopped=False)
        result=ARCHIVE["generate"](folder,meta,folder/"unused")
        full=ARCHIVE["parse"](result["verified.json"])
        view=REPORT["decoder_screen"]("demo",full)
        for key in ("1,346","17,640","75.54","59 of 63","Eligible for official comparison"):
            self.assertIn(key,view)
        probe=verify["review"](*verify["synthetic"]((-20,)*6))
        self.assertIn("Hold",REPORT["decoder_screen"]("demo",probe))
        times=REPORT["ACCOUNT"]["summarize"]("shuffle-run",["rows.jsonl"],lambda _: rows)
        self.assertEqual(len(times["windows"]),15)
        (folder/"test.bin").write_bytes(b"x")
        with self.assertRaises(ValueError):
            ARCHIVE["entries"](folder,"shuffle-run")

    def test_merge_decision(self):
        r = dict(allow_full_comparison=False, stock_batch_us=450, candidate_batch_us=383,
                 wins=400, pairs=504, compared_bf16=232243200, positions=63, saved_batch_us=67)
        def block():
            return REPORT["decode_probe"]({"demo": ("shuffle", {}, r)})
        self.assertIn("SIMD shuffle", block())
        self.assertIn("missed the 100 µs minimum", block())
        r.update(saved_batch_us=101, candidate_batch_us=349)
        self.assertIn("consistency checks", block())
        r.update(allow_full_comparison=True)
        self.assertIn("Eligible to test", block())
        self.assertNotIn("missed the 100 µs minimum", block())


class JointWitness(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name).resolve()
        self.bank=self.base/"evidence"
        self.fake=self.base/"unused"
        fixtures=runpy.run_path(str(ROOT.parent/"ProjectPrefixJoint/test_joint.py"))
        source=fixtures["folder"](self.base/"small",*fixtures["parent"]())
        prior=fixtures["J"].prerequisite(*source)
        self.data,pin,stamp=fixtures["folder"](self.base/"full",*fixtures["joint"](prior))
        self.meta=dict(kind="prefix-joint",pin=pin,evidence=stamp,stopped=False)
        local=patch.dict(ARCHIVE["replay"].__globals__,EVIDENCE=self.bank)
        local.start()
        self.addCleanup(local.stop)
        device=dict(kind="prefix-device",pin=source[1],evidence=source[2],stopped=False)
        ARCHIVE["add"](self.bank,"small",device,source[0],self.fake)
        self.catalog=self.base/"catalog.json"
        self.catalog.write_bytes(ARCHIVE["all_studies"](self.bank,self.fake))

    def test_replay_requires_cataloged_prerequisite(self):
        def run():
            ARCHIVE["generate"](self.data,self.meta,self.fake)
        small=self.bank/"small"
        raw=self.catalog.read_bytes()
        for change in (None,{"stamp":"0"*64},{"registration":"0"*64},{"stopped":True}):
            cat=ARCHIVE["parse"](raw)
            if change is None:
                del cat["studies"]["small"]
            else:
                cat["studies"]["small"].update(change)
            self.catalog.write_bytes(ARCHIVE["encode"](cat))
            with self.assertRaises(ValueError):
                run()
        self.catalog.write_bytes(raw)
        for name in ("verified.json","index.json","data/steps.json","data/seal.sha256"):
            f=small/name
            data=f.read_bytes()
            f.write_bytes(data+b" ")
            with self.assertRaises(ValueError):
                run()
            f.write_bytes(data)
        small.rename(self.base/"removed")
        with self.assertRaisesRegex(ValueError,"missing or ambiguous"):
            run()

    def test_narrow_lifetime_report(self):
        ARCHIVE["add"](self.bank,"full",self.meta,self.data,self.fake)
        raw=ARCHIVE["all_studies"](self.bank,self.fake)
        self.catalog.write_bytes(raw)
        pin=ARCHIVE["receipt"](raw)
        bank=REPORT["load"](pin,self.base)
        page=REPORT["warmed"](bank)
        for text in ("30,660 active rows","30,720-row allocation","separate synthetic acknowledgment",
                     "1,555.0 MiB","zero live bytes","evidence/small/","evidence/full/"):
            self.assertIn(text,page)
        self.assertEqual(REPORT["ACCOUNT"]["combine"](bank)["groups"],{"Mapping lifetime probes":[6,6]})
        kind,s,result=bank["full"]
        with self.assertRaises(ValueError):
            REPORT["warmed"]({"full":bank["full"]})
        for change in (dict(grant_bytes=1),dict(timing_eligible=True),dict(model=0),
                       dict(parent_evidence="0"*64),dict(registry_takes=3),dict(withheld_acks=0),
                       dict(max_observed_bytes=dict(result["max_observed_bytes"],wait4_peak_rss=4<<30))):
            with self.assertRaises(ValueError):
                REPORT["warmed"](dict(bank,full=(kind,s,dict(result,**change))))
        with self.assertRaises(ValueError):
            ARCHIVE["validate_meta"](dict(self.meta,stopped=True))
        steps=ARCHIVE["parse"]((self.data/"steps.json").read_bytes())
        with self.assertRaises(ValueError):
            REPORT["ACCOUNT"]["summarize"](kind,["steps.json"],lambda _: steps[::-1])
        parent=self.bank/"small/data/seal.sha256"
        parent.write_bytes(b"0"*64+b"\n")
        with self.assertRaises(ValueError):
            REPORT["load"](pin,self.base)


if __name__ == "__main__":
    unittest.main()
