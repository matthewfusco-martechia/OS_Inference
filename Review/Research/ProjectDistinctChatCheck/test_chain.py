"""Exercise the public importer end to end on a temporary chain of synthetic receipts."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent


class Chain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture=runpy.run_path(str(HERE/"test_study.py"),init_globals={"TOKENIZER":TOKENIZER})
        cls.fixture=fixture["Distinct"]
        cls.addClassCleanup(cls.fixture.doClassCleanups)
        cls.fixture.setUpClass()
        temp=TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.bank=Path(temp.name).resolve()/"bank"
        cls.c=runpy.run_path(str(HERE.parent/"ProjectOutcomes/catalog.py"))
        local=patch.dict(cls.c["replay"].__globals__,EVIDENCE=cls.bank)
        local.start()
        cls.addClassCleanup(local.stop)
        for i,(path,pin,receipt) in enumerate([cls.fixture.control,*cls.fixture.priors]):
            meta=dict(kind="retained" if i else "background",pin=pin,evidence=receipt,stopped=False)
            cls.c["add"](cls.bank,"parent-"+str(i),meta,path,TOKENIZER)

    def setUp(self):
        self.trial=self.fixture("test_control_replacement_and_cancellation")
        self.addCleanup(self.trial.doCleanups)
        self.trial.setUp()

    def sealed(self,stop):
        f=self.trial
        if stop:
            f.write("00.started",dict(index=0,pin=f.pin,profile="fresh-t0",previous=f.pin))
        else:
            f.populate()
        result=f.study.seal(f.folder,f.pin,f.out)
        return dict(kind="distinct-chat",pin=f.pin,evidence=result["stamp"],stopped=stop)

    def test_all_parents_and_complete_run(self):
        meta=self.sealed(False)
        archived=self.c["add"](self.bank,"synthetic",meta,self.trial.out,TOKENIZER)
        child=self.bank/"synthetic"
        self.assertEqual(self.c["receipt"]((child/"index.json").read_bytes()),archived)
        result=self.c["parse"]((child/"verified.json").read_bytes())
        self.assertEqual(result["matched_ids"],467)
        self.assertTrue(result["contract_verified"])
        self.assertFalse(result["timing_eligible"] or result["release_qualified"])
        self.assertEqual(self.c["parse"]((child/"summary.json").read_bytes())["matched_ids"],467)
        duplicate=self.bank/"duplicate"
        copytree(self.bank/"parent-2",duplicate)
        try:
            with self.assertRaisesRegex(ValueError,"ambiguous"):
                self.c["verify"](child,archived,TOKENIZER)
        finally:
            duplicate.rename(self.bank.parent/"unused")

    def test_interrupted_receipt_cannot_earn_credit(self):
        meta=self.sealed(True)
        self.c["add"](self.bank,"incomplete",meta,self.trial.out,TOKENIZER)
        record=self.c["parse"]((self.bank/"incomplete"/"verified.json").read_bytes())
        self.assertFalse(record["contract_verified"] or record["complete"])
        self.assertEqual(record["matched_ids"],0)
        with self.assertRaisesRegex(ValueError,"invalid distinct-chat status"):
            self.c["replay"](self.trial.out,dict(meta,stopped=False),TOKENIZER)

    def test_raw_log_and_unknown_attempt_are_excluded(self):
        meta=self.sealed(False)
        for name in ("private.stderr","06.started","00.started.extra"):
            extra=self.trial.out/name
            extra.write_text("{}",encoding="ascii")
            with self.assertRaisesRegex(ValueError,"inventory"):
                self.c["entries"](self.trial.out,meta["kind"],True)
            extra.rename(self.trial.folder.parent/name)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--tokenizer",required=True,type=Path)
    args,rest=p.parse_known_args()
    TOKENIZER=args.tokenizer
    unittest.main(argv=["test_chain.py",*rest])
