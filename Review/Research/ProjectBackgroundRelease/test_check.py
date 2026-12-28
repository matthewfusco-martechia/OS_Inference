"""Integrity tests without a compiler, model, engine checkout or live device."""
from pathlib import Path
from copy import deepcopy
import json
import runpy
import tempfile
import unittest

C=runpy.run_path(str(Path(__file__).with_name("check.py")))
HERE=C["HERE"]


class Safety(unittest.TestCase):
    def test_results_are_for_the_current_overlay(self):
        result=json.loads(C["read"](HERE/"results.json"))
        check=C["compare"]
        check(result)
        self.assertEqual(len(result["readers"]),len(C["READERS"]))
        for record in result["readers"]:
            self.assertEqual(record["experiment"],C["digest"](C["read"](HERE/"Release.swift")))
            self.assertEqual(record["kind"],C["READERS"][record["parent"]])
            self.assertEqual(record["storage"],C["STORAGE"])
            check(dict(result,readers=[record]))
            with self.assertRaises(ValueError):
                check(dict(result,readers=[record,record]))
        for field in ("staged","experiment","fixture","storage","parent","result"):
            wrong=deepcopy(result)
            wrong["readers"][0][field]="changed"
            with self.assertRaises(ValueError):
                check(wrong)
        for altered in (dict(eligible_for_release=True),dict(device_tested=True),dict(readers=[])):
            with self.assertRaises(ValueError):
                check(dict(result,**altered))

    def test_full_source_check_is_separate(self):
        raw=C["read"](HERE/"typecheck.json")
        self.assertEqual(C["digest"](raw),"60b06ce4885d52da39448c4306f153b4f4b1a0bb39d95434c5f522c1c08b0fd4")
        t=json.loads(raw)
        r=json.loads(C["read"](HERE/"results.json"))["readers"][0]
        self.assertFalse(t["linked"] or t["device_tested"])
        self.assertEqual(t["checked"],["off","on"])
        for k in ("parent","staged","experiment","storage"):
            self.assertEqual(t[k],r[k])

    def test_unknown_reader_fails_before_injection(self):
        with tempfile.TemporaryDirectory() as temp:
            kit=Path(temp)/C["KIT"]
            kit.mkdir(parents=True)
            (kit/"ProjectReader.swift").write_text(C["FIELDS"])
            (kit/"ProjectStorage.swift").write_text("changed")
            with self.assertRaisesRegex(ValueError,"source changed"):
                C["render"](Path(temp))
        with self.assertRaisesRegex(ValueError,"ambiguous"):
            C["section"]("abac","a","c")


if __name__=="__main__":
    unittest.main()
