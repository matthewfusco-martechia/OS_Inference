from copy import deepcopy
from pathlib import Path
import runpy
import unittest

A = runpy.run_path(str(Path(__file__).with_name("audit.py")))


class Syntax(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = A["evidence"]()

    def reject(self, *trail, value):
        d = deepcopy(self.d)
        obj = d
        for k in trail[:-1]:
            obj = obj[k]
        obj[trail[-1]] = value
        with self.assertRaises(ValueError):
            A["audit"](d)

    def test_observation(self):
        r = A["audit"](self.d)
        self.assertEqual(r["compiler_exits"], [0,0])
        self.assertEqual([r["fixed"],r["natural"]], [0,0])
        self.assertIs(r["authorized"],False)

    def test_discovery(self):
        self.reject("discovery","checks_started",value=1)
        self.reject("mirror_exact",value=11)
        self.reject("original_sources",value=6)
        self.reject("staged_sources",value=11)

    def test_source_order(self):
        manifest = self.d["manifest"]
        reordered = manifest.copy()
        reordered[0],reordered[1] = reordered[1],reordered[0]
        self.assertEqual(A["serialize"](dict(reordered)), A["serialize"](dict(manifest)))
        self.reject("manifest",value=reordered)
        self.reject("manifest",0,1,value="0"*64)
        self.reject("manifest",4,value=manifest[5])
        for key in ("tools","disabled","base","arguments"):
            self.reject(key,value="1"*64)

    def test_arguments(self):
        self.reject("commands",value=self.d["commands"][::-1])
        self.reject("commands",0,"argv",value=["sh","build.sh"])
        self.reject("commands",0,"argv",1,value="-emit-object")
        self.reject("commands",1,"argv",1,value="-c")

    def test_incomplete(self):
        self.reject("commands",value=self.d["commands"][:-1])
        self.reject("commands",1,"status",value=False)
        self.reject("commands",0,"diagnostics",value=1)
        for k in self.d["exits"]:
            self.reject("exits",k,value=1)

    def test_guards(self):
        self.reject("survey","stable_ns",value=299_999_999_999)
        self.reject("gpu",1,value=16)
        self.reject("cpu",1,1,value=64)
        self.reject("guards",value=10)
        self.reject("swaps_delta",0,value=1)
        self.reject("temporary_markers",0,0,value=True)

    def test_no_promotion(self):
        for k in self.d["claims"]:
            self.reject("claims",k,value=True)
        for k in self.d["coverage"]:
            self.reject("coverage",k,value=1)
        self.reject("decision",value="promote")

    def test_exact_prior(self):
        self.reject("first","compiler",1,value=0)
        self.reject("first","supervisor",value=0)
        self.reject("first","acceptance",value=0)
        self.reject("first","marker_bytes",value=1)
        self.reject("first","replay_exit",value=1)
        self.reject("first","decision",value="syntax_only")
        self.reject("module_markers",1,1,value=True)
        self.reject("module_markers",2,0,value=not self.d["module_markers"][1][0])

    def test_pre_submit(self):
        self.reject("refused",value=[])
        self.reject("refused",0,"compiler",value=0)
        self.reject("refused",0,"submitted",value=True)
        self.reject("refused",0,"delta",value=[0,0])
        self.reject("refused",0,"accepted",value=0)
