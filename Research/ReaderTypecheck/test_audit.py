"""Perturb the public typecheck evidence. No compiler or model required."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

A = runpy.run_path(str(Path(__file__).with_name("audit.py")))


class Reader(unittest.TestCase):
    def setUp(self):
        self.data = A["evidence"]()

    def reject(self, *path, value):
        data = deepcopy(self.data)
        item = data
        for k in path[:-1]:
            item = item[k]
        item[path[-1]] = value
        with self.assertRaises(ValueError):
            A["audit"](data)

    def test_typing_only(self):
        result = A["audit"](self.data)
        self.assertEqual(result["roles"], ["untouched","sham","cap"])
        self.assertFalse(result["model"])
        self.assertFalse(result["permission"])
        self.assertTrue(all(x > 0 for x in result["module_files"]))

    def test_order(self):
        self.reject("roles", value=self.data["roles"][::-1])
        self.reject("commands", value=self.data["commands"][:-1])
        self.reject("commands", 2, 1, value=False)
        self.reject("commands", 0, 2, value=1)
        for k in self.data["exits"]:
            self.reject("exits", k, value=1)

    def test_bound(self):
        self.reject("source_digest", value="0"*64)
        self.reject("previous", value="accepted")
        self.reject("decision", value="ready")
        for k in self.data["claims"]:
            self.reject("claims", k, value=True)

    def test_guards(self):
        self.reject("cpu", 3, 0, value=64)
        self.reject("gpu", 0, value=16)
        self.reject("swaps_delta", 1, value=1)
        self.reject("guards", value=13)
        self.reject("survey", "qualifies_for_model", value=True)
        self.reject("survey", "stable_ns", value=299_999_999_999)

    def test_reordered_transitions(self):
        for group in ("module_transitions", "scratch_transitions"):
            a,b,c,d = self.data[group]
            self.reject(group, value=[a,c,b,d])
            self.reject(group, value=[a,b,d])
            self.reject(group, 3, "root", value=10000)
            self.reject(group, 1, "bases", 0, value=b["bases"][1])
            self.reject(group, 2, "seals", 1, value=b["seals"][1])
            self.reject(group, 3, "seals", 0, value=a["seals"][0])
            self.reject(group, 1, "seals", 2, value=10001)

    def test_content(self):
        self.reject("scratch_transitions", 0, "markers", 1, value=True)
        self.reject("scratch_transitions", 2, "markers", 0, value=False)
        self.reject("module_transitions", 3, "by_kind", 2, value={})
        self.reject("module_transitions", 2, "counts", 0, value=0)
        self.reject("module_transitions", 1, "counts", 2, value=1)
