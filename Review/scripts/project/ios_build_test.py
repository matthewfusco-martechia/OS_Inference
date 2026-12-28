"""No Xcode, hardware or local output files required."""
from copy import deepcopy
from pathlib import Path
import json
import runpy
import unittest

here = Path(__file__).resolve().parent
lib = runpy.run_path(str(here/"ios_build.py"))
data = json.loads((here.parents[1]/"docs/prefill/project-cycle/evidence/ios-v7.json").read_bytes())


class Build(unittest.TestCase):
    def test_platform(self):
        m = "  platform IOS\n  minos 17.0\n  sdk 27.2\n"
        self.assertEqual(lib["metadata"](m)["sdk"],"27.2")
        for bad in (m+m,m.replace("IOS","IOSSIMULATOR"),m.replace("IOS","MACOS"),m.split("sdk")[0]):
            with self.assertRaises(ValueError):
                lib["metadata"](bad)

    def test_scope(self):
        self.assertEqual(lib["replay"](data)["warnings"],131)
        for item in ("signing","deployed","execution"):
            trial = deepcopy(data)
            trial["settings"][item] = True
            with self.assertRaises(ValueError):
                lib["replay"](trial)
        trial = deepcopy(data)
        trial["artifacts"]["OscillaEngine.o"]["sdk"] = "26.0"
        with self.assertRaises(ValueError):
            lib["replay"](trial)

    def test_missing_or_failed(self):
        ok = lib["SUCCESS"]
        self.assertEqual(lib["warnings"]("other: warning: unknown\n"+ok)["other"],1)
        for x in ("running","A: error: compile failed\n"+ok):
            with self.assertRaises(ValueError):
                lib["warnings"](x)


if __name__=="__main__":
    unittest.main()
