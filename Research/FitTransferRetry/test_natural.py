"""Offline compiler parsing and synthetic phase gate. No engine execution."""
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE/"natural.py"))
X = R["X"]
T = runpy.run_path(str(HERE.parent/"FitTransfer/test_review.py"))


class Natural(unittest.TestCase):
    def test_source(self):
        files = R["V"]["compose"](REPO)[0]
        output = R["overlay"](files)
        self.assertEqual(X["pin"]({k:X["digest"](v) for k,v in output.items()}), R["TEMPLATE"])
        self.assertEqual({k for k in files if files[k] != output[k]},
                         {R[k] for k in ("CLI", "ENGINE", "READER", "SESSION")})
        self.assertIn(b"guard false /* NATURAL_PHASE_DISABLED */",output[R["CLI"]])
        with TemporaryDirectory() as tmp:
            for k,v in output.items():
                path = Path(tmp)/k
                path.parent.mkdir(exist_ok=True,parents=True)
                path.write_bytes(v)
            subprocess.run(["swiftc","-frontend","-parse",*[k for k in output if k.endswith(".swift")]],
                           cwd=tmp, check=True)
            subprocess.run(["clang++","-fsyntax-only","-std=c++17","-ISources/OscillaEngine/include",
                            R["ENGINE"]],cwd=tmp,check=True)
        files[R["ENGINE"]] += b" "
        with self.assertRaises(ValueError):
            R["overlay"](files)

    def test_schedule(self):
        with TemporaryDirectory() as tmp:
            auth, plan, report = T["panel"](Path(tmp).resolve())
            w = T["writer"](Path(tmp).resolve()/"data", X["_accept"](plan,report,auth))
            for i in range(21):
                w.add(i)
                if i in (0,19):
                    partial = w.s.replay(w.root,w.pin,w.evidence(),partial=True)
                    with self.assertRaises(ValueError):
                        R["gate"](partial,w.pin,w.evidence())
                    w.s.data = w.s.synthetic.copy()
            doc = w.s.replay(w.root,w.pin,w.evidence())
            R["gate"](doc,w.pin,w.evidence())
            with self.assertRaises(ValueError):
                R["gate"](doc,w.pin,"0"*64)
            doc["cases"][12]["mode"] = "fit"
            with self.assertRaises(ValueError):
                R["gate"](doc,w.pin,w.evidence())


if __name__ == "__main__":
    REPO = Path(sys.argv.pop(1)).resolve(strict=True)
    unittest.main()
