"""Optional read-only native source tests, with an explicit pinned combined checkout."""
import argparse
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
S=SimpleNamespace(**runpy.run_path(str(HERE/"stage.py")))


class Rendering(unittest.TestCase):
    def test_bound_inputs(self):
        self.assertEqual(S.inventories(combined),S.SOURCES)
        for layout in S.SOURCES:
            original=S.J.render(combined,layout)
            files=S.render(combined,layout)
            for key in ("ProjectPrefix.cpp","Metal.inc","ProjectBudget.cpp","K32.cpp",
                        "LiveAdmission.cpp","PrefixDrain.cpp","WidthAdmission.cpp"):
                self.assertEqual(files[key],original[key])
            for key in ("PrefixBridge.cpp","PrefixBridge.h","PrefixRegistry.cpp","PrefixRegistry.h"):
                self.assertTrue(files[key].endswith(b"\n#else\n"+original[key]+b"#endif\n"))
            self.assertFalse(set(files)&{"SmallUnmap.h","test.cpp","Joint.cpp","mlx/c/private/array.h"})
            self.assertIn(b"#include <mlx/c/private/array.h>",files["TensorCustody.h"])
            self.assertIn(b"o.tensors.invalidate();",files["Owner.cpp"])
            self.assertIn(b"o.offered.creator->cancel(h.chat)",files["Owner.cpp"])
            self.assertIn(b"materialize(arrays)",files["Run.swift"])
            self.assertIn(b"try chat.audit(\"settled\"",files["Run.swift"])
            self.assertIn(b"try need(changed == mutation",files["Run.swift"])
            self.assertIn(b"public-test",files["GateFixture.inc"])
            self.assertEqual(files["Alias.mm"].count(b"fillBuffer:"),2)
            self.assertIn(b"pw_return(token.get(),p,n);",files["Alias.mm"])
            self.assertEqual(files["Run.swift"].count(b"pw_finish("),1)
            self.assertEqual(files["Run.swift"].count(b"pw_end("),1)
            self.assertIn(b"osc_live_begin",files["GateFixture.inc"])
            for flag in (False,True):
                self.assertIn(S.F.digest(layout,flag).encode(),files["Run.swift"])

    def test_source_substitutions(self):
        for parent,key in ((S.J,"Joint.cpp"),(S.T,"CreatorOwner.cpp"),(S.T,"TensorCustody.h")):
            original=parent.render
            def changed(*args):
                value=original(*args)
                value[key]+=b" "
                return value
            with patch.object(parent,"render",changed),self.assertRaises(ValueError):
                S.render(combined,"g64")

    def test_frozen_subgraphs(self):
        with self.assertRaises(ValueError):
            S.render(combined,"mixed")
        files=S.J.render(combined,"g64")
        body=files["Run.swift"].replace(b"try step(proof, 1)",b"try step(proof, 0)")
        with self.assertRaises(ValueError):
            S.swift(body,"g64")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("combined",type=Path)
    combined=parser.parse_args().combined.resolve(strict=True)
    unittest.main(argv=["test_sources.py"])
