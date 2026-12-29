"""Pure source tests. Does not invoke a compiler or a process."""
from pathlib import Path
import runpy
import unittest

C=runpy.run_path(str(Path(__file__).with_name("check.py")))


class Extraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=C["authenticated"]()["render"]()
        cls.f=C["sources"](cls.raw)

    def test_expected_digests_and_header_bytes(self):
        self.assertEqual(C["digest"](self.f),C["EXTRACTED"])
        self.assertEqual(C["digest"](C["harness"]()),C["HARNESS"])
        for p in C["HEADERS"]:
            self.assertEqual(self.raw[p],self.f[Path(p).name])

    def test_mutated_bindings_and_hosts(self):
        for p in list(C["HEADERS"])+[C["METAL"],C["METHODS"],
                C["ENGINE"]+"ProjectPrefix.cpp","Research/ProjectSession/VetoControl.swift",
                "Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift"]:
            with self.subTest(entry=p), self.assertRaises(ValueError):
                C["sources"]({**self.raw,p:self.raw[p]+b"\n"})
        with self.assertRaises(ValueError):
            C["sources"]({p:b for p,b in self.raw.items() if p!=C["WARM"]})

    def test_host_entrypoints_verbatim(self):
        original=self.raw[C["METHODS"]]
        entry=self.f["engine.inc"]
        self.assertIn(entry.split(b"static bool generate(")[0],original)
        self.assertIn(entry[entry.index(b"static bool generate("):],original)
        for method in (b"projectDecode(",b"dynamicDecode(",b"state->permit(",
                       b"state->completed(ok)",b"cut.open(",b"cut.close()",
                       b"if (!after(context,request,delivered,resume)) return false;"):
            self.assertEqual(entry.count(method),1)
        self.assertNotIn(b"#include <sys/",entry)
        self.assertNotIn(b"makeMetal",entry)

    def test_exact_boundary_decisions(self):
        original=self.raw[C["METAL"]]
        self.assertIn(self.f["initial.inc"],original)
        self.assertIn(self.f["final.inc"],original)
        a,b=b"if (check->boundary(",b"})) return abandon(i+1);"
        sub=lambda raw:raw.split(a,1)[1].split(b,1)[0]
        actual=sub(original).replace(b"[cb commit];",b"cb.status = InFlight;").replace(
            b"[cb waitUntilCompleted];",b"drainPart(i+1);")
        self.assertEqual(actual,sub(self.f["loop.inc"]))
        for call in (b"check->cut->take(",b"check->cut->save(",b"quiet(justDrained)",
                     b"quiet(false)",b"MTLCommandBufferStatusCompleted && !cb.error"):
            self.assertEqual(self.f["initial.inc"].count(call),1)

    def test_anchor_substitution(self):
        text=self.raw[C["METAL"]].decode()
        for key in ("        unsigned lower=0;", "return abandon(i+1);", "return abandon(40);",
                    "check->cut->take(", "check->cut->save(", "                cb = [queue commandBuffer];",
                    "                        [cb waitUntilCompleted];"):
            self.assertIn(key,text)
            with self.assertRaises(ValueError):
                C["guards"](text.replace(key,"changed"))
        with self.assertRaises(ValueError):
            C["guards"](text+text)

    def test_no_claim_with_missing_cases(self):
        for k,v in C["COUNTS"].items():
            for n in (v-1,v+1,float(v),True):
                with self.assertRaises(ValueError):
                    C["validate"]({**C["COUNTS"],k:n})
        with self.assertRaises(ValueError):
            C["validate"]({**C["COUNTS"],"admission":True})

    def test_external_reader_obligations(self):
        reader=self.raw["Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift"]
        self.assertIn(b"withExtendedLifetime((mapping, tensors, bridge))",reader)
        line=reader.split(b"try trace.drain(",1)[1].split(b"if resume {",1)[0]
        self.assertLess(line.index(b"try liveOpportunity"),line.index(b"try checkpoint()"))
        prefix=self.raw[C["ENGINE"]+"ProjectPrefix.cpp"]
        self.assertIn(b'p->owner == model && p->complete() == reused',prefix)
        self.assertIn(b"p->match(scope, prompt, count, shareable, width) == reused",prefix)
        # The combined-only raw resume route is not a short chat entry.
        r=prefix.split(b'extern "C" bool osc_probe_resume_project(',1)[1]
        self.assertIn(b"(count == 8192 || count == 32704)",r)


if __name__=="__main__":
    unittest.main()
