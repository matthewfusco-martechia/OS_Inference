"""Model-free checks of the in-memory stager and synthetic event. No build or device."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
import subprocess
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"stage.py"))
M = runpy.run_path(str(HERE/"mock.py"))
PIN = "24b302b38d6179ca6f6be5cd3dd9114f5b1216d26d7fbaa17ee7cab02f13b186"


class Probe(unittest.TestCase):
    combined = HERE.parents[2] / "project-combined"

    @classmethod
    def setUpClass(cls):
        cls.files, cls.record = S["compose"](cls.combined)

    def test_exact_sources_and_opt_in(self):
        self.assertEqual(S["digest"](S["encode"](self.record)),PIN)
        self.assertEqual(S["hashes"](self.files),self.record["files"])
        orig = S["inventory"](self.combined)
        self.assertEqual({k for k,v in orig.items() if self.files[k]!=v},
                         {S["ENTRY"],S["READER"],S["CONTRACT"]})
        self.assertEqual(self.files[S["ENTRY"]].replace(b"try await backgroundProbe(",
                         b"try await combinedContract("), orig[S["ENTRY"]])
        self.assertTrue(self.files[S["CONTRACT"]].startswith(orig[S["CONTRACT"]]))
        self.assertEqual(self.files[S["READER"]].count(b"func releaseBackground("),1)
        for flag in (b"-DOS_PROJECT_COMBINED", b"-DOS_PROJECT_BACKGROUND_RELEASE"):
            self.assertIn(flag, self.files["build.sh"])
        # Parse the generated script without executing it.
        subprocess.run(["/bin/bash","-n"],input=self.files["build.sh"],check=True)

    def test_reject_stale_inventory(self):
        source = S["inventory"](self.combined)
        for key in (S["READER"],S["CONTRACT"],S["HOST"]+"/CheckpointLease.swift",
                    "Sources/OscillaEngine/ProjectBudget.cpp"):
            bad = dict(source)
            bad[key] += b" "
            with patch.dict(S["compose"].__globals__,{"inventory":lambda _:bad}):
                with self.assertRaisesRegex(ValueError,"source inventory"):
                    S["compose"](self.combined)
        with self.assertRaises(ValueError):
            S["once"]("test test","test","unexpected")

    def test_exact_controls_and_stops(self):
        host = self.files[S["CONTRACT"]].decode()
        refs = M["refs"]()
        self.assertEqual([len(r["ids"]) for r in refs],[28,28,7])
        for r in refs:
            self.assertIn(str(r["ids"]),host)
            self.assertIn(r["prompt_sha256"],host)
            self.assertIn(r["cache_sha256"],host)
        refs[0]["ids"][0] = 151645
        with self.assertRaises(ValueError):
            S["replies"]({"refs":lambda:refs})

    def test_mock_audit_boundaries(self):
        r = M["mock"]()
        first, b, chat, replacement, fresh = r["turns"]
        for old,new in [(chat,replacement),(first,fresh)]:
            for k in ("ids","cache_sha256","prompt_sha256","active_tokens"):
                self.assertEqual(old[k],new[k])
        self.assertEqual([x["reused"] for x in r["turns"]], [0,6144,0,0,0])
        self.assertEqual([x["prefix_used"] for x in r["turns"]], [6144,6144,0,0,6144])
        self.assertEqual([x["allocated_bytes"] for x in r["turns"]],
                         [401080320,519045120,542638080,542638080,424673280])
        self.assertEqual(replacement["admission"]["held"],chat["allocated_bytes"])
        self.assertEqual(replacement["admission"]["required"],566231040)
        self.assertEqual(fresh["admission"]["held"],r["retained_charge_bytes"])
        self.assertEqual(fresh["allocated_bytes"],first["allocated_bytes"]+512*46080)
        self.assertEqual(b["admission"]["held"],first["allocated_bytes"])
        a = r["audits"]
        self.assertEqual(a["before"],a["after_stale"])
        self.assertEqual(a["before"],a["after_refusal"])
        self.assertEqual(a["retained"],{"2":a["before"]["2"]})
        self.assertEqual(a["after_challenge"],a["retained"])
        self.assertEqual(a["final"],{s:a["before"][s] for s in ("0","2")})
        self.assertEqual(first["start_ns"],r["clock_ns"])
        self.assertLess(replacement["end_ns"],r["release_ns"])
        self.assertLess(r["release_ns"],r["released_ns"])
        self.assertLess(r["released_ns"],fresh["start_ns"])
        self.assertLess(fresh["end_ns"],r["audited_ns"])


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--combined",type=Path,default=Probe.combined)
    args,remaining = parser.parse_known_args()
    Probe.combined = args.combined
    unittest.main(argv=["test_probe.py",*remaining])
