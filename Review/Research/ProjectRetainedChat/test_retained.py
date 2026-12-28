"""In-memory CPU checks only. No Swift invocation, build, native session or model."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
import subprocess
import unittest


HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"stage.py"))
F = runpy.run_path(str(HERE/"fixture.py"))
D = runpy.run_path(str(HERE.parent/"ProjectCombinedCheck/design.py"))
M = S["M"]
PIN = "2cb44321e6ac441625f90bae527850910de90b6d643f5bc3d6368c55a3c00005"


class Retained(unittest.TestCase):
    combined = HERE.parents[2]/"project-combined"

    @classmethod
    def setUpClass(cls):
        cls.parent,_ = S["G"]["compose"](cls.combined)
        cls.files,cls.manifest = S["compose"](cls.combined)

    def test_scoped_delta(self):
        self.assertEqual(S["digest"](S["encode"](self.manifest)),PIN)
        self.assertEqual(set(self.files),set(self.parent))
        self.assertEqual({k for k in self.files if self.parent[k]!=self.files[k]},
                         {S["READER"],S["ENTRY"],S["CONTRACT"],"build.sh"})
        self.assertEqual(self.files["build.sh"].replace(b"-DOS_PROJECT_RETAINED_CHAT ",b""),
                         self.parent["build.sh"])
        subprocess.run(["/bin/bash","-n"],input=self.files["build.sh"],check=True)
        old = self.parent[S["READER"]].decode()
        new = self.files[S["READER"]].decode()
        self.assertIn("guard authorization != nil, project == nil, branches.isEmpty",new)
        a = "        func pollLayers("
        b = "// Appended in the isolated reader experiment"
        self.assertEqual(old[old.index(a):old.index(b)],new[new.index(a):new.index(b)])
        with self.assertRaises(ValueError):
            S["reader"](old.replace("project == nil, branches.isEmpty,","true,"))

    def test_inert_extraction(self):
        r = F["render"](self.combined)
        actual = self.files[S["READER"]].decode()
        for begin, end in (("func serve(_ chat:","func pollLayers("),
                           ("func claimLane(","package func auditBranch("),
                           ("func generateRetained(","private func retainedBoundary()")):
            text = actual[actual.index(begin):actual.index(end)]
            self.assertIn(text.rstrip(),r)
        self.assertEqual(r.count("func generateRetained("),1)
        self.assertIn("denied { try equal.invoke() }",r)
        self.assertNotIn("import MLX",r)

    def test_verified_control_streams_and_interruption(self):
        refs = M["M"]["refs"]()
        old = M["old_chat"]()
        self.assertNotEqual(old["cache_sha256"],refs[2]["cache_sha256"])
        self.assertEqual(old["ids"][:7],refs[2]["ids"])
        host = self.files[S["CONTRACT"]].decode()
        for ref in refs+[old]:
            self.assertIn(str(ref["ids"]),host)
            self.assertIn(ref["cache_sha256"],host)
        for mode in M["PROFILES"]:
            r = M["mock"](mode)
            turns = r["turns"]
            self.assertEqual([t["slot"] for t in turns],[0,1,2,0,2]+([] if mode=="cancel-agent" else [1]))
            a,t = turns[3:5]
            self.assertEqual(r["interrupt"]["offer_ns"],t["start_ns"])
            self.assertLess(a["start_ns"], t["start_ns"])
            self.assertLess(t["end_ns"],a["end_ns"])
            if mode!="layer":
                self.assertLess(a["token_times_ns"][7],t["start_ns"])
            resume = r["interrupt"]["resume_ns"]
            if mode=="cancel-agent":
                self.assertIsNone(resume)
                self.assertEqual(len(a["ids"]),8)
            else:
                self.assertLess(t["end_ns"],resume)
                self.assertLess(resume,a["token_times_ns"][r["interrupt"]["ordinal"]])
            for i,turn in enumerate(turns):
                ref = old if i==2 else refs[turn["slot"]]
                stop = 8 if i==3 and mode=="cancel-agent" else 4 if i==4 and mode=="cancel-chat" else None
                self.assertEqual(turn["ids"],ref["ids"][:stop])
                self.assertEqual(turn["status"],"cancelled" if stop else "committed")
                self.assertEqual(turn["cache_sha256"],None if stop else ref["cache_sha256"])
                self.assertEqual(turn["active_tokens"],None if stop else ref["active_tokens"])
                self.assertEqual(len(turn["token_times_ns"]),len(turn["ids"]))
            expected = old if mode=="cancel-chat" else refs[2]
            for k in ("after_interrupt","final"):
                self.assertEqual(r["audits"][k]["2"]["cache_sha256"],expected["cache_sha256"])
            self.assertEqual(r["audits"]["retained"],r["audits"]["after_denials"])
            self.assertEqual(set(r["audits"]["final"]),{"2"} if mode=="cancel-agent" else {"0","1","2"})

    def test_combined_ledger(self):
        for mode in M["PROFILES"]:
            r = M["mock"](mode)
            p = [x["admission"] for x in r["turns"]]
            # Recompute with the original, independent combined reservation code.
            def req(slot,held,paused=0):
                data = dict(name=(D["A"],D["B"],D["T"])[slot],length=128 if slot==2 else 8192)
                return D["reservation"](data,0 if slot==2 else 6144,slot==0,held,paused)
            first = req(0,0)
            second = req(1,first["extra"])
            old = req(2,second["peak"])
            next_a = req(0,old["tail"])
            child = req(2,old["tail"],next_a["extra"])
            last = req(1,next_a["extra"]+child["tail"])
            self.assertEqual(p,[first,second,old,next_a,child]+([] if mode=="cancel-agent" else [last]))
            self.assertEqual([q["required"] for q in (next_a,child,last)],
                             [542638080,448266240,660602880])
            self.assertLessEqual(max(x["required"] for x in p),D["LIMIT"])
            self.assertEqual(r["held"]["retained"],old["tail"])
            self.assertEqual(r["held"]["after_interrupt"],child["tail"] if mode=="cancel-agent" else next_a["peak"])
            self.assertEqual(r["held"]["final"],child["tail"] if mode=="cancel-agent" else last["peak"])


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--combined",type=Path,default=Retained.combined)
    args,remaining = parser.parse_known_args()
    Retained.combined = args.combined
    unittest.main(argv=["test_retained.py",*remaining])
