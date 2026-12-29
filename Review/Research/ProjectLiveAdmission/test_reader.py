"""Source checks requiring the exact 17f588f sibling. No native compilation."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy
import unittest


HERE=Path(__file__).resolve().parent
R=runpy.run_path(str(HERE/"reader.py"))
ROOT=HERE.parents[2]/"project-combined"
PINS={
    "g64":"66798ccb5fc67dc8fe73f42f01eadaf0dfdb1ca803408f8008efdbdb5cc54c8d",
    "k32":"b02ab0a2b81095480b4d9c8005cdba5c9cd07fcd735f34b9b7fa930b0c9ca99f",
}


class Reader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files,_=R["K"]["compose"](ROOT)
        path=R["G"]["READER"]
        cls.original={"g64":(ROOT/path).read_bytes(),"k32":files[path]}
        cls.rendered={layout:R["render"](ROOT,layout) for layout in PINS}
        cls.active=[v.decode().rsplit("\n#else\n",1)[0] for v in cls.rendered.values()]

    def order(self,text,*terms):
        start=0
        for term in terms:
            start=text.index(term,start)+len(term)

    def test_disabled_and_parent(self):
        for layout,raw in self.rendered.items():
            self.assertEqual(sha256(raw).hexdigest(),PINS[layout])
            self.assertTrue(raw.startswith(b"#if OS_PROJECT_LIVE_ADMISSION\n"))
            self.assertTrue(raw.endswith(b"\n#else\n"+self.original[layout]+b"#endif\n"))
            self.assertNotIn(b"osc_live_",self.original[layout])
        with self.assertRaises(ValueError):
            R["render"](ROOT,"auto")

    def test_reader_calls(self):
        for src in self.active:
            self.order(src,"authorization.validate()","bindLiveAdmission(owner: scope)",
                       "osc_live_bind(","let native = try NativeHandle(directory)")
            self.order(src,"guard work != OSC_KV_RESTORE","guard osc_project_budget(&input, &budget)",
                       "return (input, budget)")
            entry=src[src.index("private func generateLocked"):]
            self.order(entry,"Task.isCancelled || cancelled()","self.authorization?.requireActive",
                       "osc_live_current(","osc_project_match(","try admit(work,",
                       "let reserved = charge.1.extra_bytes","input: charge.0","budget: charge.1",
                       "try checkpoint()","osc_live_begin(","defer {","osc_live_abort(",
                       "try checkpoint()","LMInput(","ProjectMapping(owner:","p.liveID = ticket.prefix",
                       "let tail = try ProjectTail(","osc_generate_project(","branch.liveID = ticket.tail",
                       "branch.digest(mapping)","try checkpoint()","osc_live_publish(","published = true",
                       "project = mapping","branches[agent] = branch")
            self.assertEqual(src.count("osc_live_begin("),1)
            self.assertEqual(src.count("osc_project_budget("),1)
            self.assertEqual(entry.count("paused: reserved"),2)
            self.assertIn("active: UInt32(b.privateRows)",src)
            self.assertIn("bytes: UInt64(p.allocated)",src)

    def test_release(self):
        for src in self.active:
            self.order(src,"func forget(","osc_live_revoke(liveGate)","authorization?.revoke()",
                       "branches.removeAll()","func reset(scope: String)","try liveDetach(15)",
                       "branches.removeAll()","func reset(scope: String, agent:","try liveDetach(UInt32(1) << agent)",
                       "branches[agent] = nil")
            self.order(src,"func releaseBackground(","ticket.epoch === backgroundEpoch",
                       "authority.approveRelease(","try authority.requireActive(","try liveDetach(11)",
                       "branches[0] = nil","branches[1] = nil","project = nil")
            self.assertIn("guard osc_live_detach(liveGate, &held, mask)",src)


if __name__=="__main__":
    p=ArgumentParser(add_help=False)
    p.add_argument("--combined",type=Path,default=ROOT)
    args,rest=p.parse_known_args()
    ROOT=args.combined.resolve(strict=True)
    unittest.main(argv=["test_reader.py",*rest])
