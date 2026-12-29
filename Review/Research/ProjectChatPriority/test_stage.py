"""Optional native checks compile only mock C++ and type-check MLX-free Swift."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
M=runpy.run_path(str(HERE/"stage.py"))
S=runpy.run_path(str(HERE/"study.py"))["Priority"]
parser=argparse.ArgumentParser(add_help=False)
parser.add_argument("--base",type=Path)
parser.add_argument("--native",action="store_true")
parser.add_argument("--swift",action="store_true")
opt,rest=parser.parse_known_args()


def env(t):
    return dict(os.environ,TMPDIR=t,CLANG_MODULE_CACHE_PATH=t+"/cache")


class Pins(unittest.TestCase):
    def test_separate_source(self):
        self.assertNotEqual(M["SOURCE"],M["OLD"])
        with self.assertRaises((ValueError,FileNotFoundError)):
            M["generate"](HERE)


@unittest.skipIf(opt.base is None,"supply prior precommit tree")
class Stage(unittest.TestCase):
    def test_scope(self):
        old=M["Y"]["generate"](opt.base)
        new=M["generate"](opt.base)
        self.assertEqual({Path(k).name for k in new if old[k]!=new[k]},{
            "MetalBackend.mm","BeforeCommit.hpp","WarmRing.h","InteractiveProducer.swift",
            "WarmControl.swift","InteractiveContract.swift","VetoControl.swift"})
        self.assertEqual(M["digest"](new),S.source)
        metal=new[M["METAL"]].decode()
        self.assertIn("cmd.retainedReferences && cmd.status == MTLCommandBufferStatusNotEnqueued",metal)
        self.assertIn("cmd.status == MTLCommandBufferStatusCompleted && !cmd.error",metal)
        keys=["*p = defaults;","PartialFlight<Command> previous(","Command cb = [queue commandBuffer];",
              "dispatch(append4,","proj(l.down","residual(h,r2","check->boundary(",
              "proj(output,","dispatch(argmax,","check->finishEncoded(","commands[s] = cb;","[cb commit];"]
        positions=[metal.index(k) for k in keys]
        self.assertEqual(positions,sorted(positions))
        self.assertNotIn("[cb enqueue]",metal)
        self.assertIn("if (check && check->split",metal)
        producer=new[M["R"]+"InteractiveProducer.swift"].decode()
        self.assertEqual(producer.count("sender.submit("),1)
        self.assertNotIn("pipeline",producer)
        self.assertIn("timer.schedule(deadline: DispatchTime(uptimeNanoseconds: target)",producer)

    def test_reject_modified_stage(self):
        with tempfile.TemporaryDirectory(dir=HERE) as t:
            root=Path(t)/"stage"
            self.assertEqual(M["stage"](opt.base,root),S.source)
            self.assertEqual(M["stage"](opt.base,root,True),S.source)
            self.assertRaises(FileExistsError,M["stage"],opt.base,root)
            (root/M["GATE"]).write_text("unreviewed")
            self.assertRaises(ValueError,M["stage"],opt.base,root,True)

    @unittest.skipUnless(opt.native,"--native for C++17 CPU mock")
    def test_native_gate(self):
        with tempfile.TemporaryDirectory(dir=HERE) as t:
            root=Path(t)/"stage"
            M["stage"](opt.base,root)
            out=Path(t)/"mock"
            subprocess.run(["clang++","-std=c++17","-Wall","-Wextra","-Werror",
                "-DOS_PROJECT_DYNAMIC","-DOS_PROJECT_WARM","-DOS_PROJECT_VETO",
                "-I"+str(root/M["C"]),"-I"+str(root/M["R"]),str(HERE/"PriorityTests.cpp"),
                "-o",str(out)],env=env(t),check=True)
            result=subprocess.check_output([str(out)],text=True,env=env(t))
            self.assertEqual([json.loads(line) for line in result.splitlines()],
                [dict(after_drain=reason,discarded_unsubmitted=1,full_commands=15,
                      partial_committed=128,partial_waited=128,ids=16,foreground=0,resumed=0)
                 for reason in ("denied","cancelled")])
            print(result,end="")

    @unittest.skipUnless(opt.swift,"--swift for Swift sender and recorder typecheck")
    def test_sender_types(self):
        with tempfile.TemporaryDirectory(dir=HERE) as t:
            root=Path(t)/"stage"
            M["stage"](opt.base,root)
            host=root/M["R"]
            substitute=Path(t)/"Context.swift"
            substitute.write_text("typealias Evidence = [String: Any]\nfinal class DynamicBridge {}\n")
            subprocess.run(["swiftc","-typecheck","-swift-version","5","-module-cache-path",t+"/modules",
                "-DOS_PROJECT_LIVE","-DOS_PROJECT_WARM","-DOS_PROJECT_DYNAMIC",
                "-DOS_PROJECT_VETO","-DOS_PROJECT_INTERACTIVE","-Xcc","-DOS_PROJECT_VETO",
                "-import-objc-header",str(host/"WarmRing.h"),str(substitute),
                *(str(host/(name+".swift")) for name in
                  ("InteractiveProducer","LiveInbox","WarmTrace","VetoControl"))],
                check=True,env=env(t))
            script=Path(t)/"Inbox.swift"
            script.write_text((host/"LiveInbox.swift").read_text()+"\n"+
                              (HERE/"InboxAbort.swift.in").read_text())
            # The interpreter checks real grant and poll transitions only.
            text=subprocess.check_output(["swift","-swift-version","5","-module-cache-path",
                t+"/modules","-DOS_PROJECT_LIVE","-DOS_PROJECT_DYNAMIC",str(script)],
                text=True,env=env(t))
            self.assertEqual(text.splitlines(),["inbox revoke denied child_ids=0",
                "inbox cancel cancelled child_ids=0","inbox abort deferred child_ids=0"])
            print(text,end="")


if __name__=="__main__":
    unittest.main(argv=[sys.argv[0],*rest])
