"""CPU-only. Optional source render reads only the pinned public native checkout."""
import copy
import json
from pathlib import Path
import runpy
import sys
import unittest

W = runpy.run_path(str(Path(__file__).resolve().with_name("window.py")))
SOURCE = None


def receipt(warm, requested, audit, stop, end):
    return dict(requested=int(requested),eligible=int(warm),initial=1 if warm and requested else 2,
                submitted=(2-int(requested)) if warm else 5,waited=1 if warm else 4,
                active=16415 if warm else 16388,stop_id=151645,stop_ns=stop,api_return_ns=end+1,
                start_offset_ns=30_000_000_000 if warm else 0,
                active_sha256="a"*64 if audit else "")


class TestWindow(unittest.TestCase):
    def test_archive_no_stop_clock(self):
        rows=W["archived"]()["archived"]
        self.assertEqual([r["native_return_ns"] for r in rows],[840795000,None,380402375])
        self.assertEqual([r["post_visible_ns"] for r in rows],[174923750,None,181366250])
        self.assertTrue(all(r["stop_ns"] is None and r["api_return_ns"] is None for r in rows))

    def test_all_caps_and_callback_cuts(self):
        for limit in range(1,65):
            for keep in range(limit+1):
                old,new=[W["paths"](n,limit,keep) for n in (False,True)]
                end=min(limit,keep+1)
                for r in (old,new):
                    self.assertEqual(r["callbacks"],list(range(end)))
                    self.assertEqual(r["active_rows"],list(range(end-1)))
                    self.assertLessEqual(r["drained"],1)
                    self.assertEqual(r["physical_writes"],list(range(end-1+r["drained"])))
                    self.assertLess(len(r["physical_writes"]),limit)
                saved=int(keep==1 and limit>=3)
                self.assertEqual(old["drained"]-new["drained"],saved)

    def test_inactive_boundary(self):
        a,b=[W["paths"](n,64,1) for n in (False,True)]
        self.assertEqual(a["physical_writes"],[0,1])
        self.assertEqual(b["physical_writes"],[0])
        self.assertEqual(a["active_rows"],b["active_rows"])
        self.assertEqual(W["paths"](False,64,4),W["paths"](True,64,4))
        # This does not imply the same latency or physical padding.
        self.assertEqual(W["paths"](True,64,0)["callbacks"],[0])

    def test_receipts_and_changed_anchors(self):
        _,folder=W["parent"]()
        r=json.loads((folder/"data/rows.jsonl").read_bytes().splitlines()[0])["result"]
        for requested,audit in ((False,True),(True,True),(True,False),(False,False)):
            for warm,turn in enumerate((r,r["warm"])):
                end=turn["phase"]["elapsed_ns"]["native_return"]
                turn["window"]=receipt(bool(warm),requested,audit,end-1,end)
            out=W["inspect_pair_of_turns"](r,requested,audit)
            self.assertEqual([o["post_stop_ns"] for o in out],[1,1])
        for field,value in (("token_ids",[1]),("reused_tokens",0),("text_sha256","a"*64)):
            with self.assertRaises(ValueError):
                W["inspect_pair_of_turns"](dict(r,warm=dict(r["warm"],**{field:value})),False,False)

    def test_no_survivor_filter(self):
        row=receipt(True,True,True,200,300)
        for k,v in dict(submitted=2,waited=2,requested=True,eligible=0,initial=2,
                        active=16416,stop_id=123,stop_ns=301,api_return_ns=280,
                        active_sha256="").items():
            with self.assertRaises(ValueError):
                W["inspect_turn"](dict(row,**{k:v}),warm=True,requested=True,audit=True,
                                  visible_ns=150,native_ns=300)

    def test_secondary_gate_requires_stop_and_both_orders(self):
        _,folder=W["parent"]()
        ref=json.loads((folder/"data/rows.jsonl").read_bytes().splitlines()[0])["result"]
        rows=[]
        for requested,audit in W["ORDER"]:
            r=copy.deepcopy(ref)
            for warm,t in enumerate((r,r["warm"])):
                clock=t["phase"]["elapsed_ns"]
                stop=clock["native_return"]-120_000_000
                if requested and warm:
                    clock["native_return"]-=60_000_000
                t["window"]=receipt(bool(warm),requested,audit,stop,clock["native_return"])
            rows.append(r)
        result=W["screen"](rows)
        self.assertTrue(result["service_signal"])
        self.assertEqual(result["visible_misses_by_arm"],[6,6])
        self.assertFalse(result["eligible_for_release"])
        with self.assertRaises(ValueError):
            W["screen"](rows[:-1])
        rows[-1]["warm"]["window"]["stop_ns"]-=1
        self.assertFalse(W["screen"](rows)["service_signal"])
        rows[1]["warm"]["window"]["active_sha256"]="b"*64
        with self.assertRaises(ValueError):
            W["screen"](rows)

    def test_pin(self):
        with self.assertRaises(ValueError):
            W["overlay"]({},{})

    def test_source(self):
        if SOURCE is None:
            self.skipTest("optional --source")
        core,swift=W["sources"](SOURCE)
        files=W["compose"](SOURCE)
        self.assertEqual(W["inventory"](files),W["STAGE"])
        for k,v in core.items():
            name="src/"+k[len(W["CORE_PATH"]):]
            if name not in (W["ENGINE"],W["HEADER"]):
                self.assertEqual(files[name],v)
        cpp=files[W["ENGINE"]]
        self.assertTrue(cpp.index(b"osc_reusable(m, prompt, count) == 16388")
                        < cpp.index(b"m->prefix.assign(prompt, prompt + count)"))
        self.assertEqual(cpp.count(b"(narrow && i == 0 ? 1u : 2u)"),1)
        self.assertIn(b"if (!emit(context, token)) break;",cpp)
        self.assertIn(b"gpu.finish();\n        m->issue.submitted = queued;",cpp)
        self.assertIn(b"clock.stop =",files["Oscilla.swift"])
        self.assertIn(b"count: active * 256",files["PromptReader.swift"])
        self.assertIn(b"OS_TURN_WINDOW",files["Command.swift"])
        for altered in ((dict(core,extra=b""),swift),(core,dict(swift,extra=b""))):
            with self.assertRaises(ValueError):
                W["overlay"](*altered)


if __name__=="__main__":
    if "--source" in sys.argv:
        i=sys.argv.index("--source")
        SOURCE=Path(sys.argv[i+1])
        del sys.argv[i:i+2]
    unittest.main()
