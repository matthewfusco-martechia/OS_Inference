"""Only mutated *copies* of public synthetic receipts. No model, archive, key or GPU."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"study.py"))
P = S["Q"]
PANEL = runpy.run_path(str(HERE/"panel.py"))
encode,digest,jobs,inspect = (S[k] for k in ("encode","digest","jobs","inspect"))
ap = ArgumentParser(add_help=False)
ap.add_argument("--tokenizer",type=Path)
args,rest = ap.parse_known_args()


class Controls(unittest.TestCase):
    def test_pinned_components(self):
        for mode in ("tile","chunk"):
            h,m = S["components"](mode)
            self.assertEqual(h["witness"],S["WITNESS"])
            self.assertEqual(len(m["stage"]["receipt"]()["source"]),64)
        with self.assertRaises(ValueError):
            S["components"]("other")

    def test_no_selection(self):
        self.assertEqual([r["service"] for r in jobs("tile")],[5]+[6]*5)
        self.assertEqual([r["arm"] for r in jobs("tile")],["off","stock","full","tail64","tail64","full"])
        self.assertEqual([r["service"] for r in jobs("chunk")],[5]+[9]*4)
        self.assertEqual([r["arm"] for r in jobs("chunk")],["off","stock","marks","marks","stock"])

    def test_both_process_and_allocator(self):
        high = dict(same_chunk=True,peak_chunk=7,mlx_first_peak_chunk=7,peak_ticks=2,peak_sweeps=2)
        def verdict(right,done=True):
            d = S["decision"]("chunk",[dict(probe=high),dict(probe=right)],done)
            self.assertFalse(d["live_admission"] or d["timing_eligible"] or d["eligible_for_release"])
            return d["last_evaluation_reproduced"]
        self.assertTrue(verdict(high))
        self.assertFalse(verdict(high,False))
        for k,v in (("same_chunk",False),("peak_chunk",None),("mlx_first_peak_chunk",6),
                    ("peak_ticks",3),("peak_sweeps",1)):
            self.assertFalse(verdict(dict(high,**{k:v})))

    def test_stopped_payload(self):
        guard = dict(sampled_peak_bytes=0,gpu_busy_pct=[3,7,None])
        S["failure"](guard,5,"busy")
        for extra in (dict(gpu_busy_pct=[True]),dict(unsafe="bogus"),dict(sampled_peak_bytes=42)):
            with self.assertRaises(ValueError):
                S["failure"](dict(guard,**extra),5,"child")
        with self.assertRaises(ValueError):
            S["failure"](guard,9,"peak")


@unittest.skipUnless(args.tokenizer,"supply --tokenizer for full linked replay")
class Linked(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = S["F"]["context"](args.tokenizer)
        cls.prior = S["parents"](cls.ctx)
        cls.parts = {mode:S["components"](mode) for mode in S["MODES"]}

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)

    def build(self,mode):
        receipt = self.parts[mode][1]["stage"]["receipt"]()
        return dict(deepcopy(self.prior["plan"]["build"]),binary="e"*64,stage_sha256=digest(encode(receipt)))

    def fake(self,mode,stop=None):
        # Fake elapsed intervals and operator marks exercise control flow only.
        p = S["plan"](mode,self.build(mode),self.prior,self.parts[mode])
        write = S["put"]
        pin = digest(encode(p))
        write(self.folder/"plan.json",p)
        write(self.folder/"started",dict(pin=pin))
        previous = pin
        R = self.parts[mode][1]["review"]
        last = 0
        for step in p["jobs"]:
            i,j,arm = step["service"],step["index"],step["arm"]
            link = S["F"]["marker"](pin,j,previous)
            write(self.folder/f"{j:02}.started",link)
            if stop==j:
                write(self.folder/"terminal.json",dict(pin=pin,verified=j,previous=digest(encode(link)),
                      reason="busy",cleaned=True,failed_guard=dict(sampled_peak_bytes=0,gpu_busy_pct=[48]*3)))
                return pin
            rec = deepcopy(self.prior["rows"][i])
            delta = max(0,last+2_000_000_000-rec["started_ns"])
            rec["started_ns"] += delta
            rec["ended_ns"] += delta
            last = rec["ended_ns"]
            rec["start"] = link
            rec["trace"]["binary_sha256"] = p["build"]["binary"]
            rec["sweep_ns"] = [[round(v["seconds"]*1e9)-20_000_000,round(v["seconds"]*1e9)+10_000]
                               for v in rec["trace"]["samples"]]
            row = rec["row"]
            row["plan"] = pin
            if arm=="marks":
                b = row["turns"][2]
                span = (b["first_ns"]-b["start_ns"])//18
                high = rec["phases"]["marks"][8]["peak"]
                marks = [[lo,hi,edge,b["start_ns"]+span*(1+2*k+edge),rec["phases"]["marks"][8]["active"],0,high]
                         for k,(lo,hi) in enumerate(R["RANGES"]) for edge in (0,1)]
                row["chunk_marks"] = dict(R["META"],marks=marks)
            elif arm in ("full","tail64"):
                rows = 2048 if arm=="full" else 64
                t = row["turns"][0]["start_ns"]
                row["tile"] = dict(arm=arm,slot=2,head_rows=rows,offset=2048-rows,input_rows=2048,
                                  vocab=151936,bf16_words=151936,sha256="a"*64,
                                  check_start_ns=t+100,check_end_ns=t+200)
            write(self.folder/f"{j:02}.json",rec)
            previous = digest(encode(rec))
        write(self.folder/"terminal.json",dict(pin=pin,verified=j+1,previous=previous,reason="",cleaned=True))
        return pin

    def replay(self,pin):
        return inspect(self.folder,pin,self.prior,self.ctx)[2]

    def alter(self,index,change):
        path = self.folder/f"{index:02}.json"
        x = S["parse"](path.read_bytes())
        change(x)
        path.write_bytes(encode(x))

    def test_dashboard_replays_the_same_record(self):
        pin = self.fake("tile")
        r = self.replay(pin)
        meta = dict(pin=pin,evidence=r["evidence"],stopped=False)
        self.assertEqual(PANEL["display_replay"](self.folder,meta,P["DOCUMENTS"]),r)
        with self.assertRaisesRegex(ValueError,"receipt"):
            PANEL["display_replay"](self.folder,dict(meta,stopped=True),P["DOCUMENTS"])
        self.alter(1,lambda x:x["row"]["turns"][1]["ids"].__setitem__(3,999))
        with self.assertRaisesRegex(ValueError,"changed reply"):
            PANEL["display_replay"](self.folder,meta,P["DOCUMENTS"])

    def test_diagnostics_visible_without_credit(self):
        p = self.fake("chunk")
        r = self.replay(p)
        meta = dict(pin=p,evidence=r["evidence"],stopped=False)
        self.assertEqual(PANEL["display_replay"](self.folder,meta,P["DOCUMENTS"]),r)
        page = PANEL["view"]("x",r,str,lambda head,rows: str(rows))
        self.assertIn("answered incorrectly",page)
        self.assertIn("could not both",page)
        self.assertIn("No first-read",page)

    def test_complete_and_reject_underlying_witness(self):
        p = self.fake("chunk")
        report = self.replay(p)
        self.assertTrue(report["complete"])
        self.assertFalse(report["last_evaluation_reproduced"])
        self.assertEqual(report["forced_ids"],64+384*4)
        self.assertEqual(len(report["agent_quality_failures"]),3)
        self.alter(1,lambda x:x["phases"]["marks"][8].update(active=0))
        with self.assertRaisesRegex(ValueError,"active lifetime"):
            self.replay(p)

    def test_projection_agreement_before_replay_chain(self):
        p = self.fake("tile")
        r = self.replay(p)
        self.assertTrue(r["final_row_confirmed"] and r["complete"])
        self.assertEqual([v["order"] for v in r["paired"]],["AB","BA"])
        self.assertEqual(r["forced_ids"],64+384*5)
        self.alter(3,lambda x:x["row"]["tile"].update(sha256="b"*64))
        with self.assertRaisesRegex(ValueError,"projection"):
            self.replay(p)

    def test_reject_counter_below_held_bytes(self):
        pin = self.fake("chunk")
        r = self.replay(pin)
        meta = dict(pin=pin,evidence=r["evidence"],stopped=False)
        self.alter(2,lambda x:x["row"]["chunk_marks"]["marks"][8].__setitem__(4,32))
        with self.assertRaisesRegex(ValueError,"lost held state"):
            PANEL["display_replay"](self.folder,meta,P["DOCUMENTS"])

    def test_terminal_no_credit(self):
        p = self.fake("tile",5)
        r = self.replay(p)
        self.assertFalse(r["final_row_confirmed"] or r["complete"])
        self.assertEqual(len(r["paired"]),1)
        (self.folder/"05.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            self.replay(p)

    def test_refuse_prior_slot_substitution(self):
        p = self.fake("chunk")
        self.alter(2,lambda x:x["start"].update(index=9))
        with self.assertRaisesRegex(ValueError,"launch link"):
            self.replay(p)

    def test_reject_missing_native_input(self):
        b = self.build("tile")
        b["objects"]["ArchiveIO.cpp.o"] = "7"*64
        with self.assertRaises(ValueError):
            S["plan"]("tile",b,self.prior,self.parts["tile"])

    def test_extra_flag_on_stock(self):
        p = self.fake("tile")
        self.alter(1,lambda x:x["row"].update(tile={}))
        with self.assertRaisesRegex(ValueError,"reply"):
            self.replay(p)

    def test_stale_fingerprint(self):
        p = self.fake("chunk")
        x = deepcopy(self.prior)
        x["report"]["jobs"][9]["match_sha256"] = "3"*64
        with self.assertRaisesRegex(ValueError,"reference"):
            inspect(self.folder,p,x,self.ctx)


if __name__=="__main__":
    unittest.main(argv=["test_study.py",*rest])
