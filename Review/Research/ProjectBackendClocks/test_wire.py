"""CPU reference events. No app, inference, process launch or network."""
from argparse import ArgumentParser
import ast
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from time import monotonic_ns
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
W = runpy.run_path(str(HERE/"wire.py"))
S = runpy.run_path(str(HERE/"stage.py"))
SLOTS = W["inventory"]()
SOURCE = None


def digits(ids):
    # Numeric-only test decoder. Prose receives no fabricated correct answer.
    return "".join(str(t-15) if 15<=t<=24 else " " if t==220 else "?" for t in ids)


class Sim:
    """Imitate pipe fragmentation, batching and delayed process termination."""
    def __init__(self,index,policy,ids=None,code=0):
        self.slot = s = SLOTS[index]
        self.policy,self.returncode,self.code = policy,None,code
        self.sent = self.closed = self.killed = self.reaped = False
        self.ready = f"R {s['arm']} {policy} {s['n']} {s['prompt_sha256']}\n".encode()
        tokens = list(ids if ids is not None else s["token_ids"])
        if policy=="natural":
            tokens = tokens[:next((j+1 for j,t in enumerate(tokens) if t in W["STOPS"]),64)]
        count = len(tokens)
        cursor = -1 if s["arm"]=="original" else s["n"]+count-int(s["arm"]=="llama")
        self.lines = [f"I {j} {t} {j+1}\n".encode() for j,t in enumerate(tokens)]
        self.lines += [f"D {count} {count+2} {cursor}\n".encode()]
        self.buf = b""
        self.block = 23

    def settimeout(self,t):
        assert t>0

    def recv(self,n):
        if not self.sent:
            return self.ready
        if not self.buf:
            self.returncode = self.code
        x,self.buf = self.buf[:self.block],self.buf[self.block:]
        return x

    def sendall(self,data):
        assert data==b"G" and not self.sent
        self.sent = True
        self.buf = b"".join(self.lines)

    def close(self):
        self.closed = True

    def poll(self):
        return self.returncode

    def kill(self):
        self.returncode,self.killed = -9,True

    def wait(self):
        assert self.returncode is not None
        self.reaped = True
        return self.returncode

    def run(self,decode=digits,past=0,**opts):
        record = W["observe"](self,self,monotonic_ns()-past,self.slot,self.policy,decode,**opts)
        assert self.reaped and self.closed
        return record


class Tests(unittest.TestCase):
    def test_full_policies(self):
        for policy in ("forced","natural"):
            records = [Sim(i,policy).run() for i in SLOTS]
            report = W["panel"](records,digits)
            self.assertEqual(len(records),24)
            for row in report["rows"]:
                self.assertTrue(row["archived_ids_match"])
                self.assertGreaterEqual(row["launch_to_visible_ns"],row["prepared_to_visible_ns"])
                self.assertGreaterEqual(row["engine_drain_ns"],row["engine_last_id_ns"])
                self.assertEqual(row["success"],row["launch_to_correct_ns"] is not None)
                if row["stop_index"] is not None:
                    self.assertEqual(row["engine_stop_ns"],row["stop_index"]+1)
                    self.assertEqual(row["ids"],64 if policy=="forced" else row["stop_index"]+1)
                else:
                    self.assertIsNone(row["engine_stop_ns"])
                    self.assertEqual(row["ids"],64)
            for group in report["groups"].values():
                self.assertEqual([group[a]["correct_stopped"] for a in W["CLOCKS"]],[1,0,2])
                self.assertTrue(all(x["attempts"]==4 for x in group.values()))
            self.assertFalse(report["eligible_for_claims"])

    def test_first_render_excludes_stop_poststop_and_incomplete_utf8(self):
        def callback(ids):
            if 151645 in ids:
                self.fail("decoded beyond stop")
            return [" ","\ufffd"," 7"][len(ids)-1]
        socket = Sim(0,"forced",[220,198,22,151645]+[15]*60)
        data = socket.run(callback)
        r = W["replay"](data,SLOTS[0],callback)
        self.assertEqual(r["launch_to_visible_ns"],data["events"][2][3])
        self.assertEqual(r["launch_to_answer_ns"],data["events"][3][2])
        self.assertTrue(all(line[3] is None for line in data["events"][3:]))
        self.assertEqual((r["engine_stop_ns"],r["engine_last_id_ns"]),(4,64))
        self.assertFalse(r["success"] or r["archived_ids_match"])
        now = Sim(2,"natural",[151643]).run()
        seen = W["replay"](now,SLOTS[2],digits)
        self.assertEqual((seen["ids"],seen["stop_index"]),(1,0))
        self.assertIsNone(seen["launch_to_visible_ns"])

    def test_pairs_keep_failures_and_prefix_drift_separate(self):
        forced = [Sim(i,"forced").run() for i in SLOTS]
        natural = [Sim(i,"natural").run() for i in SLOTS]
        natural[0] = Sim(0,"natural",[15,151645]).run()
        natural[1] = Sim(2,"natural",code=3).run()
        result = W["paired"](forced,natural,digits)
        self.assertEqual(result["prefix_drift"],[0])
        self.assertEqual(result["failed_pairs"],[2])
        self.assertEqual(result["forced"]["groups"]["8192"]["original"]["correct_stopped"],1)
        self.assertEqual(result["natural"]["groups"]["8192"]["original"]["correct_stopped"],0)

    def test_exact_without_stop(self):
        ids = SLOTS[0]["token_ids"][:55]+[220]*9
        r = W["replay"](Sim(0,"natural",ids).run(),SLOTS[0],digits)
        self.assertTrue(r["exact"])
        self.assertFalse(r["success"])
        self.assertIsNone(r["engine_stop_ns"])
        self.assertIsNone(r["launch_to_correct_ns"])

    def test_bad_routes_or_frames(self):
        for mode in ("wrong_sha","order","early_drain","no_drain","extra","post_stop","cursor","trailing"):
            stream = Sim(3,"natural")
            if mode=="wrong_sha":
                stream.ready = stream.ready.replace(stream.slot["prompt_sha256"].encode(),b"0"*64)
            if mode=="order":
                stream.lines[1] = stream.lines[0]
            if mode=="early_drain":
                stream.lines[-1] = b"D 56 1 8248\n"
            if mode=="no_drain":
                stream.lines.pop()
            if mode=="extra":
                stream.lines.append(stream.lines[-1])
            if mode=="post_stop":
                stream.lines.insert(-1,b"I 56 15 57\n")
            if mode=="cursor":
                stream.lines[-1] = b"D 56 58 8249\n"
            if mode=="trailing":
                stream.lines.append(b"private")
            with self.subTest(mode=mode):
                r = stream.run()
                self.assertEqual(r["status"],"wire")
                self.assertNotIn("events",r)
                self.assertNotIn("private",str(r))
                if mode=="wrong_sha":
                    self.assertFalse(stream.sent)

    def test_cancel_timeout_and_reap(self):
        for code in ("cancelled","timeout","guard","exit"):
            p = Sim(0,"forced",code=1 if code=="exit" else 0)
            r = p.run(cancelled=lambda:code=="cancelled" and p.sent,safe=lambda:code!="guard",
                      past=W["TIMEOUT"] if code=="timeout" else 0)
            self.assertEqual(r["status"],code)
            self.assertEqual(p.killed,code!="exit")
            self.assertFalse(W["replay"](r,SLOTS[0],digits)["success"])

    def test_cancel_during_buffered_events(self):
        child = Sim(0,"forced")
        child.block = 4096
        observed = []
        def render(ids):
            observed.append(len(ids))
            return digits(ids)
        receipt = child.run(decode=render,cancelled=lambda:len(observed)>=4)
        self.assertEqual((receipt["status"],receipt["received"]),("cancelled",4))
        self.assertTrue(child.killed)
        self.assertNotIn("events",receipt)

    def test_mlx_wire_helper_without_engine(self):
        allowed = sorted({(row["prompt_sha256"],row["n"]) for row in SLOTS.values()})
        text,_ = S["template"]("py",allowed)
        # Run only the wire class with a synthetic descriptor. No MLX imports.
        sent = []
        def write(fd,data):
            self.assertEqual(fd,42)
            sent.append(data)
            return len(data)
        env = dict(OS_CORE_QUEUE="1",OS_LOCAL_M5_QUEUE="1",**W["options"]("natural",42))
        stub = SimpleNamespace(environ=env,write=write,read=lambda *x:b"G",close=lambda x:None)
        with TemporaryDirectory(dir=HERE) as tmp:
            helper = Path(tmp)/"adapter.py"
            helper.write_text(text)
            klass = runpy.run_path(str(helper),init_globals=dict(os=stub,require=self.assertTrue,STOPS=W["STOPS"],
                     fingerprint=lambda x:SLOTS[3]["prompt_sha256"]))["Clock"]
            class Shape:
                def __len__(self):
                    return 8192
            clock = klass(Shape(),64,2048)
            self.assertTrue(clock.emit(0,151645,7))
            clock.finish(1,8,8192)
            self.assertEqual(sent,[Sim(3,"natural").ready,b"I 0 151645 7\n",b"D 1 8 8192\n"])
            with self.assertRaises(AssertionError):
                klass(Shape(),64,512)

    def test_failure_denominator_and_lockstep(self):
        rows = [Sim(i,"natural",code=1 if i==0 else 0).run() for i in SLOTS]
        table = W["panel"](rows,digits)["groups"]["8192"]["original"]
        self.assertEqual((table["attempts"],table["failed"],table["correct_stopped"]),(4,1,0))
        for bad in (rows[:-1],rows+[rows[0]],rows[1:]+[rows[-1]],rows[1:]+[Sim(0,"forced").run()]):
            with self.assertRaises(ValueError):
                W["panel"](bad,digits)

    def test_replay_clock_and_payload_tampering(self):
        r = Sim(0,"forced").run()
        for key,x in (("engine_origin","host"),("units","ms"),("go_ns",0),("visible_ns",None),
                      ("host_drain_ns",r["elapsed_ns"]+10),("elapsed_ns",W["TIMEOUT"]),("returncode",1)):
            with self.subTest(key=key),self.assertRaises(ValueError):
                W["replay"](dict(r,**{key:x}),SLOTS[0],digits)
        for i,j,x in ((63,0,16),(62,3,1),(3,1,1),(1,2,0),(0,1,True)):
            broken = deepcopy(r)
            broken["events"][i][j] = x
            with self.assertRaises(ValueError):
                W["replay"](broken,SLOTS[0],digits)
        with self.assertRaises(ValueError):
            W["replay"](r,SLOTS[2],digits)

    def test_private_stage_if_supplied(self):
        if SOURCE is None:
            self.skipTest("optional pinned host sources, never required for replay")
        f,m = S["render"](SOURCE)
        self.assertEqual(set(f),set(S["INPUTS"]))
        self.assertEqual(m["archive"],W["BUNDLE"])
        self.assertTrue(all(b"@INPUTS@" not in x for x in f.values()))
        ast.parse(f[S["MLX"]].decode())
        self.assertIn(b"clock?(token)\n            if !fixed",f[S["SESSION"]])
        self.assertIn(b"llama_synchronize(ctx);\n        const auto returned = ns()",f[S["LLAMA"]])
        self.assertIn(b"mx.synchronize(generation_stream)\n        if clock:",f[S["MLX"]])
        for name in (S["CLI"],S["LLAMA"],S["MLX"]):
            for slot in SLOTS.values():
                self.assertIn(slot["prompt_sha256"].encode(),f[name])


if __name__=="__main__":
    p=ArgumentParser(add_help=False)
    p.add_argument("--source",type=Path)
    a,rest=p.parse_known_args()
    SOURCE=a.source
    unittest.main(argv=[__file__,*rest])
