"""Real CPU replay over synthetic descriptors. Optionally check source composition in memory."""
import argparse
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
s = runpy.run_path(str(HERE/"study.py"))
S,G,K,R,encode,digest,write = (s[k] for k in ("S","G","K","R","encode","digest","write"))
T = s["O"]["trusted"](HERE.parent/"ProjectOlderKeys/test_study.py",
                      "a2ab4b7a5e111cab1c71e93499794a947922c7b3e6730a1c24b47e53d42e6052")
h = T["h"]
SOURCE = None


class Fixture(s["Study"]):
    correct = T["Synthetic"].correct

    def describe(self,job,row,proc):
        # The synthetic tokenizer uses arbitrary repeated IDs. No real prompt bytes are read.
        return super().describe(job,dict(row,prompt_ids=None,text=None),proc)


class Trial(T["F"]["Chain"]):
    def __init__(self,root,study):
        self.root,self.study,self.values = root,study,False
        self.bin = h("new binary")
        self.plan = study.plan({"k32":self.bin})
        self.pin = self.previous = digest(encode(self.plan))
        root.mkdir()
        write(root/"plan.json",encode(self.plan))

    def add(self,i,ids=None,change=None):
        def adapt(row,trace):
            T["evidence"](row,trace,i,self.study)
            trace["binary_sha256"] = self.bin
            trace["spawn_ns"] += 30*10**9
            m = row.pop("older_keys")
            m.update(schema=2,plane="value",group_size=64,tag=S["TAGS"][m["mode"]])
            if i:
                m.update(sidecar_sha256=h("value"),inputs_sha256=h("values"),
                         samples_sha256=h("inputs",i))
            row["older_values"] = m
            if change:
                change(row,trace)
        self.emit(i,ids,adapt)


class Suite(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = T["Suite"]()
        self.base.root = self.root
        self.base.study = T["Synthetic"]()
        self.base.study.values.update(dict(zip(("pin","evidence"),G["VALUES"])))
        self.keys = ("synthetic",*R["KEY_PINS"])
        self.values = ("synthetic",*G["VALUES"])

    def predecessor(self,name="prior",kind="negative"):
        c = self.base.chain(name)
        self.base.emit(c,0)
        self.base.emit(c,1)
        if kind!="incomplete":
            ids = self.base.study.anchor.copy()
            change = None
            if kind=="success":
                ids = self.base.study.correct("sham")
            if kind=="post":
                ids[63] += 1
            if kind=="history":
                ids[41] = 198
            if kind=="peak":
                change = lambda row,t:row["older_keys"].update(mlx_peak_bytes=12<<30)
            if kind=="missing_effect":
                def change(row,t):
                    p = [h("cut",j,False) for j in range(240)]
                    row["older_keys"]["cut"] = R["cut_mark"](p)
            self.base.emit(c,2,ids,change)
        return c.root,c.pin,c.study.replay(c.root,c.pin,partial=True)["evidence_sha256"]

    def child(self,older,folder="trial"):
        # Substitute the fixture source before admission. Keep the full older-key replay.
        with patch.dict(K,Study=lambda *_:self.base.study):
            obj = Fixture(None,self.keys,self.values,older)
        return Trial(self.root/folder,obj)

    def test_blocked_parents_and_ancestry(self):
        for k in ("incomplete","success","history","missing_effect","peak"):
            with self.subTest(kind=k),self.assertRaises(ValueError):
                self.child(self.predecessor(k,k),k+"-child")
        old = self.predecessor()
        with self.assertRaises(ValueError):
            self.child((*old[:2],h("unlinked")))
        self.values = (*self.values[:2],h("wrong value"))
        with self.assertRaises(ValueError):
            self.child(old)
        with self.assertRaisesRegex(ValueError,"parents"):
            S["stage"](None,self.root/"unauthorized")

    def test_success_preserves_negative(self):
        c = self.child(self.predecessor())
        self.assertEqual(c.plan["study"],"older-values")
        self.assertEqual(c.plan["parent_pin"],c.plan["older"]["pin"])
        self.assertEqual(len(c.plan["jobs"]),3)
        self.assertEqual(c.plan["older"]["holds"],["wrong_first_divergence",*G["HOLD"]])
        with self.assertRaises(ValueError):
            c.study.plan({"k32":c.plan["older"]["binary"]})
        for i in range(3):
            c.add(i)
        report = c.study.seal(c.root,c.pin,self.root/"export")
        self.assertTrue(report["complete"])
        self.assertEqual(report["disposition"],"recovered_for_review")
        self.assertEqual([x["correct_positions"] for x in report["cases"]],[6,6,8])
        self.assertEqual(report["cases"][2]["comparison"]["first_difference"],42)
        self.assertFalse(any(report[k] for k in ("timing_eligible","release_qualified",
                                              "eligible_for_unseen","assisted","supplied_history")))
        with self.assertRaises(ValueError):
            c.study.replay(c.root,c.pin,h("bad result"))

    def test_scored_negative(self):
        c = self.child(self.predecessor(kind="post"))
        for i in range(3):
            c.add(i,c.study.anchor)
        report = c.study.seal(c.root,c.pin,self.root/"export")
        self.assertFalse(report["complete"])
        self.assertEqual(report["disposition"],"scored_negative")
        self.assertEqual(report["first_failure"]["codes"],["wrong_first_divergence",*G["HOLD"]])
        self.assertEqual(report["older"]["first_difference"],63)

    def test_no_spent_retry_or_reused_controls(self):
        old = self.predecessor()
        c = self.child(old)
        write(c.root/"00.attempt.json",encode(dict(index=0,plan=c.pin,previous=c.pin)))
        self.assertEqual(c.replay()["disposition"],"interrupted")
        with self.assertRaises(FileExistsError):
            c.add(0)
        d = self.child(old,"drift")
        d.add(0)
        tail = d.study.anchor.copy()
        tail[63] += 1
        d.add(1,tail)
        self.assertIn("anchor_drift",d.replay()["first_failure"]["codes"])
        self.assertEqual(d.replay()["disposition"],"control_hold")
        d.add(2)
        with self.assertRaisesRegex(ValueError,"continued after failure"):
            d.replay()

    def test_state_and_operand_holds(self):
        old = self.predecessor()
        def cut(row,t):
            m = row["older_values"]
            stamps = m["cut"]["planes"]
            stamps[23] = h("early")
            m["cut"] = R["cut_mark"](stamps)
        for i,(change,code) in enumerate((
            (cut,"missing_or_unexplained_fixed_history_effect"),
            (lambda r,t:r["older_values"].update(inputs_sha256=h("source")),"older_key_witness_reused"),
            (lambda r,t:r["older_values"].update(sidecar_sha256=h("other")),"sample_mismatch"),
            (lambda r,t:r["older_values"].update(ready_active_bytes=9<<30),"active_allowance_exceeded"),
            (lambda r,t:r["older_values"].update(mlx_peak_bytes=12<<30),"high_water"))):
            c = self.child(old,str(i))
            c.add(0)
            c.add(1)
            c.add(2,change=change)
            r = c.replay()
            self.assertIn(code,r["first_failure"]["codes"])
            self.assertEqual(r["disposition"],"state_or_resource_hold")

    def test_malformed_or_wrong_plane(self):
        old = self.predecessor()
        for i,change in enumerate((
              lambda r,t:r.update(older_keys=r.pop("older_values")),
              lambda r,t:r.update(older_values=list(r["older_values"].items())),
              lambda r,t:r["older_values"].update(group_size=32),
              lambda r,t:r["older_values"].update(plane="key"),
              lambda r,t:r["older_values"].update(tag=0xd2),
              lambda r,t:r["older_values"]["differences"][1].__setitem__(41,0),
              lambda r,t:r["older_values"].update(visits=R["VISITS"]-1),
              lambda r,t:t.update(swapouts=1),
              lambda r,t:r["callback_ns"].reverse())):
            c = self.child(old,str(i))
            c.add(0)
            c.add(1,change=change)
            with self.subTest(i=i),self.assertRaises(ValueError):
                c.replay()

    def test_geometry_and_selector(self):
        self.assertEqual(R["budget"]("bf16")["required_bytes"],2489.03125*2**20)
        self.assertEqual(R["VISITS"],387072)
        layers = S["B"]["LAYERS"]
        self.assertEqual(layers,[3,10,16,23,30,36])
        self.assertEqual([6*i//40 for i in layers],list(range(6)))
        for step in range(63):
            for stripe in range(128):
                row = 255*stripe+4*step+2
                channel = ((stripe+step)%32)*4+(stripe+step//32)%4
                self.assertEqual(channel//64,((stripe+step)%32)//16)
                self.assertLess(row,32640)
                self.assertLess(((7*32640+row)*128+channel),1<<25)
        env = dict(OS_LAYER_HISTORY="bf16",OS_REQUIRE_POWER="1")
        self.assertEqual(s["selector"](env),dict(OS_OLDER_VALUES="bf16",OS_REQUIRE_POWER="1"))
        with self.assertRaises(ValueError):
            s["selector"](dict(env,OS_OLDER_KEYS="bf16"))

    def test_source(self):
        if SOURCE is None:
            self.skipTest("optional --source")
        with patch("subprocess.Popen",side_effect=AssertionError):
            files,stage = S["render"](SOURCE)
            parent,_ = S["B"]["render"](SOURCE)
        self.assertEqual(digest(stage),s["STAGE"])
        key = "kernel void osc_cache_attention4_tail("
        m = files[S["SHADER"]].decode()
        self.assertEqual(m.partition(key)[0],parent[S["SHADER"]].decode().partition(key)[0])
        tail = m.partition(key)[2]
        self.assertEqual(tail.count("osc_unpack_narrow(kc, ks, kb, index, lane)"),1)
        self.assertEqual(tail.count("osc_unpack4(vc, vs, vb, index, lane)"),2)
        self.assertIn("if (t < 32640u && applyValues)",tail)
        self.assertIn("as_type<uint>(packedValue[j]), as_type<uint>(val[j])",tail)
        self.assertIn("acc[i] = acc[i] * prev + val * weight",tail)
        self.assertNotIn("key[j]",tail)
        swift = files[S["READER"]].decode()
        self.assertIn("input: values)\n        write(keys, 0, 32)\n        write(values, 3, 64)",swift)
        self.assertIn("let i = layers[g] * 6 + 3",swift)
        self.assertIn("row * 2 + channel / 64",swift)
        self.assertIn("0xe4000000 : 0xe2000000",swift)
        self.assertIn("actual == (select ? raw : old)",swift)
        self.assertIn("rows: 32746",swift)
        self.assertIn("early.values, early.witness",swift)
        self.assertIn("OS_OLDER_VALUES",files[S["COMMAND"]].decode())
        self.assertNotIn(K["V"]["PROMPTS"]["original"],files[S["COMMAND"]].decode())
        self.assertNotIn(K["V"]["PROMPTS"]["exchange"],files[S["COMMAND"]].decode())


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source",type=Path)
    args, rest = p.parse_known_args()
    SOURCE = args.source
    unittest.main(argv=[__file__,*rest])
