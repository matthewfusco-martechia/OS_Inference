"""Synthetic, CPU-only, no subprocess. Optionally compose frozen sources in memory."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
s = runpy.run_path(str(HERE/"study.py"))
S, V = s["stager"],s["V"]
encode,digest,write = (s[k] for k in ("encode","digest","write"))
s["read"](HERE.parent/"ProjectEarlyRetrieval/test_review.py",
          "f5b5976fdcf95b003db8df7c4bc7bb4f3d9c5351b7ccfd717f907a53477c351b")
F = s["O"]["trusted"](HERE.parent/"ProjectEarlyRetrievalCheck/test_study.py",
          "ccdc698fd5b365a009324dcc9216cfd304eb9c2db514005ee1e6a2fb47bf811d")
PARENT = None


class Fixture(s["Study"]):
    correct = F["FixtureStudy"].correct

    def __init__(self,keys,end):
        self.__dict__.update(vars(F["FixtureStudy"]()))
        self.keys,self.after = keys,end

    def describe(self,job,row,proc):
        return super().describe(job,dict(row,prompt_ids=None,text=None),proc)


class Chain:
    def __init__(self,folder,study):
        self.study,self.root = study,folder
        self.root.mkdir()
        self.values = isinstance(study,Fixture)
        self.bin = "a"*64 if self.values else F["BINARY"]["k32"]
        self.plan = study.plan({"k32":self.bin})
        self.pin = self.previous = digest(encode(self.plan))
        write(folder/"plan.json",encode(self.plan))

    def emit(self,i,ids=None,edit=None):
        def patch(row,t):
            if self.values:
                t.update(binary_sha256=self.bin,spawn_ns=t["spawn_ns"]+30*10**9)
                m = row.pop("early_keys")
                m.update(schema=2,plane="value",tag=s["TAGS"][m["mode"]])
                if m["tag"]:
                    m.update(sidecar_sha256="9"*64,sample_sha256="8"*64)
                row["tail_values"] = m
            if edit:
                edit(row,t)
        F["Records"].emit(self,i,ids,patch)

    def replay(self):
        return self.study.replay(self.root,self.pin)

    def child(self,folder):
        h = self.replay()["evidence_sha256"]
        keys,end = s["negative"](self.study,self.root,self.pin,h)
        return Chain(folder,Fixture(keys,end))


class Test(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.parent = Chain(self.root/"keys",F["FixtureStudy"]())
        self.parent.emit(0)
        self.parent.emit(1)

    def fresh(self):
        self.parent.emit(2,V["anchors"]("sham"))
        return self.parent.child(self.root/"values")

    def test_complete_series(self):
        c = self.fresh()
        for i in range(9):
            c.emit(i)
        out = self.root/"copy"
        r = c.study.seal(c.root,c.pin,out)
        self.assertEqual(r,c.study.replay(out,c.pin,r["evidence_sha256"]))
        self.assertTrue(r["complete"] and r["sham_comparable"])
        self.assertEqual(r["parent_pin"],self.parent.pin)
        self.assertFalse(r["eligible_for_unseen"] or r["timing_eligible"] or r["release_qualified"]
                         or r["independently_qualified"])
        self.assertEqual([x["value_tag"] for x in r["cases"]],[0,0xb610,0xb611]*3)
        self.assertEqual([x["comparison"]["first_difference"] for x in r["triplets"]],[42,48,57])
        with self.assertRaisesRegex(ValueError,"key binary"):
            c.study.plan(F["BINARY"])

    def test_rejection_seals_once(self):
        c = self.fresh()
        c.emit(0)
        c.emit(1)
        c.emit(2,c.study.correct("sham",7))
        r = c.study.seal(c.root,c.pin,self.root/"export")
        self.assertEqual(r["failures"][0]["codes"],["supplemental_retention_hold"])
        self.assertTrue(r["sham_comparable"])
        self.assertFalse(r["complete"])
        c.emit(3)
        with self.assertRaisesRegex(ValueError,"continued after failure"):
            c.replay()

    def test_no_unfinished_or_successful_key_parent(self):
        with self.assertRaises(ValueError):
            self.parent.child(self.root/"no")
        for i in range(2,9):
            self.parent.emit(i)
        with self.assertRaisesRegex(ValueError,"only sham"):
            self.parent.child(self.root/"no")

    def test_bad_key_link(self):
        self.fresh()
        with self.assertRaisesRegex(ValueError,"evidence drift"):
            s["negative"](self.parent.study,self.parent.root,self.parent.pin,"9"*64)

    def test_key_resource_failure_cannot_qualify(self):
        def change(row,t):
            t["samples"][0]["rows"]["TOTAL"]["wired_bytes"] = t["sampled_peak_bytes"] = 12<<30
        self.parent.emit(2,V["anchors"]("sham"),change)
        with self.assertRaisesRegex(ValueError,"clean key"):
            self.parent.child(self.root/"no")

    def test_matching_ids_with_incompatible_kv(self):
        c = self.fresh()
        c.emit(0,edit=lambda r,t:F["helpers"]["change_plane"](r,"final",10))
        self.assertEqual(c.replay()["failures"][0]["codes"],["key_parent_state_drift"])

    def test_repeated_key_hash(self):
        c = self.fresh()
        c.emit(0)
        c.emit(1,edit=lambda r,t:r["tail_values"].update(sample_sha256=c.study.keys["key_sample"]))
        self.assertEqual(c.replay()["failures"][0]["codes"],["key_witness_repeated"])

    def test_wrong_wire_domain(self):
        row = F["helpers"]["fixture"]("sham","shadow")
        job = dict(name="sham",mode="shadow")
        with self.assertRaisesRegex(ValueError,"plane confusion"):
            s["normalized"](row,job)
        m = dict(row.pop("early_keys"),schema=2,plane="value",tag=0xb610)
        for changes in (dict(tag=0xa510),dict(tag=0xb611),dict(plane="key"),dict(schema=1),
                        dict(visits=0),dict(mode="bf16"),dict(extra=0)):
            with self.subTest(changes=changes),self.assertRaisesRegex(ValueError,"value witness"):
                s["normalized"](dict(row,tail_values=dict(m,**changes)),job)
        for mode in V["MODES"]:
            self.assertEqual(s["value_env"](dict(OS_EARLY_KEYS=mode)),dict(OS_TAIL_VALUES=mode))
        with self.assertRaises(ValueError):
            s["value_env"](dict(OS_EARLY_KEYS="shadow",OS_TAIL_VALUES="bf16"))

    def test_private_selector_binding(self):
        # Substitute only the final process call. Exercise both frozen adapters.
        def observe(command,env,stdin):
            self.assertEqual(command,["dummy"])
            return env
        fake = SimpleNamespace(Popen=observe,DEVNULL=-1,SubprocessError=Exception,TimeoutExpired=Exception)
        proxy = SimpleNamespace(**vars(fake))
        proxy.Popen = s["bind"](s["invoke"],subprocess=fake)
        wrapped = s["bind"](s["run"].__globals__["g"]["capture"],subprocess=proxy,
                            g={"capture":F["collector_stub"]},V={"authorize":lambda *x:None})
        child = self.fresh()
        for job in child.plan["jobs"]:
            env = wrapped(child.study,"dummy",None,job,None,None,None)
            self.assertEqual(env,dict(OS_CORE_QUEUE="1",OS_TAIL_VALUES=job["mode"]))

    def test_sources(self):
        if PARENT is None:
            self.skipTest("pass --parent for original private K32 source pins")
        old,_ = S["base"]["render"](PARENT)
        new,receipt = S["render"](PARENT)
        self.assertEqual(digest(receipt),s["STAGE"])
        key = S["METAL"]
        split = b"kernel void osc_cache_attention4_tail("
        left,a = old[key].split(split)
        right,b = new[key].split(split)
        self.assertEqual(left,right)
        self.assertIn(b"as_type<uint>(val[j])",b)
        self.assertIn(b"val[j] = as_type<float>(uint(tailValues[off+j])",b)
        self.assertNotIn(b"key[j]",b)
        self.assertIn(b"0xb6110000u : 0xb6100000u",b)
        self.assertEqual(a[a.index(b"float score"):],b[b.index(b"float score"):])
        self.assertIn(b"input: values)\n        write(keys, 0, 32)\n        write(values, 3, 64)",new[S["READER"]])
        self.assertIn(b'guard env["OS_EARLY_KEYS"] == nil',new[S["COMMAND"]])
        with self.assertRaises(ValueError):
            S["shader"](old[key].decode().replace("key[j] = as_type<float>","changed"))


if __name__=="__main__":
    p = ArgumentParser(add_help=False)
    p.add_argument("--parent",type=Path)
    args,other = p.parse_known_args()
    PARENT=args.parent
    unittest.main(argv=[__file__,*other])
