"""Stdlib-only trial mutations using inert inputs and no child processes."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"study.py"))
D,bind,enc,sha,parse,write = (S[k] for k in ("D","bind","encode","digest","parse","write"))
T = S["O"]["trusted"](HERE.parent/"ProjectLayerHistory/test_study.py",
        "6fb83b5969ad0a54715263905421793dd8fca9ada80242c9d27c5f2fa002bc53")
U = S["O"]["trusted"](S["REPAIR"]/"test_repair.py",
        "90d4393575e64cac11d7e95f8415e1044063a3942526748ff053aef5808c6b67")
BINARY = T["PIN"]
SOURCE = None


class Fake(S["Study"]):
    def __init__(self):
        self.__dict__.update(vars(T["Synthetic"]()))
        self.attach()


def fixture(s,i,ids=None):
    row = U["receipt"](i,ids)["result"]
    return dict(row,ttft_s=.5,first_text_s=.501,decode_tps=63,
                callback_ns=[500000000+round(k*1e9/63) for k in range(64)])


class Trial(unittest.TestCase):
    attempt,through,replay = (getattr(T["Results"],k) for k in ("attempt","through","replay"))
    _emit = bind(T["Results"].emit,fixture=fixture,S=S,PIN=BINARY)

    def emit(self,i,ids=None,change=None):
        self._emit(i,ids,change)

    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"inert"
        self.root.mkdir()
        self.s = Fake()
        self.plan = self.s.plan(BINARY)
        raw = enc(self.plan)
        self.pin = self.previous = sha(raw)
        write(self.root/"plan.json",raw)

    def test_order_check_separate_from_safety(self):
        self.through(9)
        result = self.replay(partial=True)
        self.assertTrue(result["orders_passed"])
        self.assertFalse(result["dictionary_passed"] or result["complete"])
        self.assertEqual(result["pending"],[9,10,11])
        self.assertRaises(ValueError,self.s.seal,self.root,self.pin,self.root.parent/"unfinished")
        self.emit(9)
        self.emit(10)
        self.emit(11)
        exported = self.root.parent/"sealed"
        full = self.s.seal(self.root,self.pin,exported)
        self.assertEqual(full,self.s.replay(exported,self.pin,full["evidence_sha256"]))
        self.assertTrue(full["dictionary_passed"] and full["complete"])
        self.assertFalse(full["eligible_for_unseen"] or full["release_qualified"] or full["timing_eligible"])
        self.assertEqual([r["correct_positions"] for r in full["cases"]],[7,7,8,8,8,8,6,6,8,8,8,8])
        self.assertEqual([r["first_difference"] for r in full["cases"][2::3]],[48,56,42,56])
        self.assertEqual([r["first_difference_through_stop"] for r in full["cases"][2::3]],[48,None,42,None])
        self.assertEqual([r["state"]["historical_state_match"] for r in full["cases"][::3]],[True]*3+[None])
        self.assertTrue(all(r["state"]["canonical_match"] for r in full["cases"][1::3]))
        self.assertEqual(full["cases"][8]["changes"]["fields"]["gained"],["Birch","Elm"])
        self.assertEqual(D["review"](self.s.normalized)["status"],full["status"])
        for file in exported.glob("*.result.json"):
            record = parse(file.read_bytes())
            self.assertIsNone(record["prompt_ids"])
            self.assertIsNone(record["text"])
        self.assertNotIn(str(self.root).encode(),enc(full))
        self.assertRaises(ValueError,self.replay,evidence="f"*64)

    def test_negative_and_no_followup(self):
        self.through(2)
        self.emit(2,self.s.refs["original"]["ids"])
        r = self.s.seal(self.root,self.pin,self.root.parent/"negative")
        self.assertEqual(r["status"],"scored_negative")
        self.assertEqual(r["cases"][2]["correct_positions"],7)
        self.assertEqual(r["cases"][2]["visible_ids"],48)
        self.assertEqual(r["first_failure"]["index"],2)
        self.assertTrue(r["triplets"][0]["controls_match"])
        self.assertFalse(r["orders_passed"])
        self.assertEqual(r["pending"],list(range(3,12)))
        self.attempt(3)
        self.assertRaisesRegex(ValueError,"continued after failure",self.replay)

    def test_dictionary_veto_even_after_all_orders(self):
        self.through(11)
        row = fixture(self.s,11)
        ids = row["token_ids"]
        ids[21] = 15 if ids[21]!=15 else 16
        self.emit(11,ids)
        r = self.replay()
        self.assertTrue(r["orders_passed"])
        self.assertFalse(r["dictionary_passed"] or r["complete"])
        self.assertEqual(r["first_failure"]["case"],"dictionary")
        self.assertIn("loss",r["first_failure"]["codes"])
        self.assertEqual(r["cases"][11]["correct_positions"],7)
        self.assertEqual(len(r["cases"][11]["changes"]["raw"]["lost"]),1)

    def test_post_stop_control_drift(self):
        self.emit(0)
        ids = list(self.s.refs["original"]["ids"])
        ids[-1] ^= 1
        self.emit(1,ids)
        r = self.replay()
        self.assertEqual(r["first_failure"]["codes"],["anchor_drift"])
        self.assertEqual(r["cases"][1]["first_difference"],63)
        self.assertEqual(r["status"],"hold")
        self.assertFalse(r["triplets"][0]["controls_match"])

    def test_rehashed_shadow_mismatch(self):
        def change(row,t):
            x = row["recall_probe"]["canonical_k32"]
            mark = x["final"]
            mark["planes"][-1] = "1"*64
            x["final"] = D["K"]["mark"]("k32",x["prompt_sha256"],32704,32767,mark["planes"])
        self.emit(0)
        self.emit(1,change=change)
        r = self.replay()
        self.assertEqual(r["first_failure"]["codes"],["shadow_planes"])
        self.assertFalse(r["cases"][1]["state"]["canonical_match"])

    def test_changed_stop_and_new_loss(self):
        self.through(2)
        ids = fixture(self.s,2)["token_ids"]
        ids[55] = 151643
        self.emit(2,ids)
        r = self.replay()
        self.assertTrue(r["cases"][2]["exact"])
        self.assertIn("stop_changed",r["first_failure"]["codes"])
        self.assertFalse(r["complete"])

    def test_retain_unrecognized_visible_output(self):
        self.through(2)
        ids = fixture(self.s,2)["token_ids"]
        ids[50] = 198
        def change(row,t):
            row["token_ids"] = ids
            row["recall_probe"]["commands"] = D["commands"]("split",ids,256)
        self.emit(2,change=change)
        r = self.replay()
        self.assertEqual(r["status"],"hold")
        self.assertEqual(r["first_failure"]["codes"],["grammar_unverified"])
        self.assertEqual(r["cases"][2]["token_ids"],ids)
        self.assertEqual(r["cases"][2]["changes"]["fields"]["lost"],[])
        self.assertEqual(r["cases"][2]["correct_positions"],7)

    def test_reordered_attempts_and_forged_annotations(self):
        bad = deepcopy(self.plan)
        for key,value in (("jobs",bad["jobs"][::-1]),("parent_pin","f"*64),
                          ("stage","1"*64),("max_gpu_pct",100),("release_qualified",True)):
            raw = enc(dict(bad,**{key:value}))
            (self.root/"plan.json").write_bytes(raw)
            self.assertRaises(ValueError,self.s.collect,self.root,sha(raw))
        (self.root/"plan.json").write_bytes(enc(self.plan))
        self.attempt(0)
        self.assertEqual(self.replay()["first_failure"]["codes"],["interrupted"])
        write(self.root/"00.failure.json",enc(dict(phase="collect",code="resource")))
        self.assertEqual(self.replay()["first_failure"]["codes"],["resource"])
        write(self.root/"00.result.json",b"{}")
        self.assertRaises(ValueError,self.replay)

    def test_sample_power_swap_and_budget(self):
        self.emit(0,change=lambda r,t:r["recall_probe"].update(mlx_prefill_peak_bytes=12<<30))
        self.assertEqual(self.replay()["status"],"resource_hold")
        for m,b in self.plan["budgets"].items():
            self.assertLessEqual(b["required_bytes"],2560<<20)
            self.assertEqual(b["cache_bytes"],33792*(48640 if m=="stock" else 53760))
        path = self.root/"00.trace.json"
        t = parse(path.read_bytes())
        for changes in (dict(swapouts=1),dict(index=1),dict(power_end="Battery Power"),
                        dict(before=dict(cpu_idle_pct=[0,0],gpu_busy_pct=16)),
                        dict(samples=t["samples"][:1],attempted=1),
                        dict(previous_sha256="e"*64),dict(binary_sha256="b"*64),
                        dict(missed=[.9],attempted=3,exit_poll=True),
                        dict(samples=[dict(t["samples"][0],seconds=1.51),dict(t["samples"][1],seconds=1.9)])):
            path.write_bytes(enc(dict(t,**changes)))
            with self.subTest(changes=list(changes)),self.assertRaises(ValueError):
                self.replay()

    def test_child_selector_no_os_calls(self):
        def inert(study,cli,model,job,binary,previous,temp):
            study.lib["reg"]["inspect"](model,cli)
            return subprocess.Popen([],env={"OS_CORE_QUEUE":"1","OS_LOCAL_M5_QUEUE":"1"}),{}
        fake = SimpleNamespace(Popen=lambda command,*,env:env,DEVNULL=None,
                               SubprocessError=Exception,TimeoutExpired=Exception)
        before = dict(cpu_idle_pct=[0,8],gpu_busy_pct=15)
        for job in self.plan["jobs"]:
            template = bind(S["L"]["capture"],g=dict(capture=inert),
                digest=lambda raw:job["prompt_file_sha256"],os=SimpleNamespace(environ={"OS_REQUIRE_POWER":"1"}),
                O={"trusted":lambda *args:{"pre_run_load":lambda:before}})
            invoke = bind(S["capture"],subprocess=fake,L={"capture":template})
            lib = dict(reg=dict(inspect=lambda *x:None),driver={})
            stub = SimpleNamespace(lib=lib,data=self.s.data,response=None)
            env,trace = invoke(stub,None,None,job,None,None,None)
            self.assertEqual(env,dict(OS_RECALL_KEYS=job["mode"],OS_REQUIRE_POWER="1",
                                      OS_CORE_QUEUE="1",OS_LOCAL_M5_QUEUE="1"))
            self.assertEqual(trace["before"],before)
        before["gpu_busy_pct"]=16
        self.assertRaises(ValueError,invoke,stub,None,None,job,None,None,None)

    def test_single_use_spent_when_bad_command(self):
        self.emit(0)
        self.emit(1,change=lambda row,t:row["recall_probe"]["commands"][0].__setitem__(2,123))
        root = self.root.parent/"fresh"
        root.mkdir()
        write(root/"plan.json",enc(self.plan))
        calls = []
        def recorded(study,cli,model,job,binary,previous,temp):
            i = job["index"]
            calls.append(i)
            self.assertTrue((root/f"{i:02}.attempt.json").is_file())
            return (self.root/f"{i:02}.result.json").read_bytes(),parse((self.root/f"{i:02}.trace.json").read_bytes())
        exe = bind(S["execute"],os=SimpleNamespace(getenv=lambda k:"1"),
            lib={"driver":{"platform":lambda:self.plan["host"]}},
            shutil=SimpleNamespace(disk_usage=lambda x:SimpleNamespace(free=12<<30)),
            TemporaryDirectory=lambda **kw:TemporaryDirectory(dir=self.root.parent),
            g=dict(GIB=1<<30,capture=recorded),proof=lambda paths,old:BINARY)
        def run(i,pin=self.pin):
            return exe(self.s,root,pin,i,{"k32":None},None)
        self.assertRaises(ValueError,run,0,"0"*64)
        self.assertRaises(ValueError,run,1)
        self.assertEqual(run(0)["status"],"pending")
        self.assertRaises(ValueError,run,0)
        self.assertEqual(run(1)["first_failure"]["codes"],["coverage"])
        self.assertRaises(ValueError,run,2)
        self.assertEqual(calls,[0,1])
        self.assertFalse((root/"02.attempt.json").exists())

    def test_stage_inventory(self):
        if SOURCE is None:
            self.skipTest("optional pinned source")
        files,manifest = S["P"]["render"](SOURCE)
        self.assertEqual(sha(manifest),S["STAGE"])
        target = self.root.parent/"package"
        target.mkdir()
        for k,v in files.items():
            (target/k).parent.mkdir(parents=True,exist_ok=True)
            write(target/k,v)
        write(target/"stage.json",manifest)
        cli = target/"oscilla"
        write(cli,b"inert synthetic digest test")
        check = bind(S["proof"],os=SimpleNamespace(access=lambda *_:True,X_OK=1))
        record = S["inputs"](self.s.old["objects"])
        log = target/"build-inputs.json"
        write(log,record)
        self.assertEqual(check({"k32":cli},self.s.old),{"k32":sha(cli.read_bytes())})
        (target/next(iter(files))).write_bytes(b"changed")
        self.assertRaises(ValueError,check,{"k32":cli},self.s.old)
        (target/next(iter(files))).write_bytes(next(iter(files.values())))
        log.write_bytes(record+b" ")
        self.assertRaises(ValueError,check,{"k32":cli},self.s.old)


if __name__=="__main__":
    p = ArgumentParser(add_help=False)
    p.add_argument("--source",type=Path)
    opts,rest = p.parse_known_args()
    SOURCE = opts.source.resolve(strict=True) if opts.source else None
    unittest.main(argv=["test_study.py",*rest])
