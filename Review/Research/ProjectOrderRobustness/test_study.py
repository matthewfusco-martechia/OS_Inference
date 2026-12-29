"""Portable synthetic receipts. Optional --source binds regular source files in memory."""
import argparse
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import runpy
import struct
import unittest
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"study.py"))
P,R,O,D,TABLE,enc,sha = (S[k] for k in ("P","R","O","D","SCHEDULE","encode","digest"))
write = S["L"]["write"]
F = S["source"]("ProjectFitTrial/test_study.py","2c8eeb9fc78fa68680ac721fb871ff8dab933176505866fec6dc947fce3f9337")
T = F["T"]
BINARY = T["PIN"]
SOURCE = None


def f32(x):
    return struct.unpack(">f",struct.pack(">f",x))[0]


def bits(x):
    return int.from_bytes(struct.pack(">f",x),"big")


def distribution(scores,scale):
    # Only a toy mathematical counterexample. The real kernel uses online FP32 reductions.
    raw = [math.exp((x-max(scores))*scale) for x in scores]
    return [x/sum(raw) for x in raw]


class Fake(S["Study"]):
    def __init__(self):
        self.__dict__.update(vars(T["Synthetic"]()))
        self.attach_controls()

    def describe(self,job,row,proc):
        # Parent replay checks that only these inert synthetic IDs were reconstructed.
        return super().describe(job,dict(row,prompt_ids=None,text=None),proc)

    perfect = T["Synthetic"].perfect


def fixture(s,i,ids=None):
    name,mode = TABLE[i]
    if ids is None:
        ids = s.perfect(name) if mode=="scaled" else list(s.anchors[name]["ids"])
    active = F["control"]("dictionary" if name==D else name)
    data = dict(S["V"]["ROUTE"],token_ids=ids,prompt_ids=None,native_active_rows=32767,active_kv=active,
                ttft_s=.5,first_text_s=.501,decode_tps=63,resident_bytes=100,phys_footprint_peak_bytes=120,
                callback_ns=[500000000+round(j*1e9/63) for j in range(64)],
                scale_probe=dict(schema=1,mode=mode,prompt_sha256=R["PROMPTS"][name],bytes=16384,
                                 mlx_prefill_peak_bytes=300,commands=S["commands"](mode,ids,256)))
    if mode=="scaled":
        F["change_plane"](data,"final",7)
    return data


class Tests(unittest.TestCase):
    attempt,through,replay = (getattr(T["Results"],k) for k in ("attempt","through","replay"))
    _emit = S["bind"](T["Results"].emit,fixture=fixture,S=dict(S,parse=S["L"]["parse"]),PIN=BINARY)

    def emit(self,i,ids=None,change=None):
        self._emit(i,ids,change)

    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"data"
        self.root.mkdir()
        self.s = Fake()
        self.plan = self.s.plan(BINARY)
        raw = enc(self.plan)
        self.pin = self.previous = sha(raw)
        write(self.root/"plan.json",raw)

    def test_fixed_scalar_and_limit_of_hypothesis(self):
        gain = bits(f32(1+f32(f32(.1)*f32(math.log(4)))))
        self.assertEqual(gain,S["PINNED_GAIN"])
        rounded = ((gain+32767+((gain>>16)&1))>>16)<<16
        self.assertEqual(rounded,0x3f920000)
        g = struct.unpack(">f",rounded.to_bytes(4,"big"))[0]
        stock = f32(1/f32(math.sqrt(128)))
        scaled = f32(stock/(g*g))
        self.assertEqual((bits(stock),bits(scaled)),P["SCALES"])
        self.assertEqual(f32(scaled*g*g),stock)
        scores = [54,43,-12,3]
        a,b = (distribution(scores,v) for v in (stock,scaled))
        self.assertLess(b[0],a[0])
        self.assertGreater(b[1]/b[0],a[1]/a[0])
        self.assertEqual(sorted(range(4),key=a.__getitem__),sorted(range(4),key=b.__getitem__))
        # Flattening can also dilute an already correct key. No sign is assumed.

    def test_full_and_external_pins(self):
        self.through(8)
        doc = self.s.seal(self.root,self.pin,self.root.parent/"sealed")
        self.assertEqual(doc,self.replay(evidence=doc["evidence_sha256"]))
        self.assertTrue(doc["complete"])
        self.assertFalse(doc["eligible_for_unseen"] or doc["timing_eligible"] or doc["release_qualified"])
        self.assertEqual([r["correct_positions"] for r in doc["cases"]],[6,8,8,8,7,8,8,8])
        self.assertEqual([doc["cases"][j]["first_difference"] for j in (1,5)],[42,48])
        self.assertRaises(ValueError,self.replay,evidence="e"*64)
        self.assertRaises(ValueError,self.s.replay,self.root,"1"*64)

    def test_negative_kept(self):
        self.emit(0)
        self.emit(1,self.s.anchors["sham"]["ids"])
        doc = self.s.seal(self.root,self.pin,self.root.parent/"sealed")
        self.assertEqual(doc["status"],"scored_negative")
        self.assertEqual(doc["pending"],list(range(2,8)))
        self.assertIn("birch_not_recovered",doc["first_failure"]["codes"])
        self.emit(2)
        self.assertRaises(ValueError,self.replay)

    def test_dictionary_loss(self):
        self.through(3)
        ids = self.s.perfect(D)
        ids[7] = 15 if ids[7]!=15 else 16
        self.emit(3,ids)
        doc = self.replay()
        self.assertEqual(doc["status"],"scored_negative")
        self.assertIn("strict_loss",doc["first_failure"]["codes"])

    def test_changed_stop(self):
        self.emit(0)
        ids = self.s.perfect("sham")
        ids[55] = 151643
        self.emit(1,ids)
        doc = self.replay()
        self.assertEqual(doc["status"],"scored_negative")
        self.assertIn("ordinary_stop_changed",doc["first_failure"]["codes"])

    def test_no_hidden_prefill_change(self):
        self.emit(0)
        self.emit(1,change=lambda r,t:F["change_plane"](r,"prefill",236))
        doc = self.replay()
        self.assertEqual(doc["status"],"invalid")
        self.assertIn("prefill_changed",doc["first_failure"]["codes"])

    def test_witness(self):
        for i,(name,mode) in enumerate(TABLE[:2]):
            row = fixture(self.s,i)
            S["verify"](row,name,mode)
            self.assertRaises(ValueError,S["verify"],row,"original",mode)
            for j in range(10):
                bad = deepcopy(row)
                bad["scale_probe"]["commands"][-1][j] ^= 1
                self.assertRaises(ValueError,S["verify"],bad,name,mode)
            bad = deepcopy(row)
            bad["scale_probe"]["commands"][41][4] = P["SCALES"][1-i]
            self.assertRaises(ValueError,S["verify"],bad,name,mode)

    def test_interrupted_is_terminal(self):
        self.attempt(0)
        self.assertEqual(self.replay()["first_failure"]["phase"],"interrupted")
        self.assertRaises(FileExistsError,self.attempt,0)

    def test_post_stop_control(self):
        ids = list(self.s.anchors["sham"]["ids"])
        ids[63] = (ids[63]+1)%151936
        self.emit(0,ids)
        self.assertEqual(self.replay()["first_failure"]["codes"],["control_id_drift"])

    def test_state_control_and_resources(self):
        def change(row,trace):
            F["change_plane"](row,"final",218)
            row["resident_bytes"] = 12<<30
        self.emit(0,change=change)
        self.assertEqual(self.replay()["first_failure"]["codes"],["memory","control_state_drift"])
        t = self.root/"00.trace.json"
        trace = S["L"]["parse"](t.read_bytes())
        t.write_bytes(enc(dict(trace,swapouts=1)))
        self.assertRaises(ValueError,self.replay)

    def test_supervised_selector_and_idle_gate(self):
        # Substitutes inert functions for every OS interaction before entering the wrappers.
        def recording(study,cli,model,job,binary,previous,temp):
            study.lib["reg"]["inspect"](model,cli)
            return subprocess.Popen([],env={"OS_CORE_QUEUE":"1","OS_LOCAL_M5_QUEUE":"1"}),{}
        fake = SimpleNamespace(Popen=lambda command,*,env:env,DEVNULL=None,
                               SubprocessError=Exception,TimeoutExpired=Exception)
        before = dict(cpu_idle_pct=[0,9],gpu_busy_pct=15)
        for job in self.plan["jobs"]:
            template = S["bind"](S["L"]["capture"],g=dict(capture=recording),
                digest=lambda raw:job["prompt_file_sha256"],os=SimpleNamespace(environ={"OS_REQUIRE_POWER":"1"}),
                O={"trusted":lambda *args:{"pre_run_load":lambda:before}})
            invoke = S["bind"](S["capture"],subprocess=fake,L={"capture":template})
            lib = dict(reg=dict(inspect=lambda *x:None),driver={})
            stub = SimpleNamespace(lib=lib,data=self.s.data,response=None)
            env,trace = invoke(stub,None,None,job,None,None,None)
            self.assertEqual(env,dict(OS_ORDER_SCALE=job["mode"],OS_REQUIRE_POWER="1",
                                      OS_CORE_QUEUE="1",OS_LOCAL_M5_QUEUE="1"))
            self.assertEqual(trace["before"],before)
        before["gpu_busy_pct"]=16
        self.assertRaises(ValueError,invoke,stub,None,None,job,None,None,None)

    def test_marker_chain_and_one_use_with_synthetic_collector(self):
        self.emit(0)
        self.emit(1,self.s.anchors["sham"]["ids"])
        root = self.root.parent/"inert"
        root.mkdir()
        write(root/"plan.json",enc(self.plan))
        calls = []
        def recorded(study,cli,model,job,binary,previous,temp):
            i = job["index"]
            calls.append(i)
            payload = (self.root/f"{i:02}.result.json").read_bytes()
            trace = S["L"]["parse"]((self.root/f"{i:02}.trace.json").read_bytes())
            return payload,trace
        run = S["bind"](S["run"],os=SimpleNamespace(getenv=lambda k:"1"),
            lib={"driver":{"platform":lambda:self.plan["host"]}},
            shutil=SimpleNamespace(disk_usage=lambda x:SimpleNamespace(free=12<<30)),
            TemporaryDirectory=lambda **kw:TemporaryDirectory(dir=self.root.parent),
            g=dict(GIB=1<<30,capture=recorded),proof=lambda paths,old:BINARY)
        def advance(i,pin=self.pin):
            return run(self.s,root,pin,i,{"k32":None},None)
        self.assertRaises(ValueError,advance,1)
        self.assertRaises(ValueError,advance,0,"a"*64)
        self.assertEqual(advance(0)["status"],"partial")
        self.assertRaises(ValueError,advance,0)
        last = advance(1)
        self.assertEqual(last["status"],"scored_negative")
        self.assertEqual(last["pairs"][0]["stock_verified"],True)
        self.assertRaises(ValueError,advance,2)
        self.assertEqual(calls,[0,1])
        self.assertFalse((root/"02.attempt.json").exists())

    def test_reordered_or_retargeted_registration(self):
        for change in (lambda p:p["jobs"].reverse(),lambda p:p["jobs"][1].update(scale_bits=1),
                       lambda p:p["jobs"][1].update(prompt_file_sha256="9"*64),
                       lambda p:p.update(order_pin="9"*64,parent_pin="9"*64),
                       lambda p:p.update(release_qualified=True)):
            p=deepcopy(self.plan)
            change(p)
            raw=enc(p)
            (self.root/"plan.json").write_bytes(raw)
            self.assertRaises(ValueError,self.s.collect,self.root,sha(raw))

    def test_stage_if_requested(self):
        if not SOURCE:
            self.skipTest("Optional pinned source composition")
        original,_ = P["L"]["original"](SOURCE.resolve())
        files,manifest = P["render"](SOURCE)
        self.assertEqual(sha(manifest),S["STAGE"])
        raw = S["L"]["parse"](manifest)
        self.assertEqual(raw["prompts"],{"32704/"+n:h for n,h in R["PROMPTS"].items()})
        metal = P["BASE"]+"Metal/"
        shader = metal+"LongContext.hpp"
        self.assertEqual(files[shader],original[shader])
        self.assertIn(b"q[i][j] = scale * float(query",files[shader])
        cpp = files[metal+"MetalBackend.mm"].decode()
        self.assertEqual(cpp.count("p->scale ="),1)
        self.assertIn("if (scaled) p->scale = 0x1.164594p-4f",cpp)
        self.assertLess(cpp.index("*p = defaults;"),cpp.index("if (scaled)"))
        self.assertLess(cpp.index("if (scaled)"),cpp.index("dispatch(share ?"))
        self.assertLess(cpp.index("[enc endEncoding]"),cpp.index("offsetof(Params,scale)"))
        self.assertNotIn(b"OS_CHOICE_MARGIN",files[P["order"]["COMMAND"]])
        # Validate a disposable source inventory and synthetic object list without compiling.
        mock = self.root.parent/"package"
        mock.mkdir()
        for k,v in files.items():
            (mock/k).parent.mkdir(parents=True,exist_ok=True)
            write(mock/k,v)
        write(mock/"stage.json",manifest)
        binary = mock/"oscilla"
        write(binary,b"synthetic data only")
        fake_os = SimpleNamespace(access=lambda *_:True,X_OK=1)
        proof = S["bind"](S["proof"],os=fake_os)
        record = S["inputs"](self.s.old["objects"])
        write(mock/"build-inputs.json",record)
        self.assertEqual(proof(dict(k32=binary),self.s.old),{"k32":sha(binary.read_bytes())})
        self.assertEqual(len(S["L"]["parse"](record)["objects"]),20)
        for index in range(20):
            drift = self.s.old["objects"].copy()
            drift[index] = "d"*64
            (mock/"build-inputs.json").write_bytes(S["inputs"](drift))
            self.assertRaises(ValueError,proof,{"k32":binary},self.s.old)


if __name__=="__main__":
    arg = argparse.ArgumentParser(add_help=False)
    arg.add_argument("--source",type=Path)
    parsed,rest = arg.parse_known_args()
    SOURCE = parsed.source
    unittest.main(argv=[__file__,*rest])
