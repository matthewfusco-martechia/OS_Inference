"""Self-contained CPU replay. Only synthetic BF16 scores, times and hashes."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
s = runpy.run_path(str(HERE/"study.py"))
R,V,O,g,encode,digest = (s[x] for x in ("R","V","O","g","encode","digest"))
write = O["write"]
T = O["trusted"](HERE.parent/"ProjectEarlyRetrievalCheck/test_study.py",
                 "ccdc698fd5b365a009324dcc9216cfd304eb9c2db514005ee1e6a2fb47bf811d")
PARENT = None


def observation(ids,j,edits=None,outside=0x3e00,earliest=0):
    # Thirteen test logits, one outside maximum and all remaining IDs tied at -1.
    listed = R["CHOICES"]
    bits = {t:0x3f00 for t in listed}
    bits[ids[j]] = 0x4000
    bits.update(edits or {})
    values = [R["score"](x) for x in bits.values()]+[R["score"](outside)]
    assert min(values)>-1
    selected = [[t,bits[t],sum(y>x for y in values),values.count(x)]
                for t,x in zip(listed,values[:-1])]
    levels = sorted(set(values[:-1]),reverse=True)
    bands = [0]*(2*len(levels)+1)
    bands[-1] = R["VOCAB"]-len(values)
    bands[2*sum(x>values[-1] for x in levels)+int(values[-1] in levels)] += 1
    return dict(index=j,step=j-1,ring=2,witness=[32703+j,32704+j,2**32-1,0,ids[j],ids[j-1],ids[j]],
                cpu_argmax=ids[j],finite=151936,selected=selected,bands=bands,
                outside_max=outside,outside_first=earliest,payload_sha256=digest(encode([ids,j,bits])))


class Fixture(s["Study"]):
    def __init__(self):
        self.__dict__.update(vars(T["FixtureStudy"]()))

    def describe(self,job,row,proc):
        # Synthetic prompt fills have no authorization for the real executable.
        return super().describe(job,dict(row,prompt_ids=None,text=None),proc)


class Replay(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"trial"
        self.root.mkdir()
        self.study = Fixture()
        self.plan = self.study.plan(T["BINARY"])
        raw = encode(self.plan)
        self.pin = self.previous = digest(raw)
        write(self.root/"plan.json",raw)

    def add(self,i,change=None):
        def fill(r,t):
            name,mode = s["SCHEDULE"][i]
            del r["early_keys"]
            r["callback_ns"] = [500000000+20000000*j for j in range(64)]
            r["decode_tps"] = 50
            r["choice"] = dict(schema=1,mode=mode,prompt_sha256=V["PROMPTS"][name],
                bytes=622592 if mode=="on" else 0,mlx_prefill_peak_bytes=910,
                records=[observation(r["token_ids"],j) for j in (42,48)] if mode=="on" else [])
            t["before"] = dict(cpu_idle_pct=[10,60],gpu_busy_pct=15)
            if change:
                change(r,t)
        # Use the original byte reconstruction and trace chain fixture. Override
        # only the record factory's old mode name.
        def fixture(name,mode,ids=None):
            return T["helpers"]["fixture"](name,"reference",ids)
        emit = s["bind"](T["Records"].emit,helpers={"fixture":fixture})
        emit(self,i,None,fill)

    def test_six_fresh_controls(self):
        for i in range(6):
            self.add(i)
        dst = self.root.parent/"sealed"
        out = self.study.seal(self.root,self.pin,dst)
        self.assertEqual(out,self.study.replay(dst,self.pin,out["evidence_sha256"]))
        self.assertTrue(out["complete"])
        self.assertFalse(out["timing_eligible"] or out["eligible_for_unseen"] or out["release_qualified"])
        self.assertEqual([t["correct_positions"] for t in out["pairs"]],[6,7,8])
        self.assertEqual([t["stop_index"] for t in out["pairs"]],[48,48,55])
        self.assertEqual([t["first_wrong_index"] for t in out["pairs"]],[42,48,None])
        self.assertEqual([t["decisions"][1]["prefix"] for t in out["pairs"]],["already_wrong","correct","correct"])
        for pair in out["pairs"]:
            self.assertEqual(pair["scratch_delta_bytes"],622592)
        for f in dst.glob("*.result.json"):
            row = s["parse"](f.read_bytes())
            self.assertIsNone(row["prompt_ids"])
            self.assertIsNone(row["text"])
        with self.assertRaisesRegex(ValueError,"evidence drift"):
            self.study.replay(dst,self.pin,"0"*64)

    def test_tie_and_one_step(self):
        ids = V["anchors"]("original")
        w = observation(ids,42,{22:0x4000})
        self.assertEqual(R["ranks"](w,ids,42)[0][17]["tied"],2)
        w = observation(ids,42,{22:0x3fff})
        expected = T["FixtureStudy"]().correct("original")[:55]
        d = R["decision"](w,ids,42,expected)
        self.assertEqual(d["winner_minus_runner_up"],
                         dict(raw=0.0078125,bf16_steps=1,separation="adjacent"))
        self.assertEqual(R["ordinal"](0x8000),R["ordinal"](0))
        self.assertEqual(R["score"](0xbf80),-1.0)
        # An outside maximum can tie only if its first ID follows the winner.
        tie = observation(ids,42,outside=0x4000,earliest=10)
        self.assertEqual(R["ranks"](tie,ids,42)[0][17]["rank"],1)
        for bad in (observation(ids,42,{16:0x4000}), observation(ids,42,{22:0x4001}),
                    observation(ids,42,outside=0x4000),observation(ids,42,outside=0x4100)):
            with self.assertRaisesRegex(ValueError,"argmax"):
                R["ranks"](bad,ids,42)

    def test_rank_tampering(self):
        ids = V["anchors"]("sham")
        row = observation(ids,42)
        for field,value in (("index",41),("step",42),("ring",0),("cpu_argmax",17),("finite",True),
                            ("payload_sha256","0"*64),("outside_max",0x7fc1),("outside_first",7),
                            ("bands",[0,1]),("unknown",123)):
            with self.subTest(field=field),self.assertRaises(ValueError):
                R["ranks"](dict(row,**{field:value}),ids,42)
        for k in range(7):
            x = deepcopy(row)
            x["witness"][k] ^= 1
            with self.assertRaises(ValueError):
                R["ranks"](x,ids,42)
        for slot,v in ((0,16),(1,0xff80),(2,9),(3,151936)):
            x = deepcopy(row)
            x["selected"][0][slot] = v
            with self.assertRaises(ValueError):
                R["ranks"](x,ids,42)

    def test_first_stop_censors_later_scores(self):
        ids = V["anchors"]("sham")
        expected = T["FixtureStudy"]().correct("sham")[:55]
        self.assertTrue(R["decision"](observation(ids,48),ids,48,expected)["stop_here"])
        ids[44] = 151643
        self.assertEqual(R["decision"]({},ids,48,expected),dict(index=48,eligible=False,reason="after_first_stop"))

    def test_active_mismatch_stops(self):
        self.add(0)
        self.add(1,lambda r,t:T["helpers"]["change_plane"](r,"final",239))
        report = self.study.seal(self.root,self.pin,self.root.parent/"hold")
        self.assertEqual(report["failures"],[dict(index=1,codes=["cache_drift"])])
        self.assertFalse(report["pairs"])
        self.add(2)
        with self.assertRaisesRegex(ValueError,"continued after failure"):
            self.study.replay(self.root,self.pin)

    def test_after_stop_anchor_still_required(self):
        self.add(0)
        self.add(1,lambda r,t:r["token_ids"].__setitem__(63,18))
        r = self.study.replay(self.root,self.pin)
        self.assertEqual(r["failures"][0]["codes"],["anchor_drift"])
        self.assertEqual(r["pairs"],[])

    def test_wrong_physical_provenance(self):
        self.add(0)
        raw = (self.root/"00.result.json").read_bytes()
        trace = s["parse"]((self.root/"00.trace.json").read_bytes())
        for edit in (dict(before={"cpu_idle_pct":[5,6],"gpu_busy_pct":16}),dict(swapouts=1),
                     dict(previous_sha256="3"*64),dict(power_start="Battery Power"),dict(missed=[1.9])):
            with self.subTest(edit=edit),self.assertRaises(ValueError):
                self.study.validate(raw,dict(trace,**edit),self.plan["jobs"][0],"f"*64,self.pin,0)
        with self.assertRaisesRegex(ValueError,"unfinished"):
            self.study.seal(self.root,self.pin,self.root.parent/"unfinished")
        write(self.root/"01.attempt.json",encode(dict(plan=self.pin,index=1,previous=self.previous)))
        self.assertEqual(self.study.replay(self.root,self.pin)["failures"][0]["codes"],["interrupted"])

    def test_high_water_hold(self):
        self.add(0,lambda r,t:r.update(phys_footprint_peak_bytes=12<<30))
        self.assertEqual(self.study.replay(self.root,self.pin)["failures"][0]["codes"],["high_water"])

    def test_callback_binding(self):
        self.add(0,lambda r,t:r["callback_ns"].__setitem__(48,1))
        with self.assertRaisesRegex(ValueError,"callback order"):
            self.study.replay(self.root,self.pin)

    def test_off_has_no_observation(self):
        self.add(0,lambda r,t:r["choice"].update(bytes=622592))
        with self.assertRaisesRegex(ValueError,"observer mode"):
            self.study.replay(self.root,self.pin)

    def test_registration_and_source(self):
        self.plan["jobs"][0]["mode"] = "on"
        raw = encode(self.plan)
        (self.root/"plan.json").write_bytes(raw)
        with self.assertRaisesRegex(ValueError,"plan drift"):
            self.study.replay(self.root,digest(raw))
        self.assertEqual(s["main"].__globals__["run"].__globals__["g"]["capture"],s["capture"])
        with self.assertRaisesRegex(ValueError,"unauthorized prompt"):
            V["authorize"]("sham",b"[]")

    def test_command_scope(self):
        def stub(study,cli,model,job,binary,previous,temp):
            study.lib["reg"]["inspect"](model,cli)
            return subprocess.Popen(["dummy"],env={"OS_CORE_QUEUE":"1"},stdin=subprocess.DEVNULL),{}
        load = lambda:dict(cpu_idle_pct=[20,90],gpu_busy_pct=2)
        process = SimpleNamespace(Popen=lambda cmd,env,stdin:env,DEVNULL=-1,
                                  TimeoutExpired=Exception,SubprocessError=Exception)
        args = dict(O={"trusted":lambda *args:{"pre_run_load":load}},V={"authorize":lambda *args:None},
                    g={"capture":stub},os=SimpleNamespace(getenv=lambda key:"1"),subprocess=process)
        local = SimpleNamespace(lib={"reg":{"inspect":lambda *a:None},"driver":{}},response=None,data=self.study.data)
        for j in self.plan["jobs"]:
            env,trace = s["bind"](s["capture"],**args)(local,None,None,j,None,None,None)
            self.assertEqual(env,dict(OS_CORE_QUEUE="1",OS_CHOICE_MARGIN=j["mode"],OS_REQUIRE_POWER="1"))
            self.assertEqual(trace,dict(before=load()))

    def test_render(self):
        if PARENT is None:
            self.skipTest("provide --parent for private in-memory source check")
        stage = runpy.run_path(str(HERE/"stage.py"))
        files,raw = stage["render"](PARENT)
        self.assertEqual(digest(raw),s["STAGE"])
        self.assertEqual(s["parse"](raw)["prompts"],{"32704/"+k:v for k,v in V["PROMPTS"].items()})
        fn = "Sources/OscillaEngine/Metal/MetalBackend.mm"
        old = (PARENT/fn).read_text()
        new = files[fn].decode()
        projection = old[old.index("        Ref input(tokens"):old.index("        commands[s] = cb;")]
        self.assertIn(projection,new)
        self.assertLess(new.index("dispatch(argmax"),new.index("[cb blitCommandEncoder]"))
        self.assertLess(new.index("[b endEncoding]"),new.index("[cb commit]"))
        self.assertEqual(new.count("[b copyFromBuffer:"),5)
        self.assertIn("step == 41 || step == 47",new)
        self.assertIn("p->forced == -1",new)


if __name__=="__main__":
    p = ArgumentParser(add_help=False)
    p.add_argument("--parent",type=Path)
    a,extra = p.parse_known_args()
    PARENT = a.parent
    unittest.main(argv=[__file__,*extra])
