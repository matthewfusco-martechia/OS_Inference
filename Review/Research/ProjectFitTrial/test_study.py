"""Portable adversarial fixtures. All fit responses and the prerequisite are synthetic."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import runpy
import unittest

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"study.py"))
A,P,C,R,O,g,N,write,read,encode,digest,parse = (S[k] for k in
    ("A","P","C","R","O","g","N","write","read","encode","digest","parse"))
T = O["trusted"](HERE.parent/"ProjectLayerHistory/test_study.py",
    "6fb83b5969ad0a54715263905421793dd8fca9ada80242c9d27c5f2fa002bc53")
BINARY = {"k32":"e"*64}
SAMPLE = P["F"]["PATHS"][2]


def parent(root,order=SAMPLE):
    root.mkdir()
    raw = P["encode"](P["plan"]("d"*64,A["DRIVER"]))
    pin = digest(raw)
    record = P["encode"](dict(pin=pin,exit=0,stderr=False,state="captured",response=P["answer"](order)))
    write(root/"plan.json",raw)
    write(root/"attempt.json",P["encode"](P["attempt"](pin)))
    write(root/"result.json",record)
    return root,pin,P["seal"](pin,record)


class Synthetic(S["Study"]):
    def __init__(self,operand):
        self.__dict__.update(vars(T["Synthetic"]()))
        self.link(operand)
        self.codes["dictionary"] = self.codes.pop(R["D"])
        self.orders["dictionary"] = self.orders.pop(R["D"])
        self.data[N,"dictionary"] = self.data.pop((N,R["D"]))
        for name in S["CASES"]:
            assert A["original"](self.grade(name,self.anchors[name]["ids"]))==self.anchors[name]["grade"]

    def describe(self,job,row,proc):
        # No artificial input is authorized. Only after the synthetic CLI
        # bytes are reconstructed do we skip the second physical input check.
        return super().describe(job,dict(row,prompt_ids=None),proc)

    def perfect(self,name):
        return T["Synthetic"].perfect(self,name)


def control(name):
    if name=="dictionary":
        def part(rows):
            return R["kv"]["mark"]("k32",A["PROMPTS"][name],N,rows,
                [digest(encode([name,rows,i])) for i in range(240)])
        pre = part(N)
        return dict(schema=1,profile="k32",key=32,value=64,pitch=33792,
            checkpoint=R["kv"]["CHECKPOINT"],prompt_sha256=A["PROMPTS"][name],prefill=pre,
            prefix_after_decode=pre["sha256"],final=part(N+63))
    base = O["BANK"].parent/"choice-01"
    ix = parse(read(base/"index.json",C["INDEX"]["choice-01"]))
    path = {"sham":"00","original":"02","exchange":"04"}[name]+".result.json"
    return parse(read(base/"data"/path,ix["files"][path]))["active_kv"]


def fixture(s,i,ids=None):
    name,mode = S["SCHEDULE"][i]
    enabled,applied = mode!="off",mode=="fit"
    if ids is None:
        ids = s.perfect(name) if applied else s.anchors[name]["ids"].copy()
    hist = [0,400,1,2,C["GROUPS"]-403,0] if enabled else [0]*6
    probe = dict(mode=mode,prompt_sha256=A["PROMPTS"][name],order=s.proof["prefill_order"],
        steps=[17]*40,end=[N]*40,outcomes=hist,proposals=hist[1],selected=hist[1] if applied else 0,
        changed_history=12 if applied else 0,changed_decode=15 if applied else 0,
        checked_prefill=5120,checked_decode=5120,guards=4480 if enabled else 0,
        metal_high=6200000 if enabled else 0,witness_bytes=32768,mlx_peak_bytes=10<<30)
    row = dict(C["ROUTE"],native_active_rows=N+63,active_kv=control(name),fit_probe=probe,
        prompt_ids=None,token_ids=ids,text=None,ttft_s=.5,first_text_s=.501,decode_tps=63,
        callback_ns=[500000000+round(k*1e9/63) for k in range(64)],
        resident_bytes=100,phys_footprint_peak_bytes=120)
    if applied:
        for stage in ("prefill","final"):
            change_plane(row,stage,1)
            change_plane(row,stage,8)
    return row


def change_plane(row,stage,where):
    kv = row["active_kv"]
    part = kv[stage]
    part["planes"][where] = digest(encode([where,part["sha256"]]))
    kv[stage] = R["kv"]["mark"]("k32",kv["prompt_sha256"],N,part["active_tokens"],part["planes"])
    kv["prefix_after_decode"] = kv["prefill"]["sha256"]


class Replay(unittest.TestCase):
    attempt = T["Results"].attempt
    _emit = S["bind"](T["Results"].emit,fixture=fixture,PIN=BINARY,S=S)

    def emit(self,i,ids=None,change=None):
        self._emit(i,ids,change)

    through = T["Results"].through
    replay = T["Results"].replay

    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory(dir=HERE)
        cls.addClassCleanup(tmp.cleanup)
        cls.parent_data = parent(Path(tmp.name)/"synthetic")

    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.tmp/"mock"
        self.root.mkdir()
        self.s = Synthetic(self.parent_data)
        self.plan = self.s.plan(BINARY)
        raw = encode(self.plan)
        self.pin = self.previous = digest(raw)
        write(self.root/"plan.json",raw)

    def test_both_orders_and_torn_prerequisite(self):
        path,pin,evidence = parent(self.tmp/"operand",P["F"]["PATHS"][1])
        alt = Synthetic((path,pin,evidence))
        self.assertNotEqual(alt.plan(BINARY)["operand"],self.plan["operand"])
        for triple in ((path,"d"*64,evidence),(path,pin,"d"*64)):
            self.assertRaises(ValueError,A["operand"],triple)
        self.assertRaises(ValueError,alt.replay,self.root,self.pin,None,True)
        data = parse(read(path/"result.json"))
        data["response"]["rows"][2]["native"] = True
        raw = encode(data)
        (path/"result.json").write_bytes(raw)
        self.assertRaises(ValueError,alt.plan,BINARY)
        self.assertRaises(ValueError,A["operand"],(path,pin,P["seal"](pin,raw)))

    def test_all_twelve(self):
        self.through(12)
        target = self.tmp/"sealed"
        report = self.s.seal(self.root,self.pin,target)
        self.assertEqual(report,self.s.replay(target,self.pin,report["evidence_sha256"]))
        self.assertTrue(report["complete"])
        self.assertEqual(report["strict_gate"],C["gate"](self.s.normalized))
        self.assertEqual(report["strict_gate"]["status"],"complete")
        self.assertFalse(report["timing_eligible"] or report["eligible_for_unseen"] or report["release_qualified"])
        self.assertEqual([r["name"] for r in report["triplets"]],list(C["CASES"]))
        self.assertEqual([r["correct_positions"] for r in report["cases"]],[6,6,8,8,8,8,7,7,8,8,8,8])
        self.assertEqual([r["first_difference_through_stop"] for r in report["cases"][2::3]],[42,None,48,None])
        self.assertEqual(report["triplets"][0]["quality"]["changes"]["fields"]["gained"],["Birch","Elm"])
        self.assertEqual(report["triplets"][0]["quality"]["changes"]["anywhere"]["gained"],["Birch"])
        self.assertTrue(all(r["controls_match"] for r in report["triplets"]))
        self.assertEqual(report["verdict"],"complete")
        for f in target.glob("*.result.json"):
            row = parse(read(f))
            self.assertIsNone(row["prompt_ids"])
            self.assertIsNone(row["text"])
        self.assertRaises(ValueError,self.s.replay,target,self.pin,"b"*64)

    def test_sham_no_gain_is_a_real_negative(self):
        self.through(2)
        self.emit(2,self.s.anchors["sham"]["ids"])
        r = self.s.seal(self.root,self.pin,self.tmp/"negative")
        self.assertEqual(r["verdict"],"scored_negative")
        self.assertEqual(r["first_failure"]["codes"],["incomplete_answer"])
        self.assertEqual(r["pending"],list(range(3,12)))
        self.assertTrue(r["triplets"][0]["controls_match"])
        self.assertEqual(r["cases"][2]["correct_positions"],6)
        self.assertTrue(r["cases"][2]["comparison"]["same_64_ids"])
        self.emit(3)
        with self.assertRaisesRegex(ValueError,"continued after failure"):
            self.replay()

    def test_loose_numeric_and_premature_stop(self):
        self.through(2)
        ids = self.s.perfect("sham")
        ids[55] = 220
        self.emit(2,ids)
        result = self.replay()
        self.assertEqual(result["verdict"],"scored_negative")
        self.assertEqual(result["first_failure"]["index"],2)
        self.assertFalse(result["cases"][2]["quality"]["strict_gain"])

    def test_dictionary_regresses(self):
        self.through(5)
        ids = self.s.perfect("dictionary")
        ids[0] = 15
        self.emit(5,ids)
        r = self.replay()
        self.assertEqual(r["verdict"],"scored_negative")
        self.assertEqual(r["first_failure"]["codes"],["lost_field"])
        self.assertTrue(r["cases"][-1]["quality"]["strict_loss"])
        self.assertTrue(r["triplets"][0]["accepted"])

    def test_non_numeric_failure_is_scored(self):
        self.through(2)
        ids = self.s.perfect("sham")
        ids[0] = 39
        self.emit(2,ids)
        r = self.replay()
        self.assertEqual(r["verdict"],"scored_negative")
        self.assertEqual(r["first_failure"]["codes"],["non_numeric"])

    def test_shadow_poststop(self):
        self.emit(0)
        self.emit(1,change=lambda row,t:row["token_ids"].__setitem__(63,16))
        r = self.replay()
        self.assertEqual(r["first_failure"]["codes"],["control_id_drift"])
        self.assertEqual(r["verdict"],"implementation_failure")

    def test_historical_active_drift(self):
        self.emit(0,change=lambda r,t:change_plane(r,"final",239))
        self.assertEqual(self.replay()["first_failure"]["codes"],["historical_state_drift"])

    def test_dictionary_shadow_active_drift(self):
        self.through(4)
        self.emit(4,change=lambda r,t:change_plane(r,"prefill",2))
        self.assertEqual(self.replay()["first_failure"]["codes"],["shadow_active_drift"])

    def test_unfitted_fit_and_same_input_writer(self):
        a = fixture(self.s,0)
        b = fixture(self.s,2)
        no_change = A["compare"](a,a,"fit")
        self.assertEqual(no_change["state_holds"],["unchanged_prefill","unchanged_final"])
        for j in (0,3,4,5):
            row = deepcopy(b)
            change_plane(row,"prefill",j)
            self.assertEqual(A["compare"](a,row,"fit")["state_holds"],["layer_zero_prefill"])
        change_plane(b,"final",3)
        self.assertFalse(A["compare"](a,b,"fit")["state_holds"])
        b["token_ids"] = a["token_ids"]
        self.assertEqual(A["compare"](a,b,"fit")["state_holds"],["layer_zero_final"])

    def test_malformed_receipts(self):
        order = self.s.proof["prefill_order"]
        original = fixture(self.s,2)
        fields = dict(mode="shadow",order=P["F"]["PATHS"][1],prompt_sha256=A["PROMPTS"]["original"],
            steps=[17]*39+[16],end=[N+1]*40,guards=4479,witness_bytes=0,proposals=True,selected=0,
            changed_decode=0,changed_history=5121,outcomes=[1,400,0,0,C["GROUPS"]-401,0],
            checked_prefill=1,checked_decode=5119,metal_high=A["MIN_METAL"]-1,mlx_peak_bytes=True,extra=True)
        for k,v in fields.items():
            with self.subTest(k=k):
                m = dict(original["fit_probe"],**{k:v})
                self.assertRaises(ValueError,A["marker"],m,"sham","fit",order)
        for k,v in (("prompt_ids",[1]*N),("kv_bits",8),("native_active_rows",N+64),
                    ("reused_tokens",1),("callback_ns",[1]*64)):
            with self.subTest(k=k):
                self.assertRaises(ValueError,A["verify"],dict(original,**{k:v}),"sham","fit",
                                  order,self.s.anchors["sham"])

    def test_attempt_chain_and_resources(self):
        self.emit(0)
        self.assertRaises(ValueError,self.s.seal,self.root,self.pin,self.tmp/"short")
        self.attempt(1)
        self.assertEqual(self.replay()["first_failure"]["phase"],"interrupted")
        write(self.root/"01.failure.json",encode(dict(phase="collect",code="resident")))
        r = self.replay()
        self.assertEqual(r["verdict"],"resource_hold")
        self.assertEqual(r["strict_gate"]["first_failure"]["index"],1)
        self.assertEqual(r["pending"],list(range(2,12)))
        raw = read(self.root/"00.result.json")
        trace = parse(read(self.root/"00.trace.json"))
        for change in (dict(swapouts=1),dict(binary_sha256="b"*64),
                       dict(before=dict(cpu_idle_pct=[30,30],gpu_busy_pct=16)),
                       dict(power_start="Battery Power"),dict(previous_sha256="d"*64)):
            self.assertRaises(ValueError,self.s.validate,raw,dict(trace,**change),
                              self.plan["jobs"][0],BINARY["k32"],self.pin,0)

    def test_high_water(self):
        self.emit(0,change=lambda r,t:r["fit_probe"].update(mlx_peak_bytes=12<<30))
        self.assertEqual(self.replay()["verdict"],"resource_hold")

    def test_reregistration_or_reordering(self):
        self.assertRaises(ValueError,self.s.plan,{"k32":self.s.proof["binary"]})
        self.plan["jobs"][0],self.plan["jobs"][1] = self.plan["jobs"][1],self.plan["jobs"][0]
        raw = encode(self.plan)
        (self.root/"plan.json").write_bytes(raw)
        self.assertRaises(ValueError,self.s.replay,self.root,digest(raw),None,True)

    def test_selector_flow(self):
        def recording(study,cli,model,job,binary,previous,temp):
            study.lib["reg"]["inspect"](model,cli)
            return subprocess.Popen([],env={"OS_CORE_QUEUE":"1","OS_LOCAL_M5_QUEUE":"1"}),{}
        fake = SimpleNamespace(Popen=lambda command,*,env:env,DEVNULL=None,
                               SubprocessError=Exception,TimeoutExpired=Exception)
        for case in (0,1,2,4):
            job = self.plan["jobs"][case]
            template = S["bind"](S["L"]["capture"],g=dict(capture=recording),digest=lambda raw:job["prompt_file_sha256"],
                os=SimpleNamespace(environ={"OS_REQUIRE_POWER":"1"}),
                O={"trusted":lambda *args:{"pre_run_load":lambda:dict(cpu_idle_pct=[0,5],gpu_busy_pct=10)}})
            fn = S["bind"](S["capture"],subprocess=fake,L={"capture":template})
            lib = dict(reg=dict(inspect=lambda *x:None),driver={})
            stub = SimpleNamespace(lib=lib,data=self.s.data,proof=self.s.proof,response=None,attest=self.s.attest)
            env,trace = fn(stub,None,None,job,None,None,None)
            self.assertNotIn("OS_LAYER_HISTORY",env)
            self.assertEqual((env["OS_FIT_MODE"],env["OS_FIT_PREFILL"]),(job["mode"],SAMPLE))
            self.assertEqual(env["OS_REQUIRE_POWER"],"1")
            self.assertEqual(trace["before"]["gpu_busy_pct"],10)


if __name__=="__main__":
    unittest.main()
