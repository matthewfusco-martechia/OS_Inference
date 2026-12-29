"""Offline tests. No real input tokens, executable, tokenizer or physical device."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"study.py"))
D,O,R,G,digest,encode,parse = (S[k] for k in ("D","O","R","g","digest","encode","parse"))
P,N = D["PROMPT"],D["N"]
BINS = {"k32":"a"*64,"g32":"b"*64}
BANK = D["evidence"]()
CHECK_SOURCE = False


class Alphabet:
    def decode(self,ids,skip_special_tokens=True):
        return "".join(str(t-15) if 15<=t<=24 else " " if t==220 else
                       "" if t in (151643,151645) and skip_special_tokens else "_" for t in ids)


def witness(ids,other=0x3fff):
    # All outside scores below all thirteen listed ones.
    bits = {t:0x3f00 for t in R["CHOICES"]}
    i = ids[43]
    bits[19 if i==23 else 23] = other
    bits[i] = 0x4000
    counts = [[t,x,sum(v>x for v in bits.values()),list(bits.values()).count(x)] for t,x in bits.items()]
    return dict(index=43,step=42,ring=0,witness=[32746,32747,2**32-1,1,i,ids[42],i],cpu_argmax=i,
                finite=151936,selected=counts,bands=[0]*(2*len(set(bits.values())))+[151936-13],
                outside_first=0,outside_max=0x3e00,payload_sha256=digest(encode(counts)))


def cache(profile,alter=None):
    mark,verify = D["geometry"](profile)
    def stage(n):
        planes = [digest(encode([profile,n,i])) for i in range(240)]
        if n==alter:
            planes[239] = "1"*64
        return mark(profile,P,N,n,planes)
    initial,final = stage(N),stage(N+63)
    kv = dict(schema=1,profile=profile,prompt_sha256=P,key=32,value=64 if profile=="k32" else 32,
              pitch=33792,prefill=initial,prefix_after_decode=initial["sha256"],final=final,
              checkpoint=D["KV"]["CHECKPOINT"])
    verify(kv,profile,P,N)
    return kv


class Fixture(S["Study"]):
    def __init__(self):
        self.lib,self.tok = O["lib"],Alphabet()
        self.data = {(N,"original"):(encode([1]*N)[:-1],None,None,None)}
        self.attach(deepcopy(BANK))
        self.after = 0
        self.earlier = cache("k32")

    def describe(self,job,row,proc):
        # Synthetic fill has no production prompt authorization. The real
        # receipt validator is also tested directly with this invalid fill.
        return super().describe(job,dict(row,prompt_ids=None),proc)


def synthetic(i):
    p,m = S["SCHEDULE"][i]
    ids = list(BANK["anchors"][p])
    marker = dict(schema=1,mode=m,prompt_sha256=P,mlx_prefill_peak_bytes=600,
                  bytes=311296 if m=="on" else 0,records=[witness(ids)] if m=="on" else [])
    return dict(**D["route"](p),token_ids=ids,prompt_ids=[1]*N,ttft_s=.5,first_text_s=.51,
                decode_tps=50,callback_ns=[500000000+20000000*j for j in range(64)],
                resident_bytes=100,phys_footprint_peak_bytes=101,native_active_rows=N+63,
                active_kv=cache(p),choice=marker)


class Test(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"records"
        self.root.mkdir()
        self.study = Fixture()
        self.plan = self.study.plan(BINS)
        raw = encode(self.plan)
        self.pin = self.previous = digest(raw)
        G["write"](self.root/"plan.json",raw)

    def add(self,i,mutation=None):
        key = self.root/f"{i:02}"
        j = self.plan["jobs"][i]
        row = synthetic(i)
        meter = dict(dirty_bytes=0,swapped_or_compressed_bytes=0,clean_bytes=100,
                     reclaimable_bytes=0,resident_bytes=100,wired_bytes=0)
        t = dict(index=i,previous_sha256=self.previous,command=j["command"],binary_sha256=BINS[j["group"]],
                 checkpoint_sha256=D["KV"]["CHECKPOINT"],preflight_swapouts=0,
                 spawn_ns=(10*i+1)*10**9,power_start="AC Power",power_end="AC Power",
                 elapsed_s=2,wall_s=2,swapouts=0,attempted=2,sampled_peak_bytes=100,missed=[],exit_poll=False,
                 samples=[dict(rows={"TOTAL":meter,"mapped file":meter},seconds=x) for x in (.75,1.5)],
                 before=dict(cpu_idle_pct=[40,60],gpu_busy_pct=15))
        if mutation:
            mutation(row,t)
        row["text"] = self.study.tok.decode(row["token_ids"])
        raw = G["swift"](row)
        t["result_sha256"] = digest(raw)
        G["write"](key.with_suffix(".attempt.json"),encode(dict(plan=self.pin,index=i,previous=self.previous)))
        G["write"](key.with_suffix(".result.json"),G["substitute"](raw,row,G["EMPTY"]))
        G["write"](key.with_suffix(".trace.json"),encode(t))
        self.previous = digest(encode(t))

    def test_complete_and_seal(self):
        for i in range(4):
            self.add(i)
        out = self.root.parent/"sealed"
        r = self.study.seal(self.root,self.pin,out)
        self.assertEqual(r,self.study.replay(out,self.pin,r["evidence_sha256"]))
        self.assertTrue(r["complete"])
        self.assertFalse(r["eligible_for_unseen"] or r["timing_eligible"] or r["release_qualified"])
        self.assertTrue(r["contrast"]["both_near_tie"])
        self.assertFalse(r["contrast"]["common_history_at_48"])
        self.assertEqual(r["contrast"]["lost"],["Birch"])
        self.assertEqual(r["contrast"]["gained"],["Elm"])
        self.assertEqual([x["earlier_active_match"] for x in r["cases"]],[True,True,None,None])
        self.assertEqual([x["visible_ids"] for x in r["cases"]],[48,48,55,55])
        self.assertTrue(all(not x["exact"] and x["correct_positions"]==7 for x in r["cases"]))
        for fn in out.glob("*.result.json"):
            row = parse(fn.read_bytes())
            self.assertIsNone(row["prompt_ids"])
            self.assertIsNone(row["text"])
        with self.assertRaisesRegex(ValueError,"evidence drift"):
            self.study.replay(out,self.pin,"0"*64)

    def test_one_tie_and_one_large_separation(self):
        a,b = BANK["anchors"].values()
        with self.assertRaisesRegex(ValueError,"argmax"):
            D["decision"](witness(a,0x4000),a)
        self.assertEqual(D["decision"](witness(b,0x4000),b)["birch_minus_cedar"]["magnitude"],"tie")
        self.assertEqual(D["decision"](witness(a,0x3ffc),a)["birch_minus_cedar"]["steps"],4)
        with self.assertRaisesRegex(ValueError,"ineligible"):
            D["decision"](witness(a),[151645]+a[1:])
        self.assertEqual(R["ordinal"](0x8000),R["ordinal"](0))

    def test_rank_step_and_feedback(self):
        ids = BANK["anchors"]["k32"]
        for index in range(7):
            r = witness(ids)
            r["witness"][index] ^= 1
            with self.assertRaises(ValueError):
                D["decision"](r,ids)
        for edit in (dict(index=42),dict(step=43),dict(ring=1),dict(cpu_argmax=19),
                     dict(bands=[1]),dict(outside_max=0x4100),dict(outside_max=0xff80)):
            with self.assertRaises(ValueError):
                D["decision"](dict(witness(ids),**edit),ids)
        r = witness(ids)
        r["selected"][8][2] += 1
        with self.assertRaisesRegex(ValueError,"rank counts"):
            D["decision"](r,ids)

    def test_new_prefix_new_stop_or_new_control(self):
        for p,i in (("k32",41),("k32",48),("g32",55),("g32",43),("g32",53)):
            a = deepcopy(BANK["anchors"])
            a[p][i] ^= 1
            with self.assertRaises(ValueError):
                D["split"](a)
        with self.assertRaises(ValueError):
            self.study.plan(dict(k32="1"*64,g32="1"*64))
        with self.assertRaises(ValueError):
            self.study.plan(dict(BINS,k32=next(iter(BANK["historic"]))))
        with self.assertRaisesRegex(ValueError,"unauthorized"):
            D["receipt"]("g32",synthetic(2),"off")

    def test_profile_domains(self):
        r = dict(synthetic(2),prompt_ids=None)
        self.assertEqual(D["receipt"]("g32",r,"off")["active_bytes"],32767*51200)
        for change in (dict(active_kv=cache("k32")),dict(kv_group_size={"key":32,"value":64}),
                       dict(native_active_rows=N+64),dict(kv_allocated_bytes=33792*48640),
                       dict(choice=synthetic(3)["choice"]),dict(callback_ns=[100]*64)):
            with self.assertRaises(ValueError):
                D["receipt"]("g32",dict(r,**change),"off")

    def test_historical_drift_and_spent_attempt(self):
        self.add(0,lambda r,t:r.update(active_kv=cache("k32",N)))
        report = self.study.seal(self.root,self.pin,self.root.parent/"fail")
        self.assertEqual(report["failures"][0]["codes"],["historical_k32_cache_drift"])
        self.assertIsNone(report["contrast"])
        self.add(1)
        with self.assertRaisesRegex(ValueError,"continued"):
            self.study.replay(self.root,self.pin)

    def test_late_prediction_drift(self):
        self.add(0)
        self.add(1,lambda r,t:r["token_ids"].__setitem__(63,19))
        report = self.study.replay(self.root,self.pin)
        self.assertEqual(report["failures"][0]["codes"],["anchor_drift"])
        self.assertIsNone(report["contrast"])

    def test_g32_final_plane(self):
        for i in range(3):
            self.add(i)
        self.add(3,lambda r,t:r.update(active_kv=cache("g32",N+63)))
        report = self.study.replay(self.root,self.pin)
        self.assertEqual(report["failures"][0]["codes"],["off_on_cache_drift"])
        self.assertIsNone(report["contrast"])

    def test_attempt_and_safety(self):
        self.add(0)
        with self.assertRaisesRegex(ValueError,"unfinished"):
            self.study.seal(self.root,self.pin,self.root.parent/"incomplete")
        G["write"](self.root/"01.attempt.json",encode(dict(plan=self.pin,index=1,previous=self.previous)))
        self.assertEqual(self.study.replay(self.root,self.pin)["failures"][0]["codes"],["interrupted"])
        raw = (self.root/"00.result.json").read_bytes()
        trace = parse((self.root/"00.trace.json").read_bytes())
        for mutation in (dict(before=dict(cpu_idle_pct=[40,80],gpu_busy_pct=16)),dict(power_end="Battery Power"),
                         dict(swapouts=1),dict(previous_sha256="7"*64),dict(binary_sha256=BINS["g32"])):
            with self.assertRaises(ValueError):
                self.study.validate(raw,dict(trace,**mutation),self.plan["jobs"][0],BINS["k32"],self.pin,0)

    def test_memory_bound(self):
        self.add(0,lambda r,t:r.update(phys_footprint_peak_bytes=12<<30))
        self.assertEqual(self.study.replay(self.root,self.pin)["failures"][0]["codes"],["high_water"])

    def test_plan_identity(self):
        self.plan["jobs"][1]["group"] = "g32"
        raw = encode(self.plan)
        (self.root/"plan.json").write_bytes(raw)
        with self.assertRaisesRegex(ValueError,"plan drift"):
            self.study.replay(self.root,digest(raw))
        self.assertIs(S["main"].__globals__["run"].__globals__["g"]["capture"],S["capture"])

    def test_stage(self):
        if not CHECK_SOURCE:
            self.skipTest("optional immutable source composition")
        st = runpy.run_path(str(HERE/"stage.py"))
        for p in S["ARMS"]:
            files,raw = st["render"](p)
            self.assertEqual(digest(raw),S["STAGES"][p])
            self.assertEqual(parse(raw)["prompts"],{"32704/original":P})
            backend = files["Sources/OscillaEngine/Metal/MetalBackend.mm"].decode()
            self.assertIn("snapshots && step == 42",backend)
            self.assertEqual(backend.count("[b copyFromBuffer:"),5)
            self.assertIn("p->forced == -1",backend)
            reader = files["Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift"].decode()
            self.assertIn('ActiveKV(profile: "'+p+'"',reader)
            self.assertIn("active * "+str(S["ROW"][p]),reader)
            self.assertIn("[43].enumerated()",reader)
            self.assertNotIn("[42,48].enumerated()",reader)
            self.assertEqual(files["Apps/BaselineBench/Sources/oscilla/Command.swift"].count(P.encode()),1)


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--check-source",action="store_true")
    args,rest = parser.parse_known_args()
    CHECK_SOURCE = args.check_source
    unittest.main(argv=[__file__,*rest])
