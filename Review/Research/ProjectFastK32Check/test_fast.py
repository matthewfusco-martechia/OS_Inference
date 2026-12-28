"""Light CPU-only fixtures for the four-case fast K32 registration and replay."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

a=runpy.run_path(str(Path(__file__).with_name("fast.py")))
c,s,g,kv,lib,encode,digest,N=(a[k] for k in ("c","s","g","kv","lib","encode","digest","N"))
CLI,STAGE="b"*64,"d"*64
GIB=1<<30
TOKENIZER=None


class Toy:
    def decode(self,ids,skip_special_tokens=True):
        return "".join(str(t-15) if 15<=t<=24 else " " if t==220 else
                       ("" if skip_special_tokens else "<stop>") if t in (151643,151645) else "x" for t in ids)


def digits(text):
    return [220 if x==" " else 15+int(x) for x in text]


def inputs(tok):
    out={}
    for i,name in enumerate(c["CASES"]):
        raw=encode([i+11]*N)
        if name.startswith("agent"):
            case=dict(session=name,field_names=list("abcd"),expected=["123456","234567","345678",
                lib["work"]["SECRETS"][name]])
            codes=case["expected"]
        else:
            raw=raw[:-1]
            prior=lib["quality"]["prior"]
            nums,order=prior["records_for_seed"](100+i)
            case=dict(seed=100+i,record_starts=[(j+1)*3300 for j in range(8)],
                      request_order=[prior["NAMES"][j] for j in order])
            codes=[nums[j] for j in order]
            if name=="archive_logbook":
                codes.pop()
        ids=digits(" ".join(codes))
        ids+= [151645]+[151643]*(63-len(ids))
        anchor=dict(index=[14,4,12,11][i],result=digest(name.encode()),score=c["score"](tok,name,case,ids))
        out[N,name]=(raw,case,ids,anchor)
    return out


TOK=Toy()
DATA=inputs(TOK)


def proof(h,damage):
    def block(rows):
        planes=[digest(f"{h}/{rows}/{i}".encode()) for i in range(240)]
        if damage=="final" and rows>N or damage=="prefill" and rows==N:
            planes[4]="d"*64
        return kv["mark"]("k32",h,N,rows,planes)
    pre=block(N)
    return dict(schema=1,profile="k32",key=32,value=64,checkpoint=kv["CHECKPOINT"],prompt_sha256=h,
                pitch=33792,prefill=pre,prefix_after_decode=pre["sha256"],final=block(N+63))


def route(j,change=None):
    n=j["arm"]=="native"
    h=j["prompt_file_sha256"]
    return dict(schema=1,arm=j["arm"],audit=j["audit"],n=32704,reused=0,limit=64,width=2044,
                chunks=16,pitch=33792,kg=32,vg=64,active=32767,appends=680,projections=3120 if n else 0,
                tails=195 if n else 0,histories=585 if n else 0,history_tails=39 if n else 0,fused=624 if n else 0,
                prompt_sha256=h,active_kv=proof(h,change) if j["audit"] else None)


def sample(t,peak):
    def cells(size):
        return dict(dirty_bytes=size,swapped_or_compressed_bytes=0,clean_bytes=0,reclaimable_bytes=0,
                    resident_bytes=size,wired_bytes=2*GIB)
    return dict(seconds=t,rows={"TOTAL":cells(peak-GIB),"mapped file":cells(GIB)})


def synthetic(j,prev,cli,change=None):
    i=j["index"]
    arm=j.get("arm")
    fast=arm=="native"
    first=1 if change=="tie" or not fast else .8
    ids=[]
    if (N,j["name"]) in DATA:
        raw,_,tokens,_=DATA[N,j["name"]]
        ids=tokens[:]
        if change=="ids":
            ids[-1]=198
        if change=="stop":
            ids[0]=151643
        if change=="ticket":
            ids[-6:]=digits(lib["work"]["SECRETS"]["agent_b"])
        item=dict(engine="oscilla-cpp-metal",prefill="mlx",kv_bits=4,kv_group_size=s["WIDTHS"].get(j["group"],64),
                  kv_allocated_bytes=j["allocated"],dense_prefill=False,split_prefill=False,grouped_prefill=False,
                  prefill_step=2048,reused_tokens=int(change=="reuse"),split_projections=0,overlapped_attention=0,
                  prompt_ids=lib["parse"](raw),token_ids=ids,text=TOK.decode(ids),
                  ttft_s=first,first_text_s=first+.01,decode_tps=28 if change=="slow" else 63,
                  phys_footprint_peak_bytes=9*GIB,resident_bytes=9*GIB)
        data=g["swift"](item)+b"\n"
        kept=g["substitute"](data,item,g["EMPTY"])
    else:
        kept=data=b"{}\n"
    peak=(12 if change=="peak" else 11)*GIB
    t=dict(index=i,command=j["command"],binary_sha256=cli,previous_sha256=prev,
           checkpoint_sha256=kv["CHECKPOINT"],preflight_swapouts=0,power_start="AC Power",
           power_end="Battery Power" if change=="power" else "AC Power",
           swapouts=int(change=="swap"),elapsed_s=3.1,wall_s=3.1,attempted=3,
           samples=[sample(q,peak) for q in (1,2,3)],missed=[],exit_poll=False,
           result_sha256=digest(data),sampled_peak_bytes=peak,spawn_ns=(i+(30 if arm else 1))*4*10**9)
    if arm:
        info=route(j,change)
        if change=="wrong":
            info["histories"]+=1
        t.update(route=info,stderr_sha256=digest(b"M5_K32 "+encode(info)),exit_code=int(change=="exit"))
    return kept,t


def save(root,plan,count=16,mutations=None):
    root.mkdir()
    data=encode(plan)
    pin=prev=digest(data)
    (root/"plan.json").write_bytes(data)
    for i,j in enumerate(plan["jobs"][:count]):
        change=(mutations or {}).get(i)
        (root/f"{i:02}.attempt.json").write_bytes(encode(dict(index=i,plan=pin,previous=prev)))
        if change=="aborted":
            break
        if change=="failed":
            t=dict(index=i,previous=prev,failed_phase="exit",exit_code=17)
        else:
            binary=plan["binary"] if "arm" in j else plan["registered_cli"][str(j["group"])]
            kept,t=synthetic(j,prev,binary,change)
            (root/f"{i:02}.result.json").write_bytes(kept)
            if change=="orphan":
                break
        (root/f"{i:02}.trace.json").write_bytes(encode(t))
        prev=digest(encode(t))
    receipt=digest(encode({x.name:digest(x.read_bytes()) for x in root.iterdir()}))
    return root,pin,receipt


class Checks(unittest.TestCase):
    def setUp(self):
        td=TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.tmp=Path(td.name)
        old=SimpleNamespace(toks=TOK,tok=TOK,data=DATA,after=0,objects={},blocked={"a"*64},
                            binding=dict(plan=c["PIN"],evidence="5"*64,executable="c"*64))
        with patch.dict(c,Prior=lambda t,x:old):
            self.study=a["Study"](None,None)
        self.plan=self.study.plan(CLI,STAGE)

    def test_full_and_seal(self):
        folder,pin,receipt=save(self.tmp/"measure",self.plan)
        out=self.study.seal(folder,pin,self.tmp/"export",evidence=receipt)
        self.assertTrue(out["complete"] and out["faster_screen"])
        self.assertFalse(out["release_qualified"])
        self.assertEqual((out["audit_pairs"],out["timed_pairs"],out["matched_ids"]),(4,4,1024))
        self.assertEqual((out["matched_active_pairs"],out["ttft_wins"]),(4,4))
        self.assertEqual(out["rows"][4]["correct"],7)
        self.assertFalse(out["rows"][4]["strict"])
        self.assertEqual(len(list((self.tmp/"export").iterdir())),49)
        self.assertNotIn("ttft_s",out["rows"][0])
        self.assertIsNone(out["rows"][8]["cache"])
        self.assertEqual([j["arm"] for j in self.plan["jobs"]],
            ["reference","native","native","reference"]*2+["native","reference","reference","native"]*2)
        self.assertFalse(self.study.replay(folder,pin,partial=True)["faster_screen"])
        with self.assertRaises(ValueError):
            self.study.replay(folder,pin,evidence="f"*64)

    def test_failures(self):
        for change,reason in (("final","final changed at layer 0 plane VS"),
                              ("prefill","prefill changed at layer 0 plane VS"),
                              ("peak","sampled_peak_at_or_above_12_gib"),("ticket","foreign_ticket"),
                              ("ids","anchor_predictions"),("stop","anchor_predictions"),
                              ("aborted","started_without_receipt"),("failed","exit"),
                              ("orphan","started_without_receipt")):
            folder,pin,receipt=save(self.tmp/change,self.plan,2,{1:change})
            out=self.study.seal(folder,pin,self.tmp/("out"+change),True,receipt)
            self.assertIn(reason,out["failures"][0]["reasons"])
            self.assertFalse(out["complete"] or out["faster_screen"])
            if change=="ids":
                self.assertTrue(out["rows"][-1]["matched_through_stop"])
                self.assertEqual(out["matched_ids"],127)
            if change=="stop":
                self.assertFalse(out["rows"][-1]["matched_through_stop"])
        folder,pin,_=save(self.tmp/"continued",self.plan,3,{1:"ids"})
        with self.assertRaises(ValueError):
            self.study.replay(folder,pin,partial=True)

    def test_malformed(self):
        for change in ("wrong","power","swap","exit","reuse"):
            folder,pin,_=save(self.tmp/change,self.plan,1,{0:change})
            with self.assertRaises(ValueError):
                self.study.replay(folder,pin,partial=True)
        wrong=deepcopy(self.plan)
        wrong["jobs"][0]["env"]["OS_FAST_K32_AUDIT"]="0"
        folder,pin,_=save(self.tmp/"misroute",wrong,1)
        with self.assertRaises(ValueError):
            self.study.replay(folder,pin,partial=True)
        folder,pin,receipt=save(self.tmp/"incomplete",self.plan,1)
        with self.assertRaises(ValueError):
            self.study.replay(folder,pin)
        with self.assertRaises(ValueError):
            self.study.seal(folder,pin,self.tmp/"fake",True,receipt)

    def test_slow(self):
        for change,wins in (("slow",4),("tie",3)):
            folder,pin,_=save(self.tmp/change,self.plan,16,{8:change})
            out=self.study.replay(folder,pin)
            self.assertEqual(out["ttft_wins"],wins)
            self.assertTrue(out["complete"])
            self.assertFalse(out["faster_screen"])

    def test_route(self):
        for i in (0,1,8,9):
            j=self.plan["jobs"][i]
            obj=route(j)
            payload=b"M5_K32 "+encode(obj)
            self.assertEqual(c["stderr"](payload,j),obj)
            with self.assertRaises(ValueError):
                c["stderr"](payload+payload,j)
            for k,v in obj.items():
                bad=deepcopy(obj)
                bad[k]=True if type(v) is int else 1 if type(v) is bool else None if v is not None else {}
                with self.subTest(i=i,key=k),self.assertRaises((ValueError,TypeError)):
                    c["sidecar"](bad,j)

    def test_failed_run_consumes_index(self):
        root,pin,_=save(self.tmp/"device",self.plan,0)
        calls=[]
        def no_device(*args):
            calls.append(1)
            args[-1].update(phase="exit",code=17)
            raise ValueError("synthetic process failure")
        with patch.dict(a["device"],build=lambda *args:CLI,capture=no_device), \
             patch.dict(lib["driver"],platform=lambda:lib["classic"]["HOST"]), \
             patch.dict(a["os"].environ,OS_CORE_QUEUE="1",OS_LOCAL_M5_QUEUE="1"), \
             patch.object(a["shutil"],"disk_usage",return_value=SimpleNamespace(free=20*GIB)):
            with self.assertRaises(SystemExit):
                a["run"](self.study,root,pin,0,None,None)
            for i in (0,1):
                with self.assertRaises(ValueError):
                    a["run"](self.study,root,pin,i,None,None)
        self.assertEqual(calls,[1])
        out=self.study.replay(root,pin,partial=True)
        self.assertEqual(out["failures"],[dict(index=0,reasons=["exit"],exit_code=17)])

    def test_prior(self):
        jobs=[]
        for n,name in s["ORDER"]:
            raw,_,ids,_=DATA.get((n,name),(b"x",None,[1]*64,None))
            jobs.append(dict(n=n,name=name,group=64,prompt_file_sha256=digest(raw),
                        command=["probe",name+".ids.json","--kv-bits","4","--max-tokens","64"],
                        control=dict(ids_sha256=c["stamp"](ids))))
        parent=dict(jobs=jobs,registered_cli={"64":"e"*64,"32":"f"*64},checkpoint=kv["CHECKPOINT"],
                    objects=[digest(x.encode()) for x in g["OBJECTS"]])
        (self.tmp/"plan.json").write_bytes(encode(parent))
        with patch.dict(s,PARENT=digest(encode(parent)),EVIDENCE=self.tmp), \
             patch.dict(lib["work"],tokenizer=lambda t:TOK):
            plan=c["audit"]["prior_plan"](parent,"k32","7"*64)
            folder,pin,receipt=save(self.tmp/"prior",plan,18)
            def old_inputs(_):
                return {k:(r,case,None,None) for k,(r,case,_,_) in DATA.items()}
            with patch.dict(c["Prior"].__init__.__globals__,PIN=pin,inputs=old_inputs):
                old=c["Prior"](None,(folder,pin,receipt))
                self.assertEqual([old.data[N,k][3]["index"] for k in c["CASES"]],[14,4,12,11])
                with self.assertRaises(ValueError):
                    c["Prior"](None,(folder,pin,"8"*64))
                with self.assertRaises(ValueError):
                    c["Prior"](None,save(self.tmp/"drift",plan,18,{5:"ids"}))

    def test_known_inputs(self):
        if TOKENIZER is None:
            self.skipTest("supply --tokenizer for the four earlier input hashes")
        self.assertEqual(set(c["inputs"](lib["work"]["tokenizer"](TOKENIZER))),set(DATA))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--tokenizer",type=Path)
    TOKENIZER=cli.parse_args().tokenizer
    unittest.main(argv=[__file__])
