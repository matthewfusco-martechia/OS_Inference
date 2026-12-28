"""CPU-only native-width replay tests. No process, checkpoint or Metal device is opened."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

a=runpy.run_path(str(Path(__file__).with_name("width.py")))
c,g,lib,N,digest,encode=(a[k] for k in ("c","g","lib","N","digest","encode"))
PINS={"g64":"d"*64,"k32":"b"*64}
GIB=1<<30
SCREEN=TOKENIZER=None


class Toy:
    def decode(self,ids,skip_special_tokens=True):
        return "".join(str(t-15) if 15<=t<=24 else " " if t==220 else
                       ("" if skip_special_tokens else "<stop>") if t in (151643,151645) else "x"
                       for t in ids)


def digits(text):
    return [220 if x==" " else 15+int(x) for x in text]


def fixtures():
    tok=Toy()
    bank=SimpleNamespace(tok=tok,after=0,blocked={"a"*64},objects={},binding={},jobs=[],data={},anchors={})
    for i,(name,arm) in enumerate(a["ORDER"]):
        raw=encode([10+i//2]*N)
        if name in lib["NAMES"]:
            codes=["234562","345671","456781","567891"]
            case=dict(session=name,field_names=list("abcd"),expected=codes)
        else:
            raw=raw[:-1]
            seed=100+i//2
            prior=lib["quality"]["prior"]
            numbers,order=prior["records_for_seed"](seed)
            codes=[numbers[j] for j in order]
            case=dict(seed=seed,request_order=[prior["NAMES"][j] for j in order],
                      record_starts=[(j+1)*3300 for j in range(8)])
        if name=="archive_logbook":
            codes=codes[:-1]
        ids=digits(" ".join(codes))
        ids+=[151645]+[151643]*(63-len(ids))
        ids[-1]=15 if arm=="k32" else 16
        old=dict(index=2+(i^1),score=c["score"](tok,name,case,ids))
        bank.anchors[name,arm]=ids,old
        bank.data[N,name]=raw,case,None,None
        bank.jobs.append(dict(index=i,n=N,name=name,arm=arm,group=a["GROUP"][arm],prior=old,
                       allocated=a["ROW"][arm]*33792,prompt_file_sha256=digest(raw),
                       command=["probe",name+".ids.json","--kv-bits","4","--max-tokens","64"],
                       env={"OS_NATIVE_WIDTH":arm}))
    return bank


def sample(second,peak):
    def group(n):
        return dict(dirty_bytes=n,swapped_or_compressed_bytes=0,clean_bytes=0,reclaimable_bytes=0,
                    resident_bytes=n,wired_bytes=2*GIB)
    return dict(seconds=second,rows={"TOTAL":group(peak-GIB),"mapped file":group(GIB)})


def artificial(study,j,previous,mutation):
    name,arm,i=j["name"],j["arm"],j["index"]
    ids=study.old.anchors[name,arm][0][:]
    if mutation in ("ids","continuation"):
        ids[-1]=19
    if mutation=="stop":
        ids[1]=151643
    if mutation=="ticket":
        ids[-6:]=digits(lib["work"]["SECRETS"]["agent_b"])
    first=.8 if arm=="k32" else 1
    item=dict(engine="oscilla-cpp-metal",prefill="mlx",kv_bits=4,kv_group_size=a["WIDTH"][arm],
              kv_allocated_bytes=j["allocated"],dense_prefill=False,split_prefill=False,grouped_prefill=False,
              prefill_step=2048,reused_tokens=0,split_projections=0,overlapped_attention=0,
              prompt_ids=lib["parse"](study.data[N,name][0]),token_ids=ids,text=study.tok.decode(ids),
              ttft_s=first,first_text_s=first+.01,decode_tps=63,phys_footprint_peak_bytes=9*GIB,
              resident_bytes=9*GIB)
    if mutation=="width":
        item["kv_group_size"]=64
    if mutation=="reuse":
        item["reused_tokens"]=1
    if mutation=="allocation":
        item["kv_allocated_bytes"]-=1
    if mutation=="prompt":
        item["prompt_ids"][20]+=1
    raw=g["swift"](item)+b"\n"
    peak=(12 if mutation=="peak" else 11)*GIB
    info=a["route"](j)
    if mutation=="fallback":
        info["histories"]-=1
    trace=dict(index=i,command=j["command"],binary_sha256=PINS["g64" if mutation=="binary" else arm],
           previous_sha256=previous,checkpoint_sha256=a["kv"]["CHECKPOINT"],preflight_swapouts=0,
           power_start="AC Power",power_end="Battery Power" if mutation=="power" else "AC Power",
           swapouts=int(mutation=="swap"),elapsed_s=3.1,wall_s=3.1,attempted=3,exit_poll=False,missed=[],
           samples=[sample(q,peak) for q in (1,2,3)],result_sha256=digest(raw),sampled_peak_bytes=peak,
           spawn_ns=(i+1)*4*10**9,route=info,stderr_sha256=digest(a["PREFIX"]+encode(info)),exit_code=0)
    if mutation=="gap":
        trace.update(samples=trace["samples"][1:],attempted=2)
    return g["substitute"](raw,item,g["EMPTY"]),trace


class Test(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        with patch.dict(a["Study"].__init__.__globals__,Prior=lambda *_:fixtures()):
            self.study=a["Study"](None,None)
        self.plan=deepcopy(self.study.plan(PINS))

    def save(self,mutation="",count=16):
        root=self.root/("trial-"+mutation)
        root.mkdir()
        data=encode(self.plan)
        pin=prev=digest(data)
        (root/"plan.json").write_bytes(data)
        for i,j in enumerate(self.plan["jobs"][:count]):
            (root/f"{i:02}.attempt.json").write_bytes(encode(dict(index=i,plan=pin,previous=prev)))
            if mutation=="interrupted":
                break
            if mutation=="failed":
                t=dict(index=i,previous=prev,failed_phase="exit",exit_code=7)
            else:
                kept,t=artificial(self.study,j,prev,mutation if i==0 else "")
                (root/f"{i:02}.result.json").write_bytes(kept)
                if mutation=="orphan":
                    break
            (root/f"{i:02}.trace.json").write_bytes(encode(t))
            prev=digest(encode(t))
        return root,pin

    def test_full(self):
        folder,pin=self.save()
        r=self.study.seal(folder,pin,self.root/"export")
        self.assertTrue(r["complete"] and r["no_mean_loss"])
        self.assertFalse(r["release_qualified"])
        self.assertEqual((r["matched_ids"],r["matched_through_stop"]),(1024,16))
        self.assertEqual(r["profiles"]["k32"]["strict"],7)
        self.assertEqual(r["profiles"]["g64"]["correct"],47)
        self.assertEqual(r["pairs"][0]["allocation_bytes"]["delta"],33792*2560)
        self.assertEqual(r["clocks"]["ttft_s"]["by_first"]["k32"]["pairs"],4)
        self.assertEqual(len(r["clocks"]["forced_completion_s"]["omit"]),8)
        self.assertFalse(self.study.replay(folder,pin,partial=True)["no_mean_loss"])
        with self.assertRaises(ValueError):
            self.study.replay(folder,pin,evidence="a"*64)
        with self.assertRaises(ValueError):
            self.study.replay(folder,"a"*64)

    def test_sensitivity(self):
        for ds,order_ok in (([0]*8,True),([1,-1,-1,1,1,-1,-1,1],False),([-2,0,0,1,0,0,0,0],True)):
            pairs=[]
            for (name,first),d in zip(a["ORDER"][::2],ds,strict=True):
                t=dict(g64=10,k32=10+d,delta=d)
                pairs.append(dict(case=name,first=first,ttft_s=t,forced_completion_s=t))
            for k in a["CLOCKS"]:
                stats=a["timing"](pairs,k)
                self.assertTrue(stats["no_mean_loss"])
                self.assertEqual(stats["by_first"]["k32"]["no_mean_loss"],order_ok)
                self.assertEqual(stats["all_checks_hold"],not any(ds))
                if ds[0]==-2:
                    self.assertFalse(stats["omit"]["baseline"]["no_mean_loss"])
        # A good first-ID measurement cannot conceal a slower forced completion.
        for p in pairs:
            p["ttft_s"]=dict(g64=10,k32=9,delta=-1)
        decision=a["summarize"]([],pairs,True)
        self.assertTrue(decision["clocks"]["ttft_s"]["all_checks_hold"])
        self.assertFalse(decision["no_mean_loss"])

    def test_receipts(self):
        for mutation in ("width","allocation","prompt","reuse","fallback","power","swap","gap","binary"):
            with self.subTest(mutation),self.assertRaises(ValueError):
                self.study.replay(*self.save(mutation,1),partial=True)
        for mutation in ("ids","stop","peak","ticket","failed","interrupted","orphan"):
            with self.subTest(mutation):
                folder,pin=self.save(mutation,1)
                r=self.study.seal(folder,pin,self.root/("export-"+mutation),partial=True)
                self.assertTrue(r["failures"] and not r["no_mean_loss"])
                if mutation=="ids":
                    self.assertEqual(r["matched_ids"],63)
                    self.assertTrue(r["rows"][0]["matched_through_stop"])
        with self.assertRaisesRegex(ValueError,"attempt after a failure"):
            self.study.replay(*self.save("continuation",2),partial=True)
        with self.assertRaises(ValueError):
            self.study.replay(*self.save("early",1))

    def test_preflight_and_stop(self):
        root,pin=self.save("device",0)
        invoked=[]
        def fail(*args):
            invoked.append(1)
            args[-1].update(phase="exit",code=7)
            raise ValueError("synthetic failure")
        with patch.dict(a["device"],capture=fail), \
             patch.dict(a["run"].__globals__,builds=lambda *_:PINS), \
             patch.dict(lib["driver"],platform=lambda:lib["classic"]["HOST"]), \
             patch.dict(a["os"].environ,OS_CORE_QUEUE="1",OS_LOCAL_M5_QUEUE="1"), \
             patch.object(a["shutil"],"disk_usage",return_value=SimpleNamespace(free=20*GIB)):
            with self.assertRaises(SystemExit):
                a["run"](self.study,root,pin,0,PINS,None)
            for i in (0,1):
                with self.assertRaises(ValueError):
                    a["run"](self.study,root,pin,i,PINS,None)
        self.assertEqual(invoked,[1])

    def test_plan_and_route(self):
        for x in (dict(g64=PINS["k32"],k32=PINS["k32"]),dict(PINS,g64="a"*64),dict(PINS,k32=None)):
            with self.assertRaises(ValueError):
                self.study.plan(x)
        for j in self.plan["jobs"][:2]:
            info=a["route"](j)
            self.assertEqual(a["stderr"](a["PREFIX"]+encode(info),j),info)
            for k,v in info.items():
                changed=deepcopy(info)
                changed[k]=True if type(v) is int else 1 if type(v) is bool else None if v is not None else {}
                with self.subTest(k),self.assertRaises(ValueError):
                    a["stderr"](a["PREFIX"]+encode(changed),j)
        self.plan["jobs"].reverse()
        with self.assertRaises(ValueError):
            self.study.replay(*self.save("schedule",1),partial=True)

    def test_archive(self):
        if not SCREEN:
            self.skipTest("optional --screen and --tokenizer omitted")
        study=a["Study"](TOKENIZER,SCREEN)
        plan=study.plan(PINS)
        self.assertEqual([j["prior"]["index"] for j in plan["jobs"]],[2+(i^1) for i in range(16)])
        for profile,want in (("g64",(28,4)),("k32",(47,7))):
            anchor=[j["prior"]["score"] for j in plan["jobs"] if j["arm"]==profile]
            self.assertEqual(tuple(sum(item[k] for item in anchor) for k in ("correct","strict")),want)
        self.assertEqual(plan["build_inputs"],{
            "g64":"a321b3f9edbeb28905671b4f7b2258f807cc1ef8641e6de90e9089f8b0c3eca7",
            "k32":"aecf6a2e0568de3e1db34e797b1da4e2a75cdc2cc14ebb7101d46352f2089235"})


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--screen",nargs=3)
    parser.add_argument("--tokenizer",type=Path)
    args,extra=parser.parse_known_args()
    SCREEN,TOKENIZER=args.screen,args.tokenizer
    if bool(SCREEN)!=bool(TOKENIZER):
        parser.error("supply both --screen DIR PIN EVIDENCE and --tokenizer")
    unittest.main(argv=["test_width.py",*extra])
