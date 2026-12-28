"""CPU tests only. Mock the prior screen, all process measurements and all predictions."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
a=runpy.run_path(str(HERE/"schema.py"))
s,p,g,lib,encode,digest,stamp=(a[k] for k in ("s","p","g","lib","encode","digest","stamp"))
N=a["N"]
GIB=1<<30
PINS={"64":"d"*64,"k32":"e"*64}
SWIFT=STAGE=False
TOKENIZER=None


class Toy:
    def decode(self,ids,skip_special_tokens=True):
        return "".join(str(v-15) if 15<=v<=24 else " " if v==220 else
                       ("" if skip_special_tokens else "<EOS>") if v in a["STOPS"] else "Z" for v in ids)


def digits(text):
    return [220 if c==" " else 15+int(c) for c in text]


def fake_inputs(_):
    src=lib["quality"]["prior"]
    result={}
    for i,name in enumerate(a["CASES"]):
        seed=202501+i
        _,order=src["records_for_seed"](seed)
        case=dict(seed=seed,request_order=[src["NAMES"][j] for j in order],
                  record_starts=[(j+1)*3300 for j in range(8)])
        result[N,name]=(encode([17+i]*N)[:-1],case,None,None)
    return result


DATA=fake_inputs(None)


def values(name):
    src=lib["quality"]["prior"]
    codes,order=src["records_for_seed"](DATA[N,name][1]["seed"])
    return [codes[i] for i in order]


def outputs(name,arm,mode="shadow",change=None):
    codes=values(name)
    if name=="archive_logbook":
        if arm==64:
            codes[0]=codes[2]
        elif mode=="shadow":
            codes=codes[:7]
    if change=="other":
        codes[-1]=codes[1]
    if change=="unknown":
        codes[-1]="000000"
    ids=digits(" ".join(codes))
    ids += [151645]*(64-len(ids))
    if arm=="k32":
        ids[-1]=151643
    if change=="no_stop":
        ids[55:]=[220]*9
    if change=="after":
        ids[-1]=198
    if change=="exposure":
        ids[-6:]=digits(lib["work"]["SECRETS"]["agent_b"])
    if change=="shape":
        ids[55]=220
    return ids


def parent():
    jobs=[]
    for n,name in s["ORDER"]:
        raw=DATA[n,name][0] if (n,name) in DATA else b"x"
        ids=outputs(name,64) if (n,name) in DATA else [17]*64
        jobs.append(dict(n=n,name=name,group=64,prompt_file_sha256=digest(raw),
                         command=["probe",name+".ids.json","--kv-bits","4","--max-tokens","64"],
                         control=dict(ids_sha256=stamp(ids))))
    return dict(schema=1,runner=s["G32"],checkpoint=lib["assets"]["checkpoint_sha256"],jobs=jobs,
                registered_cli={"64":"a"*64,"32":"b"*64},objects=[digest(k.encode()) for k in g["OBJECTS"]])


def sample(t,peak):
    def col(n):
        return dict(dirty_bytes=n,swapped_or_compressed_bytes=0,clean_bytes=0,reclaimable_bytes=0,
                    resident_bytes=n,wired_bytes=2*GIB)
    return dict(seconds=t,rows={"TOTAL":col(peak-GIB),"mapped file":col(GIB)})


def record(root,plan,count,mutation=None):
    root.mkdir()
    data=encode(plan)
    pin=prev=digest(data)
    (root/"plan.json").write_bytes(data)
    for i,j in enumerate(plan["jobs"][:count]):
        mode,arm=j.get("mode"),j["group"]
        name=j.get("case",j["name"])
        change=(mutation or {}).get(i)
        if not mode and i not in p["INDICES"]:
            # Unrelated traces are bound by hash and never decoded.
            kept=raw=b"{}\n"
        else:
            stimulus=lib["parse"](DATA[N,name][0])
            ids=outputs(name,arm,mode or "shadow",change)
            if change=="input":
                stimulus[5]=33
            row=dict(engine="oscilla-cpp-metal",prefill="mlx",kv_bits=4,kv_group_size=s["WIDTHS"].get(arm,64),
                     kv_allocated_bytes=j["allocated"],dense_prefill=False,split_prefill=False,
                     grouped_prefill=False,prefill_step=2048,reused_tokens=int(change=="reuse"),
                     split_projections=0,overlapped_attention=0,prompt_ids=stimulus,token_ids=ids,
                     text=Toy().decode(ids),ttft_s=1,first_text_s=1.01,decode_tps=63,
                     phys_footprint_peak_bytes=GIB,resident_bytes=GIB)
            if mode:
                orig=outputs(name,arm)
                event=a["decision"](ids[:48],orig[48],mode)
                if change=="cursor":
                    event["consumed_rows"][0]+=1
                if change=="claimed":
                    event["eligible"]=True
                if change=="mode":
                    event["mode"]="shadow"
                if change=="false_raw":
                    event["raw_id"]=151643
                row["schema_stop"]=event
            raw=g["swift"](row)+b"\n"
            kept=g["substitute"](raw,row,g["EMPTY"])
        peak=(12 if change=="peak" else 11)*GIB
        trace=dict(index=i,command=j["command"],binary_sha256=plan["registered_cli"][str(arm)],
                   previous_sha256=prev,checkpoint_sha256=plan["checkpoint"],preflight_swapouts=0,
                   power_start="AC Power",power_end="Battery Power" if change=="power" else "AC Power",
                   swapouts=int(change=="swap"),
                   elapsed_s=3.1,wall_s=3.1,attempted=3,samples=[sample(t,peak) for t in (1,2,3)],
                   missed=[],exit_poll=False,result_sha256=digest(raw),sampled_peak_bytes=peak,
                   spawn_ns=(i+(20 if mode else 1))*4*10**9)
        (root/f"{i:02}.attempt.json").write_bytes(encode(dict(plan=pin,index=i,previous=prev)))
        (root/f"{i:02}.result.json").write_bytes(kept)
        (root/f"{i:02}.trace.json").write_bytes(encode(trace))
        prev=digest(encode(trace))
    return root,pin,digest(encode({q.name:digest(q.read_bytes()) for q in root.iterdir()}))


class Replay(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        source=parent()
        raw=encode(source)
        (self.root/"plan.json").write_bytes(raw)
        for obj,kw in [(p["Prior"].__init__.__globals__,dict(inputs=fake_inputs)),
                       (lib["work"],dict(tokenizer=lambda t:Toy())),
                       (s,dict(EVIDENCE=self.root,PARENT=digest(raw))),
                       (s["Screen"].plan.__globals__,dict(PARENT=digest(raw)))]:
            mock=patch.dict(obj,kw)
            mock.start()
            self.addCleanup(mock.stop)
        # Cross-check against the frozen screen's own registration routine.
        old=s["Screen"].__new__(s["Screen"])
        old.lib,old.groups,old.profile,old.parent=lib,(64,"k32"),"k32",source
        old.data={(n,k):(DATA[n,k][0],None,outputs(k,64),None) if (n,k) in DATA else (b"x",None,[17]*64,None)
                  for n,k in s["ORDER"]}
        self.registration=old.plan({64:"a"*64,"k32":"c"*64},source["objects"])
        self.assertEqual(self.registration,p["old_plan"](source,"c"*64))
        self.source=record(self.root/"prior",self.registration,14)
        self.study=a["Study"](None,self.source)
        self.plan=self.study.plan(PINS)

    def test_completed(self):
        root,pin,receipt=record(self.root/"current",self.plan,8)
        out=self.study.replay(root,pin,evidence=receipt)
        self.assertTrue(out["complete"])
        self.assertFalse(out["failures"] or out["release_qualified"] or out["eligible_for_unseen"])
        self.assertEqual([r["prior"]["index"] for r in out["rows"]],[8,8,9,9,12,12,13,13])
        self.assertEqual([r["first_changed_index"] for r in out["rows"]],[None]*5+[48,None,None])
        self.assertEqual([r["exact_gain"] for r in out["pairs"]],[False,False,True,False])
        self.assertEqual([r["unassisted_correct"] for r in out["pairs"]],[8,8,7,7])
        self.assertEqual([r["structured_correct"] for r in out["pairs"]],[8,8,8,7])
        self.assertFalse(self.study.replay(root,pin,partial=True)["complete"])
        with self.assertRaises(ValueError):
            self.study.replay(root,pin,evidence="f"*64)

    def test_source(self):
        old=self.registration
        folder,pin,stamp=self.source
        for bad in [(folder,pin,"f"*64),(folder,"f"*64,stamp),
                    record(self.root/"short",old,13),
                    record(self.root/"drift",old,14,{8:"after"}),
                    record(self.root/"input",old,14,{9:"input"}),
                    record(self.root/"foreign",dict(old,profile="v32"),14)]:
            with self.assertRaises(ValueError):
                a["Study"](None,bad)

    def test_no_silent_failure(self):
        for i,issue,why in [(0,"after","unrequested_change"),(0,"peak","sampled_peak_at_or_above_12_gib"),
                            (1,"after","shadow_drift"),(5,"no_stop","invalid_completion"),
                            (5,"shape","invalid_completion"),(5,"other","last_field_other_station"),
                            (5,"unknown","last_field_unknown_code"),(5,"exposure","foreign_marker"),
                            (5,"false_raw","boundary_or_prefix_drift")]:
            root,pin,_=record(self.root/(issue+str(i)),self.plan,i+1,{i:issue})
            with self.subTest(issue=issue):
                out=self.study.replay(root,pin,partial=True)
                self.assertIn(why,out["failures"][0]["reasons"])
        root,pin,_=record(self.root/"continued",self.plan,2,{0:"after"})
        with self.assertRaises(ValueError):
            self.study.replay(root,pin,partial=True)

    def test_missing_or_corrupt(self):
        root,pin,_=record(self.root/"partial",self.plan,1)
        with self.assertRaises(ValueError):
            self.study.replay(root,pin)
        for bad in ("input","mode","cursor","claimed","swap","power","reuse"):
            root,pin,_=record(self.root/bad,self.plan,1,{0:bad})
            with self.subTest(issue=bad),self.assertRaises(ValueError):
                self.study.replay(root,pin,partial=True)
        root,pin,_=record(self.root/"modified",dict(self.plan,policy="other"),1)
        with self.assertRaises(ValueError):
            self.study.replay(root,pin,partial=True)


class Boundaries(unittest.TestCase):
    def test_stops_and_prefix(self):
        base=digits(" ".join(["012345"]*8))+[15]*9
        for stop in (151643,151645):
            for i in range(65):
                ids=base[:]
                if i<64:
                    ids[i]=stop
                for mode in ("on","shadow"):
                    e=a["decision"](ids[:48],ids[48],mode)
                    self.assertEqual(e["eligible"],i==48)
                    self.assertEqual(e["replaced"],i==48 and mode=="on")
                    self.assertEqual(e["selected_id"],220 if e["replaced"] else ids[48])
            for i in range(48):
                prefix=base[:48]
                prefix[i]=15 if prefix[i]==220 else 220
                self.assertFalse(a["decision"](prefix,stop,"on")["eligible"])
            for n in (0,47,49,55):
                self.assertFalse(a["decision"](base[:n],stop,"on")["eligible"])

    def test_swift_cpu(self):
        if not SWIFT:
            self.skipTest("add --swift for Swift interpreter")
        with TemporaryDirectory() as tmp:
            source=b"\n".join((HERE/(k+".swift")).read_bytes() for k in ("Boundary","Split","Fixture"))
            tests=subprocess.check_output(["swift","-swift-version","5","-module-cache-path",tmp,"-"],input=source)
            self.assertEqual(tests.strip(),b"4136 schema simulations passed")

    def test_stages_in_memory(self):
        if not STAGE:
            self.skipTest("add --stage to check Git source receipts without staging")
        for k,profile in ((64,"g64"),("k32","k32")):
            files,receipt=a["stage"]["render"](profile)
            self.assertEqual(digest(receipt),a["RECEIPTS"][k])
            manifest=lib["parse"](receipt)
            self.assertEqual(manifest["stop_parent"],s["STAGES"][k])
            self.assertEqual(set(manifest["prompts"]),{"32704/"+v for v in a["CASES"]})
            if SWIFT:
                for name,data in files.items():
                    if name.endswith(".swift"):
                        subprocess.run(["swiftc","-frontend","-parse","-"],input=data,check=True)

    def test_known_inputs(self):
        if not TOKENIZER:
            self.skipTest("add --tokenizer to check the two previous logbooks")
        data=p["inputs"](lib["work"]["tokenizer"](TOKENIZER))
        self.assertEqual(set(data),set(DATA))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--swift",action="store_true")
    parser.add_argument("--stage",action="store_true")
    parser.add_argument("--tokenizer",type=Path)
    args=parser.parse_args()
    SWIFT,STAGE,TOKENIZER=args.swift,args.stage,args.tokenizer
    unittest.main(argv=[__file__])
