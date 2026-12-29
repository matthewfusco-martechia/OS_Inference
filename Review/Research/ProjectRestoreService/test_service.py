"""Offline only. Synthetic controls, no weights, archive, native compilation or device."""
from copy import deepcopy
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
s=runpy.run_path(str(HERE/"study.py"))
F,S,C,put,parse,digest,encode=(s[k] for k in ("F","S","C","put","parse","digest","encode"))
t=C["load"](HERE.parent/"ProjectRestoreFitCheck/test_study.py",
            "39108e1d2d251116d3df2f2f24b9ef9b0b0f6e2dab17a71e69fa3312f90b0e29")
ctx=t["ctx"]
BUILD=dict(t["BUILD"],stage_sha256=digest(encode(S["receipt"]())),binary="b"*64)
PARENT=None
if "--parent" in sys.argv:
    k=sys.argv.index("--parent")
    PARENT=Path(sys.argv[k+1])
    del sys.argv[k:k+2]


def fake_cases(n):
    _,cap,_=C["SHAPES"][n]
    cases={}
    for name in ("baseline","agent_a","agent_b","edit_at"):
        case=deepcopy(ctx[1][n,name])
        ids=[3]*n
        if name.startswith("agent"):
            ids[cap]=6
        for j,text in zip(case["fact_offsets"],case["expected"]):
            ids[j:j+6]=[15+int(v) for v in text]
        case.update(ids=ids,sha256=digest(encode(ids)))
        cases[n,name]=case
    return cases


real_compound=C["compound"]
def synthetic(n,_):
    # No tokenizer. Synthetic digit-only composition exercises field selection.
    # The non-edited anchors always use the actual frozen public digests.
    result=real_compound(n,(ctx[0],fake_cases(n)))
    for role,name in C["KEYS"].items():
        result[role+"0"]["prompt_sha256"]=ctx[1][n,name]["sha256"]
    return result


def wire(p,i,pin,refs):
    n=p["size"]
    width,cap,mid=C["SHAPES"][n]
    edit=i in (2,3,8,9)
    envelopes,disk,roles,boundary=C["expected"](n,i)
    fit=i in (7,9)
    hit=(mid if edit else cap) if i>=5 else 0
    block=lambda k:(k+511)//512*512*46080
    used=block(hit if fit else cap) if hit else 0
    private=0
    turns,states=[],[{}]
    active={}
    for role in roles:
        refused=role=="replace-a" or (role=="b" and n==32704 and i==8)
        chat=role=="chat"
        key="chat" if chat else ("a" if role=="replace-a" else role)+str(int(edit))
        q=p["fixtures"][key]
        duration={"a":(100,400,500,530),"b":(600,650,710,720),
                  "seed":(100,150,220,250),"replace-a":(810,820,830,850),"chat":(120,150,210,230)}
        begin,first,last,end=duration[role]
        slot=C["SLOTS"][role]
        length,limit=(2048,256) if chat else (n,64)
        turn=dict(role=role,start_ns=begin,end_ns=end,slot=slot,length=length,limit=limit,
                  prompt_sha256=q["prompt_sha256"],status="deferred" if refused else "served",ids=[])
        if not refused:
            h=digest(key.encode())
            if chat:
                ids=[101]*256
            elif edit:
                ids=[15+int(x) if x.isdigit() else 220 for x in " ".join(q["expected"])]
                ids += [151645]*(64-len(ids))
            else:
                ids,h=refs[role]["ids"][:],refs[role]["cache_sha256"]
            current=0 if chat else hit
            used+=block(length+limit-current)
            span=(length+limit-1-current)*46080
            private+=span
            turn.update(ids=ids,first_ns=first,last_ns=last,
                        usage=dict(allocated_bytes=used,prefix_used=current,shared_tokens=hit,
                                   private_bytes=private,current_private_bytes=span,
                                   reused=current if i>=6 else 0,active_tokens=length+limit-1,cache_sha256=h))
            active[str(slot)]=h
        turns.append(turn)
        if not (chat and i>=6):
            states.append(dict(active))
    return dict(schema=1,size=n,action=C["JOBS"][i],run=C["label"](n,i),plan=pin,fit=fit,admissions=envelopes,
                disk=disk,boundary=boundary,turns=turns,snapshots=states,entry_offset_ns=20,
                done_ns=999,peak_mlx_bytes=1<<30)


def panel(root,n,parents,short=None):
    p=s["plan"](n,BUILD,parents,ctx,short)
    refs=C["controls"](n,ctx)
    root.mkdir(mode=0o700)
    put(root/"plan.json",p)
    previous=pin=digest(encode(p))
    put(root/"started",dict(pin=pin))
    for i in range(10):
        start=F["marker"](pin,i,previous)
        put(root/f"{i:02}.started",start)
        rec=t["trial"](n,2,start)
        rec.update(row=wire(p,i,pin,refs),
                   archive_bytes=0 if i<5 else F["layout"](n,1)["archive_write_bytes"])
        rec["trace"].update(command=["service",C["JOBS"][i]],binary_sha256=BUILD["binary"])
        for key in ("started_ns","ended_ns"):
            rec[key]+=i*1000*10**9
        put(root/f"{i:02}.json",rec)
        previous=digest(encode(rec))
    put(root/"terminal.json",dict(verified=10,reason="",pin=pin,cleaned=True,previous=previous))
    return pin,s["inspect"](root,pin,parents,ctx,short)[2]


class RestoreService(unittest.TestCase):
    def test_geometry_and_guards(self):
        for n,unchanged,stock,fit in ((8192,720,900,810),(32704,1800,3060,2430)):
            for i,want in ((6,unchanged),(7,unchanged),(8,stock),(9,fit)):
                calls,disk,_,end=C["expected"](n,i)
                self.assertEqual(end,{(8192,False):8191,(32704,False):32703,
                                      (8192,True):6144,(32704,True):18396}[n,i>=8])
                self.assertEqual(calls[3]["required_bytes"],want<<20)
                self.assertEqual(calls[2]["tail_bytes"],117964800)
                self.assertEqual(calls[2]["required_bytes"],calls[1]["required_bytes"])
                self.assertEqual(calls[3]["held_bytes"],calls[2]["peak_bytes"])
                self.assertEqual(calls[3]["shared_rows"],disk["restored_tokens"])
                if n==32704 and i==9:
                    self.assertEqual(calls[4]["required_bytes"],3326607360)
                    self.assertFalse(calls[4]["accepted"])
                if n==32704 and i==8:
                    self.assertFalse(calls[3]["accepted"])
        for i in range(10):
            env=s["environment"](HERE,HERE,i,"3"*64)
            self.assertEqual("OS_PROJECT_RESTORE_FIT" in env,i in (7,9))
            self.assertEqual("OS_RESEARCH_ARCHIVE" in env,i>=5)
            self.assertEqual(env["OS_PROJECT_RESTORE_SERVICE"],"1")

    def test_revision_rubric(self):
        for n in C["SHAPES"]:
            cases=fake_cases(n)
            out=real_compound(n,(ctx[0],cases))
            for k in ("a","b"):
                self.assertEqual(out[k+"0"]["expected"][3],out[k+"1"]["expected"][3])
                self.assertNotEqual(out[k+"0"]["expected"][1],out[k+"1"]["expected"][1])
            for key,where in (("edit_at",n-1),("agent_a",40),("agent_b",n-49)):
                c=deepcopy(cases)
                v=c[n,key]
                v["ids"][where]+=1
                v["sha256"]=digest(encode(v["ids"]))
                with self.assertRaises(ValueError):
                    real_compound(n,(ctx[0],c))

    def test_linked_evidence(self):
        with TemporaryDirectory(dir=HERE) as tmp, patch.dict(C,compound=synthetic):
            root=Path(tmp)
            short=root/"fit8"
            pin,result=t["make"](short,8192)
            f8=(short,pin,result["evidence"])
            long=root/"fit32"
            pin,result=t["make"](long,32704,f8)
            f32=(long,pin,result["evidence"])
            parents=s["prerequisite"](f8,f32,ctx)
            with self.assertRaises(ValueError):
                s["prerequisite"](f8,(long,pin,"0"*64),ctx)
            with self.assertRaises(ValueError):
                s["plan"](32704,BUILD,parents,ctx,None)
            with self.assertRaises(ValueError):
                s["plan"](8192,dict(BUILD,release={}),parents,ctx,None)
            small=root/"service8"
            p,a=panel(small,8192,parents)
            control=small,p,a["evidence"]
            large=root/"service32"
            q,b=panel(large,32704,parents,control)
            self.assertTrue(a["complete"] and b["complete"])
            self.assertEqual(a["forced_ids"],2112)
            self.assertEqual(b["forced_ids"],2048)
            self.assertIn("fresh-a",b["agent_quality_failures"])
            self.assertFalse(b["release_qualified"] or b["timing_eligible"] or b["chat_quality_assessed"])
            self.assertEqual([x["deferred"] for x in b["jobs"][-2:]],[["b"],["replace-a"]])
            args=SimpleNamespace(folder=large,pin=q,short=control,out=root/"portable")
            self.assertEqual(b,s["seal"](args,parents,ctx))
            with patch.dict(F,context=lambda _:ctx):
                self.assertEqual(b,s["replay"](args.out,q,b["evidence"],None,f8,f32,control))
                with self.assertRaises(ValueError):
                    s["replay"](args.out,q,"0"*64,None,f8,f32,control)
            (small/"09.json").unlink()
            with self.assertRaises((ValueError,OSError)):
                s["inspect"](large,q,parents,ctx,control)
            (long/"05.json").unlink()
            with self.assertRaises((ValueError,OSError)):
                s["prerequisite"](f8,f32,ctx)

    def test_mutated_receipts(self):
        n,pin=32704,"5"*64
        refs=C["controls"](n,ctx)
        fixtures=synthetic(n,None)
        verify=lambda i,r,f:C["response"](n,i,pin,r,fixtures,ctx,refs,f)
        fresh={}
        for i in range(5):
            verify(i,wire(dict(fixtures=fixtures,size=n),i,pin,refs),fresh)
        for i,path,value in [
                (9,("boundary",),16352),(9,("disk","fit_rows"),30660),
                (9,("admissions",2,"in_flight_bytes"),0),(9,("admissions",3,"held_private_bytes"),0),
                (9,("admissions",2,"chat_reserve_bytes"),0),(9,("admissions",4,"accepted"),True),
                (9,("turns",1,"ids",63),-1),(9,("turns",0,"ids",255),205),
                (9,("turns",1,"usage","cache_sha256"),refs["a"]["cache_sha256"]),
                (8,("turns",2,"ids"),[1]),(8,("snapshots",2,"1"),"5"*64),
                (8,("admissions",3,"shared_rows"),30660),(8,("admissions",3,"required_bytes"),2548039680),
                (8,("admissions",3,"accepted"),True),(9,("turns",1,"first_ns"),197),
                (7,("turns",0,"usage","reused"),1),(9,("turns",0,"slot"),0),
                (9,("turns",1,"usage","allocated_bytes"),0),(9,("turns",0,"start_ns"),90),
                (9,("turns",2,"end_ns"),850),(9,("turns",2,"prompt_sha256"),refs["b"]["prompt_sha256"]),
                (9,("snapshots",3,"0"),"7"*64),(9,("plan",),"8"*64),
                (9,("peak_mlx_bytes",),12<<30),(9,("fit",),1)]:
            row=wire(dict(fixtures=fixtures,size=n),i,pin,refs)
            node=row
            for part in path[:-1]:
                node=node[part]
            node[path[-1]]=value
            with self.subTest(path=path),self.assertRaises(ValueError):
                verify(i,row,fresh)

    def test_collector_failures_and_incomplete_seal(self):
        with TemporaryDirectory(dir=HERE) as tmp, patch.dict(C,compound=synthetic):
            folder=Path(tmp)/"service"
            parents=dict(links=[dict(binary=t["BUILD"]["binary"])],release=BUILD["release"])
            pin,_=panel(folder,8192,parents)
            plan=parse((folder/"plan.json").read_bytes())
            refs=C["controls"](8192,ctx)
            original=parse((folder/"00.json").read_bytes())
            start=deepcopy(original["start"])
            for group,key,bad in [
                    ("trace","power_end","Battery Power"),("trace","swapouts",1),
                    ("trace","sampled_peak_bytes",0),("trace","binary_sha256",t["BUILD"]["binary"]),
                    ("start","pin","0"*64),("row","done_ns",10**15),
                    (None,"free_bytes",1),(None,"archive_bytes",1),(None,"exit_poll",True)]:
                changed=deepcopy(original)
                (changed[group] if group else changed)[key]=bad
                accepted={}
                with self.subTest(key=key),self.assertRaises(ValueError):
                    s["verify_record"](plan,0,changed,start,ctx,refs,accepted,0)
                self.assertEqual(accepted,{})
            # A failed fourth command preserves the verified prefix and its
            # attempt marker. Deleting the marker must never repair the trial.
            for item in list(folder.iterdir()):
                if item.name in ("plan.json","started","03.started") or item.name[:2] in ("00","01","02"):
                    continue
                item.unlink()
            put(folder/"terminal.json",dict(verified=3,reason="peak",pin=pin,cleaned=True,
                previous=digest((folder/"03.started").read_bytes()),
                failed_guard=dict(sampled_peak_bytes=12<<30,gpu_busy_pct=[1])))
            report=s["inspect"](folder,pin,parents,ctx,None)[2]
            self.assertFalse(report["complete"])
            self.assertEqual(report["forced_ids"],192)
            with self.assertRaises(ValueError):
                s["plan"](32704,BUILD,parents,ctx,(folder,pin,report["evidence"]))
            (folder/"03.started").unlink()
            with self.assertRaises((ValueError,OSError)):
                s["inspect"](folder,pin,parents,ctx,None)

    def test_private_marker_and_previously_wrong_answer(self):
        n,pin=32704,"6"*64
        fixtures=synthetic(n,None)
        refs=C["controls"](n,ctx)
        row=wire(dict(size=n,fixtures=fixtures),0,pin,refs)
        outcome=C["response"](n,0,pin,row,fixtures,ctx,refs,{})
        self.assertFalse(outcome["scores"]["a"]["exact"])
        # Correct visible text does not excuse a foreign ticket after stop.
        edit=wire(dict(size=n,fixtures=fixtures),2,pin,refs)
        edit["turns"][0]["ids"][-6:]=[15+int(d) for d in F["work"]["SECRETS"]["agent_b"]]
        with self.assertRaisesRegex(ValueError,"foreign marker"):
            C["response"](n,2,pin,edit,fixtures,ctx,refs,{})

    def test_source_pins(self):
        S["validate_build"](BUILD)
        with self.assertRaises(ValueError):
            S["validate_build"](dict(BUILD,stage_sha256=t["BUILD"]["stage_sha256"]))
        with self.assertRaises(ValueError):
            S["render"]({})
        if PARENT is None:
            return
        with TemporaryDirectory(dir=HERE) as tmp:
            slot=Path(tmp)/"stage"
            info=S["stage"](PARENT,slot)
            self.assertEqual(S["receipt"](),info)
            base=S["F"]["compose"](S["F"]["inventory"](PARENT))
            now=S["F"]["inventory"](slot,True)
            self.assertEqual({k for k in now if now[k]!=base[k]},
                             {S[k] for k in ("HOST","BUILD","READER","HELPER")})
            self.assertEqual(now[S["READER"]].count(b"osc_project_budget(&input, &budget)"),1)
            file=slot/S["HOST"]
            file.chmod(0o600)
            file.write_bytes(file.read_bytes()+b"\n")
            with self.assertRaises(ValueError):
                S["check"](PARENT,slot)


if __name__=="__main__":
    unittest.main()
