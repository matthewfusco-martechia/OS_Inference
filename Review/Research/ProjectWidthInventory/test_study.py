"""Offline only. Synthetic observations on published smoke clock envelopes."""
from argparse import ArgumentParser, Namespace
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
M=runpy.run_path(str(HERE/"study.py"))
R,K,I,G,ROOT,E,D=(M[k] for k in ("R","K","I","G","ROOT","encode","digest"))
A,B,T=K["S"]["NAMES"]
BINARY="d"*64
prior=M["pinned"](HERE.parent/"ProjectSharedKeysCheck/test_study.py",
    "e011b585a83737d55e283b4b8d983f85894da25e442e5682a77d55b900871591")


def synthetic():
    """Only the synthetic tests mock the tokenizer, parent seal and answers."""
    reg=runpy.run_path(str(ROOT/"scripts/project/registration.py"))
    def score(*args):
        return dict(exact=True,visible=True,stopped=True,foreign_anywhere=False,foreign_visible=False)
    reg["classic"]=dict(reg["classic"],verify=dict(reg["classic"]["verify"],score=score))
    tokenizer=SimpleNamespace(decode=lambda *_,**kw:"ok")
    manifest=reg["parse"]((ROOT/"docs/prefill/project-verification/manifest.json").read_bytes())
    prompts={}
    for c in manifest["cases"]:
        if c["name"] in (A,B,T) and c["size"]==32704:
            raw=E([1]*(c["length"]-1)+[1+(A,B,T).index(c["name"])])
            c["sha256"]=D(raw)
            prompts[c["path"]]=raw
    ctx=reg,tokenizer,manifest,prompts
    cases=K["S"]["cases"](ctx,32704)
    base=K["public_plan"]("c-smoke-32704-01",K["SMOKE"])[0]
    controls={name:{mode:base["original_controls"][mode+"-"+name]["ids"]
                    for mode in ("natural","forced")} for name in (A,B,T)}
    # The archived G64 A had 21 callbacks. Stretch only the synthetic case.
    controls[A]["natural"][-1:-1]=[16]*7
    records=prior["synthetic"](dict(controls=controls,commands=K["COMMANDS"]),"c"*64)
    for row in records:
        for e in row["events"]:
            e["prompt_sha256"]=cases[e["case"]]["sha256"]
    refs={n:{k:records[i+3]["events"][0][k] for k in
             ("prompt_sha256","ids","cache_sha256","active_tokens")} for i,n in enumerate((A,B,T))}
    link=dict(pin="c"*64,stamp="b"*64,stage=K["STAGE"],binary=prior["BINARY"],
              ended_ns=records[-1]["ended_ns"],controls=refs,
              samples=[D(E(r["trace"]["samples"])) for r in records],
              callbacks=[D(E(e["token_times_ns"])) for r in records for e in r["events"]])
    return ctx,link,records


def inventory(i,events):
    info=I["shape"](i,len(events[0]["layer_events_ns"]))
    targets={e["slot"]:e for e in events}
    for s in info["samples"]:
        e=targets[s["slot"]]
        if s["attempt"]==3:
            tx=events[0]["contract"] or events[0]["deferral"]
            t=tx["start_ns"]+(10 if s["phase"]=="admit" else 20)
        elif s["phase"]=="admit":
            t=e["begin_ns"]+10
        elif s["phase"]=="ready":
            t=e["first_ns"]-100
        else:
            t=e["last_ns"]+10
        if "paused" in s:
            s["paused"].update(at_ns=e["start_ns"]+1,end_ns=e["begin_ns"]-1)
        s.update(at_ns=t,end_ns=t+5)
    return info


def fixtures(p,pin,records):
    rows=[]
    for i,j in enumerate(I["INDICES"]):
        row=deepcopy(records[j])
        cmd=p["commands"][i]
        start=records[-1]["ended_ns"]+(i+1)*300_000_000_000
        wall=row["ended_ns"]-row["started_ns"]
        row.update(pin=pin,index=i,started_ns=start,ended_ns=start+wall)
        row["trace"].update(binary_sha256=BINARY,command=cmd)
        row["trace"]["samples"][0]["seconds"]+=(i+1)*1e-5
        for e in row["events"]:
            e.update(run=cmd[1])
            e["token_times_ns"][-2]+=i+1
        row["events"][0]["inventory"]=inventory(i,row["events"])
        rows.append(row)
    return rows


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx,cls.link,original=synthetic()
        cls.plan=M["registration"](cls.ctx,cls.link,BINARY)
        cls.pin=D(E(cls.plan))
        cls.rows=fixtures(cls.plan,cls.pin,original)

    def setUp(self):
        temp=TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        self.folder=Path(temp.name)
        self.root=self.folder/"raw"
        self.root.mkdir()
        (self.root/"plan.json").write_bytes(E(self.plan))
        self.s=M["Study"].__new__(M["Study"])
        self.s.ctx=self.ctx
        self.s.link=self.link

    def step(self,i,row):
        def temp(**kw):
            return TemporaryDirectory(dir=HERE,**kw)
        args=Namespace(root=self.root,pin=self.pin,index=i)
        step=M["Study"].step.__globals__
        with patch.dict(step,attest=lambda *_:BINARY),patch.dict(step["K"]["step"].__globals__,
                capture=lambda *_:deepcopy(row),TemporaryDirectory=temp):
            return self.s.step(args)

    def replay(self,root,stamp):
        def parent(ctx,triple):
            return self.link
        with patch.dict(M["S"],context=lambda *_:self.ctx),patch.dict(M["Study"].__init__.__globals__,parent=parent):
            return M["replay"](root,self.pin,stamp,"unused",())

    def reject(self,i,*changes):
        for change in changes:
            with self.subTest(index=i,path=change):
                rows=self.rows[:i]+[deepcopy(self.rows[i])]
                obj=rows[-1]
                for key in change[:-2]:
                    obj=obj[key]
                obj[change[-2]]=change[-1]
                with self.assertRaises((KeyError,TypeError,ValueError)):
                    M["analyze"](self.ctx,self.plan,self.pin,rows)

    def test_complete(self):
        for i,row in enumerate(self.rows):
            r=self.step(i,row)
            self.assertEqual(r["failures"],[])
            self.assertEqual(r["verified"],i+1)
            self.assertEqual(r["controls_verified"],i>=2)
            self.assertEqual(r["inventory_verified"],i==4)
        out=self.folder/"sealed"
        result=self.s.seal(self.root,self.pin,out)
        self.assertEqual(result,self.replay(out,result["stamp"]))
        with self.assertRaises(ValueError):
            self.replay(out,"f"*64)
        (out/"04.json").write_bytes(E(self.rows[3]))
        with self.assertRaises(ValueError):
            self.replay(out,result["stamp"])
        self.assertEqual((result["predictions"],result["matched_predictions"],result["total_delivered_ids"]),
                         (189,126,193))
        self.assertEqual((result["admissions"],result["samples"],result["cache_audits"]),(11,30,9))
        self.assertFalse(result["timing_eligible"] or result["dispatch_authorized"] or result["release_qualified"])
        self.assertIsNone(result["whole_device_bound_bytes"])
        render=runpy.run_path(str(HERE.parent/"ProjectOutcomes/report.py"))["width_inventory"]
        panel=render("example",result)
        for word in ("36,352","34,968","3,182.50","1,805.00","unpublished","126 loaded"):
            self.assertIn(word,panel)
        for changes in (dict(whole_device_bound_bytes=0),dict(dispatch_authorized=True),
                        dict(samples=29),dict(cancelled_prefix_ids=0),dict(cache_audits=8)):
            with self.assertRaises(ValueError):
                render("example",dict(result,**changes))
        altered=deepcopy(result)
        altered["runs"][3]["inventory"]["stored_rows"]-=1
        with self.assertRaisesRegex(ValueError,"accounting"):
            render("example",altered)
        shared,private=[r["inventory"] for r in result["runs"][3:]]
        self.assertEqual(shared["stored_rows"],36352)
        self.assertEqual(shared["active_rows"],34968)
        self.assertEqual(shared["paused_unobserved_mapping_bytes"],30720*48640)
        self.assertEqual(shared["max_accepted_kv_bytes"],1805<<20)
        self.assertEqual(private["denied_required_bytes"],3182.5*(1<<20))
        self.assertEqual(private["stored_rows"],33280)
        self.assertEqual(private["active_rows"],32897)
        self.assertEqual(private["paused_unobserved_mapping_bytes"],0)

    def test_seal_failure_and_no_retry(self):
        with self.assertRaises(ValueError):
            self.step(1,self.rows[1])
        r=self.step(0,self.rows[0])
        with self.assertRaises(ValueError):
            self.replay(self.root,r["stamp"])
        row=deepcopy(self.rows[1])
        row["events"][0]["ids"][3]+=1
        r=self.step(1,row)
        self.assertEqual(r["failures"][0]["first_difference"],3)
        self.assertFalse(r["complete"] or r["inventory_verified"])
        for i in (1,2):
            with self.assertRaises(ValueError):
                self.step(i,self.rows[i])
        out=self.folder/"failed"
        self.assertEqual(self.s.seal(self.root,self.pin,out),r)
        self.assertEqual(self.replay(out,r["stamp"]),r)

    def test_broken_parent(self):
        report=dict(stamp="b"*64,complete=False,contract_verified=True,controls_verified=True,
                    matched_active_caches=24,matched_predictions=762,cancelled_prefix_ids=4,failures=[])
        with patch.dict(K,collect=lambda *_:(None,[{}]*14,None,None,report)):
            for key,value in (("complete",False),("stamp","a"*64),("matched_predictions",761),
                              ("cancelled_prefix_ids",0)):
                with patch.dict(report,{"complete":True,key:value}),self.assertRaises(ValueError):
                    M["Study"](self.ctx,("unused","c"*64,"b"*64))
        with self.assertRaises(ValueError):
            M["registration"](self.ctx,self.link,self.link["binary"])

    def test_observed_geometry(self):
        key=("events",0,"inventory","samples")
        self.reject(3,(*key,0,"input","reserve",2560*46080),
            (*key,1,"paused","mapping_planes_observed",240),
            (*key,2,"paused","mapping_pitch",30660),
            (*key,2,"next",0,"widths",[64,4,4,64,4,4]),
            (*key,2,"paused","ready","planes",240),
            (*key,3,"paused","complete_rows",2044),
            (*key,4,"next",0,"pitch",30660),
            (*key,5,"held",0,"allocation",42),
            (*key,6,"input","private",0),
            (*key,7,"next",0,"active",2043),
            (*key,8,"held",1,"allocation",7),
            (*key,8,"decision","accepted",1),
            (*key,9,"next",0,"allocation",14),
            (*key,10,"held",2,"shared",0),
            (*key,10,"extents",720),
            (*key,10,"extent_bytes",36352*46080))
        self.reject(4,(*key,6,"decision","accepted",True),
            (*key,6,"decision","required",1805<<20),(*key,7,"held",[]))

    def test_clock_validation_and_no_extra_fields(self):
        key=("events",0,"inventory","samples")
        self.reject(3,(*key,1,"paused","at_ns",1),
            (*key,2,"paused","end_ns",0),(*key,3,"end_ns",1),
            (*key,4,"at_ns",self.rows[3]["events"][0]["first_ns"]),
            (*key,5,"at_ns",self.rows[3]["events"][0]["last_ns"]-1),
            (*key,6,"raw_address",0),("events",1,"inventory",{}))
        self.reject(4,(*key,6,"at_ns",self.rows[4]["events"][0]["deferral"]["end_ns"]))
        e=self.rows[3]["events"][0]
        self.reject(3,(*key,0,"end_ns",e["layer_events_ns"][0]+1),
                    (*key,4,"at_ns",e["resume_ns"]-1))
        for i in range(5):
            event=deepcopy(self.rows[i]["events"][0])
            v=deepcopy(event["inventory"])
            M["relative"](event,1)
            for left,right in zip(v["samples"],event["inventory"]["samples"],strict=True):
                self.assertEqual(left["at_ns"]-1,right["at_ns"])
                self.assertEqual(left["end_ns"]-1,right["end_ns"])
                if "paused" in left:
                    self.assertEqual(left["paused"]["at_ns"]-1,right["paused"]["at_ns"])

    def test_original_controls_and_rejections(self):
        self.reject(0,("events",0,"cache_sha256","0"*64),("events",0,"owner_denied",False),
                    ("events",0,"token_times_ns",[]),("trace","binary_sha256",prior["BINARY"]))
        self.reject(3,("events",0,"contract","revoked_calls",0),("events",1,"active_tokens",32704),
                    ("events",0,"contract","ids",[]),("events",0,"contract","before",{}),
                    ("events",1,"ids",[]),("events",2,"visible_ns",None),("events",2,"slot",1))
        self.reject(4,("events",0,"deferral","callbacks",1),("events",0,"deferral","retained",{}),
                    ("swap_after",-1),("trace","power_start","Battery Power"))
        for flag,value in (("exact",False),("visible",False),("stopped",False),("foreign_visible",True)):
            score=self.ctx[0]["classic"]["verify"]["score"]
            with patch.dict(self.ctx[0]["classic"]["verify"],score=lambda *a:dict(score(*a),**{flag:value})):
                with self.assertRaises(ValueError):
                    M["analyze"](self.ctx,self.plan,self.pin,self.rows)

    def test_ledger_and_pause_extremes(self):
        for i in (3,4):
            for layer in (1,39):
                events=deepcopy(self.rows[i]["events"])
                e=events[0]
                t0=e["begin_ns"]+100
                t1=events[2]["start_ns"]
                e["layer_events_ns"]=[t0+j for j in range(layer-1)]+[t1]
                proof=I["verify"](i,events,inventory(i,events))
                self.assertEqual(proof["paused_observed_layers"],layer+1)
                self.assertEqual(proof["paused_reservation_bytes"],(33280 if i==3 else 32768)*48640)
        self.assertEqual(M["K"]["C"]["D"]["ROW"],46080)

    def test_optional_tokenizer(self):
        # For the supervising host only. All clocks and digests are synthetic.
        if TOKENIZER is None:
            self.skipTest("--tokenizer for optional original scoring and full parent replay")
        ctx=M["S"]["context"](ROOT,TOKENIZER)
        parent=self.folder/"synthetic-parent"
        parent.mkdir()
        plan=K["plan"](ctx,prior["BINARY"])
        raw=E(plan)
        pin=last=D(raw)
        (parent/"plan.json").write_bytes(raw)
        original=prior["synthetic"](plan,pin)
        for i,row in enumerate(original):
            (parent/f"{i:02}.started").write_bytes(E(K["marker"](plan,pin,i,last)))
            (parent/f"{i:02}.json").write_bytes(E(row))
            last=D(E(row))
        stamp=K["collect"](parent,pin,ctx)[-1]["stamp"]
        triple=parent,pin,stamp
        s=M["Study"](ctx,triple)
        p=M["registration"](ctx,s.link,BINARY)
        pin=last=D(E(p))
        (self.root/"plan.json").write_bytes(E(p))
        for i,row in enumerate(fixtures(p,pin,original)):
            (self.root/f"{i:02}.started").write_bytes(E(K["marker"](p,pin,i,last)))
            (self.root/f"{i:02}.json").write_bytes(E(row))
            last=D(E(row))
        out=self.folder/"synthetic-sealed"
        report=s.seal(self.root,pin,out)
        self.assertTrue(report["inventory_verified"])
        self.assertEqual(report,M["replay"](out,pin,report["stamp"],TOKENIZER,triple))

    def test_failure_without_inventory(self):
        row=deepcopy(self.rows[0])
        del row["events"][0]["inventory"]
        output=self.step(0,row)
        self.assertEqual(output["failures"],[dict(index=0,reason="unverified native result")])
        self.assertEqual(output["verified"],0)
        self.assertFalse((self.root/"00.json").exists())

    def test_flag_and_guard(self):
        called=[]
        def launch(cmd,**kw):
            called.append(kw["env"])
        with patch.dict(K,launch=launch):
            M["capture"].__globals__["subprocess"].Popen([],env={"OTHER":"1"})
        self.assertEqual(called,[{"OTHER":"1","OS_PROJECT_WIDTH_INVENTORY":"1"}])
        self.assertNotIn("OS_PROJECT_WIDTH_INVENTORY",K["C"]["capture"].__code__.co_names)
        self.assertIsNot(K["C"]["capture"].__globals__["subprocess"],M["capture"].__globals__["subprocess"])

    def test_stage(self):
        if COMBINED is None:
            self.skipTest("--combined for non-portable source-stage test")
        slot=self.folder/".build"/"private"
        files,manifest=G["compose"](COMBINED)
        parent=G["K"]["compose"](COMBINED)[0]
        self.assertEqual({name for name in files if files[name]!=parent[name]},{"build.sh",G["READER"],G["CONTRACT"]})
        self.assertEqual(D(E(manifest)),M["STAGE"])
        self.assertEqual(manifest["parent_commands"],[3,4,5,8,12])
        reader=files[G["READER"]].decode()
        self.assertEqual(reader.count("osc_project_budget(&input, &budget)"),1)
        self.assertEqual(reader.count("widthInventory.record("),3)
        self.assertNotIn("osc_project_plane(",reader.split("func pause(_ part:")[1].split("func resume()")[0])
        self.assertIn('env["OS_PROJECT_WIDTH_INVENTORY"] == "1"',files[G["CONTRACT"]].decode())
        self.assertEqual(G["stage"](COMBINED,slot),manifest)
        with self.assertRaises(FileExistsError):
            G["stage"](COMBINED,slot)
        (slot/G["READER"]).write_bytes(parent[G["READER"]])
        with self.assertRaises(ValueError):
            G["check"](COMBINED,slot)


COMBINED=TOKENIZER=None
if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--combined",type=Path)
    parser.add_argument("--tokenizer",type=Path)
    options=parser.parse_args()
    COMBINED,TOKENIZER=options.combined,options.tokenizer
    unittest.main(argv=[__file__])
