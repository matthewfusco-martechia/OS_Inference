"""Offline synthetic release and interruption fixtures. No model or process launch."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
s = runpy.run_path(str(HERE/"study.py"))
K,R,B,E,D = (s[k] for k in ("K","R","B","encode","digest"))
prev = runpy.run_path(str(HERE.parent/"ProjectRetainedCheck/test_study.py"))
HOST,ACK = prev["HOST"],prev["ACK"]
X,Y = K["X"],K["Y"]
CHATS = {X:"9"*64, Y:"d"*64}
BINARY = "b"*64
MIB = 1<<20
TAIL = 512*46080


def shift(row,i):
    for k in ("started_ns","ended_ns"):
        row[k] += i*60_000_000_000
    return row


def mock(profile):
    # Keep the old synthetic clocks, replace the old 191-row and 134-row
    # same-prompt chat with two different 134-row private histories.
    fresh = profile.startswith("fresh")
    event = prev["MOCK"]("decode" if fresh else profile)
    event.update(mode="distinct-chat",profile=profile)
    event["checks"]["stale_chat_denied"] = True
    for i,name in ((2,X),(4,Y)):
        t = event["turns"][i]
        item = K["CHAT"][name]
        n = 4 if t["status"]=="cancelled" else 7
        ids = item["digits"]+[151645]
        times = t["token_times_ns"][:n]
        t.update(case=name,forced=False,ids=ids[:n],prompt_sha256=item["prompt_sha256"],
                 token_times_ns=times,last_ns=times[-1])
        if n==7:
            t["private_bytes"] -= 46080*(t["active_tokens"]-134)
            t.update(cache_sha256=CHATS[name],active_tokens=134)
    if profile=="cancel-chat":
        for i in (3,5):
            event["turns"][i]["private_bytes"] -= 57*46080
    for phase,slots in event["audits"].items():
        latest = phase in ("after_interrupt","final") and profile!="cancel-chat"
        slots["2"] = dict(active_tokens=134,cache_sha256=CHATS[Y if latest else X])
    if fresh:
        name = X if profile=="fresh-t0" else Y
        t = event["turns"][2 if name==X else 4]
        t.update(shared_tokens=0,private_bytes=134*46080,allocated_bytes=TAIL)
        t["admission"].update(held=0,peak=TAIL,required=TAIL,paused=0)
        return dict(schema=1,mode="distinct-chat",profile=profile,n=8192,owner_denied=True,
                    clock_ns=t["start_ns"],end_ns=t["end_ns"],audited_ns=t["end_ns"]+1_000_000,
                    turns=[t],held=dict(final=TAIL),
                    audits=dict(final={"2":dict(active_tokens=134,cache_sha256=CHATS[name])}))
    return event


def synthetic_child(ctx,args,reg):
    """Bound in place of the launch routine, with no subprocess or host access."""
    i = args.index
    assert reg["commands"][i]==CMD
    (args.root/"started").write_text(args.pin+"\n",encoding="ascii")
    if args.fail:
        (args.root/"private.stderr").write_bytes(b"project-probe failed: distinct_reply\n")
        raise ValueError("missing or oversized combined event")
    meta = shift(prev["counters"](args.pin,CMD),5+i)
    meta["trace"]["binary_sha256"] = BINARY
    (args.root/"trace.json").write_bytes(E(meta))
    (args.root/"events.jsonl").write_bytes(E(mock(CMD[-1])))


class Distinct(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = s["S"]["context"](s["ROOT"],TOKENIZER)
        sandbox = TemporaryDirectory(dir=HERE)
        cls.addClassCleanup(sandbox.cleanup)
        root = Path(sandbox.name)
        p = B["plan"](cls.ctx,HOST["BINARY"])
        base = root/"control"
        pin = prev["create"](base,p,HOST["mock"](),HOST["host"](D(E(p))))
        stamp = D(E(B["review"](cls.ctx,base,pin)))
        cls.control = (base,pin,stamp)
        cls.priors = []
        for i,m in enumerate(s["LOADED"],1):
            src = dict(pin=pin,stamp=stamp)
            q = R["plan"](cls.ctx,prev["BINARY"],m,src)
            meta = shift(prev["counters"](D(E(q)),q["command"]),i)
            parent = prev["create"](root/m,q,prev["MOCK"](m),meta)
            cls.priors.append((root/m,parent,D(E(R["review"](cls.ctx,root/m,parent,src)))))
        cls.prior = s["parents"](cls.ctx,cls.control,cls.priors)
        cls.study = s["Study"](cls.ctx,cls.prior)
        cls.plan = s["plan"](cls.ctx,cls.prior,BINARY)
        cls.pin = D(E(cls.plan))
        cls.controls = {}
        for m,name in zip(s["PROFILES"],(X,Y)):
            t = mock(m)["turns"][0]
            cls.controls[name] = {k:t[k] for k in ("prompt_sha256","ids","cache_sha256","active_tokens")}

    def setUp(self):
        sandbox = TemporaryDirectory(dir=HERE)
        self.addCleanup(sandbox.cleanup)
        self.folder = Path(sandbox.name)/"source"
        self.folder.mkdir()
        self.out = self.folder.parent/"published"
        self.write("plan.json",self.plan)

    def write(self,name,obj):
        raw = E(obj)
        (self.folder/name).write_bytes(raw)
        return D(raw)

    def populate(self,n=6,change=None):
        last = self.pin
        for i,profile in enumerate(s["PROFILES"][:n]):
            linked = s["attempt"](self.pin,i,last)
            self.write(f"{i:02}.started",linked)
            trace = shift(prev["counters"](self.pin,self.plan["commands"][i]),5+i)
            trace["trace"]["binary_sha256"] = BINARY
            record = dict(trace,**linked,events=[mock(profile)],**s["labels"](profile))
            if change:
                change(i,record)
            last = self.write(f"{i:02}.json",record)
        return last

    def test_control_replacement_and_cancellation(self):
        self.populate()
        r = self.study.seal(self.folder,self.pin,self.out)
        self.assertEqual(r,self.study.replay(self.out,self.pin,r["stamp"]))
        self.assertTrue(r["controls_verified"] and r["contract_verified"] and r["complete"])
        self.assertFalse(r["timing_eligible"] or r["release_qualified"])
        rows = r["cases"]
        self.assertEqual([a["matched_ids"] for a in rows],[7,7,126,126,123,78])
        self.assertEqual(r["matched_ids"],467)
        self.assertEqual([a["final_private"] for a in rows],[X,Y,Y,Y,X,Y])
        for z in rows:
            loaded = z["index"]>=2
            self.assertEqual(z["nested_peak_bytes"],448266240 if loaded else None)
            required = 630*MIB if loaded else TAIL
            self.assertEqual(z["required_peak_bytes"],required-TAIL if z["index"]==5 else required)
            self.assertEqual(z["held"]["final"],542638080 if loaded and z["index"]!=5 else TAIL)
            self.assertEqual(z["elapsed_ns"],z["ended_ns"]-z["started_ns"])
            self.assertEqual(z["process"]["samples"],56)
            self.assertEqual(z["process"]["missed_polls"],0)

    def test_registration_and_parent_links(self):
        for bad in [self.priors[:3], [self.priors[0]]*4, self.priors[::-1],
                    [(*self.priors[0][:2],"1"*64),*self.priors[1:]]]:
            with self.assertRaises(ValueError):
                s["parents"](self.ctx,self.control,bad)
        with self.assertRaises(ValueError):
            s["plan"](self.ctx,self.prior,prev["BINARY"])
        raw = self.write("plan.json",dict(self.plan,commands=self.plan["commands"][::-1]))
        with self.assertRaises(ValueError):
            self.study.collect(self.folder,raw)

    def test_unfinished_start_is_spent_and_terminal(self):
        last = self.populate(1)
        self.write("01.started",s["attempt"](self.pin,1,last))
        r = self.study.seal(self.folder,self.pin,self.out)
        self.assertFalse(r["contract_verified"] or r["controls_verified"])
        self.assertEqual(r["failures"][0]["reasons"],["interrupted"])
        self.assertEqual(r["pending"],[2,3,4,5])
        self.write("02.started",s["attempt"](self.pin,2,last))
        with self.assertRaises(ValueError):
            self.study.collect(self.folder,self.pin)

    def test_failed_control_cannot_be_followed(self):
        last = self.populate(1)
        marker = s["attempt"](self.pin,1,last)
        self.write("01.started",marker)
        self.write("01.failure.json",dict(marker,reason="private answer length"))
        r = self.study.seal(self.folder,self.pin,self.out)
        self.assertFalse(r["complete"] or r["controls_verified"])
        self.assertEqual(r["cases"][1]["failures"],["private answer length"])
        self.write("02.started",s["attempt"](self.pin,2,last))
        with self.assertRaises(ValueError):
            self.study.collect(self.folder,self.pin)

    def test_failure_text_cannot_export_free_form_logs(self):
        marker = s["attempt"](self.pin,0,self.pin)
        self.write("00.started",marker)
        self.write("00.failure.json",dict(marker,reason="foreign raw data"))
        with self.assertRaises(ValueError):
            self.study.seal(self.folder,self.pin,self.out)
        for raw,text in list(s["HOST_FAILURES"].items())+[(b"unregistered reason","collector or host failed")]:
            (self.folder/"private.stderr").write_bytes(raw)
            self.assertEqual(s["reason"](ValueError("unknown"),self.folder,"capture"),text)

    def test_partial_success_cannot_seal(self):
        self.populate(5)
        r = self.study.replay(self.folder,self.pin,partial=True)
        self.assertTrue(r["controls_verified"])
        self.assertFalse(r["contract_verified"] or r["complete"])
        with self.assertRaises(ValueError):
            self.study.seal(self.folder,self.pin,self.out)
        self.assertFalse(self.out.exists())

    def test_synthetic_collection_blocks_loaded_until_both_fresh_controls_pass(self):
        capture = B["bind"](s["capture"],C={"capture":synthetic_child},
                            TemporaryDirectory=lambda **kw: TemporaryDirectory(dir=HERE,**kw))
        def simulate(i,fail=False):
            args = s["Namespace"](root=self.folder,pin=self.pin,index=i,fail=fail)
            return capture(self.study,args)
        with self.assertRaises(ValueError):
            simulate(2)
        first = simulate(0)
        self.assertFalse(first["controls_verified"])
        self.assertEqual(first["cases"][0]["profile"],"fresh-t0")
        with self.assertRaises(ValueError):
            simulate(0)
        second = simulate(1,True)
        self.assertEqual(second["cases"][1]["failures"],["host rejected the natural response"])
        self.assertFalse(second["controls_verified"])
        for i in (1,2):
            with self.assertRaises(ValueError):
                simulate(i)
        self.assertFalse((self.folder/"02.started").exists())
        self.assertFalse((self.folder/"private.stderr").exists())
        self.assertEqual(second,self.study.seal(self.folder,self.pin,self.out))

    def test_torn_stamp_and_reordered_record(self):
        self.populate()
        result = self.study.replay(self.folder,self.pin)
        with self.assertRaises(ValueError):
            self.study.replay(self.folder,self.pin,result["stamp"][:-1])
        (self.folder/"02.json").write_bytes((self.folder/"03.json").read_bytes())
        with self.assertRaises(ValueError):
            self.study.collect(self.folder,self.pin)

    def test_bad_launch_clocks_profile_phase_power_or_swap(self):
        for drift in [dict(started_ns=10),dict(ack_ns=1),dict(elapsed_ns=True),dict(swap_after=10),
                      dict(profile="cancel-agent"),dict(events=[mock("fresh-t1")]),
                      dict(stage="interruption"),dict(cases=["chat_t1"])]:
            self.populate(1,lambda i,row: row.update(drift))
            with self.assertRaises(ValueError):
                self.study.collect(self.folder,self.pin)
        for drift in [dict(power_end="Battery Power"),dict(command=["distinct-chat","decode"]),
                      dict(binary_sha256=prev["BINARY"]),dict(sampled_peak_bytes=1)]:
            self.populate(1,lambda i,row: row["trace"].update(drift))
            with self.assertRaises(ValueError):
                self.study.collect(self.folder,self.pin)

    def test_resource_hold_after_good_response(self):
        def miss(i,row):
            h = row["trace"]
            h["samples"].pop(5)
            h["attempted"] -= 1
        self.populate(1,miss)
        r = self.study.replay(self.folder,self.pin)
        self.assertEqual(r["failures"][0]["reasons"],["sample gap over 1.5 s"])
        self.assertFalse(r["controls_verified"])
        self.populate(2,miss)
        with self.assertRaises(ValueError):
            self.study.collect(self.folder,self.pin)

    def test_recorded_poll_miss_and_exact_budget_boundary(self):
        def change(i,row):
            h = row["trace"]
            h["missed"] = [h["samples"].pop(3)["seconds"]]
            h["sampled_peak_bytes"] = 12<<30
            h["samples"][0]["rows"]["TOTAL"].update(clean_bytes=12<<30,resident_bytes=12<<30)
        self.populate(1,change)
        first = self.study.replay(self.folder,self.pin)["cases"][0]
        self.assertEqual(first["process"]["missed_polls"],1)
        self.assertEqual(first["process"]["sampled_peak_bytes"],12<<30)
        self.assertIn("sampled residency reached 12 GiB",first["failures"])
        self.assertIn("missing memory samples",first["failures"])

    def reject(self,profile,*mutations):
        controls = {} if profile=="fresh-t0" else {X:self.controls[X]} if profile=="fresh-t1" else self.controls
        for path in mutations:
            with self.subTest(profile=profile,path=path):
                e = mock(profile)
                obj = e
                for k in path[:-2]:
                    obj = obj[k]
                obj[path[-2]] = path[-1]
                with self.assertRaises(K["Rejected"]):
                    K["service"](e,profile,ACK,self.plan["agents"],controls)

    def test_inexact_reply_stop_and_repeated_private_history(self):
        t = self.controls[Y]
        self.reject("fresh-t1",("turns",0,"ids",0,16),("turns",0,"ids",6,10),
                    ("turns",0,"ids",t["ids"]+[0]),("turns",0,"ids",t["ids"][:-1]),
                    ("turns",0,"cache_sha256",CHATS[X]),("turns",0,"active_tokens",191))
        self.reject("fresh-t0",("turns",0,"prompt_sha256",t["prompt_sha256"]),
                    ("turns",0,"forced",True),("turns",0,"visible_ns",None))
        self.reject("decode",("turns",4,"ids",6,151643),("turns",2,"cache_sha256","f"*64),
                    ("turns",4,"cache_sha256",CHATS[X]),("turns",4,"ids",self.controls[X]["ids"]),
                    ("turns",4,"prompt_sha256",self.controls[X]["prompt_sha256"]))

    def test_denials_retained_stale_and_premature_release(self):
        for m in s["LOADED"]:
            e = mock(m)
            self.reject(m,("checks","stale_chat_denied",False),("checks","approvals",2),
                        ("checks","denial_callbacks",1),("owner_denied",False),
                        ("held","retained",0),("audits","after_denials","2","cache_sha256",CHATS[Y]),
                        ("release_ns",e["turns"][2]["end_ns"]),("turns",4,"admission","held",401080320),
                        ("turns",4,"admission","required",424673280),("turns",3,"admission","held",0),
                        ("turns",4,"admission","paused",0),("turns",2,"private_bytes",134*46080))

    def test_failed_agent_or_chat_cannot_commit(self):
        self.reject("cancel-chat",("turns",4,"ids",3,151645),("turns",4,"cache_sha256",CHATS[Y]),
                    ("turns",4,"active_tokens",131),("audits","after_interrupt","2","cache_sha256",CHATS[Y]),
                    ("audits","final","2","cache_sha256",CHATS[Y]))
        self.reject("cancel-agent",("turns",3,"allocated_bytes",0),("interrupt","resume_ns",1),
                    ("audits","final","2","cache_sha256",CHATS[X]),("held","final",542638080))

    def test_order_and_callback_peaks(self):
        e = mock("decode")
        self.reject("decode",("turns",4,"peak_mlx_bytes",2<<30),("turns",3,"peak_mlx_bytes",0),
                    ("turns",4,"visible_ns",e["turns"][4]["token_times_ns"][2]),
                    ("turns",4,"start_ns",e["interrupt"]["offer_ns"]+1),
                    ("interrupt","resume_ns",e["turns"][4]["end_ns"]-1),
                    ("turns",5,"start_ns",e["turns"][3]["end_ns"]-1),
                    ("audited_ns",e["end_ns"]))
        self.reject("layer",("interrupt","ordinal",8),("interrupt","layer",2))
        e = deepcopy(e)
        e["turns"][3]["peak_mlx_bytes"] = e["turns"][5]["peak_mlx_bytes"] = 2<<30
        accepted = K["service"](e,"decode",ACK,self.plan["agents"],self.controls)
        self.assertEqual(accepted["peak_mlx_bytes"],2<<30)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--tokenizer",required=True,type=Path)
    args,rest = parser.parse_known_args()
    TOKENIZER = args.tokenizer
    unittest.main(argv=["test_study.py",*rest])
