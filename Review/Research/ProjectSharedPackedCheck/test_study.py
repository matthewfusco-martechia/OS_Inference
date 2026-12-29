"""Synthetic only. With --tokenizer, replay the public fixture anchors and generated traces."""
from argparse import ArgumentParser, Namespace
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
m = runpy.run_path(str(HERE/"study.py"))
R,K,S,F,M,V,E,D,ORDER = (m[k] for k in ("R","K","S","F","M","V","encode","digest","ORDER"))
prior = m["helper"]("ProjectSharedReceiverCheck/test_study.py",
                    "1026dc2c62cee68deaa26c4f1b25b1cf3d272012748e42e9613abcc42727a187")
fast_mock = m["helper"]("ProjectFastK32Check/test_fast.py",
                        "11245db7b78f3d7ced7fcff665d7de74bc204bf7a43f896d336e7b6c51c3bb5b")
BINARY = "9"*64
TOKENIZER = None


def winning():
    out = []
    for i,(j,arm) in enumerate(ORDER):
        t = 100 if arm=="stock" else 97
        clocks = dict(service_ns=t,correct_stop_ns=95,spawn_to_done_ns=t+55,spawn_to_correct_stop_ns=150,ttft_ns=t,visible_ns=t+1,
                      spawn_to_first_ns=t+50,chat_visible_ns=21,chat_stop_ns=25,cancel_ns=30)
        out.append(dict(index=i,arm=arm,case_index=j,clocks=clocks,started_ns=200*i+1,ended_ns=200*i+150,
                        sampled_peak_bytes=999))
    return out


class Clocks(unittest.TestCase):
    def test_exact_threshold(self):
        runs = winning()
        report = M["compare"](runs,True)
        self.assertTrue(report["followup_warranted"])
        self.assertEqual(report["totals"]["fresh_ttft_ns"],dict(stock=200,packed=194,delta=-6))
        self.assertEqual(report["pairs"][4]["packed_index"],8)
        self.assertFalse(M["compare"](runs,False)["evaluated"])
        for i,metric,value in ((1,"ttft_ns",98),(7,"service_ns",98),(8,"chat_visible_ns",22),
                               (7,"chat_stop_ns",26),(2,"correct_stop_ns",96),(8,"correct_stop_ns",96)):
            bad = deepcopy(runs)
            bad[i]["clocks"][metric] = value
            self.assertTrue(M["compare"](bad,True)["misses"])
        runs[8]["sampled_peak_bytes"] += 1
        self.assertIn("loaded maximum sampled peak increased",M["compare"](runs,True)["misses"])

    def test_tie_loses_even_with_aggregate_win(self):
        runs = winning()
        for i,j,key in ((1,2,"ttft_ns"),(8,7,"service_ns")):
            runs[i]["clocks"][key] = 100
            runs[j]["clocks"][key] = 85
        self.assertEqual(len(M["compare"](runs,True)["misses"]),2)

    def test_physical_order(self):
        self.assertEqual([j for j,_ in ORDER], [i//2 for i in range(10)])
        self.assertEqual([i for i,(_,arm) in enumerate(ORDER) if arm=="packed"],[1,2,5,7,8])
        self.assertEqual(m["COMMANDS"][7][6:],["agent_a","agent_b","chat_short"])
        self.assertEqual(m["COMMANDS"][8][6:],["agent_b","agent_a","chat_short"])

    def test_bound_launcher(self):
        # The simulated collector invokes our Popen wrapper. No subprocess exists.
        def fake_capture(ctx,args,plan):
            cmd = [None,None,"32704",*plan["commands"][args.index]]
            return subprocess.Popen(cmd,env={})
        def fake_launch(cmd,**kw):
            return dict(observed=kw["env"]["OS_SHARED_PACKED"])
        with TemporaryDirectory(dir=HERE) as d, patch.dict(K["C"],capture=fake_capture),patch.dict(K,launch=fake_launch):
            for i,(j,arm) in enumerate(ORDER):
                path = Path(d)/f"{i:02}.stderr"
                path.write_bytes(b"M5_SHARED_PACKED "+E(V["expected"](j,arm)))
                opts = Namespace(root=Path(d),index=i)
                row = m["capture"](None,opts,dict(commands=m["COMMANDS"]))
                self.assertEqual(row["observed"],"1" if arm=="packed" else "0")
                self.assertEqual(row["stderr_sha256"],D(path.read_bytes()))
                path.write_bytes(path.read_bytes()+b"other\n")
                with self.assertRaises(ValueError):
                    m["capture"](None,opts,dict(commands=m["COMMANDS"]))


def synthetic_fast(root,screen):
    # No FastK32 device evidence is read. Produce all 16 traces from the
    # original completed K32-02 answers and the pinned parent test factory.
    f = F["Study"](TOKENIZER,screen)
    plan = f.plan("e"*64,m["FAST_STAGE"])
    old = fast_mock["synthetic"]
    def generate(j,prev,binary,change):
        with patch.dict(old.__globals__,DATA=f.data,TOK=f.tok):
            kept,t = old(j,prev,binary,change)
        t["spawn_ns"] += f.old.after
        t["samples"][0]["seconds"] += (j["index"]+1)*1e-5
        return kept,t
    with patch.dict(fast_mock["save"].__globals__,synthetic=generate):
        return fast_mock["save"](root,plan)


def synthetic_rows(p,pin,base):
    rows = []
    for i,(j,arm) in enumerate(ORDER):
        raw = deepcopy(base[j])
        start = p["parent"]["ended_ns"]+(i+1)*300_000_000_000
        end = start+raw["ended_ns"]-raw["started_ns"]
        receipt = V["expected"](j,arm)
        raw.update(pin=pin,index=i,started_ns=start,ended_ns=end,projection=receipt,
                   stderr_sha256=D(b"M5_SHARED_PACKED "+E(receipt)))
        raw["trace"]["binary_sha256"] = BINARY
        raw["trace"]["samples"][0]["seconds"] += (i+21)*1e-5
        for event in raw["events"]:
            event["token_times_ns"][-2] += i+20
            if event["contract"]:
                event["contract"]["token_times_ns"][1] += i+20
        rows.append(raw)
    return rows


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if TOKENIZER is None:
            raise unittest.SkipTest("supply the approved --tokenizer to exercise prior fixture replay")
        temp = TemporaryDirectory(dir=HERE)
        cls.addClassCleanup(temp.cleanup)
        d = Path(temp.name)
        shared,receiver = d/"shared",d/"receiver"
        shared.mkdir()
        receiver.mkdir()
        ctx = cls.ctx = S["context"](m["ROOT"],TOKENIZER)
        base = K["plan"](ctx,prior["prior"]["BINARY"])
        pin = D(E(base))
        smoke = prior["prior"]["synthetic"](base,pin)
        prior["put"](shared,base,smoke)
        key = shared,pin,K["collect"](shared,pin,ctx)[-1]["stamp"]
        rec = R["Study"](ctx,key)
        plan = R["registration"](ctx,rec.link,prior["BINARY"])
        pin = D(E(plan))
        cls.baseline = prior["synthetic"](plan,pin,smoke)
        prior["put"](receiver,plan,cls.baseline)
        recv = receiver,pin,rec.collect(receiver,pin,ctx)[-1]["stamp"]
        screen = (K["BANK"]/"k32-02/data",*m["SCREEN"])
        fast = synthetic_fast(d/"fast",screen)
        cls.links = (screen,fast,key,recv)
        cls.s = m["Study"](ctx,TOKENIZER,*cls.links)
        cls.plan = m["registration"](ctx,cls.s.link,BINARY)
        cls.pin = D(E(cls.plan))
        cls.rows = synthetic_rows(cls.plan,cls.pin,cls.baseline)

    def setUp(self):
        d = TemporaryDirectory(dir=HERE)
        self.addCleanup(d.cleanup)
        self.root,self.out = Path(d.name)/"work",Path(d.name)/"out"
        self.root.mkdir()
        prior["put"](self.root,self.plan,[])

    def step(self,i,row):
        with patch.dict(m["Study"].step.__globals__,attest=lambda *_:BINARY,capture=lambda *_:deepcopy(row)), \
             patch.dict(K["step"].__globals__,TemporaryDirectory=lambda **k:TemporaryDirectory(dir=HERE,**k)):
            return self.s.step(Namespace(index=i,root=self.root,pin=self.pin))

    def test_every_attempt_and_offline_replay(self):
        for i,row in enumerate(self.rows):
            r = self.step(i,row)
            self.assertEqual((r["verified"],r["controls_verified"]),(i+1,i>=5))
            self.assertFalse(r["timing_eligible"] or r["release_qualified"] or r["failures"])
            self.assertEqual(r["runs"][i]["index"],i)
        r = self.s.seal(self.root,self.pin,self.out)
        self.assertEqual(r,m["replay"](self.out,self.pin,r["stamp"],TOKENIZER,*self.links))
        catalog=runpy.run_path(str(HERE.parent/"ProjectOutcomes/catalog.py"))
        render=runpy.run_path(str(HERE.parent/"ProjectOutcomes/report.py"))["packed_project"]
        parent=self.plan["parent"]
        flags=catalog["packed_parents"]
        def fake(root,pin,stamp,kinds):
            want=("selective","fast-k32","shared-k32","receiver").index(kinds[0])
            folder,p,e=self.links[want]
            self.assertEqual((pin,stamp),(p,e))
            return [str(folder),p,e]
        with patch.dict(flags.__globals__,prior=fake):
            self.assertEqual(flags(K["BANK"],parent)[::4],["--screen","--fast","--shared","--receiver"])
        check=catalog["packed_service_check"]
        check(r,self.pin,r["stamp"],False,parent)
        self.assertIn("252 loaded predictions",render("test",r))
        for k in ("cache_audits","verified","matched_predictions","cancelled_prefix_ids"):
            with self.assertRaises(ValueError):
                check(dict(r,**{k:r[k]-1}),self.pin,r["stamp"],False,parent)
        broken=deepcopy(r)
        broken["comparison"]["followup_warranted"]=True
        with self.assertRaisesRegex(ValueError,"timings"):
            check(broken,self.pin,r["stamp"],False,parent)
        with self.assertRaises(ValueError):
            render("test",dict(r,timing_eligible=True))
        self.assertTrue(r["complete"] and r["receiver_a_verified"] and r["contract_verified"])
        self.assertEqual((r["predictions"],r["matched_predictions"],r["cancelled_prefix_ids"]),(378,252,16))
        self.assertEqual((r["cache_audits"],r["matched_active_caches"],r["total_delivered_ids"]),(18,12,394))
        self.assertFalse(r["comparison"]["followup_warranted"]) # all synthetic pairs tie
        self.assertTrue(r["comparison"]["misses"])
        e = self.rows[8]["events"]
        clock = r["runs"][8]["clocks"]
        self.assertEqual(clock["service_ns"],e[1]["end_ns"]-e[0]["start_ns"])
        self.assertEqual(clock["correct_stop_ns"],e[1]["last_ns"]-e[0]["arrival_ns"])
        self.assertEqual(clock["spawn_to_correct_stop_ns"],e[1]["last_ns"])
        self.assertEqual(clock["chat_visible_ns"],e[2]["visible_ns"]-e[2]["arrival_ns"])
        self.assertEqual(clock["turns"]["agent_a"]["correct_stop_ns"],e[1]["last_ns"]-e[0]["clock_ns"])
        self.assertGreater(clock["turns"]["agent_a"]["queue_ns"],clock["cancel_ns"])

    def test_parent_gates(self):
        screen,fast,shared,receiver = self.links
        for pos in range(4):
            refs = list(self.links)
            refs[pos] = (*refs[pos][:2],"f"*64)
            with self.assertRaises(ValueError):
                m["Study"](self.ctx,TOKENIZER,*refs)
        f = F["Study"](TOKENIZER,screen)
        p = f.registered(*fast[:2])
        r = f.replay(*fast[:2],evidence=fast[2])
        for k in ("complete","matching","matched_active_pairs","matched_ids","matched_through_stop_pairs","timed_pairs"):
            bad = deepcopy(r)
            if k=="matching":
                bad["rows"][2]["strict"] = False
            else:
                bad[k] = 0
            with self.assertRaises(ValueError):
                m["fast_gate"](p,bad,self.s.link["controls"])
        with self.assertRaises(ValueError):
            m["registration"](self.ctx,self.s.link,self.s.link["binary"])

    def test_marker_and_branch_mutations(self):
        for i,path,bad in ((1,("projection","attempts",0,"products"),0),
                            (3,("projection","arm"),"packed"),(6,("stderr_sha256",),"e"*64),
                            (7,("projection","attempts",2,"fused"),0),
                            (8,("events",1,"case"),"agent_b"),(9,("index",),8),
                            (8,("events",2,"admission","paused"),0),(8,("events",1,"reused"),0),
                            (8,("events",0,"layer_events_ns"),[]),(9,("events",1,"owner_denied"),False),
                            (9,("events",1,"contract","before"),{}),(8,("events",0,"final"),{}),
                            (4,("trace","power_end"),"Battery Power"),(5,("swap_after",),-2)):
            rows = deepcopy(self.rows[:i+1])
            obj = rows[-1]
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = bad
            if path[0]=="projection":
                rows[-1]["stderr_sha256"] = D(b"M5_SHARED_PACKED "+E(rows[-1]["projection"]))
            with self.subTest(i=i,path=path),self.assertRaises(ValueError):
                m["analyze"](self.ctx,self.plan,self.pin,rows)

    def test_global_duplicates(self):
        for key in ("trace","callback","parent","cancel"):
            rows = deepcopy(self.rows)
            if key=="trace":
                rows[1]["trace"]["samples"] = rows[0]["trace"]["samples"]
            elif key=="cancel":
                for e in rows[7]["events"]:
                    e["contract"]["token_times_ns"] = rows[6]["events"][0]["contract"]["token_times_ns"]
            else:
                source = rows if key=="callback" else self.baseline
                rows[1]["events"][0]["token_times_ns"] = source[0]["events"][0]["token_times_ns"]
            with self.subTest(key=key),self.assertRaises(ValueError):
                m["analyze"](self.ctx,self.plan,self.pin,rows)

    def test_failure_binding_and_spent_attempt(self):
        with self.assertRaises(ValueError):
            self.step(2,self.rows[2])
        self.step(0,self.rows[0])
        bad = deepcopy(self.rows[1])
        bad["events"][0]["ids"][4] = 9
        r = self.step(1,bad)
        self.assertEqual(r["failures"][0]["first_difference"],4)
        audit=runpy.run_path(str(HERE.parent/"ProjectOutcomes/catalog.py"))["packed_service_check"]
        audit(r,self.pin,r["stamp"],True,self.plan["parent"])
        render=runpy.run_path(str(HERE.parent/"ProjectOutcomes/report.py"))["packed_project"]
        self.assertIn("Hold at process 2",render("test",r))
        self.assertFalse(r["comparison"]["evaluated"])
        for i in (1,2):
            with self.assertRaises(ValueError):
                self.step(i,self.rows[i])
        self.assertEqual(r,self.s.seal(self.root,self.pin,self.out))
        with self.assertRaises(ValueError):
            m["replay"](self.out,self.pin,"2"*64,TOKENIZER,*self.links)

    def test_interrupted_or_altered_chain(self):
        previous = prior["put"](self.root,self.plan,self.rows[:4])
        with self.assertRaises(ValueError):
            self.s.seal(self.root,self.pin,self.out)
        link = K["marker"](self.plan,self.pin,4,previous)
        path = self.root/"04.started"
        path.write_bytes(E(link))
        self.assertEqual(self.s.seal(self.root,self.pin,self.out)["failures"],[dict(index=4,reason="interrupted")])
        path.write_bytes(E(dict(link,previous=self.pin)))
        with self.assertRaises(ValueError):
            self.s.collect(self.root,self.pin,self.ctx)

    def test_resource_violation_stops(self):
        row = deepcopy(self.rows[0])
        sample = row["trace"]["samples"][0]
        total = sample["rows"]["TOTAL"]
        delta = (12<<30)-self.ctx[0]["classic"]["estimate"](sample)
        total["wired_bytes"] = 12<<30
        total["resident_bytes"] += delta
        total["clean_bytes"] += delta
        row["trace"]["sampled_peak_bytes"] = 12<<30
        result = self.step(0,row)
        self.assertEqual(result["failures"],[dict(index=0,reason="sampled residency reached 12 GiB")])
        self.assertEqual(result["verified"],1)
        with self.assertRaises(ValueError):
            self.step(1,self.rows[1])


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--tokenizer",type=Path)
    args,rest=parser.parse_known_args()
    TOKENIZER=args.tokenizer
    unittest.main(argv=[__file__,*rest])
