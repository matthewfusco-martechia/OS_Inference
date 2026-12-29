"""Portable evidence, independent receipt-state oracle and source-hook tests. No compilation."""
import copy
from pathlib import Path
import runpy
import sys
import unittest

HERE=Path(__file__).resolve().parent
R=runpy.run_path(str(HERE/"replay.py"))
S=runpy.run_path(str(HERE/"stage.py"))
G,K,MiB=46080,48640,1<<20
ENGINE=None
if "--engine" in sys.argv:
    j=sys.argv.index("--engine")
    ENGINE=Path(sys.argv[j+1])
    del sys.argv[j:j+2]


class Replay(unittest.TestCase):
    def test_canonical(self):
        doc=R["review"]()
        self.assertEqual(doc["checked_native_admissions"],11)
        self.assertFalse(doc["dispatch_authorized"])
        self.assertFalse(doc["physical_overlap_measured"])
        self.assertIsNone(doc["whole_device_bound_bytes"])
        cache=doc["observed_g64_8k"]
        self.assertEqual(cache["largest_cache_mark_bytes"],227016736)
        self.assertGreater(cache["largest_cache_mark_bytes"],cache["cache_setting_bytes"])
        cancel,detach=doc["transitions"]
        self.assertEqual(cancel["measured"]["exit_to_admit_ns"],534079375)
        self.assertEqual(detach["measured"]["exit_to_admit_ns"],3112834)
        self.assertEqual(cancel["measured"]["observed_pitch"],2560)
        self.assertEqual(detach["measured"]["observed_pitch"],32768)
        for layout,posted,shared,retry,private in (("k32",1805,1923.75,1662.5,3182.5),
                                                  ("g64_model",1710,1822.5,1575,3015)):
            a=cancel["model"][layout]
            b=detach["model"][layout]
            self.assertEqual(a["retry_nominal_bytes"],posted*MiB)
            self.assertEqual(a["if_prior_still_held"]["request_bytes"],shared*MiB)
            self.assertEqual(a["if_prior_still_held"]["status"],"pending")
            self.assertEqual(b["retry_nominal_bytes"],retry*MiB)
            self.assertEqual(b["if_prior_still_held"]["request_bytes"],private*MiB)
            self.assertEqual(b["if_prior_still_held"]["status"],"insufficient")

    def test_hidden_overrun(self):
        cases=R["review"]()["transitions"][1]["model"]
        for label,n,child,outer in (("k32",24,2479.5,2574.5),("g64_model",28,2493,2583)):
            m=cases[label]["sensitivity_only"]
            self.assertEqual(m["layers"],n)
            self.assertEqual(m["at_crossing"],dict(request_bytes=child*MiB,
                            parent_bytes=outer*MiB,status="insufficient"))
            self.assertEqual(m["one_less"]["status"],"pending")
            self.assertEqual(m["one_less"]["parent_bytes"],(outer-m["layer_bytes"]/MiB)*MiB)

    def test_parent_charged_once(self):
        for row in (G,K):
            q=dict(work=0,prompt=32704,output=64,shared=0,candidate=0,page=16384,
                   prefix=0,private=512*row,flight=0,limit=R["CAP"],reserve=2560*row)
            flight=32768*row
            c=dict(q,work=3,prompt=160,flight=flight)
            held=flight+q["private"]
            self.assertEqual(R["veto"](row,c,0,q),dict(request_bytes=held+512*row,
                             parent_bytes=held+2560*row,status="no_extra_veto"))
            big=R["veto"](row,dict(c,prompt=2048,output=256),0,q)
            self.assertEqual(big["request_bytes"],big["parent_bytes"])
            cut=R["CAP"]-big["parent_bytes"]
            self.assertEqual(R["veto"](row,c,cut,q)["status"],"pending")
            self.assertEqual(R["veto"](row,c,cut+1,q)["status"],"insufficient")
            for wrong in (None,dict(q,private=0),dict(q,work=3)):
                with self.assertRaises(ValueError):
                    R["veto"](row,c,0,wrong)
            with self.assertRaises(ValueError):
                R["veto"](row,dict(c,flight=2048*row),0,q)
            with self.assertRaises(ValueError):
                R["veto"](row,c,R["MAX"],q)
            with self.assertRaises(ValueError):
                R["veto"](row,dict(q,reserve=(2560*(K if row==G else G))),0)
            with self.assertRaises(ValueError):
                R["veto"](row,q,True)

    def test_duplicate_or_relabelled_lifetime(self):
        _,rows=R["archive"]("inventory-32704-01")
        for mode in ("wrong_pitch","foreign","swapped","time","missing_callback"):
            events=copy.deepcopy(rows[4]["events"])
            e=events[0]
            samples=e["inventory"]["samples"]
            if mode=="wrong_pitch": samples[6]["held"][0]["pitch"]=32731
            if mode=="foreign": samples[7]["held"][0]["allocation"]=5
            if mode=="swapped": samples[6]["held"].reverse()
            if mode=="time": e["deferral"]["released_ns"]=samples[7]["at_ns"]
            if mode=="missing_callback": e["deferral"]["callbacks"]=1
            with self.subTest(mode=mode),self.assertRaises(ValueError):
                R["transition"](4,events)


# Independent CPU oracle. The input tuples are simulated holder outcomes,
# never minted from a published inventory or passed to a live authority.
class Barrier:
    def __init__(self,row,pitch):
        self.subject=(1,2,3,4,5,6,7,8,9,10,11,12,row*pitch,0,pitch,row)
        widths=(64,8,8,64,4,4) if row==K else (64,4,4,64,4,4)
        self.sizes=[w*8*pitch for _ in range(40) for w in widths]
        self.registered=tuple(range(801,1041))
        self.records=[(self.subject,i,self.registered[i],v,True) for i,v in enumerate(self.sizes)]
        self.ack=(2,5,10,10,row*pitch)
        self.done=set()
        self.stopped=self.paid=False
        self.pending=row*pitch
        self.calls=0
        self.last_ledger=9

    def poll(self,records,registered=None,ack=None,failed=False):
        if self.stopped or self.paid:
            return False
        current=set()
        good=not failed and records is not None and len(records)<=240
        if registered is not None:
            good=good and registered==self.registered
        for key,i,token,b,ok in records or []:
            if (type(i) is not int or not 0<=i<240 or i in current or ok is not True or
                    self.subject!=key or self.registered[i]!=token or self.sizes[i]!=b):
                good=False
                break
            current.add(i)
        if not good or not current.issuperset(self.done):
            self.stopped=True
            return False
        self.done=current
        if len(current)<240:
            return False
        self.calls+=1
        if ack is None or ack==(0,0,0,0,0):
            return False
        if ack[:3]!=self.ack[:3] or ack[3]<=self.last_ledger or ack[4]!=self.pending:
            self.stopped=True
            return False
        self.paid=True
        self.pending=0
        return True


class Receipt(unittest.TestCase):
    def test_all_or_nothing(self):
        for row in (G,K):
            for pitch in (2560,32768):
                b=Barrier(row,pitch)
                self.assertEqual(sum(b.sizes),b.pending)
                for count in (0,1,96,239):
                    self.assertFalse(b.poll(b.records[:count],ack=b.ack))
                    self.assertEqual(b.pending,row*pitch)
                    self.assertEqual(b.calls,0)
                self.assertFalse(b.poll(b.records,ack=(0,0,0,0,0)))
                self.assertEqual(b.pending,row*pitch)
                self.assertTrue(b.poll(b.records[::-1],ack=b.ack))
                self.assertFalse(b.poll(b.records,ack=b.ack))
                self.assertEqual(b.calls,2)
                self.assertEqual(b.pending,0)

    def test_unrelated_callback_identity(self):
        for row in (G,K):
            for index in range(16):
                b=Barrier(row,32768)
                wrong=list(b.subject)
                wrong[index]+=1
                r=b.records.copy()
                r[-1]=(tuple(wrong),*r[-1][1:])
                self.assertFalse(b.poll(r,ack=b.ack))
                self.assertFalse(b.poll(b.records,ack=b.ack))
                self.assertEqual(b.calls,0)
                self.assertEqual(b.pending,row*32768)

    def test_failed_or_incomplete_callback(self):
        for case in ("duplicate","oversize","out","span","token","failed","ambiguous","late",
                     "registration","shrinking"):
            b=Barrier(K,2560)
            r=b.records.copy()
            a,i,t,n,_=r[-1]
            if case=="duplicate": r[-1]=r[0]
            if case=="oversize": r.append(r[0])
            if case=="out": r[-1]=a,240,t,n,True
            if case=="span": r[-1]=a,i,t,n+16,True
            if case=="token": r[-1]=a,i,t+1,n,True
            if case=="failed": r[-1]=a,i,t,n,False
            if case in ("registration","shrinking"):
                self.assertFalse(b.poll(r[:120]))
                if case=="shrinking": r=r[1:]
            if case=="late":
                self.assertFalse(b.poll(r))
                r=r[:-1]
            with self.subTest(case=case):
                self.assertFalse(b.poll(r,registered=b.registered[::-1] if case=="registration" else None,
                                        ack=b.ack,failed=case=="ambiguous"))
                self.assertTrue(b.stopped)
                self.assertEqual(b.pending,K*2560)

    def test_bad_payment(self):
        for j in range(5):
            b=Barrier(G,32768)
            bad=list(b.ack)
            bad[j]-=1
            self.assertFalse(b.poll(b.records,ack=tuple(bad)))
            self.assertFalse(b.poll(b.records,ack=b.ack))
            self.assertEqual(b.pending,G*32768)
        b=Barrier(K,2560)
        b.last_ledger=11
        self.assertFalse(b.poll(b.records,ack=b.ack))
        self.assertTrue(b.stopped)


class Hooks(unittest.TestCase):
    def test_separate_cpu_fixture_source(self):
        data=S["fixture"]()
        self.assertEqual(S["digest"](data),"ef3a97eb0b6d01be991e15eb6f0ee4f2e5d82331920aa0fbe247bee40ac16266")
        self.assertEqual(data.count(b"privateReturns("),1)
        self.assertEqual(data.count(b"v.retiring={"),1)
        self.assertIn(b"consuming?extraDebt:0",data)
        self.assertIn(b"++o.s.ledger",data)
        self.assertNotIn(b"returns[239]",b"".join(S["render"]().values()))

    def test_pinned_disabled_and_hook_order(self):
        source=S["render"]()
        for path,raw in source.items():
            self.assertTrue(raw.endswith(b"#else\n"+(S["LIVE"]/path).read_bytes()+b"#endif\n"))
        cpp=source["LiveAdmission.cpp"].decode().split("\n#else\n")[0]
        for marks in (("inspectReturns(retirement_,key,batch)","host_.settle(bound_",
                        "a.ledger<=std::max(transition_.ledger,lastLedger_)","retirement_={};","transition_={};"),
                      ("for (int pass=0; pass<2; ++pass)","host_.observe(n,ids,pass!=0,e)",
                       "const auto result=inspect(s,c)","retiringProjection(s,c.job,result,e.retiring)",
                       "s.ledger<=blockedLedger_","if (depth_) invalid_|=1u","!host_.acquire(claim,e,result)")):
            self.assertEqual(sorted(marks,key=cpp.index),list(marks))
        self.assertIn("::osc_project_budget_k32(&q,&result)",cpp)
        self.assertIn("::osc_project_budget(&q,&result)",cpp)
        self.assertIn("parent.extra_bytes!=s.paused->extraBytes",cpp)
        self.assertIn("progress.witnessed[i] && !seen[i]",cpp)
        self.assertIn("blockedLedger_=std::max(blockedLedger_,s.ledger)",cpp)
        self.assertIn("if (a.reader || a.generation || a.serial || a.ledger || a.pendingBytes) failed_=true",cpp)
        self.assertIn("if (batch.failed || batch.count || batch.reports) failed_=true",cpp)
        self.assertNotIn("cacheLimit",cpp)
        self.assertNotIn("sleep(",cpp)

    @unittest.skipUnless(ENGINE,"pass --engine for exact public source checks")
    def test_engine(self):
        self.assertEqual(S["planners"](ENGINE)["k32"],
                         "fe0736d4becc397eaa6ad3015197029963ffc8136e5e502b7c48a431825fa490")


if __name__=="__main__":
    unittest.main()
