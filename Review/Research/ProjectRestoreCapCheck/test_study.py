"""Offline rejection tests, including the original terminal condition and the two lengths."""
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
import fcntl
import os
import runpy
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
s=runpy.run_path(str(HERE/"study.py"))
t=runpy.run_path(str(HERE.parent/"ProjectRestoreService/test_service.py"))
A,V,F,S,C,digest,encode,parse=(s[x] for x in ("A","V","F","S","C","digest","encode","parse"))
put=A["put"]
ctx=t["ctx"]
BUILD=dict(t["BUILD"],stage_sha256=digest(encode(S["receipt"]())),binary="d"*64)
prior=t["t"]
OLD=4<<30


def wire(n,i,rec):
    row=rec["row"]
    base=row["entry_offset_ns"]
    clock=[10,20,30,40,90,110,240,540,580,740,790,860,1100,1200]
    if i==5:
        clock[7]=260
    values=[]
    for x in V["sequence"](n,i):
        limit=OLD if i<6 or x in (0,13) else V["LIMIT"]
        values.append(dict(point=x,offset_ns=base+clock[x],cache=196<<20,active=100,peak=1<<30,
                           rss_high=(900<<20)+x,limit=limit))
    samples=rec["trace"]["samples"]
    estimate=A["api"]["estimate"]
    high=max(samples,key=estimate)
    return dict(marks=values,peak_bytes=estimate(high),poll_ns=round(high["seconds"]*1e9),malformed=False)


def profiles():
    out={}
    for n,count in ((8192,10),(32704,6)):
        p=dict(fixtures=t["synthetic"](n,None),size=n)
        refs=C["controls"](n,ctx)
        h=[s["fingerprints"](t["wire"](p,i,"a"*64,refs)) for i in range(count)]
        out[str(n)]=dict(index=s["PINS"][n],references=h,pin="1"*64,stamp="2"*64,binary="e"*64)
    return out


def create(folder,n,parents,short=None,stop=False):
    p=s["plan"](n,BUILD,parents,ctx,short)
    folder.mkdir(mode=0o700)
    put(folder/"plan.json",p)
    prev=pin=digest(encode(p))
    put(folder/"started",dict(pin=pin))
    refs=C["controls"](n,ctx)
    for i in range(10):
        marker=F["marker"](pin,i,prev)
        put(folder/f"{i:02}.started",marker)
        rec=prior["trial"](n,2,marker)
        rec.update(row=t["wire"](p,i,pin,refs),
                   archive_bytes=0 if i<5 else F["layout"](n,1)["archive_write_bytes"])
        rec["trace"].update(command=["service",C["JOBS"][i]],binary_sha256=BUILD["binary"])
        for key in ("started_ns","ended_ns"):
            rec[key]+=i*1000*10**9
        rec["phases"]=wire(n,i,rec)
        if stop and i==6:
            obs=dict(rec["phases"],peak_bytes=12942002624,marks=rec["phases"]["marks"][:6])
            guard=dict(phases=obs,gpu_busy_pct=[0],sampled_peak_bytes=obs["peak_bytes"])
            put(folder/"terminal.json",dict(verified=i,reason="peak",pin=pin,cleaned=True,
                                            previous=digest(encode(marker)),failed_guard=guard))
            break
        put(folder/f"{i:02}.json",rec)
        prev=digest(encode(rec))
    else:
        put(folder/"terminal.json",dict(verified=10,reason="",pin=pin,cleaned=True,previous=prev))
    return pin,s["inspect"](folder,pin,parents,ctx,short)[2]


class Linked(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory(dir=HERE)))
        self.enterContext(patch.dict(C,compound=t["synthetic"]))
        start=self.root/"first"
        a,x=prior["make"](start,8192)
        second=self.root/"second"
        self.f8=(start,a,x["evidence"])
        b,y=prior["make"](second,32704,self.f8)
        self.f32=(second,b,y["evidence"])
        self.parents=dict(A["prerequisite"](self.f8,self.f32,ctx),original=profiles())
        self.small=self.root/"short"
        self.pin,self.result=create(self.small,8192,self.parents)
        self.ref=(self.small,self.pin,self.result["evidence"])

    def test_both_lengths(self):
        self.assertEqual(self.result["verified_legacy"],10)
        self.assertEqual(self.result["forced_ids"],2112)
        big=self.root/"large"
        pin,full=create(big,32704,self.parents,self.ref)
        self.assertTrue(full["complete"] and full["caps_applied"])
        self.assertEqual((full["forced_ids"],full["verified_legacy"]),(2048,6))
        self.assertEqual([q["deferred"] for q in full["jobs"][-2:]],[["b"],["replace-a"]])
        self.assertTrue(full["original_failure_retained"])
        self.assertIn("fresh-a",full["agent_quality_failures"])
        self.assertFalse(full["timing_eligible"] or full["release_qualified"] or full["live_admission"])
        args=SimpleNamespace(folder=big,pin=pin,short=self.ref,out=self.root/"sealed")
        self.assertEqual(full,s["seal"](args,self.parents,ctx))
        with patch.dict(F,context=lambda _:ctx):
            replay=V["bind"](s["replay"],prerequisite=lambda *args:self.parents)
            self.assertEqual(replay(args.out,pin,full["evidence"],None,self.f8,self.f32,self.ref),full)
            with self.assertRaises(ValueError):
                replay(args.out,pin,"a"*64,None,self.f8,self.f32,self.ref)

    def test_failed_peak(self):
        root=self.root/"stop"
        pin,report=create(root,32704,self.parents,self.ref,True)
        self.assertFalse(report["complete"] or report["caps_applied"])
        self.assertEqual(report["failed_observation"]["last"],"chat_start")
        self.assertEqual(report["verified_legacy"],6)
        self.assertEqual(report["forced_ids"],576)
        f=root/"terminal.json"
        term=parse(f.read_bytes())
        term["failed_guard"]["phases"]["marks"][2]["limit"]=0
        f.write_bytes(encode(term))
        with self.assertRaisesRegex(ValueError,"phase"):
            s["inspect"](root,pin,self.parents,ctx,self.ref)

    def test_no_reordering_or_different_short(self):
        for short in (None,(self.small,self.pin,"0"*64)):
            with self.assertRaises(ValueError):
                s["plan"](32704,BUILD,self.parents,ctx,short)
        wrong=deepcopy(self.parents)
        wrong["original"]["8192"]["index"]="a"*64
        with self.assertRaises(ValueError):
            s["plan"](8192,BUILD,wrong,ctx,None)
        other=deepcopy(BUILD)
        other["binary"]=self.parents["original"]["8192"]["binary"]
        with self.assertRaises(ValueError):
            s["plan"](8192,other,self.parents,ctx,None)
        extra=self.small/"next.json"
        extra.write_bytes(b"{}")
        with self.assertRaises(ValueError):
            s["inspect"](self.small,self.pin,self.parents,ctx,None)

    def test_missing_peak_evidence(self):
        folder=self.root/"weak"
        pin,_=create(folder,32704,self.parents,self.ref,True)
        file=folder/"terminal.json"
        term=parse(file.read_bytes())
        term["failed_guard"]=dict(gpu_busy_pct=[0],sampled_peak_bytes=0)
        file.write_bytes(encode(term))
        with self.assertRaisesRegex(ValueError,"missing peak evidence"):
            s["inspect"](folder,pin,self.parents,ctx,self.ref)

    def test_historical_control(self):
        p=deepcopy(self.parents)
        p["original"]["8192"]["references"][0]="0"*64
        with self.assertRaisesRegex(ValueError,"reference"):
            create(self.root/"changed",8192,p)

    def test_phase_mutations(self):
        original=parse((self.small/"06.json").read_bytes())
        for path,v in ((("peak_bytes",),0),(("poll_ns",),7),(("malformed",),True),
                       (("marks",1,"limit"),OLD),(("marks",11,"limit"),V["LIMIT"]),
                       (("marks",0,"limit"),0),(("marks",2,"point"),4),
                       (("marks",6,"offset_ns"),231),(("marks",0,"active"),2<<30),
                       (("marks",11,"rss_high"),12<<30),(("marks",1,"cache"),True),
                       (("marks",9,"peak"),2<<30),(("marks",11,"offset_ns"),2**61)):
            rec=deepcopy(original)
            value=rec["phases"]
            for k in path[:-1]:
                value=value[k]
            value[path[-1]]=v
            with self.subTest(path=path), self.assertRaises(ValueError):
                V["complete"](8192,6,rec,A["api"]["estimate"])
        original["phases"]["marks"].pop()
        with self.assertRaises(ValueError):
            V["complete"](8192,6,original,A["api"]["estimate"])

    def test_terminal_after_load(self):
        root=self.root/"broken"
        pin,r=create(root,8192,self.parents,stop=True)
        self.assertFalse(r["complete"])
        with self.assertRaises(ValueError):
            s["plan"](32704,BUILD,self.parents,ctx,(root,pin,r["evidence"]))


class Metadata(unittest.TestCase):
    def test_reject_extra_bytes_and_redirects(self):
        wire=b"0 111 2 255 4 5 6\n"
        self.assertEqual(V["parse"](wire,100)[0]["offset_ns"],11)
        for trial in (wire+b" ",wire.strip(),b"00"+wire,wire+b"extra\n",wire*15,
                      wire.replace(b"255",b"-123"),wire.replace(b" 5 ",b" 5.0 ")):
            with self.assertRaisesRegex(ValueError,"phase"):
                V["parse"](trial,100)
        with self.assertRaises(ValueError):
            V["parse"](wire,False)

    def test_real_descriptor_no_spawn(self):
        with tempfile.TemporaryDirectory(dir=HERE) as name:
            args=SimpleNamespace(model=Path(name),pin="1"*64,guard={})
            def parent(*a):
                time.monotonic_ns()
                subprocess.Popen([],env={})
                driver["observe"]()
                return {}
            def fake(command,*,env,pass_fds):
                fd,=pass_fds
                self.assertEqual(str(fd),env[V["FD"]])
                self.assertTrue(fcntl.fcntl(fd,fcntl.F_GETFL)&os.O_APPEND)
                self.assertEqual(os.fstat(fd).st_nlink,0)
                tick=V["time"].monotonic_ns()
                os.write(fd,f"0 {tick} 4 8 10 123 8\n".encode())
            base=dict(A,capture=parent,driver=dict(observe=lambda:dict(seconds=0.1)),
                      api=dict(estimate=lambda _:600))
            with patch.object(V["subprocess"],"Popen",fake):
                q=V["capture"](base,args,dict(size=8192),0,{},0,Path(name)/"data",None)
            self.assertEqual(q["phases"]["marks"][0]["limit"],123)
            self.assertEqual(q["phases"]["poll_ns"],100000000)
            self.assertEqual(q["phases"],args.guard["phases"])

    def test_all_stops(self):
        for n in (8192,32704):
            for i in range(10):
                markers=[dict(point=p,offset_ns=p+1,active=1,cache=256<<20,peak=1,
                              limit=64<<20,rss_high=1) for p in V["sequence"](n,i)]
                for j in range(len(markers)+1):
                    x=dict(marks=markers[:j],peak_bytes=0,poll_ns=0,malformed=False)
                    V["validate"](n,i,x,False)
                    self.assertFalse(V["summarize"](x)["limit_changed"])


if __name__=="__main__":
    unittest.main()
