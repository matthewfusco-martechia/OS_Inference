from dataclasses import replace
import json
from pathlib import Path
import runpy
import unittest

R = runpy.run_path(str(Path(__file__).with_name("review.py")))
Blob, Enrollment, digest, NS = (R[k] for k in ("Blob","Enrollment","digest","NS"))
SUP = digest(b"independent-controller")
SUB = 1_700_000_000 * NS
END = SUB + 20 * NS


def stream(rows):
    return b"".join(json.dumps(r).encode()+b"\n" for r in rows)


def memory(n):
    return dict(dirty_bytes=n,swapped_or_compressed_bytes=0,clean_bytes=0,
                reclaimable_bytes=0,resident_bytes=n,wired_bytes=0)


def setup(arm="order", number="05"):
    first = dict(previous_exit=0,first={"digest":digest(b"previous")})
    prefix = stream([dict(at=SUB-20*NS,**first),
                     *[dict(at=SUB-n*NS,idle=[65,87],gpu=15) for n in (12,8,4)],
                     dict(at=SUB,submitted=True)])
    e = Enrollment(arm,number,digest(prefix),digest(b"program"),digest(b"library"),first,SUP)
    result = R["COUNTS"][arm]
    log = b"2023-11-14T22:13:20Z GPU=0 memory_free=40 battery=45\n"*2
    log += (repr(json.dumps(result,separators=(",",":")).encode()+b"\n")+" 100\n").encode()
    observer = prefix+stream([dict(at=END,outer_exit=0,launch=True,log=digest(log))])
    counters = [30,128]
    tick = dict(initial=counters,observed=counters)
    load = stream([tick]+[dict(cpu=[65,79],gpu=15,before=counters,after=counters,causes=[]),tick]*4)
    w = dict(elapsed_ns=8*NS,samples_ns=[i*NS for i in (2,4,6,8)],
             gpu_busy_pct=[15]*4,swaps_unchanged=True,attempt_started=False,
             phase="before_registration_or_launch")
    launch = stream([dict(window=w,pins=[e.executable_sha,e.library_sha],swaps=counters),
                     *[dict(sample=dict(seconds=t,rows={"mapped file":memory(30),"TOTAL":memory(100)}))
                       for t in (.1,.9)],dict(result=result),dict(exit=0,sampled_peak=100),
                     dict(reaped=0,contained=True)])
    return e,{
        f"observer-{number}.ndjson":Blob(observer,SUB-20*NS,END),
        f"outer-{number}.log":Blob(log,SUB,END),
        "load":Blob(load,SUB+10*NS,SUB+18*NS),
        "launch":Blob(launch,SUB+18*NS,SUB+19*NS),
        "err":Blob(b"",SUB+18*NS,SUB+18*NS),
        "executable":Blob(b"program",SUB-60*NS,SUB-60*NS),
        "library":Blob(b"library",SUB-60*NS,SUB-60*NS)}


class Receipt(unittest.TestCase):
    def setUp(self):
        self.e,self.f = setup()

    def hold(self, e=None, files=None, code=0, controller=SUP):
        out = R["review"](self.e if e is None else e,self.f if files is None else files,code,controller)
        self.assertEqual(out["decision"],"hold")
        self.assertFalse(out["timing_eligible"])
        return out

    def mutate(self, key, i, fn):
        rows = R["lines"](self.f[key].data)
        fn(rows[i])
        self.hold(files={**self.f,key:replace(self.f[key],data=stream(rows))})

    def test_valid_separate_arms(self):
        for arm,n in (("witness","04"),("order","05")):
            e,f = setup(arm,n)
            out = R["evidence"](e,f,0,SUP)
            self.assertEqual((out["decision"],out["sampled_peak"]),("pass",100))
            self.assertFalse(out["timing_eligible"])

    def test_verifier_exit_is_independent(self):
        out = self.hold(code=1)
        self.assertEqual((out["outer_exit"],out["child_exit"],out["verifier_exit"]),(0,0,1))
        self.assertEqual(out["arithmetic"],"exact")
        for code in (None,True,0.0):
            self.hold(code=code)

    def test_crossed_attempts(self):
        e = replace(self.e,attempt="04")
        self.hold(e)
        self.hold(replace(self.e,role="witness"))
        self.hold(replace(self.e,submitted_sha=digest(b"older attempt")))
        self.hold(replace(self.e,predecessor={"previous_exit":1}))
        f = dict(self.f)
        f["observer-04.ndjson"] = f.pop("observer-05.ndjson")
        self.hold(files=f)
        self.hold(controller=digest(b"other controller"))

    def test_partial_and_missing(self):
        for k,item in self.f.items():
            self.hold(files={name:value for name,value in self.f.items() if name!=k})
            if item.data:
                self.hold(files={**self.f,k:replace(item,data=item.data[:-1])})
        self.hold(files={**self.f,"err":replace(self.f["err"],data=b"mismatch")})
        for key in ("load","launch","err","outer-05.log"):
            self.hold(files={**self.f,key:replace(self.f[key],created=SUB-NS)})

    def test_observer_failures(self):
        for key,value in [("outer_exit",1),("outer_exit",False),("launch",False),
                          ("at",SUB),("log",digest(b"unknown"))]:
            self.mutate("observer-05.ndjson",-1,lambda row:row.update({key:value}))
        name = "observer-05.ndjson"
        old = self.f[name]
        self.hold(files={**self.f,name:replace(old,data=old.data.replace(b'"outer_exit": 0',b'"outer_exit": 1, "outer_exit": 0'))})

    def test_load_and_swaps(self):
        for k,v in [("cpu",[True,80]),("cpu",[64,84]),("gpu",16),("after",[31,128]),
                    ("before",[30,127]),("causes",["swapouts"])]:
            self.mutate("load",1,lambda row:row.update({k:v}))
        self.mutate("load",4,lambda row:row.update(observed=[30,129]))
        self.mutate("launch",0,lambda row:row["window"].update(elapsed_ns=30*NS))
        self.mutate("launch",0,lambda row:row["window"].update(samples_ns=[0,2*NS,4*NS,8*NS]))

    def test_stale_success_and_arithmetic(self):
        self.mutate("launch",0,lambda row:row["pins"].reverse())
        self.mutate("launch",-3,lambda row:row["result"].update(prefixes=62976))
        self.mutate("launch",-3,lambda row:row["result"].update(ok=1))
        self.mutate("launch",-2,lambda row:row.update(exit=1))
        self.mutate("launch",-2,lambda row:row.update(sampled_peak=99))
        self.mutate("launch",-1,lambda row:row.update(reaped=False))
        self.mutate("launch",-1,lambda row:row.update(contained=False))

    def test_coverage(self):
        self.mutate("launch",1,lambda row:row["sample"]["rows"].pop("mapped file"))
        self.mutate("launch",2,lambda row:row["sample"].update(seconds=1.7))
        self.mutate("launch",1,lambda row:row["sample"]["rows"].update(TOTAL=memory(12<<30)))
        self.hold(files={**self.f,"launch":replace(self.f["launch"],written=END-1,
                                                    created=SUB+18*NS-1)})
        self.hold(files={**self.f,"launch":replace(self.f["launch"],written=SUB+18*NS)})

    def test_log_guard_even_with_consistent_digest(self):
        key,obs = "outer-05.log","observer-05.ndjson"
        for old,new in [(b"GPU=0",b"GPU=90"), (b"battery=45",b"battery=20"),
                        (b"memory_free=40",b"memory_free=2"), (b" 100\n",b" 99\n"),
                        (b"22:13:20",b"22:10:00")]:
            data = self.f[key].data.replace(old,new)
            rows = R["lines"](self.f[obs].data)
            rows[-1]["log"] = digest(data)
            self.hold(files={**self.f,key:replace(self.f[key],data=data),
                             obs:replace(self.f[obs],data=stream(rows))})


if __name__=="__main__":
    unittest.main()
