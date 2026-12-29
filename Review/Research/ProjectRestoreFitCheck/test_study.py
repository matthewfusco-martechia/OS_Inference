"""Portable, model-free checks. The trial records and build inputs here are synthetic."""
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
s = runpy.run_path(str(HERE/"study.py"))
g = s["stager"]()
encode,digest,parse,put = (s[k] for k in ("encode","digest","parse","put"))
# Changed source digests alone let the tests validate the real generator receipt
# without another checkout. No executable, platform call, random key or model.
CHANGES = {'scripts/project/build.sh': 'e35ccd6a53d905a53e2d425df1efbce865567f60ebeb3787d401e93133b3d7ad',
 'scripts/project/FitReceipt.py': 'adcf528bec5de06e9896e6a6a740dde7a94fc7b360fbb65a0f7735bb966644c4',
 'Research/ProjectSession/AppleArchive.swift': '3a1328d530a5c8fca1a4996ce71015d923c211e8d1f9b0e15f761d6459a83102',
 'Research/ProjectSession/ArchiveIO.h': '751f875bc607ba23221de700d4387be20a7923124583df35579d24be12aacb95',
 'Research/ProjectSession/ArchiveIO.cpp': '3b44baac5f5f6fed65c189dba7c1f60353a217d3ff5596e0dda39ce3a8a9ebb7',
 'Research/ProjectSession/Probe.swift': 'f76ef3eef525a24885425c4ca9abc849f2855bd2cd35f0205bf4b767106754c7',
 'Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift': 'f810e6f2833637d709f56d7b0f40da5f714dd7e9b594615351f9e734c481c687'}
STAGE = dict(schema=1,parent=g["REV"],base=g["BASE"],source=g["SOURCE"],
             generator=s["GENERATOR"],changed=CHANGES)
BUILD = dict(schema=1,binary="1"*64,release_rechecked=True,stage_sha256=digest(encode(STAGE)),
             **{k:{name:digest(name.encode()) for name in g["R"][k.upper()]} for k in ("objects","release")})


class Digits:
    """Exercise the visible score only. Full-ID checks still include all 64 IDs."""
    def decode(self,seq,**_):
        return "".join(str(v-15) if 15<=v<=24 else (" " if v==220 else "?") for v in seq)


cases = parse(s["bounded"](s["work"]["FROZEN"],s["verify"]["MANIFEST_PIN"]))["cases"]
ctx = Digits(),{(v["size"],v["name"]):v for v in cases}
refs = {n:s["controls"](n,ctx) for n in s["V9"]}


def trial(n,i,start):
    j = s["ARCHIVED"][i]
    row = dict(refs[n][j],run=s["label"](n,i)+"-0")
    if i in (3,5):
        row.update(s["layout"](n,i),fit_s=.0002)
    base = s["ROOT"]/f"docs/prefill/project-cycle/evidence/v9-{n}/{n}-restart"
    t = parse((base/f"{n}-restart-{j:02}.trace.json").read_bytes())
    elapsed,wall = round(t["elapsed_s"]*1e9),round(t["wall_s"]*1e9)
    t.update(binary_sha256=BUILD["binary"],wall_s=wall/1e9,elapsed_s=elapsed/1e9)
    a = (i+1)*100*10**9
    return dict(row=row,trace=t,loads=[dict(cpu_idle_pct=[25,35],gpu_busy_pct=15)],start=start,
                archive_bytes=0 if not i else s["layout"](n,1)["archive_write_bytes"],
                started_ns=a,ended_ns=a+wall,elapsed_ns=elapsed,free_bytes=20<<30,exit_poll=False)


def register(folder,n,short=None):
    p = s["plan"](n,STAGE,BUILD,short,ctx)
    folder.mkdir(mode=0o700)
    put(folder/"plan.json",p)
    return digest(encode(p))


def make(folder,n,short=None):
    pin = previous = register(folder,n,short)
    put(folder/"started",dict(pin=pin))
    for i in range(6):
        link = s["marker"](pin,i,previous)
        rec = trial(n,i,link)
        put(folder/f"{i:02}.started",link)
        put(folder/f"{i:02}.json",rec)
        previous = digest(encode(rec))
    put(folder/"terminal.json",dict(pin=pin,reason="",previous=previous,verified=6,cleaned=True))
    return pin,s["inspect_records"](folder,pin,short,ctx)[2]


class RestoreFit(unittest.TestCase):
    def test_public_v9_and_short_dependency(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            small,large = Path(tmp)/"s",Path(tmp)/"l"
            pin,v = make(small,8192)
            short = small,pin,v["evidence"]
            with self.assertRaises(ValueError):
                s["plan"](32704,STAGE,BUILD,None,ctx)
            with self.assertRaises(ValueError):
                s["plan"](32704,STAGE,BUILD,(small,pin,"0"*64),ctx)
            _,w = make(large,32704,short)
            for r,delta,read,full in ((v,90,180,180),(w,630,540,900)):
                self.assertTrue(r["complete"])
                self.assertFalse(r["timing_eligible"])
                self.assertEqual(r["verified_predictions"],384)
                a,b = (r["comparisons"][k] for k in ("edit_at","baseline"))
                self.assertEqual([a["allocated_bytes_saved"],b["allocated_bytes_saved"]],[delta<<20,0])
                self.assertEqual([a["extra_read_bytes"],b["extra_read_bytes"]],[read,full])
            with patch.dict(s["seal"].__globals__,context=lambda t:ctx):
                out = Path(tmp)/"export"
                self.assertEqual(v,s["seal"](small,pin,out,None))
                self.assertEqual(v,s["replay"](out,pin,v["evidence"],None))
                with self.assertRaises(ValueError):
                    s["replay"](out,pin,"0"*64,None)
            (small/"05.json").unlink()
            with self.assertRaises((ValueError,OSError)):
                s["inspect_records"](large,w["pin"],short,ctx)

    def test_ledger_parity_scan_safety_and_private_fields(self):
        n = 8192
        p = s["plan"](n,STAGE,BUILD,None,ctx)
        original = trial(n,3,{})
        for target,k,value in [
                ("row","allocated_bytes",refs[n][3]["allocated_bytes"]),
                ("row","shared_bytes",0),("row","private_bytes",0),("row","processed",0),
                ("row","archive_read_bytes",refs[n][3]["archive_read_bytes"]),
                ("row","restored_tokens",6144),("row","fit_rows",4095),("row","fit_read_bytes",120),
                ("row","fit_s",10),("row","peak_mlx_bytes",12<<30),("row","sequence",False),
                ("row","prompt_sha256",refs[n][-1]["prompt_sha256"]),
                ("row","cache_sha256",refs[n][-1]["cache_sha256"]),
                ("row","ids",original["row"]["ids"][:-1]+[0]),("row","route","fallback"),
                ("row","extra","not in schema"),("row","spawn_visible_s",.1),
                ("trace","power_end","Battery Power"),("trace","swapouts",1),
                ("trace","sampled_peak_bytes",1),("trace","missed",[.8]),
                ("trace","binary_sha256","0"*64),(None,"free_bytes",10<<30),
                (None,"exit_poll",True),(None,"archive_bytes",0),(None,"started_ns",5),
                (None,"loads",[dict(cpu_idle_pct=[99,99],gpu_busy_pct=16)])]:
            with self.subTest(key=k), self.assertRaises((KeyError,ValueError)):
                rec = deepcopy(original)
                (rec[target] if target else rec)[k] = value
                s["verify_record"](p,3,rec,{},ctx,refs[n],10)
        for i in (2,4,5):
            rec = trial(n,i,{})
            rec["row"]["fit_rows"] = 4096
            with self.assertRaises(ValueError):
                s["verify_record"](p,i,rec,{},ctx,refs[n],0)

    def test_busy_wait_and_environment(self):
        loads = [dict(cpu_idle_pct=[2,12],gpu_busy_pct=v) for v in (25,16,15)]
        s["idle"](loads,2)
        for a in ([],loads[:-1],loads[::-1],loads*2):
            with self.assertRaises(ValueError):
                s["idle"](a,2)
        for i in range(6):
            with patch.dict(s["os"].environ,{"PRIVATE":"x","OS_PROJECT_RESTORE_FIT":"1"}):
                env = s["launch_env"](HERE,HERE,i)
            self.assertNotIn("PRIVATE",env)
            self.assertEqual("OS_PROJECT_RESTORE_FIT" in env,i in (3,5))
            self.assertEqual("OS_RESEARCH_ARCHIVE" in env,i!=0)

    def test_broken_receipts(self):
        for x in (dict(BUILD,objects={}),dict(BUILD,release_rechecked=False),
                  dict(BUILD,stage_sha256="0"*64)):
            with self.assertRaises(ValueError):
                s["plan"](8192,STAGE,x,None,ctx)
        with TemporaryDirectory(dir=HERE) as tmp:
            folder = Path(tmp)/"data"
            pin,_ = make(folder,8192)
            for name in ("03.started","03.json","terminal.json","started"):
                f = folder/name
                raw = f.read_bytes()
                f.unlink()
                with self.assertRaises((OSError,ValueError)):
                    s["inspect_records"](folder,pin,None,ctx)
                f.write_bytes(raw)
            (folder/"06.started").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                s["inspect_records"](folder,pin,None,ctx)

    def test_in_memory_child_clock_and_one_way_pipe(self):
        import io
        n,i = 8192,3
        p = s["plan"](n,STAGE,BUILD,None,ctx)
        rec = trial(n,i,{})
        native = dict(rec["row"])
        start = 10**11
        native["entry_ns"] = start+round(native.pop("entry_from_spawn_s")*1e9)
        native["clock_ns"] = start+round(native.pop("request_from_spawn_s")*1e9)
        native.pop("spawn_visible_s")
        samples = list(rec["trace"]["samples"])
        key = bytearray(b"synthetic")
        emitted = []
        class Pipe(io.BytesIO):
            def close(self):
                if not self.closed:
                    emitted.append(self.getvalue())
                super().close()
        class Fake:
            def __init__(self,command,**kwargs):
                self.pid,self.returncode,self.stdin = 1,None,Pipe()
                self.out = kwargs["stdout"]
            def __enter__(self):
                return self
            def __exit__(self,*_):
                pass
            def poll(self):
                return self.returncode
            def wait(self,timeout):
                if samples:
                    raise s["subprocess"].TimeoutExpired("fake",timeout)
                self.out.write(encode(native))
                self.out.flush()
                self.returncode = 0
        wall = iter([rec["started_ns"],rec["ended_ns"]])
        mono = iter([start]*(len(samples)+1)+[start+rec["elapsed_ns"]])
        fakes = dict(subprocess=SimpleNamespace(**{**vars(s["subprocess"]),"Popen":Fake}),
                     time=SimpleNamespace(time_ns=lambda:next(wall),monotonic_ns=lambda:next(mono)),
                     driver=dict(power=lambda:"AC Power",system_swaps=lambda:5,observe=lambda *_:samples.pop(0)),
                     shutil=SimpleNamespace(disk_usage=lambda _:SimpleNamespace(free=20<<30)),
                     before=lambda:rec["loads"][0])
        args = SimpleNamespace(binary=HERE,fixtures=HERE,model=HERE,folder=HERE,guard=dict(gpu_busy_pct=[]))
        with TemporaryDirectory(dir=HERE) as tmp,patch.dict(s["capture"].__globals__,**fakes):
            result = s["capture"](args,p,i,{},5,Path(tmp)/"fake",key)
            s["verify_record"](p,i,result,{},ctx,refs[n],0)
        self.assertEqual(emitted,[key])
        self.assertNotIn(bytes(key),encode(result))

    def test_first_error_stops_and_cleans_without_device(self):
        calls = []
        def fake(args,p,i,link,base,scratch,key):
            calls.append(i)
            if i==1:
                scratch.mkdir(mode=0o700)
                (scratch/"marker").write_bytes(b"synthetic")
            if i==3:
                raise ValueError("swap")
            return trial(8192,i,link)
        with TemporaryDirectory(dir=HERE) as tmp:
            folder = Path(tmp)/"data"
            args = SimpleNamespace(folder=folder,pin=register(folder,8192),short=None)
            fake_driver = dict(platform=lambda:s["api"]["HOST"],system_swaps=lambda:0,power=lambda:"AC Power")
            stub_temp = SimpleNamespace(TemporaryDirectory=lambda **kw:TemporaryDirectory(dir=tmp,**kw))
            with patch.dict(s["os"].environ,{k:"1" for k in s["GUARDS"]},clear=True), \
                 patch.dict(s["supervise"].__globals__,driver=fake_driver,tempfile=stub_temp,
                            safe_inputs=lambda *_:None,archive_stamp=lambda *_:1,capture=fake,
                            os=SimpleNamespace(**{**vars(s["os"]),"urandom":lambda n:b"x"*n})):
                result = s["supervise"](args,ctx)
                self.assertEqual(calls,[0,1,2,3])
                self.assertEqual(result["terminal"]["reason"],"swap")
                self.assertFalse(result["complete"])
                self.assertEqual(list(Path(tmp).iterdir()),[folder])
                with self.assertRaises(ValueError):
                    s["supervise"](args,ctx)
                with self.assertRaises(ValueError):
                    s["plan"](32704,STAGE,BUILD,(folder,args.pin,result["evidence"]),ctx)


if __name__=="__main__":
    unittest.main()
