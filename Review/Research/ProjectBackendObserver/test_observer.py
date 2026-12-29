"""Synthetic receipts and tiny CPU-only child fixtures. No real backend or hardware calls."""
from pathlib import Path
from types import SimpleNamespace
import runpy
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
O=runpy.run_path(str(HERE/"observer.py"))
R=O["R"]
W=R["W"]
S=R["SLOTS"]
P=R["registration"](dict(schema=1,stage=R["STAGE"],original="f"*64,llama="e"*64,
                          python="d"*64,dependencies="c"*64),"b"*64)
J=P["jobs"]
sha,encode=R["sha"],R["encode"]
PIN=sha(encode(P))
IDLE=[70,80,0]
ONE=10**9
COLS=[100,4,2,2,90,20,2,1,1,31]


def render(ids):
    if any(i in W["STOPS"] for i in ids):
        raise AssertionError("decoded a stop")
    return "".join(str(t-15) if 15<=t<=24 else " " if t==220 else "?" for t in ids)


def lines(j,ids,ns=100):
    cursor=j["n"]+len(ids)-int(j["arm"]=="llama") if j["arm"]!="original" else -1
    hello=f'R {j["arm"]} {j["policy"]} {j["n"]} {j["prompt"]}\n'.encode()
    stream=[f"I {i} {t} {ns+i}\n".encode() for i,t in enumerate(ids)]
    return hello,stream,f"D {len(ids)} {ns+len(ids)+1} {cursor}\n".encode()


def sample(j,mark,ids=None):
    if j["blocked"]:
        return R["blocked"](mark,j)
    s=S[j["index"]]
    ids=s["token_ids"] if ids is None else ids
    end=next((i for i,t in enumerate(ids) if t in W["STOPS"]),64)
    if j["policy"]=="natural":
        ids=ids[:end+1]
    hello,stream,d=lines(j,ids)
    events=[[t,100+i,ONE+1000+i*20,ONE+1001+i*20 if i<end else None] for i,t in enumerate(ids)]
    visible=next((e[3] for i,e in enumerate(events[:end]) if render(ids[:i+1]).strip()),None)
    row=dict(W["contract"](s,j["policy"]),status="ok",elapsed_ns=2*ONE,returncode=0,ready_ns=1000,
          go_ns=2000,events=events,visible_ns=visible,engine_drain_ns=101+len(ids),
          host_drain_ns=ONE+9000,cache_rows=int(d.split()[-1]),
          answer_sha256=W["seal_text"](render(ids[:end])),tokens_sha256=W["Q"]["fingerprint"](ids))
    return dict(ticket=mark,clock=row,wire_sha256=sha(hello+b"".join(stream)+d),
                monitor=dict(idle=IDLE,starts=[750_000_000,1_505_000_000],
                             samples=[[t,*COLS] for t in (755_000_000,1_510_000_000)],miss=None,
                             fault=None,post="ok",wall_ns=2*ONE,reaped=True,exit_seen_ns=2*ONE))


def archive(folder,limit=48,mutate=None):
    O["put"](folder/"plan.json",encode(P))
    prev=PIN
    for j in J[:limit]:
        i=j["sequence"]
        mark=R["ticket"](PIN,prev,j)
        item=sample(j,mark)
        O["put"](folder/f"{i:02}.started",encode(mark))
        if mutate:
            mutate(i,item)
        O["put"](folder/f"{i:02}.json",encode(item))
        prev=sha(encode(item))
    return prev


class Audit(unittest.TestCase):
    def test_archive_exclusion_is_cpu_only_and_single_use(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)
            archive(root,26)
            a=SimpleNamespace(root=root,profile=root,pin=PIN,mode="run",manifest_pin=P["manifest"],
                              manifest=root/"build.json",index=26)
            # Keep the manifest outside the strict receipt inventory.
            with tempfile.TemporaryDirectory(dir=HERE) as cfg:
                a.manifest=Path(cfg)/"build.json"
                O["put"](a.manifest,encode(P["build"]))
                with patch.dict(R,tokenizer=lambda _: (None,render)), patch.dict(
                        O["live"].__globals__,preflight=lambda: self.fail("host for excluded row"),
                        inventory=lambda _: self.fail("runtime files for excluded row")), patch("builtins.print"):
                    self.assertEqual(O["live"](a),0)
                    with self.assertRaises(ValueError):
                        O["live"](a)
            self.assertEqual(R["review"](root,PIN,render)[1]["rows"][26]["status"],"over_budget")

    def test_refuse_foreign_input_and_unregistered_command(self):
        class Dummy:
            def encode(self,text,add_special_tokens):
                return SimpleNamespace(ids=[1]*(32704 if len(text)>500 else 10))
        j=J[6]  # program, generated only from the registered seed
        self.assertEqual(j["task"],"program")
        with self.assertRaisesRegex(ValueError,"document"):
            O["prepared"](Dummy(),j)
        self.assertEqual(j["command"],["PY","-I","-B","MLX","PROFILE","IDS","64","2048"])
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)
            plan=R["registration"](P["build"],P["nonce"])
            plan["jobs"][6]["command"][-1]="512"
            raw=encode(plan)
            O["put"](root/"plan.json",raw)
            with self.assertRaises(ValueError):
                R["review"](root,sha(raw),render)

    def test_order_policy_and_budget(self):
        self.assertEqual([j["index"] for j in J if j["policy"]=="natural"],list(S))
        self.assertEqual([j["index"] for j in J if j["policy"]=="forced"],list(S))
        self.assertEqual([j["sequence"] for j in J if j["blocked"]],[26,27,30,35,38,39,42,47])
        self.assertEqual(J[2]["command"][-1],"2048")
        self.assertEqual(J[26]["command"][-1],"512")
        self.assertEqual(J[1]["command"][-1],"--no-warmup")
        with self.assertRaises(ValueError):
            R["check_build"](dict(P["build"],stage="0"*64))
        with self.assertRaises(ValueError):
            R["check_build"](dict(P["build"],original=R["INPUTS"]["ref/oscilla"]))
        with self.assertRaises(ValueError):
            R["result"](sample(J[2],{}),{},J[26],render)
        with self.assertRaises(ValueError):
            O["collect"]([],{},J[26],{},render,0,IDLE,threading.Event())

    def test_complete_replay_with_exclusions(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)
            archive(root)
            _,out=R["review"](root,PIN,render)
            self.assertTrue(out["complete"])
            self.assertEqual(out["observed"],48)
            self.assertEqual(out["groups"]["8192/natural/original"]["stopped_correct"],1)
            self.assertEqual(out["groups"]["32704/forced/llama"]["stopped_correct"],2)
            self.assertEqual(out["groups"]["32704/forced/mlx"]["excluded"],4)
            self.assertIsNone(out["groups"]["32704/forced/mlx"]["recorded_elapsed_ns"])
            self.assertEqual(sum(v=="agree" for v in out["prefix"].values()),20)
            self.assertFalse(out["eligible_for_claims"])
            O["put"](root/"seal.json",encode({k:out[k] for k in ("pin","evidence","observed","terminal")}))
            self.assertEqual(R["replay"](root,PIN,out["evidence"],render),out)
            with self.assertRaises(ValueError):
                R["replay"](root,PIN,"7"*64,render)
            with self.assertRaises(FileExistsError):
                O["put"](root/"00.started",b"invalid retry")
            (root/"28.json").write_bytes((root/"29.json").read_bytes())
            with self.assertRaises(ValueError):
                R["replay"](root,PIN,out["evidence"],render)

    def test_incomplete_and_timeout_denominators(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)
            prev=archive(root,24)
            mark=R["ticket"](PIN,prev,J[24])
            O["put"](root/"24.started",encode(mark))
            with self.assertRaises(ValueError):
                R["review"](root,PIN,render)
            _,failed=R["review"](root,PIN,render,allow_torn=True)
            self.assertEqual(failed["terminal"],24)
            self.assertEqual(failed["groups"]["32704/forced/original"]["failed"],1)
            item=sample(J[24],mark)
            item["clock"]=W["failed"](S[16],"forced","timeout",R["TIMEOUT"],-9,19)
            item["monitor"]["wall_ns"]=R["TIMEOUT"]
            O["put"](root/"24.json",encode(item))
            _,failed=R["review"](root,PIN,render)
            g=failed["groups"]["32704/forced/original"]
            self.assertEqual((g["attempted"],g["failed"],g["unrun"],g["scheduled"]),(1,1,3,4))
            self.assertEqual(g["recorded_elapsed_ns"],R["TIMEOUT"])
            self.assertIsNone(g["ttft_total_ns"])
            O["put"](root/"25.started",encode({}))
            with self.assertRaises(ValueError):
                R["review"](root,PIN,render)

    def test_replay_rejects_clock_and_payload_drift(self):
        j=J[0]
        for key in ("go_ns","host_drain_ns","visible_ns","prompt_sha256","policy","tokens_sha256",
                    "engine_ttft_ns","cache_rows","returncode","index","wire_sha256"):
            item=sample(j,{})
            if key=="wire_sha256":
                item[key]="7"*64
            else:
                item["clock"][key]=False
            with self.subTest(key=key), self.assertRaises((ValueError,TypeError)):
                R["result"](item,{},j,render)
        for i,k,value in [(0,1,2*ONE),(0,2,0),(0,3,None),(1,0,220),(2,2,5000),(63,3,100)]:
            item=sample(j,{})
            item["clock"]["events"][i][k]=value
            with self.subTest(i=i,k=k),self.assertRaises((ValueError,TypeError)):
                R["result"](item,{},j,render)

    def test_stopped_capped_wrong_and_drift(self):
        terminal=sample(J[12],{},[151645])
        t=R["result"](terminal,{},J[12],render)
        self.assertFalse(t["success"])
        self.assertIsNone(t["launch_to_visible_ns"])
        self.assertLess(t["launch_to_answer_ns"],t["elapsed_ns"])
        ids=S[0]["token_ids"][:55]+[220]*9
        cap=R["result"](sample(J[12],{},ids),{},J[12],render)
        self.assertTrue(cap["exact"])
        self.assertFalse(cap["success"])
        self.assertIsNone(cap["engine_stop_ns"])
        self.assertIsNone(cap["launch_to_correct_ns"])
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            def change(i,item):
                if i==12:
                    item.update(sample(J[i],item["ticket"],[15,151645]))
            archive(Path(tmp),13,change)
            _,report=R["review"](Path(tmp),PIN,render)
            self.assertEqual(report["prefix"]["0"],"drift")
            self.assertEqual(report["groups"]["8192/natural/original"]["wrong_stopped"],1)

    def test_footprint_and_postflight_guard(self):
        text="100 B 4 B 2 B 2 B 90 B 12 TOTAL\n20 B 2 B 1 B 1 B 31 B 10 mapped file"
        self.assertEqual(O["counters"](text),COLS)
        self.assertEqual(R["estimate"](COLS),111)
        with self.assertRaises(ValueError):
            R["estimate"]([2,3]+[0]*8)
        for fault in ("power","swap","identity","budget","sampler","coverage","reap"):
            item=sample(J[0],{})
            mon=item["monitor"]
            if fault=="budget":
                mon["samples"][-1][1]=12<<30
            elif fault=="coverage":
                mon["samples"].pop()
                mon["starts"].pop()
            elif fault=="reap":
                mon["reaped"]=False
            elif fault=="sampler":
                mon["starts"].append(2_260_000_000)
                mon["miss"]=2_261_000_000
            else:
                mon["post"]=fault
            result=R["result"](item,{},J[0],render)
            self.assertTrue(result["success"])  # The answer can still be correct.
            self.assertEqual(result["guard"],fault)
            self.assertFalse(result["credit"])

    def test_poll_dispatch_cadence_and_exit_boundary(self):
        j=J[0]
        item=sample(j,{})
        m=item["monitor"]
        # The old acceptance bug counted a reading almost a second after exit.
        m["samples"][0][0]=1_499_000_000
        m["starts"][1]=2_249_000_000
        m["samples"][1][0]=2_998_000_000
        bad=R["result"](item,{},j,render)
        self.assertEqual((bad["samples"],bad["late_samples"],bad["guard"]),(1,1,"coverage"))
        self.assertFalse(bad["credit"])
        for key,bad in (("starts",[1,2]),("starts",[R["POLL"],1_504_999_999]),
                        ("starts",[R["POLL"]]),("starts",[True,1_505_000_000]),
                        ("exit_seen_ns",2*ONE+1),("exit_seen_ns",None)):
            item=sample(j,{})
            item["monitor"][key]=bad
            with self.subTest(key=key,bad=bad),self.assertRaises(ValueError):
                R["result"](item,{},j,render)

    def test_late_poll_never_covers_a_gap(self):
        j=J[0]
        item=sample(j,{})
        m=item["monitor"]
        item["clock"]["elapsed_ns"]=m["wall_ns"]=m["exit_seen_ns"]=2_300_000_000
        m["starts"].append(2_260_000_000)
        m["samples"].append([2_400_000_000,200,*COLS[1:]])
        result=R["result"](item,{},j,render)
        self.assertTrue(result["execution_ok"])
        self.assertEqual((result["samples"],result["late_samples"],result["max_gap_ns"]),(2,1,790_000_000))
        self.assertEqual((result["live_peak_bytes"],result["peak_bytes"]),(111,211))
        m["samples"][-1][1]=12<<30
        self.assertEqual(R["result"](item,{},j,render)["guard"],"budget")
        m["samples"][-1][1]=200
        for changed in (dict(starts=m["starts"][:2]+[2_300_000_001]),
                        dict(exit_seen_ns=2_149_999_999)):
            bad=dict(item,monitor=dict(m,**changed))
            self.assertEqual(R["result"](bad,{},j,render)["guard"],"sampler")
        m["miss"]=m["samples"].pop()[0]
        self.assertTrue(R["result"](item,{},j,render)["execution_ok"])
        m["miss"]=2_550_000_001
        self.assertEqual(R["result"](item,{},j,render)["guard"],"sampler")
        m["miss"]=2_400_000_000
        m["exit_seen_ns"]=m["wall_ns"]=item["clock"]["elapsed_ns"]=3_100_000_000
        self.assertEqual(R["result"](item,{},j,render)["guard"],"coverage")

    def test_swapped_postflight_cannot_be_counted_or_retried(self):
        def fault(i,item):
            if i==0:
                item["monitor"]["post"]="swap"
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)
            archive(root,1,fault)
            _,out=R["review"](root,PIN,render)
            self.assertEqual((out["terminal"],out["rows"][0]["guard"]),(0,"swap"))
            g=out["groups"]["8192/forced/original"]
            self.assertEqual((g["failed"],g["stopped_correct"],g["recorded_elapsed_ns"]),(1,0,2*ONE))
            self.assertTrue(out["rows"][0]["success"])
            self.assertFalse(out["rows"][0]["credit"])
            O["put"](root/"01.started",encode({}))
            with self.assertRaises(ValueError):
                R["review"](root,PIN,render)

    def test_watch_records_dispatch_and_first_exit_not_later_wait(self):
        # Simulate the real watch loop including pre-poll health and the
        # sampler winning the reap race. No host utilities are called.
        now=[0]
        class Stop:
            def wait(self,delay):
                now[0]+=round(delay*ONE)
                return False
            def is_set(self):
                return False
            def set(self):
                pass
        def alive():
            return 0 if now[0]>=2*ONE else None
        def health(base):
            now[0]+=2_000_000
            return "ok"
        def read(*args):
            now[0]+=3_000_000
            return "100 B 4 B 2 B 2 B 90 B 12 TOTAL"
        trace=dict(starts=[],samples=[],fault=None)
        stop=Stop()
        group=O["Group"](SimpleNamespace(pid=0,poll=alive,wait=lambda timeout:0),stop,0)
        with patch.dict(O["watch"].__globals__,monotonic_ns=lambda:now[0],health=health,sysread=read):
            O["watch"](group,0,0,stop,trace)
            first_exit=group.exit_seen_ns
            now[0]+=10_000_000
            group.wait()
        self.assertIsNone(trace["fault"])
        self.assertEqual(trace["starts"],[752_000_000,1_507_000_000])
        self.assertEqual([s[0] for s in trace["samples"]],[755_000_000,1_510_000_000])
        self.assertEqual((first_exit,group.exit_seen_ns),(2_260_000_000,2_260_000_000))


# Inert direct child launched with the current Python. No imports from the model tree.
STUB=r"""
import os,socket,sys,time
s=socket.socket(fileno=int(os.environ["OS_BACKEND_EVENT_FD"]))
r,m,scenario=bytes.fromhex(sys.argv[1]),bytes.fromhex(sys.argv[2]),sys.argv[3]
s.sendall(r[:5])
s.sendall(r[5:])
if s.recv(1)!=b'G':
    sys.exit(6)
if scenario=="silent":
    time.sleep(5)
elif scenario=="hang":
    s.sendall(m)
    s.close()
    time.sleep(5)
else:
    s.sendall(m[:6])
    s.sendall(m[6:])
s.close()
sys.exit(7 if scenario=="exit" else 0)
"""


class Transport(unittest.TestCase):
    def collect(self,i,scenario="ok"):
        job=J[i]
        ids=[22,151645] if job["policy"]=="natural" else [22,151643]+[21]*62
        head,body,tail=lines(job,ids)
        payload=b"".join(body)+tail
        if scenario=="overflow":
            payload=b"x"*113
        elif scenario=="bad":
            head=head.replace(b"8192",b"8193")
        elif scenario=="trailing":
            payload+=b"private"
        elif scenario=="numeric":
            payload=payload.replace(b"I 0 ",b"I 00 ",1)
        cmd=[sys.executable,"-I","-B","-S","-c",STUB,head.hex(),payload.hex(),scenario]
        if scenario=="spawn":
            cmd=[str(HERE/"no-such-executable")]
        stop=threading.Event()
        def sampler(proc,start,base,finished,trace):
            if scenario in ("silent","hang") and not finished.wait(.20):
                if scenario=="silent":
                    trace["fault"]="budget"
                else:
                    stop.set()
        row=O["collect"](cmd,{},job,{},render,0,IDLE,stop,sampler=sampler)
        self.assertEqual(row["monitor"]["reaped"],scenario!="spawn")
        if scenario!="spawn":
            self.assertTrue(0<row["monitor"]["exit_seen_ns"]<=row["clock"]["elapsed_ns"])
        self.assertLess(row["clock"]["elapsed_ns"],3*ONE)
        return row

    def test_fragmented_and_batched_frames(self):
        for i in (0,13,14):
            receipt=self.collect(i)
            self.assertEqual(receipt["clock"]["status"],"ok")
            details=R["check_clock"](receipt["clock"],J[i],render,receipt["wire_sha256"])
            self.assertEqual(details["stop_index"],1)
            self.assertLessEqual(details["prepared_to_id_ns"],details["launch_to_id_ns"])
            self.assertEqual(details["ids"],64 if i==0 else 2)

    def test_early_exit_extra_bytes_spawn_failure_and_abort(self):
        for why,wanted in (("bad","wire"),("overflow","wire"),("trailing","wire"),("numeric","wire"),
                           ("exit","exit"),("silent","guard"),("hang","cancelled"),("spawn","spawn")):
            with self.subTest(why=why):
                row=self.collect(12,why)
                self.assertEqual(row["clock"]["status"],wanted)
                self.assertFalse(R["check_clock"](row["clock"],J[12],render,row["wire_sha256"])["success"])
                self.assertNotIn("private",str(row))


if __name__=="__main__":
    unittest.main()
