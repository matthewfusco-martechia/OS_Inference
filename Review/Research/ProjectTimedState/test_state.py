"""CPU-only replay and overlay checks. No private data or compiler is required."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
T=runpy.run_path(str(HERE/"study.py"))
S=T["S"]
BUILD=dict(schema=1,stage=S["STAGE_PIN"],sources=S["SOURCE_PIN"],inputs=S["A"]["INPUTS"],
           binaries={"ref":"a"*64,"m5extended":"b"*64,"m5attnl":"c"*64})
PLAN=T["registration"](BUILD)
JOBS=PLAN["jobs"]
enc,digest,put,review,validate=(T[k] for k in ("enc","digest","put","review","validate"))
PIN=digest(enc(PLAN))
NS=10**9
GB=1<<30
PB=None


def sample(s):
    def group(value):
        return dict(dirty_bytes=value,swapped_or_compressed_bytes=0,clean_bytes=0,
                    reclaimable_bytes=0,resident_bytes=value,wired_bytes=GB)
    return dict(seconds=s,rows={"TOTAL":group(10*GB),"mapped file":group(GB)})


def restamp(e,j):
    a=e["state"]
    h=(" ".join(j["marker"])+"\n").encode() if j["marker"] else b""
    raw=h+T["SIG"]+enc(a)
    e["side_order"]=sorted(a)
    e["stderr_sha256"]=digest(raw)
    return raw


def event(i,previous=PIN):
    j=JOBS[i]
    r=T["ENTRIES"][j["archive"]]["row"]
    n=j["n"]
    v=round((r["ttft_s"]+63/r["decode_tps"])*NS)
    s=dict(schema=1,n=n,route=j["route"],count=64,prompt_sha256=j["prompt"],tokens_sha256=j["predictions"],
           reused=0,key_group=64,value_group=64,pitch=j["pitch"],allocated_bytes=j["allocated"],
           prompt_bytes=n*46080,active_rows=n+63,active_bytes=(n+63)*46080,
           prompt_after_sha256=j["dictionary_anchor"] or digest(enc([n,0])),
           active_sha256=digest(enc([j["prompt"],n+63])),setup_ns=10,ready_ns=20,turn_ns=30,
           first_ns=round(r["ttft_s"]*NS),visible_ns=round(r["first_text_s"]*NS),
           last_ns=v,drained_ns=v+10,returned_ns=v+20,audit_start_ns=v+30,audit_end_ns=v+NS)
    t=dict(command=T["COMMAND"],binary_sha256=j["binary"],power_start="AC Power",
           power_end="AC Power",swapouts=0,samples=[sample(k) for k in range(1,80)],missed=[],
           attempted=79,exit_poll=False,previous=previous,elapsed_s=80.,wall_s=80.,
           spawn_ns=(10**9+i*100)*NS,sampled_peak_bytes=10*GB)
    e=dict(process=t,state=s,before=dict(gpu_busy_pct=15,cpu_idle_pct=[65,66]),
           resident=GB,footprint=GB,peak_rss=GB,allocated_bytes=j["allocated"],reused=0,
           postflight_ns=100,preflight_ns=100,**{k:r[k] for k in ("cache_bits","token_ids",
           "ttft_s","first_text_s","decode_tps","prompt_sha256","exact_answer","correct_positions")})
    restamp(e,j)
    return e


def records(root,count=8,edit=None):
    root.mkdir(mode=0o700)
    put(root/"plan.json",PLAN)
    prev=PIN
    for i in range(count):
        e=event(i,prev)
        if edit and i+1==count:
            edit(e)
            restamp(e,JOBS[i])
        mark=T["marker"](PIN,prev,i)
        put(root/f"{i:02}.started",mark)
        item=dict(marker=mark,event=e)
        put(root/f"{i:02}.json",item)
        prev=digest(enc(item))
    return prev


class Replay(unittest.TestCase):
    def test_order_and_scope(self):
        self.assertEqual([(j["n"],j["document"],j["route"]) for j in JOBS],
                        [(8192,"dictionary","ref"),(8192,"dictionary","m5extended"),
                         (8192,"logbook","m5extended"),(8192,"logbook","ref"),
                         (32704,"dictionary","m5attnl"),(32704,"dictionary","ref"),
                         (32704,"logbook","ref"),(32704,"logbook","m5attnl")])
        for j in JOBS:
            self.assertEqual(j["allocated"],j["pitch"]*46080)
            self.assertNotEqual(j["binary"],j["original_binary"])
        for bad in ("0"*64,"b"*64,JOBS[0]["original_binary"]):
            b=deepcopy(BUILD)
            b["binaries"]["ref"]=bad
            with self.assertRaises(ValueError):
                T["registration"](b)

    def test_complete_and_seal(self):
        with tempfile.TemporaryDirectory(dir=HERE) as d:
            root=Path(d)/"source"
            records(root)
            doc=T["seal"](root,PIN,Path(d)/"export")
            self.assertTrue(doc["complete"])
            self.assertFalse(doc["adaptive_authority"] or doc["timing_eligible"] or doc["release_qualified"])
            self.assertEqual([r["correct_positions"] for r in doc["rows"]],[8,8,7,7,0,0,4,4])
            self.assertEqual(sum(r["matched_ids"] for r in doc["rows"]),512)
            self.assertEqual(doc["rows"][0]["after_last_to_drain_ns"],10)
            self.assertEqual(doc["rows"][0]["audit_ns"],NS-30)
            with self.assertRaises(ValueError):
                review(root,"f"*64)
            put(root/"private",{})
            with self.assertRaises(ValueError):
                review(root,PIN)

    def test_semantic_failures_remain_replayable(self):
        def change_token(e):
            e["token_ids"]=e["token_ids"][:-1]+[555]
            e["state"]["tokens_sha256"]=T["long"]["compare"]["fingerprint"](e["token_ids"])
        for n,change,reason in (
                (1,lambda e:e["state"].update(prompt_after_sha256="f"*64),"dictionary_state"),
                (2,lambda e:e["state"].update(active_sha256="f"*64),"paired_active_sha256"),
                (4,lambda e:e["state"].update(prompt_after_sha256="f"*64),"paired_prompt_after_sha256"),
                (1,change_token,"predictions"),(5,lambda e:e.update(correct_positions=1),"quality")):
            with tempfile.TemporaryDirectory(dir=HERE) as d:
                root=Path(d)/"a"
                records(root,n,change)
                doc=T["seal"](root,PIN,Path(d)/"stopped")
                self.assertIn(reason,doc["failure"]["issues"])
                self.assertEqual(doc["verified"],n-1)
                self.assertFalse(doc["complete"])

    def test_integrity(self):
        j=JOBS[1]
        for k,v in (("n",32704),("route","ref"),("key_group",32),("pitch",8704),
                    ("active_rows",8256),("active_bytes",1),("reused",True),
                    ("tokens_sha256","2"*64),("first_ns",1000),("last_ns",1),
                    ("drained_ns",2),("returned_ns",3),("audit_end_ns",99*NS)):
            e=event(1)
            e["state"][k]=v
            restamp(e,j)
            with self.assertRaises(ValueError,msg=k):
                validate(e,j,PIN,0)
        e=event(1)
        raw=restamp(e,j)
        for b in (raw+b"x",raw+raw,raw.split(b"\n",1)[1],raw.replace(b"1092",b"1091",1)):
            with self.assertRaises(ValueError):
                T["side"](b,j)

    def test_physical_guards(self):
        for k,v in (("power_end","Battery Power"),("swapouts",1),("binary_sha256","1"*64),
                    ("previous","3"*64),("wall_s",90.),("attempted",78),("spawn_ns",0),
                    ("command",[]),("sampled_peak_bytes",12*GB)):
            e=event(0)
            e["process"][k]=v
            with self.assertRaises(ValueError):
                validate(e,JOBS[0],PIN,0)
        for k,v in (("peak_rss",12*GB),("footprint",12*GB),("decode_tps",2.),
                    ("before",dict(cpu_idle_pct=[65,66],gpu_busy_pct=16)),("reused",1)):
            e=event(0)
            e[k]=v
            with self.assertRaises(ValueError):
                validate(e,JOBS[0],PIN,0)
        e=event(0)
        del e["process"]["samples"][5]
        e["process"]["attempted"]-=1
        with self.assertRaises(ValueError):
            validate(e,JOBS[0],PIN,0)

    def test_burn_and_timeout(self):
        with tempfile.TemporaryDirectory(dir=HERE) as d:
            root=Path(d)/"run"
            prev=records(root,4)
            _,_,r=review(root,PIN,True)
            self.assertEqual(r["verified"],4)
            mark=T["marker"](PIN,prev,4)
            put(root/"04.started",mark)
            with self.assertRaises(ValueError):
                review(root,PIN,True)
            put(root/"04.json",dict(marker=mark,failure=dict(phase="timeout",exit_code=None,
                sample_count=20,peak_bytes=GB)))
            result=review(root,PIN)[2]
            self.assertEqual(result["failure"]["phase"],"timeout")
            a=SimpleNamespace(folder=root,pin=PIN,index=4)
            with patch("subprocess.Popen",side_effect=AssertionError("launched")):
                with self.assertRaises(ValueError):
                    T["launch"](a)

    def test_prompt_identity(self):
        j=JOBS[0]
        with patch.dict(T["long"],prompt=lambda *a,**k:([0]*8192,[])):
            with self.assertRaisesRegex(ValueError,"input"):
                T["stimulus"](None,j)


class Source(unittest.TestCase):
    def test_logic_of_active_layout(self):
        # CPU analogue of head-major slice order using reduced dimensions.
        pitch,n,after=5,2,3
        planes=[bytearray((i+16*h+3*r+k)%256
                          for h in range(8) for r in range(pitch) for k in range(64 if i%3==0 else 4))
                for i in range(240)]
        def stamp(rows):
            sha=sha256()
            for i,b in enumerate(planes):
                size=64 if i%3==0 else 4
                self.assertEqual(len(b),pitch*8*size)
                for h in range(8):
                    j=h*pitch*size
                    sha.update(b[j:j+rows*size])
            return sha.hexdigest()
        one,two=stamp(n),stamp(after)
        planes[-1][-1]^=1
        self.assertEqual((one,two),(stamp(n),stamp(after)))
        planes[-1][(7*pitch+after)*4-1]^=1
        self.assertEqual(one,stamp(n))
        self.assertNotEqual(two,stamp(after))
        planes[0][0]^=1
        self.assertNotEqual(one,stamp(n))
        self.assertEqual([x*46080 for x in (8255,32767)],[380390400,1509903360])

    def test_profile_allowlist(self):
        for name in S["NAMES"]:
            txt=S["profile"](name,T["PLAN"],T["ENTRIES"]).decode()
            self.assertIn('env["OS_TIMED_STATE"] == "1"',txt)
            for j in JOBS:
                self.assertEqual(j["prompt"] in txt,name=="ref" or j["n"]==(8192 if name=="m5extended" else 32704))
        with self.assertRaises(ValueError):
            S["reader"]("guard ok else { }")

    def test_private_sources_if_requested(self):
        if not PB:
            self.skipTest("optional source-only check")
        generated,_=S["sources"](PB)
        self.assertEqual(digest(enc(S["hashes"](generated))),S["SOURCE_PIN"])
        old=(PB/S["CMD"]).read_text()
        new=generated[S["CMD"]].decode()
        start="                let start = DispatchTime.now()"
        a=old[old.index(start):old.index("                let memory = ")]
        self.assertEqual(new[new.index(start):new.index("                let returned = ")],a)
        for route,name in S["NAMES"].items():
            old=(PB/("OscillaSessionKit" if route=="ref" else "source"+route)/"PromptReader.swift").read_text()
            new=generated["source"+name+"/PromptReader.swift"].decode()
            start="        reserve(prompt.count + limit, keep: reused)"
            self.assertEqual(old[old.index(start):old.index("        guard ok else")],
                             new[new.index(start):new.index("        let at = DispatchTime")])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--sources",type=Path)
    a,extra=p.parse_known_args()
    PB=a.sources.resolve() if a.sources else None
    unittest.main(argv=["test_state",*extra])
