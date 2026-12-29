"""Pure replay fixtures. --sources additionally verifies the in-memory pinned Swift transform."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest

HERE = Path(__file__).resolve().parent
D = runpy.run_path(str(HERE/"study.py"))
S,P,T,put,digest,enc = (D[k] for k in ("S","P","T","put","digest","enc"))
fixture = P["load"](S["PARENT"]/"test_tight.py","024b85bc0d8d90a0d6560158c6ae0446a8e64686712fa310dbdeebcd6cd97f70")
stamp = fixture["fixtures"]["restamp"]
BUILD = dict(schema=1,stage=S["STAGE_PIN"],sources=S["SOURCE_PIN"],inputs=S["A"]["INPUTS"],
             binaries={"m5attnl":"4"*64})
PLAN = D["registration"](BUILD)
JOBS = PLAN["jobs"]
PIN = digest(enc(PLAN))
PB = None
MiB = 1<<20


def event(i, previous=PIN, saved=64*MiB):
    j = JOBS[i]
    e = fixture["event"](5 if j["document"]=="dictionary" else 6, previous)
    t = e["process"]
    if j["cadence"]==0:
        for s in t["samples"]:
            for col in ("resident_bytes","dirty_bytes"):
                s["rows"]["TOTAL"][col] += saved
    t.update(binary_sha256=j["binary"],spawn_ns=(10**9+i*100)*10**9,
             sampled_peak_bytes=max(T["classic"]["estimate"](x) for x in t["samples"]))
    pts = []
    for k,site in enumerate(D["schedule"](j["cadence"])):
        x = 100000*(k+1)
        pts.append(site+[x,x+33,x+155,30*MiB,1*MiB,31*MiB,34*MiB,35*MiB,11*MiB,15*MiB])
    e["state"].update(chunk_cadence=j["cadence"],chunk_points=pts,active_sha256=j["prior_active"],
                      prompt_after_sha256=j["prior_prompt"])
    stamp(e,j)
    return e


def records(folder,count=8,mutate=None):
    folder.mkdir(mode=0o700)
    put(folder/"plan.json",PLAN)
    prev = PIN
    for i in range(count):
        m = D["marker"](PIN,prev,i)
        put(folder/f"{i:02}.started",m)
        e = event(i,prev)
        if mutate:
            mutate(i,e)
            stamp(e,JOBS[i])
        record = dict(marker=m,event=e)
        put(folder/f"{i:02}.json",record)
        prev = digest(enc(record))
    return prev


def row(i):
    return D["validate"](event(i),JOBS[i],PIN,0)[0]


class Experiment(unittest.TestCase):
    def test_published_diagnosis(self):
        result = runpy.run_path(str(HERE/"diagnosis.py"))["inspect"]()
        self.assertEqual(result["physical_kv_bytes"],1440*MiB)
        self.assertEqual([r["late_minus_earlier_bytes"] for r in result["observed"]],
                         [229097472,229687296,229687296,229097472])
        self.assertTrue(all(r["same_windows_without_turn_offset"] for r in result["observed"]))
        c = result["nominal_bytes_per_layer"]
        self.assertEqual([x["query_rows"] for x in c],[2044]*15+[2043])
        self.assertEqual(c[-1]["dense_kv_bytes"],32703*4096)
        self.assertIsNone(result["allocation_bound_bytes"])

    def test_registration_and_complete(self):
        self.assertEqual([j["cadence"] for j in JOBS],[0,1,1,0,2,0,0,2])
        self.assertEqual([j["document"] for j in JOBS],["dictionary"]*2+["logbook"]*2+["dictionary"]*2+["logbook"]*2)
        self.assertTrue(all(j["pitch"]==32768 and j["allocated"]==1440*MiB for j in JOBS))
        self.assertEqual(len({j["binary"] for j in JOBS}),1)
        self.assertRaises(ValueError,D["registration"],dict(BUILD,stage="1"*64))
        self.assertRaises(ValueError,D["registration"],dict(BUILD,binaries={"m5attnl":JOBS[0]["original_binary"]}))
        with TemporaryDirectory(dir=HERE) as tmp:
            root, sealed = Path(tmp)/"control",Path(tmp)/"sealed"
            records(root)
            summary = D["seal"](root,PIN,sealed)
            self.assertEqual(D["review"](sealed,PIN)[2],summary)
            self.assertEqual(summary["verified"],8)
            self.assertEqual([x["waits"] for x in summary["rows"]],[0,9,9,0,161,0,0,161])
            self.assertEqual([x["control_index"] for x in summary["pairs"]],[0,3,5,6])
            self.assertEqual(sum(r["matched_ids"] for r in summary["rows"]),512)
            self.assertEqual([r["correct_positions"] for r in summary["rows"]],[0,0,4,4]*2)
            self.assertEqual(summary["first_passing_cadence"],1)
            self.assertIsNone(summary["allocation_bound_bytes"])
            self.assertFalse(summary["adaptive_authority"] or summary["release_qualified"] or summary["timing_eligible"])

    def test_replay_stops_on_late_or_matching_corruption(self):
        for key in ("prior_active","prior_prompt"):
            self.assertNotEqual(JOBS[0][key],JOBS[2][key])
        for k in ("active_sha256","prompt_after_sha256"):
            with TemporaryDirectory(dir=HERE) as tmp:
                root = Path(tmp)/"records"
                records(root,1,lambda i,e:e["state"].update({k:"9"*64}))
                report = D["review"](root,PIN)[2]
                self.assertIn("prior_"+k,report["failure"]["issues"])
                self.assertIsNone(report["first_passing_cadence"])
                with patch("subprocess.Popen",side_effect=AssertionError):
                    self.assertRaises(ValueError,D["launch"],SimpleNamespace(folder=root,pin=PIN,index=1))
        e = event(1)
        e["token_ids"] = list(e["token_ids"])
        e["token_ids"][-1] ^= 1
        e["state"]["tokens_sha256"] = T["long"]["compare"]["fingerprint"](e["token_ids"])
        e["correct_positions"] += 1
        stamp(e,JOBS[1])
        self.assertEqual(D["validate"](e,JOBS[1],PIN,0)[0]["issues"],["predictions","quality"])

    def test_partial_and_terminal(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)/"records"
            prev = records(root,4)
            self.assertRaises(ValueError,D["review"],root,PIN)
            self.assertIsNone(D["review"](root,PIN,True)[2]["first_passing_cadence"])
            m = D["marker"](PIN,prev,4)
            put(root/"04.started",m)
            self.assertRaises(ValueError,D["review"],root,PIN,True)
            put(root/"04.json",dict(marker=m,failure=dict(phase="peak",exit_code=None,
                                            sample_count=3,peak_bytes=T["LIMIT"])))
            d = D["review"](root,PIN)[2]
            self.assertFalse(d["complete"])
            self.assertIsNone(d["first_passing_cadence"])

    def test_thresholds(self):
        a,b = row(0), row(1)
        a["first_ns"] = 10**9
        b["first_ns"] = 1030000000
        self.assertEqual(D["compare"](a,b)["holds"],[])
        b["first_ns"] += 1
        b["sampled_peak_bytes"] += 1
        for key in D["HIGH"]:
            b[key] += 1
        self.assertEqual(set(D["compare"](a,b)["holds"]),set(D["HIGH"]+["ttft_tax","sampled_savings"]))
        with TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)/"records"
            def no_gain(i,e):
                if i==1:
                    e["peak_rss"] += 1
            records(root,mutate=no_gain)
            self.assertEqual(D["review"](root,PIN)[2]["first_passing_cadence"],2)
        self.assertRaises(ValueError,D["compare"],a,row(2))

    def test_boundary_and_wire(self):
        j = JOBS[4]
        e = event(4)
        raw = stamp(e,j)
        self.assertEqual(D["side"](raw,j),e["state"])
        self.assertRaises(ValueError,D["side"],raw+raw,j)
        pts = e["state"]["chunk_points"]
        self.assertEqual(pts[15][:3],[8,40,1])
        self.assertEqual(pts[17][:3],[9,2,1])
        self.assertEqual([p[:3] for p in pts[-4:]],[[16,38,1],[16,40,1],[16,41,0],[16,42,0]])
        for index,col,value in ((0,0,True),(1,1,0),(15,2,0),(16,2,1),(17,1,4),
                                (17,2,0),(17,4,0),(17,5,0),(-1,5,e["state"]["first_ns"]),
                                (5,8,1),(25,10,34*MiB),(99,12,12*MiB)):
            bad = deepcopy(e)
            bad["state"]["chunk_points"][index][col] = value
            stamp(bad,j)
            self.assertRaises(ValueError,D["validate"],bad,j,PIN,0)
        for key,val in (("chunk_points",pts[:-1]),("chunk_cadence",True),("chunk_cadence",0),
                        ("pitch",33792),("tight_request",0),("active_offset",32766),("aligned_planes",239)):
            bad = deepcopy(e)
            bad["state"][key] = val
            stamp(bad,j)
            self.assertRaises(ValueError,D["validate"],bad,j,PIN,0)
        pts[-1][12] = T["LIMIT"]
        stamp(e,j)
        self.assertIn("task_peak",D["validate"](e,j,PIN,0)[0]["issues"])

    def test_instrumented_control(self):
        for i in (0,1,4):
            seen = []
            def stop(tmp,cli,env,*args):
                seen.append((env["OS_TIMED_STATE"],env["OS_TIGHT_CACHE"],env["OS_CHUNK_DRAIN"]))
                raise InterruptedError()
            with TemporaryDirectory(dir=HERE) as tmp, patch.dict(T,measure=stop), \
                 patch.dict(T["lib"]["work"],tokenizer=lambda _:None), \
                 patch.dict(T["capture"].__globals__,stimulus=lambda t,j:[0]), \
                 patch.dict(T["A"],before_launch=lambda _:None,guard=lambda *a:None), \
                 patch("subprocess.Popen",side_effect=AssertionError):
                self.assertRaises(InterruptedError,D["capture"],Path(tmp),None,Path(tmp),JOBS[i],PIN,{},0)
            self.assertEqual(seen,[("1","1",str(JOBS[i]["cadence"]))])

    def test_source_differences(self):
        template = S["read"](HERE/"ChunkDrain.swift.in",S["TEMPLATE"]).decode()
        for term in ("tight, n == 32704","if wait { body() }","points.count == 186","task_info("):
            self.assertIn(term,template)
        self.assertRaises(ValueError,S["generate"],{})
        if PB is None:
            self.skipTest("optional --sources needs frozen Swift inputs")
        old = S["S"]["sources"](PB)
        new = S["generate"](old)
        self.assertEqual(digest(enc(S["hashes"](new))),S["SOURCE_PIN"])
        self.assertEqual(new[S["T"]["CMD"]],old[S["T"]["CMD"]])
        def files(key):
            return old["sourcetc32/"+key],new["sourcecd32/"+key]
        for k in old:
            if k.startswith("sourcetc32/") and k.split("/")[-1] not in ("M5Unified.swift","PromptReader.swift","TimedState.swift"):
                a,b = files(k.split("/")[-1])
                self.assertEqual(a,b)
        a,b = files("M5Unified.swift")
        self.assertEqual(a.split(b"let cache = layers[index]")[1].split(b"func prepare")[0],
                         b.split(b"let cache = layers[index]")[1].split(b"func prepare")[0])
        self.assertEqual(a.split(b"return rows")[1],b.split(b"return rows")[1])
        self.assertIn(b"eval([hidden] + states)",b)
        self.assertEqual(b.count(b"MLX.Stream.gpu.synchronize()"),2)
        self.assertEqual(b.count(b"asyncEval(cache)"),1)
        self.assertNotIn(b"clearCache",b)
        a,b = files("PromptReader.swift")
        self.assertEqual(a.split(b"let output = withPreparedCache")[1].split(b"eval(tensors)")[0],
                         b.split(b"let output = withPreparedCache")[1].split(b"eval(tensors)")[0])
        self.assertEqual(a.split(b"guard cache.allSatisfy")[-1],b.split(b"guard cache.allSatisfy")[-1])
        a,b = files("TimedState.swift")
        self.assertEqual(a.split(b"func hashes(")[1],b.split(b"func hashes(")[1])
        old["sourcetc32/M5Unified.swift"] += b"\n"
        self.assertRaises(ValueError,S["generate"],old)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--sources",type=Path)
    args,rest = parser.parse_known_args()
    PB = args.sources.resolve(strict=True) if args.sources else None
    unittest.main(argv=["test_chunk",*rest])
