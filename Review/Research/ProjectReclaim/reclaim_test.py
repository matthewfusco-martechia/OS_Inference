"""CPU tests on synthetic allocator observations and frozen synthetic project rows."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
import shutil
from tempfile import TemporaryDirectory
import unittest

a = runpy.run_path(str(Path(__file__).with_name("reclaim.py")))
r = a["R"]
encode,pretty,digest = a["encode"],a["pretty"],a["digest"]
BINARY = "a"*64
LIMIT = 12<<30


def marker(mode,n,matched,size=1024<<20):
    active = 7<<30
    return dict(schema=1,mode=mode,prompt_count=n,authorized=a["CAPS"][n],matched=matched,
                window_ns=500000 if mode=="clear" else 0,
                before=dict(active=active,cache=size),
                after=dict(active=active,cache=0 if mode=="clear" else size),
                boundary_before=dict(active=active+100,cache=300),
                boundary_after=dict(active=active+100,cache=0))


def artificial_runs(plan):
    runs = {}
    for entry in plan["runs"][2:]:
        mode = entry["mode"]
        peak = LIMIT+100 if mode=="baseline" else LIMIT-200
        requests = []
        for i in range(11):
            allocator = None
            if i==8:
                raw = marker(mode,32704,14308)
                allocator = a["snapshot"](raw,dict(size=32704,reused=14308,ttft_s=1),mode)
            requests.append(dict(sequence=i,command=lib["ORDER"][i],state="complete",allocator=allocator,
                                 ttft_s=1,visible_s=2,wall_s=3,memory=dict(peak_bytes=peak)))
        proc = dict(requests=requests,sampled_peak_bytes=peak,elapsed_s=10)
        runs[entry["name"]] = dict(mode=mode,phase_memory=dict(missed_polls=0,sampled_peak_bytes=peak),
                                   processes=[proc])
    return runs


def temporary_campaign(root,source,phase,binary,increment=0,mode=None):
    """Adapt counters in an isolated test only. These temporary files never leave the test."""
    name = "8192-"+phase
    dest = root/name
    dest.mkdir(parents=True)
    plan = lib["parse"]((source/name/"plan.json").read_bytes())
    plan["binary_sha256"] = binary
    (dest/"plan.json").write_bytes(pretty(plan))
    shutil.copyfile(source/name/"results.jsonl",dest/"results.jsonl")
    for i,cmd in enumerate(plan["schedule"]):
        label = f"{name}-{i:02}"
        trace = lib["parse"]((source/name/(label+".trace.json")).read_bytes())
        trace["binary_sha256"] = binary
        if increment:
            trace["elapsed_s"] += increment
            trace["wall_s"] += increment
            trace["samples"][0]["seconds"] += increment
        (dest/(label+".trace.json")).write_bytes(pretty(trace))
        if mode:
            values = r["MATCHES"][8192] if phase=="ceiling" else (
                r["EDIT_MATCHES"][8192] if cmd[0]=="shared" else [])
            (dest/(label+".stderr")).write_bytes(b"".join(encode(marker(mode,8192,n)) for n in values))


def simulation(base):
    # A minimal portable checkout. Exercise the entire real loader, including
    # helper pins, active state comparison, footprint arithmetic and redaction.
    repo = base/"repo"
    for name in [f"scripts/project/{d}.py" for d in r["DEPS"]]+["docs/prefill/project-verification/manifest.json"]:
        dest = repo/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(args.repo/name,dest)
    evidence = Path("docs/prefill/project-cycle/evidence")
    original = repo/evidence/"ceiling-8192"
    if args.reference_8k:
        for kind in ("controls","edits"):
            temporary_campaign(original,args.repo/evidence/"v4-8192",kind,r["OLD_BINARY"])
        shutil.copytree(args.reference_8k/"8192-ceiling",original/"8192-ceiling",ignore=shutil.ignore_patterns("*.stderr"))
        old_pin = r["OLD"][8192]["plan.json"]
        report = lib["replay"](original,8192,old_pin,args.tokenizer)
        registry = dict(kind="ceiling",selection=["8192"],plan_sha256=old_pin,input_sha256=report["evidence_sha256"],
                        report_sha256=digest(pretty(report)),source_revision=r["LEGACY"],schema=1)
        (original/"verified.json").write_bytes(pretty(report))
        (original/"registry.json").write_bytes(pretty(registry))
    else:
        shutil.copytree(args.repo/evidence/"ceiling-8192",original)
    source = base/"synthetic"
    setup = r["register"](source,8192,BINARY,repo=repo)
    clocks = []
    for i,run in enumerate(setup["runs"]):
        name = run["name"]
        temporary_campaign(source/name if name.isdigit() else source,original,
                           "ceiling" if name.isdigit() else name,BINARY,increment=.001*i,mode=run["mode"])
        clocks.append(encode(dict(run,started_ns=(1+2*i)*10**12,ended_ns=(2+2*i)*10**12)))
    (source/"clocks.jsonl").write_bytes(b"".join(clocks))
    return source,repo,setup["pin"]


class Reclaim(unittest.TestCase):
    def test_physical_trigger_order(self):
        work = lib["work"]
        index = lib["classic"]["verify"]["fixture"](work["tokenizer"](args.tokenizer),work["FROZEN"])
        for n in (8192,32704):
            rows = list(lib["geometry"](index,n))
            self.assertEqual([i for i,row in enumerate(rows) if not row["admitted"]],
                             [] if n==8192 else [4,5])
            self.assertEqual([row["reused"] for row in rows if row["admitted"]
                              and 0<row["reused"]<a["CAPS"][n]],r["MATCHES"][n])
            self.assertEqual(rows[8]["op"],"dropchat/edit_before")

    def test_contract(self):
        with TemporaryDirectory() as temp:
            for n in (8192,32704):
                root = Path(temp)/str(n)
                setup = r["register"](root,n,BINARY,repo=args.repo)
                plan = a["load"](root,setup["pin"],lib)
                self.assertEqual(plan["needed_bytes"],587517025)
                self.assertEqual(setup["ceiling_pin"],lib["trial_pin"](BINARY,n))
                self.assertEqual([run["mode"] for run in plan["runs"][2:]],
                                 ["baseline","clear","clear","baseline"][:2 if n==8192 else 4])
                with self.assertRaises(ValueError):
                    r["register"](root,n,BINARY,repo=args.repo)
                (root/"registration.json").write_bytes(b"{}")
                with self.assertRaises(ValueError):
                    a["load"](root,setup["pin"],lib)

    def test_synchronized_measurement_registration(self):
        fence = runpy.run_path(str(Path(__file__).with_name("fence.py")))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for n in (8192,32704):
                old,raw = r["plan"](lib,n,BINARY)
                side = root/str(n)
                side.write_bytes(raw)
                dest = root/(str(n)+"-fenced")
                proof = fence["register"](dest,n,BINARY,side)
                new = fence["load"](dest,proof["pin"],lib)
                self.assertEqual(new["original_source"],old["source"])
                self.assertNotEqual(new["source"],old["source"])
                for key in ("qualification","mechanism","runs","pair_indices","phases","needed_bytes"):
                    self.assertEqual(new[key],old[key])
                with self.assertRaises(ValueError):
                    a["load"](dest,proof["pin"],lib)
                with self.assertRaises(FileExistsError):
                    fence["register"](dest,n,BINARY,side)
                oldraw = encode(old)
                (dest/"plan.json").write_bytes(oldraw)
                with self.assertRaises(ValueError):
                    fence["load"](dest,digest(oldraw),lib)
                new["measurement"] = "different conditions"
                (dest/"plan.json").write_bytes(encode(new))
                with self.assertRaises(ValueError):
                    fence["load"](dest,digest(encode(new)),lib)

    def test_snapshots(self):
        row = dict(size=32704,reused=14308,ttft_s=1)
        raw = marker("baseline",32704,14308)
        self.assertEqual(a["snapshot"](raw,row,"baseline")["released_bytes"],0)
        for bad in (dict(mode="clear"),dict(matched=16352),dict(authorized=14308),dict(window_ns=True),
                    dict(before=dict(active=0,cache=0)),dict(window_ns=-1),dict(hidden="unexpected")):
            with self.assertRaises(ValueError):
                a["snapshot"](dict(raw,**bad),row,"baseline")
        raw["after"]["active"] += 1
        self.assertFalse(a["snapshot"](raw,row,"baseline")["active_stable"])

    def test_paired_requirements(self):
        plan,_ = r["plan"](lib,32704,BINARY)
        runs = artificial_runs(plan)
        good = a["decision"](plan,runs)
        self.assertTrue(good["trial_qualified"])
        self.assertFalse(good["causality_established"])
        self.assertEqual(good["capacity_check"],"capacity_sufficient_only")
        for arm in ("01","02"):
            broken = deepcopy(runs)
            broken[arm]["phase_memory"]["sampled_peak_bytes"] = LIMIT
            self.assertFalse(a["decision"](plan,broken)["trial_qualified"])
            broken = deepcopy(runs)
            broken[arm]["phase_memory"]["missed_polls"] = 1
            self.assertFalse(a["decision"](plan,broken)["trial_qualified"])
            broken = deepcopy(runs)
            broken[arm]["processes"][0]["requests"][8]["memory"]["peak_bytes"] = LIMIT+100
            self.assertFalse(a["decision"](plan,broken)["trial_qualified"])
        runs["02"]["processes"][0]["requests"][8]["allocator"]["released_bytes"] = 100
        low = a["decision"](plan,runs)
        self.assertTrue(low["trial_qualified"])
        self.assertEqual(low["capacity_check"],"insufficient_pre_tail_pool_for_original_excess")

    def test_package(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source,repo,pin = simulation(root)
            out = root/"public"
            stamp = a["seal"](source,out,pin,args.tokenizer,repo)
            result = a["replay"](out,stamp,args.tokenizer,repo)
            self.assertEqual(result["runs"]["01"]["matched_ids"],704)
            self.assertFalse(result["trial_qualified"])
            self.assertFalse(list(out.rglob("*.stderr")))
            with self.assertRaises(ValueError):
                a["replay"](out,"a"*64,args.tokenizer,repo)
            (out/"verified.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                a["replay"](out,stamp,args.tokenizer,repo)
            d = source/"01/8192-ceiling"
            marker_file = d/"8192-ceiling-00.stderr"
            original = marker_file.read_bytes()
            for bad in (b"",original+original,original.replace(b'"clear"',b'"baseline"'),b"private text\n"):
                marker_file.write_bytes(bad)
                with self.assertRaises(ValueError):
                    a["seal"](source,root/"bad",pin,args.tokenizer,repo)
            marker_file.write_bytes(original)
            clocks = (source/"clocks.jsonl").read_bytes()
            (source/"clocks.jsonl").write_bytes(clocks.replace(b'"name":"00"',b'"name":"01"'))
            with self.assertRaises(ValueError):
                a["seal"](source,root/"bad",pin,args.tokenizer,repo)
            (source/"clocks.jsonl").write_bytes(clocks)
            data = d/"results.jsonl"
            rows = [lib["parse"](line) for line in data.read_bytes().splitlines()]
            rows[8]["after"]["0"] = "0"*64
            data.write_bytes(b"".join(map(encode,rows)))
            with self.assertRaises(ValueError):
                a["seal"](source,root/"bad",pin,args.tokenizer,repo)
            self.assertFalse((root/"bad").exists())


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=r["ROOT"])
    parser.add_argument("--tokenizer",type=Path,required=True)
    parser.add_argument("--reference-8k",type=Path,help="Original pinned 8K phase when a sealed reference is unavailable")
    args = parser.parse_args()
    lib = r["helpers"](args.repo)
    unittest.main(argv=[__file__])
