"""Ephemeral CPU tests. Synthetic marks and savings never enter a physical registration."""
import ast
from copy import deepcopy
from pathlib import Path
import runpy
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
U = runpy.run_path(str(HERE/"study.py"))
M,G,parse,encode,digest = [U[n] for n in ("M","G","parse","encode","digest")]
RAW = M["parent"]()
REF = RAW["row"]
MIB = 1<<20
BUILD = dict(schema=1,binary="a"*64,stage=M["STAGE"],
             objects={k:digest(k.encode()) for k in G["OBJECTS"]})
PLAN = U["registration"](RAW,BUILD)
PIN = digest(encode(PLAN))
SOURCE = None


def panel():
    rows = []
    for i,arm in enumerate(M["ARMS"]):
        trial = arm=="clear"
        r = deepcopy(REF)
        r.update(index=i,pin=PIN)
        r["started_ns"] += (i+1)*90_000_000_000
        r["ended_ns"] += (i+1)*90_000_000_000
        events = r["events"]
        for e in events:
            e["run"] = M["COMMANDS"][i][1]
            # Distinct clocks. None of these synthetic times are measured.
            e["token_times_ns"][2] += 1000*(i+1)
        a,b,t = events
        def point(at,active,pool):
            return dict(begin_ns=at,end_ns=at+1000,active_bytes=active*MIB,cached_bytes=pool*MIB,
                        peak_bytes=a["peak_mlx_bytes"])
        z = b["begin_ns"]-a["clock_ns"]+1_000_000
        u = b["first_ns"]-a["clock_ns"]-50_000_000
        end = b["end_ns"]-a["clock_ns"]+b["final_audit_ns"]+10000
        a["receiver_drain"] = dict(schema=1,index=i,arm=arm,
            before=point(z,9000,1200),begin_ns=z+1100,end_ns=z+1200,
            after=point(z+1300,9000,688 if trial else 1200),
            evaluated=point(u,9120,1105 if trial else 1617),
            existing_begin_ns=u+1100,existing_end_ns=u+2000,cleared=point(u+2200,9120,0),
            final=point(end,9120,250),vm_ns=end+2000,
            resident_bytes=2400*MIB,peak_resident_bytes=(3800 if trial else 4400)*MIB,
            footprint_bytes=3450*MIB,peak_footprint_bytes=4700*MIB)
        trace = r["trace"]
        trace.update(binary_sha256=PLAN["binary_sha256"],command=PLAN["commands"][i].copy())
        trace["samples"][0]["seconds"] += (i+1)*.000001
        if trial:
            for sample in trace["samples"]:
                if 55.4<sample["seconds"]<59.0:
                    for k in ("resident_bytes","dirty_bytes"):
                        sample["rows"]["TOTAL"][k] -= M["SAVE"]
            trace["sampled_peak_bytes"] -= M["SAVE"]
        rows.append(r)
    return rows


def assess(rows):
    return M["analyze"](RAW,PLAN,PIN,rows)


def receipt(r):
    return r["events"][0]["receiver_drain"]


class Drain(unittest.TestCase):
    def test_parent(self):
        self.assertEqual(len(RAW["samples"]),42)
        self.assertEqual(M["LIMIT"]-REF["trace"]["sampled_peak_bytes"],5944848)
        self.assertEqual([e["active_tokens"] for e in REF["events"]],[32724,32731,1030])
        self.assertEqual([e["admission"]["required"] for e in REF["events"]][1],1755*MIB)
        self.assertEqual(set(RAW["refs"]),{(k,f) for k in M["NAMES"] for f in (False,True)})
        self.assertEqual([RAW["refs"][k,False][1]["exact"] for k in M["NAMES"]],[False,True,True])
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            d = Path(temp)
            (d/"index.json").write_bytes(encode({}))
            with self.assertRaises(ValueError):
                M["parent"](folder=d)

    def test_both_orders_and_exact_threshold(self):
        r = assess(panel())
        self.assertEqual([(p["base"],p["clear"]) for p in r["pairs"]],[(0,1),(3,2)])
        self.assertTrue(r["complete"] and r["mechanism_passed"])
        self.assertEqual([p["saved_bytes"]["process"] for p in r["pairs"]],[512*MIB]*2)
        self.assertEqual((r["emitted"],r["active_matches"],r["wrong_a"]),(224,12,4))
        self.assertFalse(r["quality_passed"] or r["release_qualified"])
        self.assertTrue(all(t["b_window"]["samples"]>=4 for t in r["runs"]))
        self.assertFalse(assess(panel()[:3])["mechanism_passed"])

    def test_no_credit(self):
        for i,edit in [
            (1,lambda r:receipt(r)["after"].update(cached_bytes=688*MIB+1)),
            (2,lambda r:receipt(r)["after"].update(active_bytes=9000*MIB+1)),
            (3,lambda r:receipt(r)["after"].update(cached_bytes=1200*MIB-1)),
            (2,lambda r:receipt(r).update(peak_footprint_bytes=4700*MIB+1)),
            (1,lambda r:receipt(r).update(peak_resident_bytes=4400*MIB+1)),
            (1,lambda r:receipt(r)["final"].update(peak_bytes=REF["events"][1]["peak_mlx_bytes"]+1)),
        ]:
            rows = panel()
            edit(rows[i])
            self.assertFalse(assess(rows)["mechanism_passed"])
        base,clear = assess(panel())["runs"][:2]
        for k in M["TIMES"]:
            v = base[k]*103//100
            self.assertTrue(M["pair"](base,dict(clear,**{k:v}))["passed"])
            self.assertFalse(M["pair"](base,dict(clear,**{k:v+1}))["passed"])
        for k in ("b_window","process"):
            trial = deepcopy(clear)
            trial[k]["peak_bytes"] += 1
            self.assertFalse(M["pair"](base,trial)["passed"])

    def test_reject(self):
        edits = [
            lambda r:r.update(pin="a"*64),
            lambda r:r["trace"].update(binary_sha256=RAW["plan"]["binary_sha256"]),
            lambda r:r["trace"]["command"].__setitem__(5,"decode-20"),
            lambda r:r["events"][0]["ids"].__setitem__(1,11),
            lambda r:r["events"][1].update(cache_sha256="a"*64),
            lambda r:r["events"][1]["admission"].update(reserve=0),
            lambda r:r["events"][2].update(arrival_ns=r["events"][2]["arrival_ns"]+1),
            lambda r:r["events"][0].update(visible_ns=r["events"][0]["last_ns"]),
            lambda r:r["events"][2].update(owner_denied=False),
            lambda r:r["events"][1].update(reused=30659),
            lambda r:r["events"][0].update(final={}),
            lambda r:r["events"][0]["token_times_ns"].__setitem__(8,r["events"][2]["begin_ns"]),
            lambda r:receipt(r).update(index=3),
            lambda r:receipt(r).update(arm="clear"),
            lambda r:receipt(r)["before"].update(begin_ns=8000),
            lambda r:receipt(r)["cleared"].update(end_ns=r["events"][1]["end_ns"]),
            lambda r:receipt(r)["final"].update(peak_bytes=1),
            lambda r:receipt(r)["before"].update(cached_bytes=True),
            lambda r:r.update(swap_after=r["swap_after"]+1),
            lambda r:r.update(ack_ns=1),
            lambda r:r["trace"].update(power_end="Battery Power"),
            lambda r:r["trace"].update(sampled_peak_bytes=1),
            lambda r:r["trace"]["missed"].append(1),
            lambda r:r["trace"]["samples"][0].update(seconds=REF["trace"]["samples"][0]["seconds"]),
            lambda r:r["events"][1].update(token_times_ns=REF["events"][1]["token_times_ns"]),
        ]
        for i,edit in enumerate(edits):
            with self.subTest(i=i):
                rows = panel()
                edit(rows[0])
                with self.assertRaises((ValueError,KeyError,TypeError)):
                    assess(rows)
        with self.assertRaises(ValueError):
            assess(panel()[::-1])

    def test_sampler_and_cap(self):
        for mode in ("gap","compression","cap"):
            rows = panel()
            tr = rows[0]["trace"]
            if mode=="gap":
                tr["samples"].pop(53)
                tr["attempted"] -= 1
            elif mode=="compression":
                x = tr["samples"][10]["rows"]["TOTAL"]
                x["swapped_or_compressed_bytes"] += 16384
                x["dirty_bytes"] += 16384
            else:
                x = tr["samples"][73]["rows"]["TOTAL"]
                for k in ("dirty_bytes","resident_bytes"):
                    x[k] += 5944848
                tr["sampled_peak_bytes"] = M["LIMIT"]
            with self.assertRaises(ValueError):
                assess(rows)

    def test_replay_and_registry(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            d = Path(temp)
            (d/"plan.json").write_bytes(encode(PLAN))
            for row in panel():
                (d/f"{row['index']:02}.json").write_bytes(encode(row))
            report,index = U["collect"](d,PIN,RAW)
            (d/"registry.json").write_bytes(encode(index))
            (d/"verified.json").write_bytes(encode(report))
            stamp = digest(encode(index))
            self.assertEqual(U["replay"](d,PIN,stamp),report)
            for key in ("verified.json","plan.json","00.json","registry.json","extra.json"):
                p = d/key
                old = p.read_bytes() if p.exists() else None
                p.write_bytes(encode({}))
                with self.assertRaises((KeyError,ValueError)):
                    U["replay"](d,PIN,stamp)
                if old is None:
                    p.unlink()
                else:
                    p.write_bytes(old)
            for pin,sha in [(PIN,"f"*64),("f"*64,stamp)]:
                with self.assertRaises(ValueError):
                    U["replay"](d,pin,sha)
            changed = deepcopy(PLAN)
            changed["arms"].reverse()
            changed["arms"][0] = "clear"
            (d/"plan.json").write_bytes(encode(changed))
            with self.assertRaises(ValueError):
                U["registered"](d,digest(encode(changed)),RAW)

    def test_reject_build(self):
        for obj in (dict(BUILD,stage="a"*64),dict(BUILD,binary=RAW["plan"]["binary_sha256"]),
                    dict(BUILD,objects={}),dict(BUILD,binary=True)):
            with self.assertRaises(ValueError):
                U["registration"](RAW,obj)
        with self.assertRaises(ValueError):
            G["reader"]("")

    def test_no_retry_or_export_after_interruption(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            root = Path(temp)
            (root/"plan.json").write_bytes(encode(PLAN))
            U["private_records"](root,0)
            (root/"00.started").write_bytes((PIN+"\n").encode())
            for count in (0,1):
                with self.assertRaises(ValueError):
                    U["private_records"](root,count)
            (root/"00.stderr").touch()
            row = encode(panel()[0])
            (root/"00.pending").write_bytes(row)
            with self.assertRaises(ValueError):
                U["private_records"](root,1)
            (root/"00.pending").rename(root/"00.json")
            U["private_records"](root,1)
            with self.assertRaises(FileExistsError):
                U["create"](root/"00.started",b"retry")
            with self.assertRaises((OSError,ValueError)):
                U["collect"](root,PIN,RAW)
            (root/"00.stderr").write_bytes(b"fault")
            with self.assertRaises(ValueError):
                U["private_records"](root,1)

    def test_clock_phase_and_duplicate(self):
        rows = panel()
        mark = receipt(rows[0])
        mark["evaluated"]["begin_ns"] = mark["after"]["end_ns"] + 1
        with self.assertRaises(ValueError):
            assess(rows)
        for field in ("clock","memory"):
            rows = panel()
            if field=="clock":
                rows[1]["events"][1]["token_times_ns"] = rows[0]["events"][1]["token_times_ns"]
            else:
                rows[1]["trace"]["samples"] = rows[2]["trace"]["samples"]
            with self.assertRaises(ValueError):
                assess(rows)

    def test_in_memory_sources(self):
        if SOURCE is None:
            self.skipTest("optional pinned sibling")
        files,manifest = G["compose"](SOURCE)
        self.assertEqual(digest(encode(manifest)),M["STAGE"])
        native = G["G"]
        original = native["inventory"](SOURCE)
        self.assertEqual({k for k in original if original[k]!=files[k]}, {native["READER"],native["CONTRACT"]})
        src = files[native["READER"]].decode()
        self.assertLess(src.index("try observer.prepare()"),src.index("let tail = try ProjectTail(project: mapping"))
        self.assertLess(src.index("try observer.existingBoundary(range)"),src.index("try boundary(range.upperBound)"))
        self.assertEqual(src.count("eval(tail.layers)"),original[native["READER"]].count(b"eval(tail.layers)"))
        host = files[native["CONTRACT"]].decode()
        self.assertEqual(host.count("if clear { Memory.clearCache() }"),1)
        self.assertEqual(host.count("Stream.gpu.synchronize()"),original[native["CONTRACT"]].count(b"Stream.gpu.synchronize()"))
        self.assertIn("inventory before",files["build.sh"].decode())
        self.assertIn("inventory after",files["build.sh"].decode())
        blocks = files["build.sh"].decode().split("<<'PY'\n")[1:]
        self.assertEqual(len(blocks),2)
        for block in blocks:
            ast.parse(block.split("\nPY\n",1)[0])


if __name__=="__main__":
    if "--combined" in sys.argv:
        i = sys.argv.index("--combined")
        SOURCE = Path(sys.argv[i+1]).resolve(strict=True)
        del sys.argv[i:i+2]
    unittest.main()
