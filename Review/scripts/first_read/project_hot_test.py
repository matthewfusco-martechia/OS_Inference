"""CPU-only checks. No Metal compiler, Apple host, model or private stage required."""
import copy
import json
from pathlib import Path
import runpy
import unittest


run = runpy.run_path(str(Path(__file__).with_name("project_hot_run.py")))
stage = run["stage"]
shapes = stage["settings"]()["shapes"]
digest = run["digest"]


def fixture():
    return [dict(name=s["name"],source=run["MSL"],device="Apple M5 Pro",ram_bytes=48<<30,
                 dyadic=run["dyadic"](s["n"],s["k"]),mixed=digest(s["name"].encode()),
                 checked_words=20*s["tiles"]*16*s["n"],
                 trials=[[m,100000-5000*m,110000] for m in stage["ORDER"]]) for s in shapes]


def replay(rows,**changes):
    raw = b"".join((json.dumps(r)+"\n").encode() for r in rows)
    times = dict(start_power="AC Power",end_power="AC Power",start_uptime_s=33,end_uptime_s=35,
                 start_unix=1000,end_unix=1002,trials_sha256=digest(raw))
    times.update(changes)
    return run["replay"](raw,times)


class Hot(unittest.TestCase):
    def test_coordinates(self):
        for n,transpose in ((32,True),(64,True),(128,False)):
            out,rhs = [],[]
            for lane in range(32):
                for i in range(8):
                    r = ((lane>>2)&4) + ((lane>>1)&3) + 8*(i>>2)
                    c = (((lane>>2)&2) | (lane&1))*4 + (i&3)
                    for p in range(n//16):
                        out.append(r*n+16*p+c)
                        for s in range(2):
                            row,k = (r,c) if transpose else (c,r)
                            rhs.append((16*p+row)*32+16*s+k)
            self.assertEqual(sorted(out),list(range(16*n)))
            self.assertEqual(sorted(rhs),list(range(32*n)))

    def test_generator(self):
        # Exercise placeholder substitution without copying a pinned dependency.
        fake = "    constexpr auto desc = 0;\n    auto ct_c = fake();\n    // Load A in"
        source = stage["metal"](fake).decode()
        self.assertEqual(source.count("kernel void "),6)
        self.assertEqual(source.count("for (uint t=0; t<steps32; ++t)"),6)
        self.assertEqual(source.count("HotFrag::mma("),7)
        self.assertEqual(source.count("gemm_op.run("),7)
        self.assertNotIn("@",source)
        for n in (32,64,128):
            decl,step,finish = stage["sections"](fake,n,True)
            self.assertNotIn("ct_c =",decl)
            for i in range(n//32):
                self.assertEqual(decl.count(f"auto ct_c{i} ="),1)
                self.assertEqual(decl.count(f"ct_c{i}[i] = 0.0f;"),1)
                self.assertEqual(step.count(f"gemm_op.run(ct_a, ct_b, ct_c{i});"),1)
                self.assertIn(f"accum[{2*i}][i] = ct_c{i}[i]",finish)
                self.assertIn(f"accum[{2*i+1}][i] = ct_c{i}[8+i]",finish)

    def test_manifest_and_order(self):
        x = stage["manifest"]({"cases.h":stage["case_file"](),"hot.metal":b"",
                               "host.mm":(stage["HERE"]/"project_hot.mm").read_bytes(),
                               "build.sh":stage["BUILD"].encode()})
        x["staged"]["hot.metal"] = run["MSL"]
        self.assertEqual(digest(stage["encode"](x)),run["MANIFEST"])
        order = stage["ORDER"]
        self.assertEqual(order,[0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0])
        self.assertEqual(len(shapes),6)
        for s in shapes:
            self.assertEqual(s["tiles"]%8,0)
            self.assertEqual(s["k"]%32,0)
            self.assertEqual(s["useful_ops_per_dispatch"],2*16*s["n"]*s["k"]*s["tiles"])

    def test_exact_and_work(self):
        self.assertEqual(run["dyadic"](32,128),
                         "be3ae125d72d7d726fa0d491d203d81a59ffe4e87cc442697bc4bc06195300b1")
        for n,count in ((8192,237826253783040),(32704,1269667216097280)):
            for sustained in (True,False):
                self.assertEqual(sum(run["useful_ops"](n,sustained).values()),count)
                proxy = {s["name"]:{m:{"useful_tops":31} for m in stage["METHODS"]} for s in shapes}
                estimate = run["sensitivity"](proxy,n,sustained)
                self.assertAlmostEqual(estimate["helper"]["weighted_tops"],31)
                self.assertFalse(estimate["persistent"]["reaches_bare_rate"])

    def test_report(self):
        data = replay(fixture())
        self.assertEqual(data["measurements"],96)
        self.assertEqual(data["checked_words"],20*sum(s["tiles"]*16*s["n"] for s in shapes))
        for row in data["by_shape"].values():
            self.assertTrue(row["local_signal"])
            self.assertAlmostEqual(row["median_time_saving"],0.05)
            self.assertAlmostEqual(row["median_pair_saving"],0.05)
            self.assertEqual(row["wins"],8)
        rows = fixture()
        for r in rows:
            for i in range(6):
                if r["trials"][i][0]==1:
                    r["trials"][i][1] = 101000
        for row in replay(rows)["by_shape"].values():
            self.assertFalse(row["local_signal"])

    def test_rejection(self):
        rows = fixture()
        def wrong_slot(data):
            data[0]["trials"][0][0] = 1
        def wrong_host(data):
            data[0]["trials"][0][2] = 500
        def wrong_type(data):
            data[0]["trials"][0][0] = False
        for change in (wrong_slot,wrong_host,wrong_type,lambda r:r.pop(),
                       lambda r:r[3]["trials"].pop(),lambda r:r.reverse(),
                       lambda r:r[0].update(dyadic="1"*64),lambda r:r[0].update(source="a"*64),
                       lambda r:r[1].update(mixed=r[0]["mixed"]),lambda r:r[2].update(checked_words=0)):
            changed = copy.deepcopy(rows)
            change(changed)
            with self.assertRaises(ValueError):
                replay(changed)
        for bad in (dict(end_power="Battery Power"),dict(end_unix=1003),dict(trials_sha256="b"*64),
                    dict(end_uptime_s=33.001,end_unix=1000.001)):
            with self.assertRaises(ValueError):
                replay(rows,**bad)


if __name__=="__main__":
    unittest.main()
