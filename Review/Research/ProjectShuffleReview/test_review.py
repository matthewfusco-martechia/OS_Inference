"""CPU tests using the completed comparison and in-memory candidate observations."""
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE/"review.py"))
sha, raw, review = R["sha"], R["raw"], R["review"]


def synthetic(savings=(100,)*6):
    registration, _, _ = R["archive"]()
    schedule = R["schedule"]()
    binary = "b"*64
    build = dict(schema=1, shader=R["SHADER"], stage=R["STAGE"], inputs=R["INPUTS"], backend=R["BACKEND"],
                 exe="oscilla", binary=binary, objects={k+".o": sha(k.encode()) for k in
                    ("Checkpoint.mm", "Engine.cpp", "ProjectBudget.cpp", "ProjectPrefix.cpp", "MetalBackend.mm")})
    plan = dict(registration, schema=1, profile="shuffle-16k-01", driver=R["DRIVER"], stager=R["STAGER"],
                screen_pin=R["SCREEN"], screen_evidence=R["EVIDENCE"], engine=build,
                review=sha((HERE/"review.py").read_bytes()), binary=binary, timeout_s=1200,
                schedule=schedule, audit=True)
    pin = sha(raw(plan)+b"\n")
    rows = []
    def clock(ns):
        return dict(power="AC Power", swapouts_pages=20, monotonic_ns=ns, unix_ns=10**18+ns)
    for job in schedule:
        n, length = R["CASES"][job["case"]]
        first = {42: 1, 16384: 20, 32768: 49}[n]*10**9
        # Fast diagnostic sentinel timings are deliberately excluded from the paired decision.
        us = 40000-job["merge"]*savings[job["pair"]-1] if job["pair"] else 20000
        last = first + round(us * 1000 * (length-1))
        start, duration = (job["index"]+1)*60*10**9, last+10**9
        row = dict(plan["anchors"][job["case"]], **job, pin=pin, binary_sha256=binary, audit=True, exit=0,
                   engine="oscilla-cpp-metal", prefill="mlx", kv_bits=16, reused_tokens=0,
                   ttft_s=first/1e9, first_text_s=(first+300)/1e9,
                   decode_tps=(length-1)/(last/1e9-first/1e9), first_ns=first, visible_ns=first+300,
                   last_ns=last, phys_footprint_peak_bytes=4<<30, peak_rss_bytes=1<<30, resident_bytes=1<<28,
                   before=dict(cpu_idle_pct=[97, 99], gpu_busy_pct=10),
                   start=clock(start), end=clock(start+duration), spawn_ns=start+20, elapsed_ns=last+130,
                   wall_s=duration/1e9, checks=[clock(t) for t in range(start+8*10**9,start+duration,8*10**9)],
                   route=R["route"](n, length, job["merge"]))
        del row["limit"]
        row["ids"] = list(row["ids"])
        rows.append(row)
    return plan, rows


class Test(unittest.TestCase):
    def test_collector_contract(self):
        path = HERE.parent/"ProjectShuffleRun/probe.py"
        R["pinned"](path, R["DRIVER"])
        probe = runpy.run_path(str(path))
        plan, rows = synthetic()
        self.assertEqual(probe["plan"](plan["engine"]), plan)
        start, end = dict(rows[0]["start"]), dict(rows[-1]["end"])
        for key in ("unix_ns", "monotonic_ns"):
            start[key] -= 1000
            end[key] += 1000
        sealed, _ = probe["seal"](plan, rows[0]["pin"], b"".join(map(probe["encode"], rows)), start, end)
        self.assertEqual(review(plan, sealed), review(plan, rows))

    def test_schedule(self):
        jobs = R["schedule"]()
        self.assertEqual([r["case"] for r in jobs[:3]], ["context_16k", "coding_prompt", "context_32k"])
        self.assertEqual([r["merge"] for r in jobs], [1, 1, 1]+[0, 1, 1, 0]*3)
        self.assertEqual([r["pair"] for r in jobs], [0]*3+[1,1,2,2,3,3,4,4,5,5,6,6])

    def test_screen_only(self):
        result = review(*synthetic())
        self.assertTrue(result["advance_to_new_comparison"])
        self.assertFalse(result["release_qualified"])
        self.assertEqual(result["matched_ids"], 1346)
        self.assertEqual(result["after_first_stop_ids"], 826)
        self.assertEqual(result["dispatches"], 7*2520)
        self.assertAlmostEqual(float(result["historical"]["floor_gap_us_per_id"]), 75.53988708885925)
        self.assertEqual(result["historical"]["old_failures"], ["context_16k speed", "follow-up latency"])
        self.assertEqual(result["mean_saved_us"], 100)
        self.assertEqual(result["by_first"]["reference"]["pairs"], 3)

    def test_hold(self):
        for savings in ((75,)*6, (74,74,74,74,80,400), (90,90,90,90,90,1), (180, -1)*3, (0,300)*3):
            with self.subTest(savings=savings):
                self.assertFalse(review(*synthetic(savings))["advance_to_new_comparison"])

    def test_order_effect(self):
        report = review(*synthetic((120,90)*3))
        self.assertEqual(report["by_first"]["reference"]["mean_saved_us"], 120)
        self.assertEqual(report["by_first"]["shuffle"]["mean_saved_us"], 90)
        self.assertEqual(report["omit_one_mean_saved_us"], [102,108]*3)

    def test_changed_post_stop_id(self):
        plan, rows = synthetic()
        rows[-1]["ids"][-1] = 18
        with self.assertRaisesRegex(ValueError, "after stop"):
            review(plan, rows)

    def test_invalid_evidence(self):
        for mutate in (lambda r: r.pop(), lambda r: r.reverse(),
                       lambda r: r[0]["route"].update(first=16384),
                       lambda r: r[1]["route"].update(eligible=1),
                       lambda r: r[2]["route"].update(shuffled=2520),
                       lambda r: r[3]["route"].update(shuffled=2520),
                       lambda r: r[-1]["route"].update(fallback=1),
                       lambda r: r[-2].update(merge=0),
                       lambda r: r[4].update(last_ns=10),
                       lambda r: r[5].update(decode_tps=float("inf")),
                       lambda r: r[6].update(first_text_s=0),
                       lambda r: r[7].update(binary_sha256="c"*64),
                       lambda r: r[8].update(prompt_sha256="0"*64),
                       lambda r: r[9].update(phys_footprint_peak_bytes=0),
                       lambda r: r[1].update(ids=r[1]["ids"][:-1]),
                       lambda r: r[2].update(checks=[]),
                       lambda r: r[3].update(before={"cpu_idle_pct": [0, 0], "gpu_busy_pct": 101}),
                       lambda r: r[10]["checks"][0].update(power="Battery Power"),
                       lambda r: r[11]["end"].update(swapouts_pages=21),
                       lambda r: r[12].update(start=r[11]["start"]),
                       lambda r: r[13].update(ids=r[1]["ids"]),
                       lambda r: r[14].update(kv_bits=4)):
            plan, rows = synthetic()
            mutate(rows)
            with self.assertRaises(ValueError):
                review(plan, rows)

    def test_wrong_prior(self):
        plan, rows = synthetic()
        plan["anchors"]["context_16k"]["ids"][-1] = 0
        with self.assertRaisesRegex(ValueError, "anchors"):
            review(plan, rows)


if __name__ == "__main__":
    unittest.main()
