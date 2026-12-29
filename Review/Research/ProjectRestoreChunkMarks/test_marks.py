"""Offline calibration of the receiver counter clocks, never device evidence."""
from copy import deepcopy
from pathlib import Path
import runpy
import sys
import unittest

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE / "stage.py"))
M = runpy.run_path(str(HERE / "review.py"))
PARENT = REFERENCE = None
for argument in ("--parent", "--reference"):
    if argument in sys.argv:
        k = sys.argv.index(argument)
        path = Path(sys.argv[k+1])
        del sys.argv[k:k+2]
        if argument == "--parent":
            PARENT = path
        else:
            REFERENCE = path
STAMP = "31ebf649be4571cb2f9612ed5d703417427943b94a70d82ccfc46a2f3a1b8c06"
MICRO = 1_000
MS = 1_000_000
OFF = 107*MS


def fixture():
    """Synthetic 09 for the supplemental check only, not the parent verifier."""
    calls, disk, roles, boundary = M["C"]["expected"](32704, 9)
    turns = []
    times = [(2350, 2400, 2650), (2000, 2850, 3100), (4010, 21010, 21600), (22400, 0, 22500)]
    for i, role in enumerate(roles):
        start, first, end = times[i]
        t = dict(role=role, start_ns=start*MS, end_ns=end*MS, slot=[2, 0, 1, 0][i],
                 prompt_sha256="a"*64, length=2048 if i == 0 else 32704,
                 status="served" if i < 3 else "deferred", ids=[], limit=256 if i == 0 else 64)
        if first:
            t.update(first_ns=first*MS, last_ns=(end-1)*MS, ids=[1]*t["limit"],
                     usage=dict(reused=0 if i == 0 else 16352))
        turns.append(t)
    row = dict(schema=1, run="32704-service-09", size=32704, action="fit-edited", turns=turns,
               entry_offset_ns=OFF, done_ns=23000*MS, fit=True, peak_mlx_bytes=2000,
               admissions=calls, disk=disk, boundary=boundary, snapshots=[{}])
    reference = dict(row=deepcopy(row))
    marks = []
    for k, (lo, hi) in enumerate(M["RANGES"]):
        for edge in (0, 1):
            marks.append([lo, hi, edge, (4100+2000*k+1800*edge)*MS, 600, 220<<20,
                          1000 if 2*k+edge < 15 else 2000])
    row["chunk_marks"] = dict(M["META"], marks=marks)
    phase_times = [100,200,300,600,1900,2300,2700,3500,4000,22000,22300,22600,24000,25000]
    phases = [dict(point=i, offset_ns=OFF+at*MS, active=500, cache=0, rss_high=100,
                   peak=1000 if i < 9 else 2000,
                   limit=4<<30 if i in (0, 13) else 192<<20) for i, at in enumerate(phase_times)]
    samples, sweeps = [], []
    for j, t in enumerate((1000, 6000, 17000, 18400, 19500, 21900)):
        def counters(amount):
            return dict(dirty_bytes=amount, resident_bytes=amount, wired_bytes=0, clean_bytes=0,
                        reclaimable_bytes=0, swapped_or_compressed_bytes=0)
        tick = OFF+t*MS
        samples.append(dict(seconds=tick/1e9, rows={"TOTAL":counters(3000 if j in (3,4) else 1500),
                                                    "mapped file":counters(0)}))
        sweeps.append([tick-2*MS, tick])
    return dict(elapsed_ns=26000*MS, row=row, sweep_ns=sweeps,
                phases=dict(marks=phases, malformed=False, peak_bytes=3000, poll_ns=sweeps[3][1]),
                trace=dict(samples=samples, sampled_peak_bytes=3000)), reference


class Review(unittest.TestCase):
    def test_offset_exact_and_both_ties(self):
        rec, ref = fixture()
        data = M["_analyze"](rec, ref)
        self.assertEqual(M["strip_marks"](rec["row"]), ref["row"])
        self.assertEqual(data["peak_ticks"], 2)
        self.assertEqual(data["peak_sweeps"], 2)
        self.assertTrue(data["same_chunk"])
        self.assertEqual(data["peak_chunk"], 7)
        self.assertEqual(data["chunks"][7]["start_ns"], OFF+18100*MS)
        self.assertEqual(data["chunks"][7]["hi"], 32703)
        self.assertIn("chunk_marks", rec["row"])
        self.assertIsNone(data["chunks"][0]["sampled_peak_bytes"])
        with self.assertRaises(ValueError):
            M["analyze"](rec, ref)  # public replay never accepts a synthetic parent

    def test_one_sweep_straddles_boundary(self):
        for start in (18100, 18099):
            rec, ref = fixture()
            rec["sweep_ns"][3][0] = OFF+start*MS
            result = M["_analyze"](rec, ref)
            self.assertEqual(result["peak_sweeps"], 1)
            self.assertIsNone(result["peak_chunk"])
            self.assertFalse(result["same_chunk"])

    def test_split_ties(self):
        rec, ref = fixture()
        rec["sweep_ns"][3] = [OFF+17700*MS, OFF+17710*MS]
        rec["phases"]["poll_ns"] = OFF+17710*MS
        rec["trace"]["samples"][3]["seconds"] = (OFF+17710*MS)/1e9
        out = M["_analyze"](rec, ref)
        self.assertEqual(out["peak_sweeps"], 2)
        self.assertIsNone(out["peak_chunk"])
        self.assertFalse(out["same_chunk"])

    def test_preexisting_or_inter_eval_high(self):
        rec, ref = fixture()
        rec["row"]["chunk_marks"]["marks"][-2][6] = 2000
        out = M["_analyze"](rec, ref)
        self.assertIsNone(out["mlx_first_peak_chunk"])
        self.assertFalse(out["same_chunk"])

    def test_sweep_inventory_clock_and_bounds(self):
        for action in ("missing", "inverted", "overlap", "late", "clock", "bool"):
            rec, ref = fixture()
            spans = rec["sweep_ns"]
            if action == "missing": spans.pop()
            if action == "inverted": spans[-1].reverse()
            if action == "overlap": spans[3][0] = spans[2][1]
            if action == "late": spans[-1][1] = rec["elapsed_ns"]+1
            if action == "clock": spans[-1][1] -= MICRO+1
            if action == "bool": spans[0][0] = True
            with self.subTest(action=action), self.assertRaises(ValueError):
                M["_analyze"](rec, ref)
        rec, ref = fixture()
        rec["sweep_ns"][-1][-1] -= MICRO
        self.assertTrue(M["_analyze"](rec, ref)["same_chunk"])

    def test_field_and_edge_guards(self):
        for action in ("drop", "flag", "role", "status", "budget", "bound", "bool", "edge",
                       "clock", "first", "active", "cache", "peak", "phase", "state"):
            rec, ref = fixture()
            r = rec["row"]
            marks = r["chunk_marks"]["marks"]
            if action == "drop": marks.pop()
            if action == "flag": r["fit"] = False
            if action == "role": r["turns"][2]["slot"] = 0
            if action == "status": r["turns"][3]["status"] = "served"
            if action == "budget": r["admissions"][3]["required_bytes"] -= 1
            if action == "bound": marks[-1][1] += 1
            if action == "bool": marks[0][2] = False
            if action == "edge": marks[3][2] = 0
            if action == "clock": marks[1][3] = marks[0][3]
            if action == "first": marks[-1][3] = r["turns"][2]["first_ns"]
            if action == "active": marks[0][4] = marks[0][6]+1
            if action == "cache": marks[0][5] = -1
            if action == "peak": marks[3][6] -= 1
            if action == "phase": marks[0][6] -= 1
            if action == "state": r["turns"][2]["ids"][2] += 1
            with self.subTest(action=action), self.assertRaises(ValueError):
                M["_analyze"](rec, ref)

    def test_build_pins(self):
        self.assertEqual(S["digest"](S["encode"](S["receipt"]())), STAMP)
        self.assertEqual(S["digest"](S["encode"](S["C"]["receipt"]())), S["CAP_STAGE"])
        fake = dict(schema=1, release_rechecked=True, stage_sha256=STAMP, binary="a"*64,
                    objects={k:S["digest"](k.encode()) for k in S["R"]["OBJECTS"]},
                    release={k:S["digest"](k.encode()) for k in S["R"]["RELEASE"]})
        S["validate_build"](fake)
        with self.assertRaises(ValueError):
            S["validate_build"](dict(fake, stage_sha256=S["CAP_STAGE"]))

    def test_in_memory_render(self):
        if not PARENT:
            self.skipTest("add --parent for the pinned in-memory render")
        old = S["F"]["inventory"](PARENT)
        parent = S["C"]["render"](old)
        files = S["render"](old)
        self.assertEqual(S["tree"](files), S["SOURCE"])
        self.assertEqual({f for f in files if files[f] != parent[f]}, {S["READER"], S["HOST"]})
        code = files[S["READER"]]
        for fragment in (b"eval(", b"asyncEval(", b"synchronize(", b"Memory.clearCache(",
                         b"withPreparedCache(", b"try checkpoint()", b"osc_generate_project("):
            self.assertEqual(code.count(fragment), parent[S["READER"]].count(fragment))
        self.assertIn(b"marks?.sample(range, after: false)\n                        eval(tail.layers)\n"
                      b"                        marks?.sample(range, after: true)", code)
        self.assertIn(b'markChunks == "1" && n == 32704 && index == 9 && fit && edit', files[S["HOST"]])
        with self.assertRaises(ValueError):
            S["overlay"](dict(parent, extra=b"unexpected"))

    def test_parent_record_only(self):
        if not REFERENCE:
            self.skipTest("add --reference for the exact sealed 09 calibration")
        raw = REFERENCE.read_bytes()
        self.assertEqual(S["digest"](raw), M["REFERENCE"])
        ref = M["CAP"]["parse"](raw)
        rec = deepcopy(ref)
        b = rec["row"]["turns"][2]
        phases = rec["phases"]["marks"]
        # Deliberately synthetic marks. This tests the adapter, not the location of a high.
        dt = (b["first_ns"]-b["start_ns"])//18
        marks = [[*bounds, edge, b["start_ns"] + (1+2*i+edge)*dt, 1, 0, phases[8]["peak"]]
                 for i, bounds in enumerate(M["RANGES"]) for edge in range(2)]
        rec["row"]["chunk_marks"] = dict(M["META"], marks=marks)
        ticks = [round(x["seconds"]*1e9) for x in rec["trace"]["samples"]]
        rec["sweep_ns"] = [[t-1, t] for t in ticks]
        result = M["analyze"](rec, ref)
        self.assertEqual(result["peak_ticks"], 2)
        self.assertIsNone(result["mlx_first_peak_chunk"])
        self.assertFalse(result["same_chunk"])


if __name__ == "__main__":
    unittest.main()
