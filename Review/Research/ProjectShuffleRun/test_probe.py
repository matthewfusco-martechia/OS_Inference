"""Model-free fixtures with real archived output IDs, synthetic route, host and memory data."""
from copy import deepcopy
from pathlib import Path
import runpy
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE / "probe.py"))
encode, digest = P["encode"], P["digest"]


def clock(seconds):
    return dict(power="AC Power", unix_ns=10**18+seconds*10**9, monotonic_ns=seconds*10**9, swapouts_pages=91)


def fixture():
    stage = P["stager"]()
    engine = dict(stage["ENGINE"], binary="a"*64,
                  objects={name: digest(name.encode()) for name in stage["OBJECTS"]})
    plan = P["plan"](engine)
    pin = digest(encode(plan))
    prompts = P["fixture_ids"]()
    data = (P["ALIGNED"] / "data/processes.jsonl").read_bytes().splitlines()[1:-1]
    originals = [P["parse"](x) for x in data]
    results = []
    for job in plan["schedule"]:
        i = job["index"]
        stock = next(r["result"] for r in originals if r["case"] == job["case"] and r["arm"] == "oscilla")
        answer = {k: v for k, v in stock.items() if k not in ("token_ids", "peak_rss_bytes")}
        answer.update(ids=stock["token_ids"], resident_bytes=10**9)
        answer.update(P["offsets"](answer, len(answer["ids"])))
        t = 5 + i*65
        raw = P["MARKER"] + encode(P["route"](job))
        route = stage["marker"](raw, bool(job["merge"]), len(prompts[job["case"]]), len(answer["ids"]))
        results.append(dict(job, **answer, pin=pin, binary_sha256=plan["binary"], audit=True,
                            exit=0, route=route, before={}, start=clock(t), end=clock(t+60),
                            spawn_ns=t*10**9+1, elapsed_ns=59*10**9, wall_s=60.0,
                            checks=[clock(t+dt) for dt in range(8, 59, 8)], peak_rss_bytes=2*10**9))
    return plan, pin, results


class Probe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.pin, cls.rows = fixture()

    def seal(self, rows, end=1000):
        raw = b"".join(map(encode, rows))
        _, proof = P["seal"](self.plan, self.pin, raw, clock(1), clock(end))
        return raw, proof

    def test_round_trip(self):
        self.assertEqual(len(self.rows), 15)
        self.assertEqual([r["merge"] for r in self.rows], [1, 1, 1]+[0, 1, 1, 0]*3)
        self.assertEqual(sum(len(r["ids"]) for r in self.rows), 1346)
        raw, proof = self.seal(self.rows)
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            folder = Path(tmp)
            (folder/"plan.json").write_bytes(encode(self.plan))
            (folder/"rows.jsonl").write_bytes(raw)
            (folder/"seal.json").write_bytes(proof)
            self.assertEqual(P["replay"](folder, self.pin, digest(proof))["rows"], self.rows)
            for pin, stamp in [(self.pin, "a"*64), ("a"*64, digest(proof))]:
                with self.assertRaises(ValueError):
                    P["replay"](folder, pin, stamp)
            (folder/"rows.jsonl").write_bytes(raw.replace(b'"merge":1', b'"merge":0', 1))
            with self.assertRaises(ValueError):
                P["replay"](folder, self.pin, digest(proof))
            (folder/"incomplete.json").write_text("{}")
            with self.assertRaises(ValueError):
                P["replay"](folder, self.pin, digest(proof))

    def test_routes_and_custody(self):
        for i, key, bad in [(0, "route", {"shuffled": 2519}), (1, "route", {"eligible": 63}),
                           (2, "route", {"shuffled": 2520}), (3, "route", {"requested": True}),
                           (4, "route", {"fallback": 1}), (7, "merge", True), (8, "audit", 1),
                           (9, "binary_sha256", "c"*64), (10, "text_sha256", "5"*64),
                           (11, "reused_tokens", 5), (12, "kv_bits", 4), (13, "exit", 2)]:
            with self.subTest(index=i, key=key):
                rows = deepcopy(self.rows)
                if key == "route":
                    rows[i]["route"].update(bad)
                else:
                    rows[i][key] = bad
                with self.assertRaises(ValueError):
                    self.seal(rows)
        rows = deepcopy(self.rows)
        rows[-1]["ids"][-1] ^= 1  # after the first EOS
        rows[-1]["tokens_sha256"] = P["C"]["fingerprint"](rows[-1]["ids"])
        with self.assertRaises(ValueError):
            self.seal(rows)

    def test_timing_and_resources(self):
        for key, value in [("decode_tps", 2.5), ("first_ns", 0), ("visible_ns", 12), ("last_ns", 8),
                           ("elapsed_ns", 900), ("peak_rss_bytes", 0), ("resident_bytes", 0),
                           ("wall_s", 65.0), ("spawn_ns", 1), ("checks", []),
                           ("start", clock(4)), ("end", dict(clock(130), power="Battery Power")),
                           ("end", dict(clock(130), swapouts_pages=92))]:
            with self.subTest(key=key):
                rows = deepcopy(self.rows)
                rows[1][key] = value
                with self.assertRaises(ValueError):
                    self.seal(rows)
        for bad in (self.rows[:-1], self.rows[::-1], self.rows+self.rows[:1]):
            with self.assertRaises(ValueError):
                self.seal(bad)
        with self.assertRaises(ValueError):
            self.seal(self.rows, 1202)

    def test_raw_projection_and_marker(self):
        row = self.rows[0]
        line = P["MARKER"] + encode(row["route"])
        self.assertEqual(P["marker"](line), row["route"])
        for bad in (b"", line[:-1], line*2, line+b"noise", b'OS_SHUFFLE {"schema":1,"schema":1}\n'):
            with self.assertRaises(ValueError):
                P["marker"](bad)
        raw = {k: row[k] for k in P["COMMON"]}
        raw.update(prompt_ids=[1, 2], token_ids=row["ids"], text="example")
        saved = P["projection"](raw, [1, 2])
        self.assertEqual(saved["last_ns"], row["last_ns"])
        self.assertNotIn("text", saved)
        with self.assertRaises(ValueError):
            P["projection"](raw, [1])
        with self.assertRaises(ValueError):
            P["projection"](dict(raw, extra=True), [1, 2])

    def test_archived_callback_grid(self):
        data = (P["ALIGNED"] / "data/processes.jsonl").read_bytes().splitlines()[1:-1]
        anchors, _ = P["anchor_data"]()
        tested = 0
        for r in map(P["parse"], data):
            if r["arm"] == "oscilla" and r["case"] in anchors:
                times = P["offsets"](r["result"], r["limit"])
                self.assertGreater(times["last_ns"], times["visible_ns"])
                tested += 1
        self.assertEqual(tested, 15)


if __name__ == "__main__":
    unittest.main()
