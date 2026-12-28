"""Offline checks on synthetic archived rows. All mutations are confined to memory."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE/"cycle_crosscheck.py"))
crosscheck = api["crosscheck"]
PROTOTYPE = "b3fc87ff1b7a88ac2d5d2163cba48ac8bacd9b700e229a811d82eee8c830609c"
BOUNDED = "036a2df5fcd145adfb2ffe982b7dee2a6de56cd51b590fb2a1f044fe41109923"


class Checks(unittest.TestCase):
    def setUp(self):
        root = docs/"project-cycle/evidence"
        self.classic = [root/"prototype"/("8192-"+k) for k in ("controls","restart","agents","cancel")]
        self.bounded = [root/"bounded"/("8192-"+k) for k in ("controls","restart")]

    def test_originals(self):
        result = crosscheck(self.classic, PROTOTYPE)
        self.assertEqual((result["nonfresh_pairs"], result["matched_ids"], result["missed"]), (24, 1536, 2))
        self.assertGreater(result["sampled_peak_gib"], 17)
        a = result["phases"]["restart"]
        self.assertEqual((a["matched_ids"], a["matched_restored_ids"]), (256, 192))
        self.assertEqual(a["launches"][-1]["reference"], "8192-restart-04-0")
        self.assertLess(a["launches"][1]["two_visits_saved_pct"], 0)
        first, again = a["launches"][:2]
        self.assertAlmostEqual(again["two_visits_saved_pct"], 100*(1-
            (first["elapsed_s"]+again["launch_visible_s"]) /
            (first["fresh_elapsed_s"]+again["fresh_launch_visible_s"])))
        c = result["phases"]["cancel"]
        self.assertEqual((c["completed_nonfresh"], c["cancelled"], c["cancelled_partial_ids"]), (8, 2, 4))
        self.assertLess(crosscheck(self.bounded, BOUNDED)["sampled_peak_gib"], 12)
        with self.assertRaises(ValueError):
            crosscheck(self.bounded, PROTOTYPE)
        with self.assertRaises(ValueError):
            crosscheck([self.classic[0], self.bounded[1]])

    def reject(self, path, index, change):
        original = Path.read_bytes
        content = [api["parse"](line) for line in path.read_bytes().splitlines()] if index is not None else [
            api["parse"](path.read_bytes())]
        change(content[index or 0])
        bad = ("\n".join(map(api["compact"], content))+"\n").encode()
        with patch.object(Path, "read_bytes", lambda p: bad if p == path else original(p)):
            with self.assertRaises(ValueError):
                crosscheck(self.classic)  # No external pin. The arithmetic checks themselves must fail.

    def test_requests(self):
        restart = self.classic[1]/"results.jsonl"
        for i, mutate in [
            (1, lambda r:r.update(spawn_visible_s=r["visible_s"])),
            (1, lambda r:r.update(cache_sha256="a"*64)),
            (1, lambda r:r["ids"].__setitem__(63,0)),
            (0, lambda r:r.update(archive_write_bytes=r["archive_write_bytes"]-1)),
            (3, lambda r:r.update(archive_read_bytes=r["archive_read_bytes"]-60)),
            (3, lambda r:r.update(allocated_bytes=r["allocated_bytes"]-46080*2048)),
            (1, lambda r:r.update(restore_s=r["ttft_s"])),
        ]:
            self.reject(restart, i, mutate)
        cancel = self.classic[3]/"results.jsonl"
        self.reject(cancel, 4, lambda r:r.update(preserved=False))
        self.reject(cancel, 7, lambda r:r["ids"].pop())
        self.reject(cancel, 9, lambda r:r.update(cache_sha256="a"*64))

    def test_polls(self):
        trace = self.classic[1]/"8192-restart-01.trace.json"
        for mutate in [
            lambda t:t.update(sampled_peak_bytes=1),
            lambda t:t.update(missed=[]),
            lambda t:t.update(power_end="AC Power"),
            lambda t:t.update(swapouts=1),
            lambda t:t["samples"][0]["rows"]["TOTAL"].update(dirty_bytes=0),
            lambda t:t["samples"][0].update(seconds=t["elapsed_s"]),
        ]:
            self.reject(trace, None, mutate)

    def test_legacy(self):
        result = api["legacy"](docs)
        self.assertEqual([result[n]["candidate_pairs"] for n in (8192,32704)], [2,6])
        self.assertEqual([result[n]["candidate_wins"] for n in (8192,32704)], [0,0])
        self.assertEqual([result[n]["archived_fields_correct"] for n in (8192,32704)], [15,4])

    def test_misses(self):
        row = dict(fingerprint_s=2, restore_s=.1, ttft_s=10, restored_tokens=0, reason="archive unavailable or rejected")
        case = dict(width=2048,project_tokens=6144)
        for mode in ("damaged", "absent"):
            api["restore"](row, mode, case, 0)
            with self.assertRaises(ValueError):
                api["restore"](dict(row, archive_read_bytes=52), mode, case, 0)
        miss = dict(row, archive_read_bytes=52, reason="no compatible prefix")
        api["restore"](miss, "restored", case, 0)
        with self.assertRaises(ValueError):
            api["restore"](dict(miss, archive_read_bytes=112), "restored", case, 0)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=HERE.parents[1]/"docs/prefill")
    docs = p.parse_args().docs
    unittest.main(argv=["cycle_crosscheck_test"])
