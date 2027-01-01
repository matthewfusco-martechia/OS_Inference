"""Offline tests using copies of the public PeerFrames synthetic fixture."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

v = runpy.run_path(str(Path(__file__).with_name("veto.py")))
test = v["pinned"]("PeerFrames/test_frames.py",
                   "90cb9c046dbbc25550564084c8691598a29a26bd386df525d083b1bbbf13563b")
base = test["base"]
args = (base["build"],test["binary"],base["tok"])
floor = v["FLOOR"]


def pending(r,i):
    r = deepcopy(r)
    f = r["frames"][i]
    r["frames"] = r["frames"][:i]
    r["pending_frame"] = {k:f[k] for k in ("wire_hex","sample_index","sample_begin_ns","received_ns")}
    for key in ("samples","physical","supply_pct"):
        r[key] = r[key][:f["sample_index"]+1]
    if i != 3:
        del r["raw"]
    for key in ("reaped","exit","wall_ns","elapsed","postflight","eof","stderr_empty","post_swaps"):
        del r[key]
    r.update(partial_hex=f["wire_hex"],accepted=False,phase=("ready","before","after","result")[i])
    return r


class Veto(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = deepcopy(test["records"]())
        for r in cls.rows:
            r["raw"]["memory"].update(active_mlx_bytes=floor)
            r.update(eof=True,stderr_empty=True,postflight=True,post_swaps=list(r["swap"]),
                     physical=[dict(dict.fromkeys(v["REQUIRED"],True),swaps=list(r["swap"]))
                               for _ in r["samples"]])
            test["sync"](r)

    def test_public_sources_and_full_replay(self):
        self.assertTrue(v["verify_sources"]())
        self.assertEqual(floor,8307916800)
        batch = base["pack"](self.rows)
        result = v["summary"](batch,*args)
        self.assertEqual(result,test["replay"](batch))
        self.assertFalse(result["launch"])
        self.assertEqual([(a["auto"],a["fresh"]) for a in result["comparisons"]],[(1,0),(2,3)])

    def test_all_phases_read_only(self):
        donor = None
        for r in self.rows:
            for i in range(4):
                p = pending(r,i)
                old = deepcopy(p)
                self.assertTrue(v["pending"](p))
                self.assertEqual(old,p)
            old = deepcopy(r)
            row = v["terminal"](r,*args,donor)
            self.assertEqual(v["terminal"](dict(r,phase="exit",accepted=False),*args,donor),row)
            self.assertEqual(r,old)
            donor = row["donor_digest"]

    def test_floor_before_release_and_replay(self):
        for i in (1,2,3):
            rows = deepcopy(self.rows)
            r = rows[0]
            m = r["raw"]["memory"] if i == 3 else r["raw"]["weight_setup"][("before","after")[i-1]]
            m.update(active_mlx_bytes=floor-1)
            test["sync"](r)
            batch = base["pack"](rows)
            self.assertEqual(len(test["replay"](batch)["comparisons"]),2)
            with self.assertRaisesRegex(ValueError,"retained MLX roots"):
                v["pending"](pending(r,i))
            with self.assertRaisesRegex(ValueError,"retained MLX roots"):
                v["summary"](batch,*args)

    def test_unregistered_fields(self):
        for target in (lambda m:m,lambda m:m["guest"],lambda m:m["donor"],lambda m:m["events"][0],
                       lambda m:m["access"]["baseline"],lambda m:m["weight_setup"]["before"]):
            r = deepcopy(self.rows[0])
            target(r["raw"])["extra_token_ids"] = [4]
            test["sync"](r)
            with self.assertRaises(ValueError):
                v["pending"](pending(r,3))
        with self.assertRaises(ValueError):
            v["frame"]("G",{"ready":False},0)
        with self.assertRaises(ValueError):
            v["frame"]("A",dict(self.rows[0]["raw"],cancelled=[]),0)

    def test_refusal_markers(self):
        for key in v["FAILURES"]:
            with self.assertRaisesRegex(ValueError,"refusal marker"):
                v["pending"](dict(pending(self.rows[0],0),**{key:False}))
            for phase in ("exit","checked"):
                r = dict(self.rows[0],phase=phase,accepted=phase=="checked",**{key:{}})
                with self.assertRaisesRegex(ValueError,"refusal marker"):
                    v["terminal"](r,*args,None)

    def test_physical_and_pending(self):
        for key in v["REQUIRED"]:
            p = pending(self.rows[0],2)
            p["physical"][0][key] = 1
            with self.assertRaises(ValueError):
                v["pending"](p)
        for change in (lambda p:p["physical"][0].update(swaps=[2,3]),
                       lambda p:p.update(physical=[]),lambda p:p["supply_pct"].append(55),
                       lambda p:p.update(partial_hex="00"),lambda p:p.update(attempt_ns=5),
                       lambda p:p["pending_frame"].update(sample_index=0),
                       lambda p:p["pending_frame"].update(received_ns=1),
                       lambda p:p["raw"]["memory"].update(active_mlx_bytes=floor+1)):
            p = pending(self.rows[0],3)
            change(p)
            with self.assertRaises(ValueError):
                v["pending"](p)

    def test_closure(self):
        for phase in ("exit","checked"):
            for k,value in dict(eof=False,postflight=False,stderr_empty=False,post_swaps=[4,3],
                                contained=False,reaped=False,exit=False,attempt_ns=1,wall_ns=1,
                                swift_sources={},build="0"*64,binary="0"*64).items():
                r = dict(self.rows[0],phase=phase,accepted=phase=="checked",**{k:value})
                with self.assertRaises(ValueError):
                    v["terminal"](r,*args,None)

    def test_prior_gates_still_required(self):
        for change in (lambda r:r["raw"]["events"][0].update(cache_sha256="0"*64),
                       lambda r:r["raw"]["events"][1]["ids"].pop(),
                       lambda r:r["raw"]["access"]["chat_short"].update(binding="a"*64),
                       lambda r:r["raw"]["donor"].update(digest="f"*64),
                       lambda r:r["frames"][1].update(ack_begin_ns=1)):
            rows = deepcopy(self.rows)
            change(rows[1])
            test["sync"](rows[1])
            with self.assertRaises(ValueError):
                v["summary"](base["pack"](rows),*args)
        batch = base["pack"](self.rows)
        batch[1],batch[2] = batch[2],batch[1]
        with self.assertRaises(ValueError):
            v["summary"](batch,*args)

    def test_retry_only(self):
        r = deepcopy(self.rows[1])
        r["slot"] = r["raw"]["index"] = 7
        r["frames"][0]["wire_hex"] = test["line"]({"ready":7})
        r["raw"]["cancelled"] = r["raw"]["events"][0]["ids"][:4]
        test["sync"](r)
        donor = self.rows[0]["raw"]["donor"]["digest"]
        self.assertEqual(v["terminal"](r,*args,donor)["slot"],7)
        r["raw"]["cancelled"].pop()
        test["sync"](r)
        with self.assertRaises(ValueError):
            v["pending"](pending(r,3))

    def test_stopped_series(self):
        rows = deepcopy(self.rows[:2])
        rows[-1].update(accepted=False,failure="memory veto",frames=[])
        data = base["pack"](rows)
        data[-1] = (*data[-1][:2],1)
        report = v["summary"](data+[(None,None,None)]*2,*args)
        self.assertIsNone(report["comparisons"])
        self.assertEqual(len(report["rows"]),1)
        self.assertEqual(report["failures"][0]["reason"],"memory veto")


if __name__ == "__main__":
    unittest.main()
