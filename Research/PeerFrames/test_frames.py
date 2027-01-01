"""Public token controls, synthetic frame streams and supervisor counters only."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy
import unittest

api = runpy.run_path(str(Path(__file__).with_name("frames.py")))
fixture = api["BASE"].with_name("test_review.py")
if sha256(fixture.read_bytes()).hexdigest() != "0e33e1c8b342f2294c4eb53a0e9fde7b91a1e709f460bccf84e2ddb2882d252a":
    raise ValueError("synthetic controls")
base = runpy.run_path(str(fixture))
binary = "c"*64


def line(payload):
    return (api["compact"](payload)+"\n").encode().hex()


def records():
    rows = base["make"]()
    for r in rows:
        r.update(swift_sources=dict(api["SOURCES"]),binary=binary,frames=[])
        raw = r["raw"]
        before = dict(raw["memory"], at_ns=2210000000, active_mlx_bytes=8307916800)
        after = dict(before, at_ns=2950000000, active_mlx_bytes=8307917824)
        raw["weight_setup"] = dict(before=before,after=after)
        for j,t in ((3,2.25),(4,3.1)):
            r["samples"].insert(j,dict(r["samples"][0],seconds=t))
            r["supply_pct"].insert(j,45)
        slot = r["slot"]
        for msg,ack,at,j in [
            ({"ready":slot},"G",r["origin"]+r["ready_ns"],0),
            (dict(weights_phase="before",index=slot,memory=before),"P",2220000000,3),
            (dict(weights_phase="after",index=slot,memory=after),"W",3000000000,4),
            (raw,"A",17010000000,len(r["samples"])-1),
        ]:
            sample = r["origin"]+round(r["samples"][j]["seconds"]*10**9)
            r["frames"].append(dict(wire_hex=line(msg),ack=ack,received_ns=at,sample_index=j,
                                    sample_begin_ns=at+100,ack_begin_ns=sample+1000,ack_end_ns=sample+1500))
    return rows


def replay(terminals):
    return api["summary"](terminals,base["build"],binary,base["tok"])


def sync(r):
    for i,phase in enumerate(("before","after"),1):
        m = r["raw"]["weight_setup"][phase]
        r["frames"][i]["wire_hex"] = line(dict(index=r["slot"],weights_phase=phase,memory=m))
    r["frames"][3]["wire_hex"] = line(r["raw"])


class Frames(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = records()

    def reject(self,*changes,refresh=False):
        for change in changes:
            rows = deepcopy(self.rows)
            change(rows[1])
            if refresh:
                sync(rows[1])
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay(base["pack"](rows))

    def test_replay(self):
        result = replay(base["pack"](self.rows))
        self.assertFalse(result["launch"])
        self.assertEqual(len(result["comparisons"]),2)
        for row in result["rows"]:
            self.assertEqual(row["peer_observer_ns"],130002002)
            self.assertEqual(row["guest_setup_ns"],600000000)
            self.assertEqual(row["process_ns"],17300000000)
            self.assertEqual(row["peer_delta_bytes"]["active_mlx_bytes"],1024)
            self.assertEqual(row["barriers"]["W"]["write_ns"],500)
        first = api["review_result"](self.rows[0],binary,base["tok"],None)
        self.assertEqual(first,result["rows"][0])
        for pair in result["comparisons"]:
            self.assertEqual(pair["auto_minus_fresh"]["agent_ns"]["complete"],-10**9)

    def test_order(self):
        self.reject(lambda r:r.pop("frames"),lambda r:r["frames"].pop(2),
                    lambda r:r["frames"].reverse(),lambda r:r["frames"].append(r["frames"][1]),
                    lambda r:r["frames"][1].update(ack="W"),
                    lambda r:r["frames"][1].update(wire_hex=r["frames"][2]["wire_hex"]),
                    lambda r:r["frames"][0].update(wire_hex=line(dict(ready=True))))

    def test_framing(self):
        self.reject(lambda r:r["frames"][2].update(wire_hex="00"*32769),
                    lambda r:r["frames"][3].update(wire_hex=r["frames"][3]["wire_hex"][:-2]),
                    lambda r:r["frames"][1].update(wire_hex=r["frames"][1]["wire_hex"]+"0a"),
                    lambda r:r["frames"][0].update(wire_hex=b'{"ready":1,"ready":1}\n'.hex()))

    def test_physical_barrier(self):
        self.reject(lambda r:r["frames"][1].update(sample_index=2),
                    lambda r:r["frames"][2].update(sample_index=3),
                    lambda r:r["frames"][2].update(sample_begin_ns=3105000000),
                    lambda r:r["frames"][1].update(ack_begin_ns=2240000000),
                    lambda r:r["frames"][1].update(received_ns=2200000000),
                    lambda r:r["frames"][2].update(ack_begin_ns=3500000000,ack_end_ns=3500001000),
                    lambda r:r["frames"][2].update(ack_begin_ns=True),
                    lambda r:r["frames"][0].update(ack_end_ns=1600000000))

    def test_copies_and_stale_memory(self):
        self.reject(lambda r:r["raw"]["weight_setup"]["before"].update(active_mlx_bytes=1),
                    lambda r:r["raw"].pop("weight_setup"))
        self.reject(lambda r:r["raw"]["weight_setup"]["before"].update(at_ns=2100000000),
                    lambda r:r["raw"]["weight_setup"]["after"].update(at_ns=2800000000),
                    lambda r:r["raw"]["weight_setup"]["after"].update(peak_mlx_bytes=12<<30),
                    lambda r:r["raw"]["weight_setup"]["after"].update(peak_resident_bytes=11<<30),
                    lambda r:r["raw"]["weight_setup"]["before"].update(active_mlx_bytes=10<<30),
                    lambda r:r["raw"]["weight_setup"]["before"].update(cache_mlx_bytes=False),
                    refresh=True)

    def test_identity_and_original_checks(self):
        self.reject(lambda r:r.update(binary="e"*64),lambda r:r["swift_sources"].clear(),
                    lambda r:r.update(contained=False),lambda r:r["supply_pct"].pop(),
                    lambda r:r["raw"]["access"]["chat_short"].update(binding="a"*64),
                    lambda r:r["raw"]["events"][0].update(cache_sha256="b"*64),
                    lambda r:r["raw"]["events"][1].update(reuse_enabled=True),
                    lambda r:r["raw"]["events"][1]["ids"].pop(),
                    lambda r:r["raw"]["guest"].update(held_bytes=0),refresh=True)

    def test_retry_is_independent(self):
        r = deepcopy(self.rows[1])
        r["slot"] = r["raw"]["index"] = 7
        r["frames"][0]["wire_hex"] = line({"ready":7})
        r["raw"]["cancelled"] = r["raw"]["events"][0]["ids"][:4]
        sync(r)
        donor = self.rows[0]["raw"]["donor"]["digest"]
        self.assertEqual(api["review_result"](r,binary,base["tok"],donor)["slot"],7)
        with self.assertRaises(ValueError):
            api["review_result"](r,binary,base["tok"],"d"*64)
        r["raw"]["cancelled"].pop()
        sync(r)
        with self.assertRaises(ValueError):
            api["review_result"](r,binary,base["tok"],donor)

    def test_interrupted(self):
        rows = deepcopy(self.rows[:2])
        rows[1].update(accepted=False,failure="memory veto")
        rows[1]["frames"] = rows[1]["frames"][:2]
        data = base["pack"](rows)
        data[1] = (*data[1][:2],1)
        result = replay(data+[(None,None,None)]*2)
        self.assertIsNone(result["comparisons"])
        self.assertEqual(len(result["rows"]),1)
        self.assertEqual(result["failures"][0]["reason"],"memory veto")
        with self.assertRaises(ValueError):
            replay(base["pack"](self.rows[:1])+[(None,None,None)]*2)


if __name__ == "__main__":
    unittest.main()
