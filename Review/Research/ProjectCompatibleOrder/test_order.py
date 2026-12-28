"""Reference checks. Run with python3 -I -B -S, with no model or device."""
from dataclasses import replace
import json
from pathlib import Path
import runpy
import unittest


O = runpy.run_path(str(Path(__file__).with_name("order.py")))
P = O["P"]
LIMIT, CHAT, RESERVE = (O[k] for k in ("LIMIT", "CHAT", "RESERVE"))


class Ordering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = O["report"]()
        cls.layouts = json.loads(O["DATA"].read_bytes())["layouts"]

    def test_original_and_reordered_coverage(self):
        expected = [(1,2,4638,0), (2,2,0,0), (2,5,86145,3), (3,5,61305,3)]
        for x, (old, new, saved, denied) in zip(self.report["layouts"], expected, strict=True):
            modes = x["original"]
            self.assertEqual(modes["fifo"]["hits"], old)
            self.assertEqual(modes["bounded"]["hits"], new)
            self.assertEqual(modes["bounded"]["saved_ids"], saved)
            self.assertEqual(modes["bounded"]["denied_then_private"], denied)
            self.assertEqual(modes["blocked"], modes["fifo" if x["base"] == 8192 else "bounded"])
            self.assertEqual(x["rotations_and_reversals"]["bounded"]["more_input_ids"], 0)
        self.assertFalse(self.report["release_qualified"])

    def test_existing_reference_for_every_pair(self):
        for layout in self.layouts:
            batch = O["ready"](layout)
            a, b = batch[:2]
            for n in layout["lengths"][0]:
                for m in layout["lengths"][1]:
                    wave = O["charge"](replace(a,n=n), replace(b,n=m))
                    ref = P["cost"](P["plan"](n,a.cap), P["plan"](m,b.cap))
                    self.assertEqual(wave.seed_request, ref.seed)
                    self.assertEqual(wave.required, ref.pair)
                    self.assertEqual(wave.reused, ref.matched)
                    self.assertLessEqual(wave.admitted_peak, LIMIT)
                    if not wave.deferred:
                        self.assertEqual(wave.retained_peak, ref.retained)
                    else:
                        self.assertGreater(ref.pair, LIMIT)
                        self.assertEqual(wave.reused, 0)

    def test_four_job_screen_both_directions(self):
        group = O["ready"](self.layouts[3])[4:8]
        for old in (group, group[::-1]):
            new = O["choose"](old, "blocked")
            self.assertEqual(new, [old[0], old[3], old[1], old[2]])
            fifo, moved = (O["simulate"](x) for x in (old, new))
            self.assertEqual((fifo["hits"], fifo["deferrals"]), (0, 2))
            self.assertEqual((moved["hits"], moved["deferrals"]), (2, 0))
            self.assertEqual(fifo["processed"] - moved["processed"], 61305)

    def test_every_wait_bound(self):
        for layout in self.layouts:
            batch = O["ready"](layout)
            for i in range(16):
                for d in (1,-1):
                    queue = [batch[(i+d*j)%16] for j in range(16)]
                    old = O["simulate"](queue)
                    for method in ("blocked", "bounded"):
                        r = O["evaluate"](queue, method, queue[0].scope)
                        self.assertEqual(sorted(r["order"]), list(range(16)))
                        new = O["simulate"]([batch[k] for k in r["order"]])
                        for j, t in enumerate(queue):
                            earlier = r["order"][:r["order"].index(t.number)]
                            # Bound actual overtakers, not just net rank movement.
                            young = {u.number for u in queue[j+1:]}
                            self.assertLessEqual(len(young.intersection(earlier)), 1)
                            self.assertLessEqual(new["before"][t.number]-old["before"][t.number], 4096)
                        self.assertLessEqual(new["deferrals"], old["deferrals"])
                        self.assertEqual(r["processed_ids"] + sum(r["covered_rows"]), sum(t.n for t in queue))

    def test_permission_and_exact_boundary(self):
        batch = O["ready"](self.layouts[3])
        a,b = batch[:2]
        hit = O["charge"](a,b).reused
        self.assertEqual(hit, 30645)
        self.assertNotEqual(a.n,b.n)
        self.assertLess(hit,a.cap)
        self.assertEqual(O["charge"](a,replace(b,public="edited")).reused,0)
        self.assertEqual(O["charge"](a,replace(b,cap=0)).reused,0)
        self.assertEqual(O["charge"](a,replace(b,n=32704)).reused,0)
        for index in range(5):
            other = list(b.scope)
            other[index] = "different"
            changed = replace(b,scope=tuple(other))
            self.assertEqual(O["charge"](a,changed).reused,0)
            with self.assertRaises(ValueError):
                O["evaluate"]([a,changed,*batch[2:]], "bounded", a.scope)
        for changed in [replace(b,role="A"), replace(b,independent=False), replace(b,cap=a.cap+1), a]:
            with self.assertRaises(ValueError):
                O["evaluate"]([a,changed,*batch[2:]], "bounded", a.scope)
        with self.assertRaises(ValueError):
            O["choose"](batch, "bounded")
        with self.assertRaises(ValueError):
            O["charge"](replace(a,n=90000), b)

    def test_interactive_priority_and_explicit_owner_release(self):
        batch = O["ready"](self.layouts[2])
        pair = batch[6:8]
        wave = O["charge"](*pair)
        self.assertTrue(wave.deferred)
        grant = pair[0].scope
        def boundary(**options):
            args = dict(second=True,safe=True,held_bytes=wave.seed_held,release_due=False)
            return O["next_action"](pair,grant,**(args|options))
        self.assertEqual(boundary(), ("deny_until_release", wave.required))
        self.assertEqual(boundary(release_due=True)[0], "wait_for_owner")
        chat = grant[0],True,2048,256
        self.assertEqual(boundary(chat=chat,safe=False)[0], "wait_for_drain")
        self.assertEqual(boundary(chat=chat,release_due=True), ("private_chat",wave.seed_held+RESERVE))
        self.assertEqual(boundary(chat=chat,held_bytes=LIMIT-RESERVE), ("private_chat",LIMIT))
        self.assertEqual(boundary(chat=chat,held_bytes=LIMIT-RESERVE+1)[0], "wait_for_capacity")
        for rejected in [("foreign",True,1,1), (grant[0],False,1,1), (grant[0],True,2049,1)]:
            with self.assertRaises(ValueError):
                boundary(chat=rejected)
        with self.assertRaises(ValueError):
            boundary(held_bytes=wave.seed_held-1)
        with self.assertRaises(ValueError):
            boundary(second=False)
        for release in [None, (grant,pair[1].number), (("other", *grant[1:]),pair[0].number)]:
            with self.assertRaises(ValueError):
                boundary(held_bytes=CHAT,released_seed=release)
        with self.assertRaises(ValueError):
            boundary(released_seed=(grant,pair[0].number))
        self.assertEqual(boundary(held_bytes=CHAT,released_seed=(grant,pair[0].number)),
                         ("retry_private",CHAT+P["pages"](pair[1].n+64)*46080+RESERVE))
        self.assertEqual(boundary(second=False,held_bytes=CHAT), ("create",wave.seed_request))


if __name__ == "__main__":
    unittest.main()
