"""Portable ownership canaries. --root adds pinned native source checks, never builds."""
from dataclasses import replace
from pathlib import Path
import runpy
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = None
if "--root" in sys.argv:
    at = sys.argv.index("--root")
    ROOT = Path(sys.argv[at+1])
    del sys.argv[at:at+2]
S = runpy.run_path(str(HERE/"stage.py"))
ADMISSION = HERE.parent/"ProjectBatchAdmission"
for path,pin in (
    ("step.py", S["STEP"]),
    ("audit.py", "49b643bab96ef4cc57e343d58c807b20e380144d2162902c8c3352cff6f1fe8b"),
    ("test_step.py", "a3f004d23d486ccc1aa2db5778b25ef5f85fa56bd287f60ffba45651857f1e38"),
):
    S["need"](S["sha"]((ADMISSION/path).read_bytes()) == pin, "fixture drift")
B = runpy.run_path(str(ADMISSION/"test_step.py"))
Step, frame, event, offer = (B[k] for k in ("Step","frame","event","offer"))
AB, BA = (0,1), (1,0)
SENTINEL = 2**32 - 1


def address_canary(k, order, *, position_bias=0, swap=False, shared_ring=False):
    """Tag the two halves of every G64 head-row. No inference or numeric simulation."""
    f = frame(ordinal=k)
    Step(f)
    seeds = (41,73)
    tokens = [[s,SENTINEL,SENTINEL] for s in seeds]
    outputs = [[SENTINEL]*3 for _ in seeds]
    if shared_ring:
        tokens = [tokens[0],tokens[0]]
        tokens[0][1] = seeds[1]
    touched, delivered = {}, {}
    for slot in order:
        peer = f.lanes[1-slot if swap else slot]
        physical_slot = slot if shared_ring else 0
        seed = tokens[slot][physical_slot]
        position = 8192 + k - 1
        index = position - 6144 + position_bias
        for layer in range(40):
            for value in range(2):
                for group in range(16):
                    # osc_cache_append4 has 16 groups for 8 heads and a second
                    # grid axis separating keys from values.
                    dest = ((group // 2)*2560 + index)*2 + group%2
                    for part,size in enumerate((32,2,2)):
                        plane = 6*layer + value*3 + part
                        owner = peer.planes[plane]
                        key = (owner,dest*size,size)
                        S["need"](key not in touched and 0 <= dest < 8*2560*2,"bad append")
                        touched[key] = (slot,seed,plane,group)
        # Symbolic distinct predictions. The stock feedback word writes t[next].
        outputs[slot][0] = seed+700
        tokens[slot][(physical_slot+1)%3] = outputs[slot][0]
        delivered[slot] = outputs[slot][0]

    # Independent host comparison by plane, head, row. This also checks that
    # every other address (old history, padding, public map) remains untouched.
    expected = {}
    for slot in order:
        for plane,owner in enumerate(f.lanes[slot].planes):
            row_size = (64,4,4)[plane%3]
            for head in range(8):
                base = (head*2560 + f.lanes[slot].active_private)*row_size
                for half in range(2):
                    key = (owner,base+half*(row_size//2),row_size//2)
                    expected[key] = (slot,seeds[slot],plane,head*2+half)
        S["need"](tokens[slot] == [seeds[slot],seeds[slot]+700,SENTINEL] and
                  outputs[slot] == [seeds[slot]+700,SENTINEL,SENTINEL],"ring overwrite")
    S["need"](touched == expected,"wrong slot, head or cursor")
    return touched,delivered


class CPU(unittest.TestCase):
    def test_two_independent_orders(self):
        for k in (1,8,16,63):
            a,b = [address_canary(k,(slot,)) for slot in AB]
            expected = a[0] | b[0], a[1] | b[1]
            self.assertEqual(sum(key[2] for key in expected[0]), 2*46080)
            for order in (AB,BA):
                self.assertEqual(address_canary(k,order),expected)

    def test_mutations_detected(self):
        for defect in (dict(swap=True),dict(position_bias=1),dict(position_bias=6144),
                       dict(shared_ring=True)):
            with self.assertRaises(ValueError):
                address_canary(8,AB,**defect)

    def test_shared_feedback_overwrites_adjacent_seed(self):
        ring = [41,73,SENTINEL]
        ring[(0+1)%3] = ring[0]+700
        self.assertEqual(ring[1],741)
        self.assertNotEqual(ring[1],73)

    def test_alias_denied(self):
        f = frame()
        a,b = f.lanes
        for other in (replace(b,rings=a.rings), replace(b,planes=f.held[1].planes),
                      replace(b,planes=b.planes[:-1]+a.planes[:1]), replace(b,grant=a.grant),
                      replace(b,emitted=64), replace(b,stopped=True), replace(b,active_private=2056)):
            with self.assertRaises(ValueError):
                Step(replace(f,lanes=(a,other)))

    def test_cancel_and_pending_chat(self):
        for boundary in ("encode","submit","drain","deliver_a","deliver_b"):
            for slot in AB:
                f = frame()
                s = Step(f)
                B["until"](s,boundary)
                before = tuple(s.delivered)
                self.assertFalse(s.cancel(slot,replace(f.lanes[slot])))
                self.assertTrue(s.cancel(slot,f.lanes[slot]))
                self.assertEqual(s.offer(offer(f)), "queued")
                for _ in range(10):
                    if s.next in ("done","serial"):
                        break
                    event(s)
                r = s.result()
                self.assertEqual(r["ticket"],"served")
                self.assertEqual(r["submitted"],boundary not in ("submit","encode"))
                self.assertEqual(r["drained"],r["submitted"])
                self.assertEqual(r["delivered"][slot],before[slot])
                self.assertEqual(r["delivered"][1-slot],int(r["submitted"]))
                self.assertEqual(r["released_bytes"],0)
                self.assertEqual(r["published_histories"],0)

    def test_missing_drain(self):
        s = Step(frame())
        B["until"](s,"drain")
        with self.assertRaises(ValueError):
            event(s, fence=tuple(list(s.fence)))
        self.assertTrue(s.result()["drain_owed"])
        self.assertEqual(s.result()["state"],"quarantine")

    def test_exact_reservation(self):
        f = frame()
        q = Step(f).bill
        self.assertEqual(q["kv_peak"],872939520)
        self.assertEqual(q["renewal_slack_case"],920125440)
        self.assertEqual(Step(replace(f,ceiling=q["slack_case"])).next,"encode")
        self.assertEqual(Step(replace(f,ceiling=q["slack_case"]-1)).next,"defer")
        self.assertIsNone(q["process_bound"])
        self.assertFalse(q["dispatch_allowed"])


@unittest.skipUnless(ROOT, "pass --root PATH for the native source audit")
class Source(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = S["sources"](ROOT)
        cls.out = {k.removeprefix(S["BASE"]):v.decode()
                   for k,v in S["transform"](cls.raw).items()}
        cls.metal = cls.out[S["METAL"]]

    def test_guard_off(self):
        for k,v in self.out.items():
            self.assertEqual(S["disabled"](v).encode(),self.raw[k])
        for k in self.raw:
            with self.assertRaises(ValueError):
                S["transform"](self.raw | {k:self.raw[k]+b" "})

    def test_exact_dispatch_body(self):
        stock = self.raw[S["METAL"]].decode()
        allocations, encoder = S["stock"](stock)
        self.assertEqual(self.metal.count(allocations),2)
        self.assertEqual(self.metal.count(encoder),1)
        self.assertNotIn("[cb commit]",encoder)
        self.assertIn("PARAM(privatePosition)",encoder)
        self.assertIn("p->next = (s+1) % ring;",encoder)
        self.assertIn("Ref(results,4*s)",encoder)
        self.assertIn("privatePosition = position - p->prefix;",encoder)
        self.assertEqual(self.metal.count("MetalBackend a(LaneTag{}, *this), b(LaneTag{}, *this);"),1)
        self.assertIn("b.projectCache = a.projectCache",self.metal)
        self.assertNotIn("b.cache = a.cache",self.metal)

    def test_linearization(self):
        body = self.metal.split("PairOutcome encodeReplacement(")[1].split(S["CLOSE"])[0]
        sequence = ["a.begin(", "b.begin(", "reverse ? 1-j : j", "->encodeLane(",
                    "MTLCommandBufferStatusNotEnqueued", "owner.maySubmit(", "[cb commit]",
                    "[cb waitUntilCompleted]", "MTLCommandBufferStatusCompleted", "a.checkFeedback(",
                    "b.checkFeedback(", "owner.stageIfCurrent("]
        self.assertEqual([body.index(x) for x in sequence], sorted(body.index(x) for x in sequence))
        self.assertEqual(body.count("[cb commit]"),1)
        self.assertEqual(body.count("[cb waitUntilCompleted]"),1)
        self.assertNotIn("emit(",body)
        e = self.out["Engine.cpp"]
        self.assertLess(e.index("owner->consume("),e.index("checkPairPrefix("))
        self.assertLess(e.index("checkPairPrefix("),e.index("->encodeReplacement("))

    def test_inventory(self):
        doc = S["review"](ROOT)
        self.assertEqual(doc["generated"],"56ae1bc75badede4575ef5487ce38b0550855a115dfc533cd0cc14ab76653334")
        self.assertEqual(doc["allocation"]["pair_rounded"],23101440)
        self.assertEqual(doc["allocation"]["controls_included"],98304)
        self.assertFalse(doc["permission"])


if __name__ == "__main__":
    unittest.main()
