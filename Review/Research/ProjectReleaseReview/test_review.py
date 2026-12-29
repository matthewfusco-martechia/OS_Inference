"""Offline clocks from the two frozen synthetic fixtures. No model or probe."""
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
v = runpy.run_path(str(HERE/"review.py"))
encode, digest, clocks, review = [v[k] for k in ("encode","digest","clocks","review")]
r = runpy.run_path(str(HERE.parent/"ProjectRetainedChat/mock.py"))
ACK = 45_000_000_000
MODES = ("background", *r["PROFILES"])


def event(mode):
    return r["M"]["mock"]() if mode == "background" else r["mock"](mode)


def fixture(folder, mode, verified=True):
    """Create only the fields needed to bind the supplementary review."""
    record = event(mode)
    bg = mode == "background"
    cmd = ["background-release"] if bg else ["retained-chat",mode]
    plan = dict(command=cmd, binary="a"*64, profile=mode)
    pin = digest(encode(plan))
    trace = dict(pin=pin,ack_ns=ACK,elapsed_ns=ACK+10**6,trace=dict(command=cmd,binary_sha256=plan["binary"]))
    raw = dict(peak_mlx_bytes=1<<30,matched_ids=sum(len(t["ids"]) for t in record["turns"]),
               terminal_ns=record["audited_ns"],pin=pin,contract_verified=verified,
               timing_eligible=False,release_qualified=False,events_sha256=digest(encode(record)),
               trace_sha256=digest(encode(trace)))
    if not bg:
        raw["profile"] = mode
    for name, data in (("started",(pin+"\n").encode()),("plan.json",encode(plan)),
                       ("trace.json",encode(trace)),("events.jsonl",encode(record))):
        (folder/name).write_bytes(data)
    stamp = digest(encode(raw))
    return (dict(kind="background" if bg else "retained",pin=pin,evidence=stamp,stopped=False),
            dict(raw,stamp=stamp))


class Cases(unittest.TestCase):
    def test_existing_clocks(self):
        for mode, count in zip(MODES,(98,183,183,180,135),strict=True):
            with self.subTest(mode=mode):
                result = clocks(event(mode),ACK)
                self.assertEqual(result["matched_ids"],count)
                self.assertEqual(result["profile"],mode)

    def test_order_is_completion_even_for_cancelled_parent(self):
        for mode in r["PROFILES"]:
            e = event(mode)
            # Array order is parent then child. Memory is sampled child then parent.
            order = [0,1,2,4,3]+([] if mode == "cancel-agent" else [5])
            for rank, i in enumerate(order):
                e["turns"][i]["peak_mlx_bytes"] += rank
            self.assertEqual(clocks(e,ACK)["completion_order"],order)
            e["turns"][3]["peak_mlx_bytes"] -= 2
            with self.assertRaisesRegex(ValueError,"peak decreased"):
                clocks(e,ACK)

    def test_new_process_resets_but_release_does_not(self):
        first = event("background")
        first["turns"][-1]["peak_mlx_bytes"] *= 2
        self.assertEqual(clocks(first,ACK)["peak_mlx_bytes"],2<<30)
        self.assertEqual(clocks(event("decode"),ACK)["peak_mlx_bytes"],1<<30)
        for mode in MODES:
            e = event(mode)
            e["turns"][-1]["peak_mlx_bytes"] = 1
            with self.assertRaises(ValueError):
                clocks(e,ACK)

    def test_nested_visibility_cannot_bypass_pause(self):
        for mode in ("decode","cancel-chat","cancel-agent"):
            e = event(mode)
            parent, child = e["turns"][3:5]
            parent["visible_ns"] = child["begin_ns"]
            with self.assertRaisesRegex(ValueError,"first visible"):
                clocks(e,ACK)

    def test_visible_happens_inside_first_callback(self):
        for mode in MODES:
            e = event(mode)
            for t in e["turns"]:
                when = t["visible_ns"]
                t["visible_ns"] = t["first_ns"]  # equal clock ticks are possible
                clocks(e,ACK)
                t["visible_ns"] = t["token_times_ns"][1]+1
                with self.assertRaises(ValueError):
                    clocks(e,ACK)
                t["visible_ns"] = when

    def test_interrupt_and_ack_boundaries(self):
        for mode in r["PROFILES"]:
            e = event(mode)
            with self.assertRaises(ValueError):
                clocks(e,e["audited_ns"]-1)
            q = e["interrupt"]
            if mode == "cancel-agent":
                q["resume_ns"] = e["turns"][4]["end_ns"]
            else:
                q["resume_ns"] = e["turns"][3]["token_times_ns"][q["ordinal"]]
            with self.assertRaises(ValueError):
                clocks(e,ACK)

    def test_stamped_launch_preserves_holds(self):
        with TemporaryDirectory(dir=HERE) as d:
            folder = Path(d)
            for mode in MODES:
                meta, doc = fixture(folder,mode,verified=mode!="layer")
                result = review(folder,meta,doc)
                self.assertEqual(result["primary_contract_verified"],mode!="layer")
                self.assertFalse(result["timing_eligible"] or result["release_qualified"])

    def test_unstamped_or_stale_launch_rejected(self):
        with TemporaryDirectory(dir=HERE) as d:
            folder = Path(d)
            meta, doc = fixture(folder,"decode")
            for other in (dict(meta,evidence=None),dict(meta,stopped=True),dict(meta,kind="background")):
                with self.assertRaises(ValueError):
                    review(folder,other,doc)
            with self.assertRaises(ValueError):
                review(folder,meta,dict(doc,peak_mlx_bytes=1))
            for name in ("started","trace.json","events.jsonl","plan.json"):
                (folder/name).write_bytes(b"{}\n")
                with self.assertRaises(ValueError):
                    review(folder,meta,doc)
                fixture(folder,"decode")
            (folder/"started").unlink()
            with self.assertRaises(ValueError):
                review(folder,meta,doc)


if __name__ == "__main__":
    unittest.main()
