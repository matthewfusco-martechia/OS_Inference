"""CPU-only. The K32 screen and control use invented clocks and externally distinct test digests."""
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest


HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE/"review.py"))
F = R["S"]["helper"]("ProjectWarmKeys/test_study.py",
                      "244500736ea3e60a9c535aa90ea3a4b532578e6e1ecccceab27450e6094f0930")
encode,digest = F["encode"],F["digest"]


def synthetic():
    host,contract,pin,item = F["contract"]()
    ctrl = host.summarize(contract,pin,[item])
    service,p,_ = F["screen"]()
    return (contract,ctrl,[item]),service,p


def seal(folder,p,v,rows):
    folder.mkdir()
    blobs = {f"{i:02}.json":encode(row) for i,row in enumerate(rows)}
    plan,verified = encode(p),encode(v)
    reg = encode(dict(schema=1,pin=digest(plan),report_sha256=digest(verified),
                      files={k:digest(b) for k,b in blobs.items()}))
    for k,b in {**blobs,"plan.json":plan,"verified.json":verified,"registry.json":reg}.items():
        (folder/k).write_bytes(b)
    return folder,digest(plan),digest(reg)


def mock_resume(q,depth):
    """The sender signals at 16. A delayed submit can be picked up much later."""
    d = q+depth-1
    calls = [10*i+2+(100 if i>d else 0) for i in range(1,29)]
    tokens = [t-1 for t in calls]
    a = dict(token_times_ns=tokens,callback_times_ns=calls,requested_ordinal=q,
             drained_ordinal=d,requested_ns=calls[q-1]+1,drained_ns=calls[d-1]+2,
             native_resume_ns=calls[d-1]+60,native_end_ns=calls[-1]+1,return_ns=calls[-1]+2,
             resume_ns=calls[d-1]+55,polls=[dict(rows=32704,layer=0,at_ns=calls[d-1]+10)])
    start = calls[d-1]+10
    t = dict(begin_ns=start,first_ns=start+5,visible_ns=start+6,last_ns=start+30,
             end_ns=start+35,return_ns=start+38,enqueued_ns=calls[q-2]+2,received_ns=calls[q-2]+3)
    e = dict(agent_a=a,agent_b=dict(received_ns=calls[-1]+5),chat=t,value=16,trigger="token",signal_ns=calls[15]+1,
             route="agent_a",disposition="served",received_ns=t["received_ns"],
             submit_ns=t["enqueued_ns"],outcome_ns=t["end_ns"])
    decoder = dict(slot=0,depth=depth,accepting=True,initial=dict(waited=d-1,submitted=d-1,max_inflight=depth),
                   resumed=dict(waited=28-d,submitted=29-d,max_inflight=2))
    row = dict(index=6,arm="one" if depth==1 else "two",marker=dict(decoders=[decoder]))
    return row,e,dict(on_time_service=True,phase="decode",native_resumed=True)


class Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.published = R["review"]()
        cls.k = cls.published["bounds_from_natural_controls"]["k32"]

    def test_real_g64_and_k32_bounds_only(self):
        result = self.published
        self.assertIsNone(result["k32"])
        self.assertIsNone(result["k32_preflight"])
        self.assertFalse(result["transfer_of_g64_p95"] or result["matched_generated_history"])
        p = result["g64"]
        self.assertEqual((p["repeated_correct"],p["correct_stopped_requests"],p["actual_a_resumes"]),(28,2,8))
        self.assertEqual((p["after_role_difference"],p["after_private_feedback"]),(8,4))
        self.assertEqual(p["after_private_feedback_by_ring"],dict(one=2,two=2))
        self.assertEqual(p["remaining_ids_including_stop"],60)
        self.assertEqual({r["remaining_ids_including_stop"] for r in p["observations"] if r["signal"]==16},{3,4})
        self.assertEqual(self.k["first_after_private_feedback"],23)
        self.assertFalse(result["late_receiver_design"]["g64_a_reaches_cut"])
        self.assertTrue(all(not m["distinguishing"] for m in self.k["signals"]))

    def test_artificial_complete_chain_and_torn_link(self):
        (c,report,rows),host,p = synthetic()
        with TemporaryDirectory(dir=HERE) as temp:
            root = Path(temp)
            control = seal(root/"control",c,report,rows)
            p["control"] = F["M"]["link"](*control[1:],c["binary"],c["stage"],rows)
            pin = digest(encode(p))
            events = [F["capture"](p,pin,i) for i in range(16)]
            study = host.summarize(p,pin,events)
            screen = seal(root/"screen",p,study,events)
            result = R["review"](control=control,screen=screen)
            self.assertTrue(result["k32_service_screen_passed"])
            self.assertEqual(result["k32"]["repeated_correct"],40)
            self.assertEqual(result["k32"]["after_private_feedback"],0)
            self.assertFalse(result["k32_preflight"]["cancelled_ids_distinguish_role"])
            self.assertFalse(result["k32_preflight"]["warm_sender_cancelled"])
            with self.assertRaises(ValueError):
                R["review"](screen=screen)
            different = deepcopy(rows)
            # A valid separate contract cannot substitute for the pinned one.
            different[0]["ended_ns"] += 1
            extra = seal(root/"extra",c,report,different)
            with self.assertRaises(ValueError):
                R["review"](control=extra,screen=screen)
            (screen[0]/"08.json").unlink()
            with self.assertRaises(ValueError):
                R["review"](control=control,screen=screen)

    def test_cancelled_slots_and_retry(self):
        (c,v,rows),_,_ = synthetic()
        for mutate in (lambda e:e[1]["ids"].__setitem__(21,15),
                       lambda e:e[0]["contract"]["after"].update({"1":e[1]["final"]["1"]}),
                       lambda e:e[0]["contract"]["before"].pop("2"),
                       lambda e:e[0]["contract"]["ids"].pop(),
                       lambda e:e[0]["contract"].update(end_ns=e[1]["end_ns"]),
                       lambda e:e[0].update(owner_denied=False)):
            with TemporaryDirectory(dir=HERE) as temp:
                copy = deepcopy(rows)
                mutate(copy[0]["events"])
                triple = seal(Path(temp)/"control",c,v,copy)
                with self.assertRaises(ValueError):
                    R["review"](control=triple)

    def test_signal_drain_and_feedback_distinct(self):
        for q,depth,seen,feedback in ((21,1,False,False),(21,2,True,False),
                                      (22,1,True,False),(22,2,True,True),(23,1,True,True)):
            out = R["interruption"](*mock_resume(q,depth),self.k)
            self.assertEqual((out["signal"],out["private_digit_at_drain"],out["private_feedback_at_drain"]),
                             (16,seen,feedback))
        row,event,run = mock_resume(22,2)
        event["route"] = "agent_b"
        run["on_time_service"] = False
        event["agent_a"]["native_resume_ns"] = None
        self.assertFalse(R["interruption"](row,event,run,self.k)["resumed_a"])

    def test_late_drain_without_actual_feedback_is_not_a_win(self):
        for mutate in (lambda r,e:e["agent_a"].update(drained_ordinal=24),
                       lambda r,e:e["agent_a"].update(native_resume_ns=e["chat"]["begin_ns"]),
                       lambda r,e:e["agent_a"].update(requested_ns=e["signal_ns"]),
                       lambda r,e:e.update(signal_ns=e["agent_a"]["callback_times_ns"][15]-1),
                       lambda r,e:r["marker"]["decoders"][0]["resumed"].update(waited=6),
                       lambda r,e:r["marker"]["decoders"][0]["initial"].update(submitted=23)):
            row,event,run = mock_resume(22,2)
            mutate(row,event)
            with self.assertRaises(ValueError):
                R["interruption"](row,event,run,self.k)

    def test_private_ticket_requires_complete_field(self):
        cases,_,refs,_ = R["W"]["anchors"](R["ROOT"])
        ids = refs["g64"]["agent_a"]["ids"]
        with self.assertRaises(ValueError):
            R["private_start"](ids[:-7]+[18]+ids[-7:],cases["agent_a"])
        with self.assertRaises(ValueError):
            R["private_start"](ids,cases["agent_b"])


if __name__=="__main__":
    unittest.main()
