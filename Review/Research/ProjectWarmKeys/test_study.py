"""No engine, device, tokenizer or reverse capture. All temporary data is synthetic."""
from copy import deepcopy
from pathlib import Path
import runpy
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE/"study.py"))
F = runpy.run_path(str(HERE.parent/"ProjectWarmEligibility/test_check.py"))
G, R, K, Study, encode, digest = (M[k] for k in ("G","R","K","Study","encode","digest"))
base, get, _ = K["public_plan"]("sharedk32-32704-01",
                               "7073e6800a72bce689c3fe8ada085e623abd040cd0b56ef839a5b426a1d89386")
names = M["S"]["NAMES"]
refs = [{k:get(f"{i:02}.json")["events"][0][k] for k in
         ("prompt_sha256","ids","cache_sha256","active_tokens")} for i in (3,4,5)]
binary = "d"*64
ctx = F["offline"]().ctx
parent = dict(pin=G["SHARED_PLAN"],stamp=G["SHARED_STAMP"],stage=G["PARENT"],
              binary=base["binary_sha256"],ended_ns=get("13.json")["ended_ns"])


def reverse():
    # Test the adapter's *additional* identity guard. Production first calls
    # the complete receiver replay. This object cannot substitute for it.
    plan = dict(base,stage=R["STAGE"],commands=R["COMMANDS"],
                parent=dict(parent,controls=dict(zip(names,refs,strict=True))))
    report = dict(pin=digest(encode(plan)),stamp="f"*64,complete=True,controls_verified=True,
                  receiver_a_verified=True,contract_verified=True,failures=[],verified=5,
                  predictions=189,cancelled_prefix_ids=8,matched_active_caches=6,stage_sha256=R["STAGE"])
    return plan,report


def validate(plan,report):
    return M["references"](ctx,plan,[{}]*5,report,report["pin"],report["stamp"])


def links():
    p,r=reverse()
    controls,scores=validate(p,r)
    old=G["BANK"]/"w-screen-32704-01/data"
    last=M["E"]["_record"](F["offline"](),old,M["G64_STAMP"],"15.json")
    return dict(parent=parent,receiver=dict(pin=r["pin"],stamp=r["stamp"],stage=R["STAGE"],
                binary="c"*64,ended_ns=parent["ended_ns"]+1),
                g64=dict(pin=G["G64"],stamp=M["G64_STAMP"],binary=M["G64"]["binary"],
                         ended_ns=last["ended_ns"]),controls=controls,scores=scores,control=None)


def screen():
    previous=links()
    previous["control"]=dict(pin="1"*64,stamp="2"*64,stage=M["STAGE"],binary=binary,
                             ended_ns=parent["ended_ns"]+2)
    service=Study(ctx,previous,set())
    plan=service.plan(binary,32704,"screen")
    return service,plan,digest(encode(plan))


def capture(p,pin,i):
    # Use fake clocks and fake samples from the portable G64 collector test.
    # Populate every response, decoder segment and admission for the K32 layout.
    row=F["capture"](dict(p,controls=M["G64"]["controls"]),i,pin,False)
    event,marker=row["events"][0],row["marker"]
    for slot,key in enumerate(M["SLOTS"]):
        job=event[key]
        if job is None:
            continue
        count=len(refs[slot]["ids"])-len(job["ids"])
        if count:
            t=job["callback_times_ns"][-2]
            for d,k in enumerate(("token_times_ns","callback_times_ns")):
                job[k][-1:-1]=[t+(v+1)*10+d for v in range(count)]
            if job["drained_ordinal"]==len(job["ids"]):
                job["drained_ordinal"]+=count
        job.update(deepcopy(refs[slot]))
        job["allocated_bytes"],job["admission"]=M["I"]["ledger"](32704,30660,event["route"],slot)
        job["visible_ns"]=job["first_callback_ns"]+1
        event["final"][str(slot)]={k:job[k] for k in ("active_tokens","cache_sha256")}
    marker["preload"].update(deepcopy(refs[2]),allocated_bytes=512*48640)
    marker["decoders"]=[M["W"]["decoder"](event[k],row["arm"]) for k in M["SLOTS"][:2] if event[k]]
    row["events"]=[F["delay"](event,1,i*100000)]
    row["marker"]=F["delay"](marker,1,i*100000)
    for k in ("started_ns","ended_ns"):
        row[k]+=p["control"]["ended_ns"]
    return row


def contract():
    host=Study(ctx,links(),set())
    plan=host.plan(binary,32704,"contract")
    pin=digest(encode(plan))
    # Emulate a NEW host trace of the same command. The old collector did
    # not force a final held sample. Reusing its clocks must fail.
    r=get("08.json")
    r["trace"]["samples"][-1]["seconds"]=r["ack_ns"]*1e-9
    r.update(index=0,marker=None,arm="contract",pin=pin)
    r["trace"].update(command=G["CANCEL"],binary_sha256=plan["binary"])
    r["ended_ns"]+=plan["receiver"]["ended_ns"]-r["started_ns"]+10
    r["started_ns"]=plan["receiver"]["ended_ns"]+10
    for event in r["events"]:
        event["run"]=G["CANCEL"][1]
    return host,plan,pin,r


class WarmKeys(unittest.TestCase):
    def test_parent_profile(self):
        plan,r=reverse()
        self.assertEqual(validate(plan,r)[0],refs)
        for field,bad in (("failures",[1]),("contract_verified",False),("cancelled_prefix_ids",4),
                          ("receiver_a_verified",False),("complete",False),("matched_active_caches",5)):
            with self.assertRaises(ValueError):
                validate(plan,dict(r,**{field:bad}))
        for field,bad in (("reserve",2560*46080),("key_group",64),("device",{}),("profile_label","old"),
                          ("prefix_rows",30659),("stage","b"*64),("value_group",32),("row_bytes",46080)):
            q=dict(plan,**{field:bad})
            with self.assertRaises(ValueError):
                validate(q,dict(r,pin=digest(encode(q))))
        q=deepcopy(plan)
        q["parent"]["controls"]["agent_a"]=M["G64"]["controls"][0]
        with self.assertRaises(ValueError):
            validate(q,dict(r,pin=digest(encode(q))))
        with self.assertRaises(ValueError):
            M["history"](ctx,("unused",G["SHARED_PLAN"],"0"*64),None)

    def test_schedule_and_hold(self):
        service,p,_=screen()
        self.assertEqual((p["commands"],p["arms"]),M["Warm"].schedule(32704,"screen"))
        with self.assertRaises(ValueError):
            Study(ctx,links(),set()).plan(binary,32704,"screen")
        for args in (("b"*64,32704,"screen"),(binary,8192,"screen"),(binary,32704,"prompt"),
                     (binary,32704,"contract"),(binary,32704,"generation")):
            with self.assertRaises(ValueError):
                service.plan(*args)
        self.assertEqual(M["Screen"].options("two")["OS_PROJECT_WARM_RING"],"two")
        self.assertNotIn("OS_PROJECT_WARM",M["Contract"].options("contract"))

    def test_cancellation(self):
        host,p,pin,r=contract()
        result=host.summarize(p,pin,[r])["summary"]
        self.assertTrue(result["contract_verified"])
        self.assertFalse(result["timing_eligible"])
        self.assertEqual(result["cancelled_prefix_ids"],4)
        for change in (lambda tx: tx["after"].pop("2"),lambda tx: tx["before"].update({"1":{}}),
                       lambda tx: tx["ids"].pop(),lambda tx: tx.update(revoked_calls=2),
                       lambda tx: tx.update(removals=2)):
            broken=deepcopy(r)
            for event in broken["events"]:
                change(event["contract"])
            with self.assertRaises(ValueError):
                host.summarize(p,pin,[broken])
        with self.assertRaises(ValueError):
            host.summarize(p,pin,[dict(r,trace=get("08.json")["trace"])])
        previous=digest(encode(r["events"][0]["contract"]["token_times_ns"]))
        with self.assertRaises(ValueError):
            M["seen"]([r],{previous})

    def test_preflight_seal_and_same_binary(self):
        # Exercise the second gate independently, without constructing or
        # opening any on-device or unpublished receiver observation.
        host,p,pin,r=contract()
        after_reverse=K["bind"](M["prepare"],history=lambda *args:(links(),set()))
        with tempfile.TemporaryDirectory(dir=HERE) as d:
            root=Path(d)
            (root/"plan.json").write_bytes(encode(p))
            (root/"00.json").write_bytes(encode(r))
            report,reg=host.done(root,pin)
            stamp=digest(encode(reg))
            (root/"registry.json").write_bytes(encode(reg))
            (root/"verified.json").write_bytes(encode(report))
            screen_host=after_reverse(ctx,None,None,(root,pin,stamp))
            self.assertEqual(screen_host.plan(binary,32704,"screen")["control"]["stamp"],stamp)
            with self.assertRaises(ValueError):
                screen_host.plan("4"*64,32704,"screen")
            with self.assertRaises(ValueError):
                after_reverse(ctx,None,None,(root,pin,"3"*64))
            r["events"][0]["contract"]["after"].pop("2")
            (root/"00.json").write_bytes(encode(r))
            with self.assertRaises(ValueError):
                after_reverse(ctx,None,None,(root,pin,stamp))

    def test_screen_and_sealed_replay(self):
        service,p,pin=screen()
        with tempfile.TemporaryDirectory(dir=HERE) as d:
            root=Path(d)
            (root/"plan.json").write_bytes(encode(p))
            for i in range(16):
                (root/f"{i:02}.json").write_bytes(encode(capture(p,pin,i)))
            report,registry=service.done(root,pin)
            self.assertFalse(service.done(root,pin,15)[0]["summary"]["screen_pass"])
            (root/"verified.json").write_bytes(encode(report))
            (root/"registry.json").write_bytes(encode(registry))
            stamp=digest(encode(registry))
            summary=service.replay(root,stamp)["summary"]
            self.assertTrue(summary["screen_pass"])
            self.assertEqual((summary["delivered_ids"],summary["warmup_ids"],summary["all_correct"],
                              summary["peak_required_kv_bytes"]),(784,112,40,1805<<20))
            self.assertFalse(summary["paired_p95_established"] or summary["release_qualified"])
            with self.assertRaises(ValueError):
                service.replay(root,"a"*64)
            report["summary"]["delivered_ids"]+=4
            (root/"verified.json").write_bytes(encode(report))
            with self.assertRaises(ValueError):
                service.replay(root,stamp)

    def test_quality_visibility_and_liveness(self):
        service,p,pin=screen()
        rows=[capture(p,pin,i) for i in range(6)]
        for change in (lambda t: t["ids"].pop(), lambda t:t.update(cache_sha256="f"*64),
                       lambda t:t.update(visible_ns=t["token_times_ns"][1]+1),
                       lambda t:t.update(reused=0),lambda t:t["admission"].update(reserve=2560*46080)):
            bad=deepcopy(rows[-1])
            change(bad["events"][0]["agent_b"])
            with self.assertRaises(ValueError):
                service.summarize(p,pin,rows[:-1]+[bad])
        good=service.summarize(p,pin,[capture(p,pin,i) for i in range(16)])["runs"]
        good[5]["on_time_service"]=False
        self.assertFalse(M["Screen"].outcome(good,p)["screen_pass"])

    def test_power_sampling_preload_depth(self):
        service,p,pin=screen()
        rows=[capture(p,pin,i) for i in range(5)]
        for change in (lambda r:r["marker"]["preload"].update(allocated_bytes=512*46080),
                      lambda r:r["marker"]["preload"].update(retained_bytes=1),
                      lambda r:r["marker"]["after"].update(peak_resident_bytes=12<<30),
                      lambda r:r["marker"]["decoders"][0].update(depth=1),
                      lambda r:r["events"][0].update(owner_denied=False),
                      lambda r:r["trace"].update(power_end="Battery Power"),
                      lambda r:r.update(swap_after=1),lambda r:r.update(arm="one")):
            bad=deepcopy(rows[-1])
            change(bad)
            with self.assertRaises(ValueError):
                service.summarize(p,pin,rows[:-1]+[bad])


if __name__=="__main__":
    unittest.main()
