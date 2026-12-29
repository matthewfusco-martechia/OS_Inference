"""Only frozen public rows and clearly synthetic shared/receiver/packed evidence."""
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE / "review.py"))
A,B,T = M["NAMES"]
ROOT, G, K, W, X = (M[k] for k in ("ROOT","G","K","WARM","TRANSFER"))
D,E = M["digest"], M["compact"]


def fake_chain(folder, change=None):
    """Simulate *only* the adjunct evidence surface. Never valid for device registration."""
    p, old, _, _ = M["archive"](ROOT,G)
    cases, inputs, _ = M["references"](ROOT)
    v = M["helper"]("ProjectSharedPacked/verify.py",
                    "a267b98a08b7b4d40e2467ecca465ea90550f27875de37ed60e01c05dbe1e46d")
    prior = M["archive"](ROOT,K)[2]
    controls, natural = {}, {}
    for name, ix in ((A,14),(B,4),(T,5)):
        forced = cases[name]["anchors"]["k32"] if name != T else None
        first = M["prefix"](forced,True) if forced else p["original_controls"]["natural-"+T]["ids"]
        controls[name] = dict(forced=forced,natural=first,prompt=cases[name]["sha256"],source_index=ix)
        natural[name] = dict(ids=first,prompt_sha256=cases[name]["sha256"],
                             active_tokens=cases[name]["length"]+len(first)-1,
                             cache_sha256=D(("fake "+name).encode()))
    args, prev, shared = {}, {}, {}
    for arg, profile in zip(("shared","receiver","packed"),M["STAGES"]):
        directory = folder/profile
        directory.mkdir()
        files = {}

        def put(name,obj):
            b = E(obj)+b"\n"
            (directory/name).write_bytes(b)
            files[name] = D(b)
            return files[name]

        commands = M["schedule"](p["commands"],profile)
        plan = dict(profile=profile, commands=commands, n=M["N"], stage=M["STAGES"][profile],
            binary_sha256=D(("fake "+profile).encode()), checkpoint_sha256=M["MODEL"],
            inputs_sha256=inputs, fixture_hashes=p["fixture_hashes"], key_group=32,value_group=64,
            kv_bits=4,row_bytes=48640,prefix_rows=M["PUBLIC"],stop_inclusive=list(M["STOPS"]),
            max_tokens=64,profile_label=M["PROFILE"],release_qualified=False,timing_eligible=False)
        if arg == "shared":
            plan.update(controls=controls,source=dict(screen=M["INDEX"][K],smoke=M["INDEX"][G],**prior))
        else:
            plan["parent"] = dict(prev,controls=natural)
            if arg == "packed":
                plan["parent"].update(shared=shared)
                plan.update(order=M["PAIRS"],switch="OS_SHARED_PACKED")
        last = pin = put("plan.json",plan)
        for i,cmd in enumerate(commands):
            j, arm = M["PAIRS"][i] if arg=="packed" else (i,"stock")
            src = j if arg=="shared" else (3,4,5,8,8)[j]
            events = old(f"{src:02}.json")["events"]
            row = dict(index=i,pin=pin,trace=dict(command=cmd,binary_sha256=plan["binary_sha256"]),events=events)
            if arg=="packed":
                proj = v["expected"](j,arm)
                row.update(projection=proj,stderr_sha256=D(b"M5_SHARED_PACKED "+E(proj)+b"\n"))
            for seq,(e,name) in enumerate(zip(events,cmd[6:])):
                ids = list(natural[name]["ids"])
                if e["forced"]:
                    ids = ids + [220]*(64-len(ids)) if name==T else list(controls[name]["forced"])
                h = D(("fake forced "+name).encode()) if e["forced"] else natural[name]["cache_sha256"]
                start,end = e["first_ns"],e["last_ns"]
                ticks = [start+x*(end-start)//(len(ids)-1) for x in range(len(ids))]
                e.update(run=cmd[1],slot=M["NAMES"].index(name),case=name,ids=ids,cache_sha256=h,
                         active_tokens=e["length"]+len(ids)-1, token_times_ns=ticks,
                         prompt_sha256=cases[name]["sha256"])
                q = e["admission"]
                for key in q.keys()-{"limit","page","shared_rows"}:
                    q[key] = q[key]*19//18
                e["allocated_bytes"] = e["allocated_bytes"]*19//18
            final = M["snapshot"](events)
            for e in events:
                before = {key:item for key,item in final.items()
                          if key==str(events[0]["slot"]) or (key=="2" and e["priority"])}
                if e["contract"]:
                    e["contract"].update(before=before,after=before,admission=events[1]["admission"])
                if e["deferral"]:
                    e["deferral"].update(before=before,after=before,retained={k:v for k,v in before.items() if k!="0"})
                e["final"] = {k:v for k,v in final.items() if not e["deferral"] or k!="0"}
            if change:
                change(arg, i, row)
            put(f"{i:02}.started",dict(index=i,pin=pin,command=cmd,previous=last))
            last = put(f"{i:02}.json",row)
        stamp = D(E(files)+b"\n")
        prev = dict(pin=pin,stamp=stamp,stage=plan["stage"],binary=plan["binary_sha256"])
        if arg=="shared":
            shared = prev
        args[arg] = (directory,pin,stamp)
    return args


class Test(unittest.TestCase):
    def test_agent_error_not_last_code(self):
        doc = M["review"]()
        self.assertTrue(all(r is None for r in doc["k32_service"].values()))
        a = doc["references"]["agents"][A]
        self.assertEqual(a["g64"]["correct_positions"],0)
        self.assertEqual(a["g64"]["missing_codes"],["early","middle"])
        self.assertTrue(a["g64"]["last_slot_empty"])
        self.assertFalse(a["g64"]["last_code_missing"])
        self.assertTrue(a["k32"]["correct_stop"])
        self.assertEqual(a["first_different_id"],4)
        self.assertEqual(doc["references"]["agents"][B]["first_different_id"],31)

    def test_final_omission_is_not_always_absence(self):
        logs = M["review"]()["references"]["one_logbook"]
        o, s, e = [logs[x]["k32"] for x in ("original","sham","exchange")]
        self.assertEqual([x["visible_ids"] for x in (o,s,e)],[48,48,55])
        self.assertEqual([x["missing_codes"] for x in (o,s,e)],[["Elm"],["Birch"],[]])
        self.assertEqual([x["last_code_missing"] for x in (o,s,e)],[True,False,False])
        self.assertEqual([x["correct_stop"] for x in (o,s,e)],[False,False,True])

    def test_cancellation_not_completed(self):
        report = M["review"]()
        d = report["g64"]
        self.assertEqual(d[G]["totals"]["ids"],968)
        self.assertEqual(d[G]["aborted"]["retries"],3)
        for a in ("one","two"):
            self.assertEqual(d[W][a]["natural"]["correct_stop"],14)
        x = d[X]["transfer"]
        self.assertEqual((x["natural"]["correct_stop"],x["natural"]["turns"]),(4,7))
        self.assertEqual((x["aborted"]["cancelled"],x["aborted"]["cancelled_ids"]),(2,4))
        self.assertEqual([report["g64_by_task"]["natural"][name]["turns"] for name in (A,B,T)],[22,22,24])

    def test_forbid_uncommitted_chat_and_callback_drift(self):
        cases, inputs, _ = M["references"](ROOT)
        refs = M["archive"](ROOT,G)[0]["original_controls"]
        p,get,study,v = M["archive"](ROOT,X)
        for i, change in (
            (1,lambda x:x["chat"].update(ids=[19])),
            (2,lambda x:x["chat"]["ids"].__setitem__(3,24)),
            (2,lambda x:x["final"].update({"2":M["state"](refs["natural-"+T])})),
            (2,lambda x:x["probe"].update(direct_retries=1)),
            (0,lambda x:x[A].update(cache_sha256=refs["forced-"+A]["cache_sha256"]))):
            def altered(key):
                row = get(key)
                if key == f"{i:02}.json":
                    change(row["events"][0])
                return row
            with self.subTest(i=i), patch.dict(M["direct"].__globals__,archive=lambda *_:(p,altered,study,v)):
                with self.assertRaises(ValueError):
                    M["direct"](ROOT,X,cases,inputs,refs)

    def test_score_does_not_promote_suffix_or_cap(self):
        case = dict(field_names=["early"],expected=["111111"])
        ids = [16]*6
        q = M["score"]([151645]+ids+[220]*57,case,True)
        self.assertFalse(q["correct_stop"] or q["anywhere"])
        q = M["score"](ids+[220]*58,case,False)
        self.assertTrue(q["exact"])
        self.assertFalse(q["correct_stop"])
        q = M["score"]([16]*7+[220]+ids+[151645],case,False)
        self.assertTrue(q["fields"]["early"])
        self.assertFalse(q["raw_positions"]["early"])
        with self.assertRaises(ValueError):
            M["score"](ids+[151645,220],case,False)
        with self.assertRaises(ValueError):
            M["score"](ids+[151645,False]+[220]*56,case,True)
        with self.assertRaisesRegex(ValueError,"foreign ticket"):
            M["score"](ids+[151645]+[int(c)+15 for c in "275943"]+[220]*51,case,True)

    def test_three_optional_bundles(self):
        with TemporaryDirectory(dir=HERE) as folder:
            args = fake_chain(Path(folder))
            review = M["review"](**args)
            d = review["k32_service"]
            renderer=runpy.run_path(str(HERE.parent/"ProjectOutcomes/report.py"))["answer_service_rows"]
            panel=renderer(review)
            for name in ("Shared · stock","Reversed · stock","Fused trial · packed","Fused trial · stock",
                         "Cancelled IDs","Deferrals","Retries"):
                self.assertIn(name,panel)
            with self.assertRaises(ValueError):
                renderer(dict(review,release_qualified=True))
            k = d["sharedk32"]["arms"]["stock"]
            self.assertEqual((k["totals"]["ids"],k["aborted"]["cancelled_ids"]),(1017,4))
            self.assertEqual(k["natural/agent_b/after_release"]["correct_stop"],2)
            for branch in ("receiver","sharedpacked"):
                for v in d[branch]["arms"].values():
                    self.assertEqual(v["natural"]["ids"],189)
                    self.assertEqual(v["natural/agent_a/receiver"]["correct_stop"],1)
                    self.assertEqual(v["aborted"]["cancelled_ids"],8)
            with self.assertRaisesRegex(ValueError,"missing parent"):
                M["review"](receiver=args["receiver"])
            f,p,s = args["packed"]
            with self.assertRaisesRegex(ValueError,"changed evidence"):
                M["review"](**dict(args, packed=(f,p,"0"*64)))
            (f/"09.started").write_bytes((f/"08.started").read_bytes())
            with self.assertRaisesRegex(ValueError,"unlinked"):
                M["review"](**args)

    def test_adversarial_resealed_rows(self):
        for arg,i,edit in (
            ("shared",0,lambda r:r["events"][0]["ids"].__setitem__(63,22)),
            ("shared",6,lambda r:r["events"][2]["ids"].__setitem__(63,17)),
            ("shared",8,lambda r:r["events"][0]["contract"]["ids"].__setitem__(0,22)),
            ("shared",9,lambda r:r["events"][1]["deferral"].update(callbacks=1)),
            ("shared",12,lambda r:r["events"][0]["final"].update({"0":{}})),
            ("receiver",1,lambda r:r["events"][0].update(cache_sha256="0"*64)),
            ("receiver",4,lambda r:r["events"][1].update(reused=0)),
            ("receiver",4,lambda r:r["events"][0]["contract"]["after"].update({"0":{}})),
            ("packed",7,lambda r:r["projection"].update(arm="stock")),
            ("packed",8,lambda r:r["events"][1].update(prompt_sha256="1"*64))):
            with self.subTest(arg=arg,i=i), TemporaryDirectory(dir=HERE) as folder:
                def change(x,j,r):
                    if (x,j)==(arg,i):
                        edit(r)
                args = fake_chain(Path(folder),change)
                with self.assertRaises(ValueError):
                    M["review"](**args)


if __name__ == "__main__":
    unittest.main()
