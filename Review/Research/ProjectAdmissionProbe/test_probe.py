"""Model-free regression. All added observations and map lengths are fictitious."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = ROOT.parent/"project-warm-interactive"
M = runpy.run_path(str(HERE/"study.py"))
G,Q,L,Probe,Study = (M[k] for k in ("G","Q","L","Probe","Study"))
CTX = [runpy.run_path(str(ROOT/"scripts/project/registration.py"))]
FAKE = [4_499_999_999,3_800_000_001]
PANELS = {
    8192: ("w-screen-8192-02","26719f9bed368621de5cae62b1a763bf8c4433cd163da7ce1202735cdfa10016"),
    32704: ("w-screen-32704-01","681290a37af501cf0627142fbaf3c021f048c5af0ad0b0c1cf992efbed27a3d9"),
}


def fake(event,warm):
    """Derive simulated native inputs from the original jobs, independent of check.request."""
    samples = []
    for slot,key in enumerate(("agent_a","agent_b","chat")):
        j = event[key]
        if not j:
            continue
        b = j["admission"]
        prefix = 0
        if slot and event["agent_a"] and j["begin_ns"]>=event["agent_a"]["return_ns"]:
            prefix = event["agent_a"]["admission"]["candidate"]
        def record(kind,left,right,**extra):
            t = (left+right)//2
            samples.append(dict(kind=kind,slot=slot,start_ns=t,end_ns=t+1,active_bytes=120,
                                cache_bytes=1,peak_bytes=130,**extra))
        q = dict(work=(1,0,3)[slot],prompt=j["active_tokens"]-len(j["ids"])+1,
                 output=j["limit"],shared=b["shared_rows"],candidate=b["shared_rows"] if not slot else 0,
                 page=b["page"],prefix=prefix,private=b["held"]-prefix-b["paused"],
                 flight=b["paused"],limit=b["limit"],reserve=b["reserve"])
        k = {key:b[key] for key in ("held","candidate","chunk","tail","extra","peak","required")}
        record("admit",j["begin_ns"],j.get("opened_ns",j["first_ns"]),input=q,decision=dict(k,accepted=True))
        record("return",j["end_ns"],j["return_ns"])
        if j.get("resume_ns"):
            record("resume",event["chat"]["return_ns"],j["resume_ns"])
    samples.sort(key=lambda s:s["start_ns"])
    warm["metrics"] = dict(schema=1,page_bytes=16384,shard_bytes=list(FAKE),
                           mapped_bytes=[(b+16383)&~16383 for b in FAKE],samples=samples)


def panel(n):
    label,stamp = PANELS[n]
    folder = ROOT/"docs/prefill/project-cycle2/evidence"/label/"data"
    load = lambda name,pin: CTX[0]["parse"](L["read"](folder,name,pin))
    reg = load("registry.json",stamp)
    plan = load("plan.json",reg["pin"])
    plan["commands"],plan["arms"] = Probe.schedule(n,"observe")
    plan.update(profile="observe",additional=dict(shard_bytes=FAKE))
    rows = []
    for i,key in enumerate(("00.json","03.json","04.json")):
        item = load(key,reg["files"][key])
        cmd = plan["commands"][i]
        event,marker = item["events"][0],item["marker"]
        assert (event["mode"],event["value"],item["arm"])==(cmd[2],int(cmd[3]),"two")
        # Reuse only archived original controls and clocks. Never write synthetic evidence.
        item["index"] = i
        item["trace"]["command"] = cmd
        event["run"] = marker["run"] = cmd[1]
        fake(event,marker)
        rows.append(item)
    return plan,reg["pin"],rows


def verify(plan,item):
    return Probe.verify(CTX,plan,item["events"][0],item["marker"],item["trace"]["command"],
                        item["arm"],item["ack_ns"])


class ProbeTest(unittest.TestCase):
    def test_shard_registration_follows_only_the_bound_pair(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp).resolve()
            profile=root/"Qwen3-14B-4bit-128K"
            peer=root/"Qwen3-14B-4bit-aligned"
            profile.mkdir()
            peer.mkdir()
            names=[f"model-{i:05}-of-00002.safetensors" for i in (1,2)]
            for i,name in enumerate(names):
                (peer/name).write_bytes(b"x"*(i+1))
                (profile/name).symlink_to(Path("..")/peer.name/name)
            direct=M["shard_stamps"](peer)
            linked=M["shard_stamps"](profile)
            self.assertEqual([s[:5] for s in linked],[s[:5] for s in direct])
            self.assertEqual([s[2] for s in linked],[1,2])
            first=profile/names[0]
            first.rename(profile/"previous")
            first.symlink_to(Path("..")/peer.name/first.name)
            self.assertNotEqual(linked,M["shard_stamps"](profile))
            for target in (peer/first.name,Path("..")/peer.name/names[1],Path("previous")):
                first.unlink()
                first.symlink_to(target)
                with self.assertRaisesRegex(ValueError,"unregistered"):
                    M["shard_stamps"](profile)
            first.unlink()
            first.write_bytes(b"x")
            with self.assertRaisesRegex(ValueError,"mixed"):
                M["shard_stamps"](profile)
            first.unlink()
            first.symlink_to(Path("..")/peer.name/first.name)
            (peer/first.name).unlink()
            (peer/first.name).hardlink_to(peer/names[1])
            with self.assertRaisesRegex(ValueError,"aliased"):
                M["shard_stamps"](profile)

    def test_plan(self):
        p = Study(CTX)
        p.bind(FAKE)
        with self.assertRaises(ValueError):
            p.bind(FAKE[::-1])
        for v in ([True,1],[0,100],[2**34,1],[1],[1,2,3]):
            with self.assertRaises(ValueError):
                Q["sizes"](v)
        self.assertEqual(Probe.options("two"),dict(OS_PROJECT_WARM="1",OS_PROJECT_WARM_RING="two",
                         OS_PROJECT_ADMISSION_PROBE="1",OS_REQUIRE_POWER="1"))
        for func,args in [(Probe.options,("one",)),(Probe.schedule,(8192,"screen")),
                          (Probe.schedule,(32768,"observe"))]:
            with self.assertRaises(ValueError):
                func(*args)
        self.assertEqual(Probe.files()["warm"]["policy"], M["WARM"])

    @unittest.skipUnless(PARENT.is_dir(),"supply the pinned a311ca2 sibling for source checks")
    def test_source(self):
        inventory = G["inventory"](PARENT)
        generated = G["compose"](inventory)
        receipt = G["receipt"](generated)
        self.assertEqual(L["C"]["native"](PARENT), G["BASE"])
        self.assertEqual(receipt["generator"],M["STAGER"])
        self.assertEqual(set(receipt["changed"]),{k for k,v in generated.items() if inventory.get(k)!=v})
        self.assertEqual(len(receipt["changed"]),6)
        self.assertEqual(generated[G["READER"]].count(b'.take("'),3)
        for phrase in (b"synchronize()",b"Memory.clearCache()",b"checkpoint()",b"try admit("):
            self.assertNotIn(phrase,generated[G["NEW"]])
            self.assertEqual(inventory[G["READER"]].count(phrase),generated[G["READER"]].count(phrase))
        for n in PANELS:
            for cmd in G["commands"](n):
                self.assertIn(json.dumps([str(n),*cmd]).encode(),generated[G["ENTRY"]])
        for data,fn in ((inventory,G["compose"]),(generated,G["receipt"])):
            with self.assertRaises(ValueError):
                fn(dict(data,**{G["READER"]:data[G["READER"]]+b" "}))

    def test_full_panels(self):
        for n in PANELS:
            p,pin,items = panel(n)
            report = Study(CTX).summarize(p,pin,items)
            summary = report["summary"]
            self.assertEqual(summary["all_correct"],7 if n==8192 else 5)
            self.assertEqual(summary["samples"],16)
            self.assertTrue(summary["clean_observation"])
            self.assertFalse(summary["eligible"] or summary["release_qualified"])
            self.assertIsNone(summary["allocation_bound_bytes"])
            idle,prompt,decode = [r["observation"] for r in report["runs"]]
            self.assertEqual(idle["flight_at_chat_bytes"],0)
            for o in (prompt,decode):
                self.assertEqual(o["flight_at_chat_bytes"],401080320 if n==8192 else 1533542400)
                self.assertEqual(o["final_active_delta_bytes"],259522560)
                self.assertEqual(o["peak_rise_across_chat_bytes"],0)
            self.assertFalse(Study(CTX).summarize(p,pin,items[:2])["summary"]["clean_observation"])
            with self.assertRaises(ValueError):
                Study(CTX).summarize(p,pin,[items[0],items[2]])

    def test_linked_receipts(self):
        encode,digest = L["encode"],L["digest"]
        p,_,items = panel(8192)
        p.update(study=Probe.name,sources=Probe.source)
        raw = {"plan.json":encode(p)}
        pin = digest(raw["plan.json"])
        records = {}
        for i,item in enumerate(items):
            item["pin"] = pin
            key = f"{i:02}.json"
            raw[key] = encode(item)
            records[key] = digest(raw[key])
        report = Study(CTX).summarize(p,pin,items)
        raw["verified.json"] = encode(report)
        reg = dict(files=records,schema=1,pin=pin,report_sha256=digest(raw["verified.json"]))
        raw["registry.json"] = encode(reg)
        stamp = digest(raw["registry.json"])
        self.assertEqual(len(Q["linked"](raw,pin,stamp)),3)
        for changed in raw:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                Q["linked"](dict(raw,**{changed:raw[changed]+b" "}),pin,stamp)
        with self.assertRaises(ValueError):
            Q["linked"](raw,pin[::-1],stamp)
        report["runs"][1]["observation"]["allocation_bound_bytes"] = 17
        raw["verified.json"] = encode(report)
        reg["report_sha256"] = digest(raw["verified.json"])
        raw["registry.json"] = encode(reg)
        with self.assertRaises(ValueError):
            Q["linked"](raw,pin,digest(raw["registry.json"]))

    def test_fallback_is_evidence_only(self):
        fixture = runpy.run_path(str(L["LIVE"]/"check_warm_test.py"))["fixture"]
        for n in PANELS:
            p,_,_ = panel(n)
            cmd = p["commands"][1]
            for route,phase in (("before_b","deferred"),("after_b","deferred"),
                                ("agent_b","decode"),("agent_a","prompt_ready")):
                e,_,m = fixture(n,route,phase,"deadline","two",deepcopy(p["controls"]))
                # The synthetic fixture has a zero-offset deadline. Shift later clocks as a unit.
                cut = e["opened_ns"]
                def shift(x):
                    if type(x) is dict:
                        return {k:shift(v) if not k.endswith("_ns") else shift_clock(v) for k,v in x.items()}
                    return [shift(v) for v in x] if type(x) is list else x
                def shift_clock(x):
                    if type(x) is list:
                        return [shift_clock(t) for t in x]
                    return x+250_000_000 if x and x>cut else x
                e,m = shift(e),shift(m)
                e.update(run=cmd[1],value=250,due_ns=cut+250_000_000)
                m.update(run=cmd[1],value=250)
                fake(e,m)
                result = Probe.verify(CTX,p,e,m,cmd,"two",m["after"]["at_ns"]+1)
                self.assertFalse(result["observation"]["route_observed"])
                self.assertEqual(result["observation"]["samples"],6 if phase=="deferred" else 7)

    def test_disclosures(self):
        p,pin,items = panel(8192)
        rows = Study(CTX).summarize(p,pin,items)["runs"]
        for k,v in (("lifetime_footprint_bytes",12<<30),("lifetime_rss_bytes",12<<30),
                    ("missed_polls",1),("swapouts",1),("sampled_below_12_gib",False)):
            altered = [dict(rows[0],**{k:v}),*rows[1:]]
            self.assertFalse(Probe.outcome(altered,p)["safety_checks"])
        items[1]["marker"]["after"]["active_mlx_bytes"] -= 1
        summary = Study(CTX).summarize(p,pin,items)["summary"]
        self.assertFalse(summary["clean_observation"])
        self.assertFalse(summary["final_deltas_match_private_kv"])

    def test_refuse_metrics(self):
        p,_,items = panel(32704)
        for key,val in (("schema",True),("shard_bytes",FAKE[::-1]),("mapped_bytes",FAKE),
                        ("page_bytes",4096),("samples",[]),("extra",1)):
            row = deepcopy(items[1])
            row["marker"]["metrics"][key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(p,row)
        for i,key,val in [(1,"input.flight",0),(1,"input.private",1533542400),(1,"input.prefix",1),
                          (0,"input.candidate",30720),(0,"decision.accepted",1),(1,"input.work",0),
                          (1,"input.output",7),(1,"input.reserve",0),(0,"decision.chunk",0),
                          (5,"input.prefix",30660*46080),(5,"input.private",2560*46080),
                          (1,"decision.peak",0),(1,"decision.required",2684354560),
                          (1,"active_bytes",True),(0,"cache_bytes",-1),(3,"kind","return"),
                          (3,"slot",1),(3,"start_ns",5),(4,"end_ns",2**63),(4,"peak_bytes",129),
                          (1,"active_bytes",131),(6,"peak_bytes",1<<39),(0,"address",1000)]:
            row = deepcopy(items[2])
            data = row["marker"]["metrics"]["samples"][i]
            *parent,leaf = key.split(".")
            for k in parent:
                data = data[k]
            data[leaf] = val
            with self.subTest(i=i,key=key), self.assertRaises(ValueError):
                verify(p,row)

    def test_original_checks_intact(self):
        p,_,items = panel(8192)
        for change in (
            lambda e,m: e.update(owner_denied=False),lambda e,m: e["agent_b"].update(reused=0),
            lambda e,m: m["preload"].update(retained_bytes=1),lambda e,m: e["chat"].update(ids=[]),
            lambda e,m: e["final"]["0"].update(cache_sha256="0"*64),lambda e,m: m.update(ring="one"),
            lambda e,m: m["decoders"][0].update(depth=1),lambda e,m: m["metrics"]["samples"].reverse(),
            lambda e,m: m["after"].update(at_ns=2**63),lambda e,m: m["metrics"]["samples"].pop()):
            row = deepcopy(items[2])
            change(row["events"][0],row["marker"])
            with self.assertRaises(ValueError):
                verify(p,row)


if __name__=="__main__":
    unittest.main()
