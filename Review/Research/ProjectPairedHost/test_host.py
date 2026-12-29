"""Small in-memory checks. No build, checkpoint reads, capture directory or launch."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

S = runpy.run_path(str(Path(__file__).with_name("stage.py")))
need,mock,commands = (S[k] for k in ("need","mock","commands"))
C = S["C"]
PROOF = "9b6c8f1fcf08752cead6ba46c8b6af9e66669562cd7307e654f106f55d3a8f0c"


def check(doc,i):
    """Independent structural checks for synthetic commands. Real runs require external pins."""
    fixed = mock(i)
    need(set(doc)==set(fixed),"shape")
    for key in ("run","arm","fault","order","n","schema","profile","checkpoint_sha256","manifest_sha256"):
        need(doc[key]==fixed[key],"identity")
    c = doc["counts"]
    f = doc["fault"]
    physical = 2 if doc["arm"]=="serial" else int(f!="veto")
    guard = 1 if f in ("veto","cancel") else 2 if f=="revoke" else 0
    pending = (3 if physical else 0) & ~(guard if f=="cancel" else 0)
    accepted = pending & ~guard
    need(set(c)==set(fixed["counts"]) and c["revoked_mask"] == guard and
         c["accepted_mask"]==accepted and c["staged_mask"]==pending,"denial")
    need(c["submitted"]==physical==c["drained"]==len(doc["commit_ns"])==len(doc["drain_ns"])
         and c["discarded"]==int(not physical) and c["published"]==c["retries"]==0
         and c["wrapped"]==c["returned"]==720 and c["unmapped"]==480,"drain")
    need(c["callbacks"]==44+int(bool(accepted&1))+int(bool(accepted&2)),"callback count")
    branches = doc["branches"]
    timeline = [doc["start_ns"],doc["ready_ns"]]
    need(len(branches)==2 and branches[0]["control_sha256"]!=branches[1]["control_sha256"],"identity")
    for s,b in enumerate(branches):
        length = 22+int(bool(accepted & (1<<s)))
        need(b["slot"]==s and b["prompt_sha256"]==C["PROMPTS"][s] and
             b["case"]==("agent_a","agent_b")[s],"slot")
        need(b["control_ids"]==C["IDS"][s][:22] and b["ids"]==C["IDS"][s][:length] and
             len(b["control_ns"])==22 and len(b["callback_ns"])==length,"prediction")
        need(b["active_tokens"]==8191+length and
             b["held_sha256"]==b["prepared_sha256"]==b["control_sha256"] and
             (b["active_sha256"]==b["held_sha256"])==(length==22),"held state")
        timeline.extend(b["control_ns"])
    timeline += branches[0]["callback_ns"][:22]+branches[1]["callback_ns"][:22]+[doc["begin_ns"]]
    for a,b in zip(doc["commit_ns"],doc["drain_ns"]):
        timeline += [a,b]
    timeline += branches[0]["callback_ns"][22:]+branches[1]["callback_ns"][22:]+[doc["end_ns"]]
    need(all(type(t) is int and t>0 for t in timeline) and timeline==sorted(set(timeline)),"ordering")
    bank = 2560*40*8*(64+4+4)*2
    held = 6144*46080+2*bank
    need(doc["memory"]==dict(held_bytes=held,prepared_bytes=2*bank,writer_bytes=2*bank,
         reserve_bytes=bank,required_bytes=held+5*bank,scratch_bytes=23101440,
         retiring_bytes=0,credited_bytes=0),"debit")


def trace(order,fault):
    """CPU ownership markers only. Exercise last-word feedback and discard eligibility."""
    slots = [[C["IDS"][s][21],-1-s,-1-s] for s in (0,1)]
    results = {}
    for slot in order:
        # Synthetic address projection. A and B differ in seed AND result.
        results[slot] = {23:18,17:22}[slots[slot][0]]
        slots[slot][1] = results[slot]
    if fault=="veto":
        return {},{}
    accepted = dict(results)
    if fault=="cancel":
        del accepted[0]
    if fault=="revoke":
        del accepted[1]
    return results,accepted


class Wire(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(commands()),10)
        self.assertEqual(len(set(tuple(c) for c in commands())),10)
        old,new,total = 0,0,0
        for i,job in enumerate(commands()):
            doc=mock(i)
            check(doc,i)
            _,accepted=trace((0,1) if job[3]=="ab" else (1,0),job[4])
            for s,b in enumerate(doc["branches"]):
                old+=len(b["control_ids"])
                new+=len(b["ids"])
                self.assertEqual(b["ids"][22:],[] if s not in accepted else [accepted[s]])
            total+=doc["counts"]["submitted"]
        self.assertEqual((old,new,total),(440,452,10))
        for i in (-1,10,False):
            with self.assertRaises(ValueError):
                mock(i)

    def test_negative_receipts(self):
        for i,mutate in [
            (2,lambda r:r.update(checkpoint_sha256="d"*64)),
            (1,lambda r:r["branches"].reverse()),
            (6,lambda r:r["branches"][0]["ids"].append(18)),
            (9,lambda r:r["branches"][1].update(active_tokens=8214)),
            (0,lambda r:r["branches"][0]["ids"].__setitem__(-1,22)),
            (1,lambda r:r["branches"][1]["callback_ns"].__setitem__(-1,330)),
            (8,lambda r:r["branches"][1].update(held_sha256="d"*64)),
            (3,lambda r:r["counts"].update(returned=719)),
            (4,lambda r:r["counts"].update(submitted=1)),
            (5,lambda r:r["counts"].update(retries=1)),
            (7,lambda r:r["memory"].update(required_bytes=872939520)),
            (2,lambda r:r["memory"].update(credited_bytes=1))]:
            doc=mock(i)
            mutate(doc)
            with self.assertRaises(ValueError):
                check(doc,i)

    def test_native_row_canaries(self):
        # Reuse one scaled physical row at a time for the two halves, all
        # 480 planes and all eight heads. Never allocate a full cache.
        for s in (0,1):
            for plane in range(240):
                width=64 if plane%3==0 else 4
                self.assertEqual(8*2560*width % 16384,0)
                for head in range(8):
                    region=bytearray([106+s])*(width*3)
                    tag=(s*97+head+plane)%256
                    region[:width]=bytes([tag])*width
                    for part in (0,1):
                        dest=((2*head+part)//2*2560 + 8213-6144)*2 + part
                        start=dest*(width//2)-(head*2560+2068)*width
                        region[start:start+width//2]=bytes([18+4*s])*(width//2)
                    self.assertEqual(region,bytes([tag])*width+bytes([18+4*s])*width+
                                     bytes([106+s])*width)

    def test_native_extra_pages(self):
        bank=sum(8*2560*(64 if i%3==0 else 4) for i in range(240))
        self.assertEqual(bank,117964800)
        self.assertEqual(6144*46080+7*bank,1108869120)
        self.assertEqual(1108869120+(4+1)*240*16384,1128529920)
        self.assertLess(1128529920,2560<<20)

    def test_build_object_receipt(self):
        stage={"proofs":S["PROOFS"]}
        doc=dict(schema=1,stage_sha256=S["digest"](S["encode"](stage)),binary="a"*64,
                 objects={k:"b"*64 for k in S["OBJECTS"]},
                 release={k:"c"*64 for k in S["R"]["RELEASE"]},release_rechecked=True)
        S["validate_build"](doc,stage)
        for mutation in (lambda r:r.update(binary="0"*64),lambda r:r["objects"].pop("Host.cpp.o"),
                         lambda r:r.update(release_rechecked=False),
                         lambda r:r.update(stage_sha256="c"*64),
                         lambda r:r["release"].pop("Cmlx.o")):
            changed=deepcopy(doc)
            mutation(changed)
            with self.assertRaises(ValueError):
                S["validate_build"](changed,stage)


class Sources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw, cls.manifest=S["compose"]()
        cls.files={k:v.decode() for k,v in raw.items()}

    def test_exact_stage_inventory(self):
        self.assertEqual(S["digest"](S["encode"](self.manifest)),PROOF)
        self.assertEqual(self.manifest["parent"],S["PARENT"])
        self.assertFalse(self.manifest["production"])
        self.assertEqual(self.manifest["commands"],commands())
        actual={name.split("/")[-1]+".o" for name in self.files if name.endswith((".mm",".cpp"))}
        self.assertEqual(actual,set(S["OBJECTS"]))
        self.assertFalse(any("DeviceKeys" in src for src in self.files.values()))

    def test_unchanged_reader_and_kernel(self):
        path=S["KIT"]+"ProjectReader.swift"
        frozen=(S["ROOT"]/path).read_text()
        new=self.files[path]
        self.assertTrue(new.startswith(frozen))
        step=S["P"]["chunk"](frozen,"        let tail = try ProjectTail(project: mapping,",
                             "        let digest = audit ? try branch.digest(mapping) : nil")
        self.assertEqual(new.count(step.rstrip()),2)
        self.assertNotIn("branches[agent] =",new[len(frozen):])
        src=S["P"]["sources"](S["ROOT"])
        metal=self.files[S["CORE"]+S["P"]["METAL"]]
        scratch,encoder=S["P"]["stock"](src[S["P"]["METAL"]].decode())
        self.assertEqual(metal.count(scratch),2)
        self.assertEqual(metal.count(encoder),1)
        for path in ("Metal/LongContext.hpp","Metal/ProjectAttention.hpp"):
            self.assertEqual(self.files[S["CORE"]+path],src[path].decode())

    def test_guarded_sequences(self):
        native=self.files[S["CORE"]+"Host.cpp"]
        metal=self.files[S["CORE"]+S["P"]["METAL"]]
        reader=self.files[S["KIT"]+"ProjectReader.swift"].split("func pairTrial(")[1]
        entry=self.files[S["HOST"]+"Probe.swift"]
        for text,anchors in (
            (entry,("commands.contains(", "try bytes(", "lease.fingerprint()", "try await ProjectReader(",
                    "reader.pairTrial(", "vm.ledger_phys_footprint_peak", 'report["end_ns"]', "try ack()")),
            (reader,("try generate(", "try enter(owner)", "try admit(", "try pairPrepare(",
                     "osc_pair_open(", "compare: false", "osc_pair_run(", "compare: true",
                     "try pairDigest(", "let unmapped = osc_pair_close(")),
            (native,("const auto o=oscilla::pairedReplacement(", "c.track->drained()", "c.accept()")),
            (metal,("if (owner.separate())", "writer->submit(", "writer->wait(0)", "->encodeLane(",
                    "owner.maySubmit(q0))", "owner.willCommit()", "[cb commit]", "owner.submitted()",
                    "[cb waitUntilCompleted]", "owner.completed()", "owner.stageIfCurrent("))):
            indices=[text.index(anchor) for anchor in anchors]
            self.assertEqual(indices,sorted(set(indices)))
        self.assertIn("try phCheck(unmapped == 480",reader)
        self.assertIn("if (fault==2) receipt.denied |= 1",native)
        self.assertIn("if (fault==3 && s==0) receipt.denied |= 2",native)

    def test_new_lane_control_challenges(self):
        metal=self.files[S["CORE"]+S["P"]["METAL"]]
        self.assertIn("t[2] == UINT32_MAX-w.slot",metal)
        self.assertIn("token->release(p,n)",metal)
        marker=self.files[S["CORE"]+"PairWatch.hpp"]
        self.assertIn("book->state[slot] != 1",marker)
        self.assertIn("book->state[slot] != 2",marker)
        self.assertIn("!bad && returned == 720",marker)
        self.assertIn("std::chrono::seconds(5)",marker)


if __name__=="__main__":
    unittest.main()
