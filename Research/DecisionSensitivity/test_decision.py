"""Synthetic owner envelopes and static checks. No data, prompt or subject lookup."""
from copy import deepcopy
from pathlib import Path
import runpy
import sys
import unittest

HERE=Path(__file__).resolve().parent
if __name__=="__main__":
    def offline(event,args):
        if event.startswith(("subprocess.","socket.")):
            raise AssertionError("no external calls")
        if event=="open":
            p=Path(str(args[0]))
            if p.suffix==".json":
                require_summary=p.name in ("verified.json","index.json") and p.parent.name in A["INDEX"]
                if not require_summary or p.parent.parent!=A["BANK"]:
                    raise AssertionError("unapproved JSON")
            if p.suffix in (".jsonl",".safetensors",".bin",".npz"):
                raise AssertionError("no inputs")
    sys.addaudithook(offline)

R=runpy.run_path(str(HERE/"review.py"))
A,G,X,F=R["A"],R["G"],R["X"],R["F"]
pin=G["pin"]
factory=G["FOLDER"]/"test_repair.py"
G["checked"](factory,"e00c6436dc6daf7f9cdf369660e6f69bb46ea36d5e94542a70d5304a546fa3ba")
base=runpy.run_path(str(factory))
STAGE=pin("fixture")
SIZES=base["sizes"]
GOLD=[str(100000+i) for i in range(8)]
LABELS=[f"L{i}" for i in range(8)]


def answer(fields):
    visible=[220 if c==" " else int(c)+15 for c in " ".join(fields)]
    return (visible+[151645]+[740]*64)[:64]


WRONG=answer(GOLD[:6]+["700007"])
RIGHT=answer(GOLD)


def logits(ids,style="stock"):
    # Synthetic logits. Both first and second place have strictly positive scores.
    choices=R["P"]["ALLOWED"]
    words={t:0 for t in choices}
    words.update({16:0x4000,18:0x4040,22:0x4080})
    if style=="correct":
        words[16]=0x40a0
    elif style=="other":
        words[18]=0x40a0
        words[16]=0x4090
    elif style=="tie":
        words[16]=0x4080
    elif style=="near":
        words[16]=0x4060
    cuts=sorted(set(words.values()),reverse=True)
    band=[0]*(len(cuts)*2+1)
    band[-2]=151936-len(choices)
    v=list(words.values())
    selected=[[t,b,sum(x>b for x in v),sum(x==b for x in v)+(band[-2] if not b else 0)]
              for t,b in words.items()]
    return dict(index=42,step=41,ring=2,witness=[32745,32746,4294967295,0,ids[42],ids[41],ids[42]],
                cpu_argmax=ids[42],finite=151936,selected=selected,bands=band,
                outside_first=0,outside_max=0,payload_sha256=pin(("logits",style)))


def fixture(after=RIGHT,style="correct"):
    rows=[]
    for i,role in enumerate(G["ROLES"]):
        ids=deepcopy(WRONG if i<2 else after)
        row=base["trace"](12+i,ids)
        row.update(stage=STAGE,index=i,profile=G["PROFILE"],supervised=True,
                   assisted=False,supplied_history=False,full_scan_clean=True,
                   primary=A["score"](ids,LABELS,GOLD))
        pkt=row["packet"]
        s=pkt["state"]
        s["probe"]=dict(prompt=s["prefill"]["sha256"],step=41,index=42,input_position=32745,
                        prior_bytes=41*48640,layer0_bytes=1216,prior=pin("prior"),layer0=pin("a"))
        if i%2:
            s["observer"]=logits(ids,"stock" if i==1 else style)
        side=pkt["layer"]["repair"]
        side.update(profile=G["PROFILE"],visited=X["GROUPS"] if i else 0,
                    applied=sum(side["changed"]) if i>=2 else 0,sampled=i%2,input_query=pin('query') if i%2 else '')
        rows.append(row)
    packet=rows[1]["packet"]
    rank,runner=R["rank"](packet["state"]["observer"],WRONG)
    ref=dict(ids=WRONG,names=LABELS,target=GOLD,prompt=G["PROMPT"],
             prefill=packet["state"]["prefill"]["sha256"],final=packet["state"]["final"]["sha256"],
             decision=dict(selected=list(rank.values()),runner_up_bf16=runner,
                           payload_sha256=packet["state"]["observer"]["payload_sha256"]))
    return rows,ref


def result(pair):
    return R["_review"](pair[0],STAGE,SIZES,pair[1])


class ClosedEvidence(unittest.TestCase):
    def test_indices(self):
        ref,summary=A["frozen"]()
        self.assertEqual((summary["correct_prefix"],summary["first_stop"]),(42,48))
        self.assertEqual((summary["stock_target_rank"],summary["stock_target_gap"]),(3,-4.5))
        self.assertEqual(summary["final64_values_only_differing_indices"],[63])
        self.assertEqual(summary["final64_values_changed_final_planes"],234)
        self.assertEqual(len(summary["holds"]),4)
        self.assertFalse(summary["isolated_positive_demonstrated"])
        self.assertEqual(ref["grade"]["correct_positions"],6)
        with self.assertRaises(KeyError):
            A["read"]("unregistered")

    def test_forged_result(self):
        bank={k:A["read"](k) for k in A["INDEX"]}
        for study,idx,key,value in (("tailv-01",2,"visible_ids",55),("choice-01",4,"exact",False),
                ("order-01",2,"correct_positions",7),("oldv-01",0,"failures",[])):
            with self.subTest(study=study):
                altered=deepcopy(bank)
                altered[study]["cases"][idx][key]=value
                with self.assertRaises(ValueError):
                    A["link"](altered)


class Source(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.new,cls.m=G["compose"]()
        cls.old,cls.f=G["T"]["compose"]()

    def read(self,k):
        return self.new[k].decode()

    def test_scope(self):
        self.assertEqual(pin(self.f),G["PARENT"])
        self.assertEqual(pin(self.m),pin(G["compose"]()[1]))
        self.assertEqual(len(self.new),13)
        self.assertEqual(sum(self.old[k]!=self.new[k] for k in self.old),5)
        self.assertFalse(self.m["launch_allowed"])
        self.assertEqual(self.m["sequence"],[("sham",k) for k in G["ROLES"]])
        self.assertEqual(self.m["release"],self.f["release"])
        self.assertEqual(self.m["objects"],self.f["objects"])
        self.assertEqual(self.m["commands"][-1][-1],"decision-41")
        for env in self.m["conditions"]:
            self.assertEqual((env["OS_DECISION_PROBE"],env["OS_VALUE_CASE"]),("41-only","sham"))
        for k,digest in G["S"]["PROMPTS"].items():
            for key in (G["READER"],G["COMMAND"]):
                self.assertEqual(digest in self.read(key),k=="sham")
        with self.assertRaises(ValueError):
            G["S"]["bind"](G["compose"],PARENT=pin("other"))()

    def test_single_decode_switch(self):
        backend=self.read(G["CORE"]+"Metal/MetalBackend.mm")
        self.assertEqual(backend.count("if (corrections && step==41u)"),1)
        self.assertEqual(backend.count("if (observe && step == 41)"),1)
        self.assertIn("Ref(taps,1023360u+(i==0u ? 4u:0u))",backend)
        self.assertIn("uint32_t(applyV)",backend)
        self.assertIn("if step != 41",self.read(G["READER"]))
        path=G["CORE"]+"Metal/LongContext.hpp"
        prior=self.old[path].decode()
        new=self.new[path].decode()
        self.assertTrue(new.startswith(prior.split("kernel void repair_")[0]))
        for name in ("osc_cache_attention4_gqa5","osc_watch_packed"):
            kernel=G["T"]["N"]["kernel"]
            self.assertEqual(kernel(new,name),kernel(prior,name))
            test=kernel(new,"repair_"+name)
            self.assertIn("length != 32746u",test)
            self.assertIn("device const uint *gate",test)
            self.assertIn("applyValue ? as_type<float>(bits) : raw",test)
            self.assertLess(test.index("if (source)"),test.index("const uint bits = word"))
            self.assertLess(test.index("const uint bits = word"),test.index("acc[i] = acc[i] * prev"))
        self.assertNotIn("words[4] == Int(ids[43])",self.read(G["READER"]))

    def test_snapshot_and_slack(self):
        reader=self.read(G["READER"])
        self.assertLess(reader.index("try native(tail)"),reader.index("let preceding = tail.boundary"))
        self.assertIn("includeCurrent && slot.layer != 0",reader)
        self.assertIn("let start = includeCurrent ? 41 * slot.width : 0",reader)
        self.assertIn("if prompt && step == 41",reader)
        self.assertIn("guard (0..<4).allSatisfy({ total($0)==0 })",reader)
        self.assertIn("1023488 + (audit ? 10240 : 0)",reader)
        self.assertIn("firstQuery[offset] = as_type<ushort>(operand)",self.read(G["CORE"]+"Metal/LongContext.hpp"))
        self.assertLess(1023488+10240,1048576-40)
        self.assertLess(1023360+8,1023488)
        self.assertEqual(40*24576+40*63*16,1023360)
        self.assertLess(1023360+4,1048576-40)
        self.assertEqual(8*sum([64,8,8,64,4,4]),1216)

    def test_single_writer_and_gate_bits(self):
        addresses=[128*(5*h+i)+4*lane+j for h in range(8) for i in range(5)
                   for lane in range(32) for j in range(4)]
        self.assertEqual(sorted(addresses),list(range(5120)))
        for role in G["ROLES"][1:]:
            obs=int(role in ("shadow","observed"))
            act=int(role in ("change","observed"))
            flags=[0x56460000+act+4*obs+2*(i==0) for i in range(40)]
            self.assertEqual([i for i,f in enumerate(flags) if f&6==6],[0] if obs else [])
            self.assertTrue(all(f&1==act for f in flags))
        kernel=self.read(G["CORE"]+"Metal/LongContext.hpp")
        self.assertEqual(kernel.count("if (block == 0u && (flag & 6u) == 6u)"),2)
        self.assertEqual(kernel.count("q[i][j] = scale * float(operand)"),2)

    def test_missing_source_anchor(self):
        with self.assertRaises(ValueError):
            G["backend"](self.old[G["CORE"]+"Metal/MetalBackend.mm"].decode().replace("step == 42","step == 40"))


class Outcome(unittest.TestCase):
    def test_real_winner_distinct_from_full_answer(self):
        r=result(fixture())
        o=r["observation"]
        self.assertEqual(o["decision"],"unique_expected")
        self.assertTrue(o["directional_evidence"] and o["correct_whole_prefix"])
        self.assertEqual((o["first_changed_id"],o["fields"],o["stop_index"]),(42,8,55))
        self.assertFalse(r["launch_allowed"] or o["free_repair_qualified"] or r["unassisted_control_credit"])
        for prefix in (GOLD[:6]+["108989"],GOLD[:7]):
            o=result(fixture(answer(prefix)))["observation"]
            self.assertTrue(o["directional_evidence"])
            self.assertFalse(o["strict_stopped"] or o["correct_whole_prefix"])
            self.assertEqual(o["seventh_field"],prefix==GOLD[:7])

    def test_no_effect_preserves_failure(self):
        record=result(fixture(WRONG,"stock"))
        r=record["observation"]
        self.assertTrue(record["complete"])
        self.assertEqual(r["decision"],"unchanged_wrong")
        self.assertEqual((r["all64_difference_count"],r["post_both_stops_difference_count"]),(0,0))
        self.assertEqual((r["stop_index"],r["fields"]),(48,6))
        self.assertFalse(r["payload_changed"] or r["directional_evidence"])

    def test_margin_movement_and_other_wrong_winner(self):
        r=result(fixture(WRONG,"near"))["observation"]
        self.assertGreater(r["delta_vs_control"],0)
        self.assertIsNone(r["first_changed_id"])
        self.assertFalse(r["directional_evidence"])
        y=answer(GOLD[:6]+["300000"])
        r=result(fixture(y,"other"))["observation"]
        self.assertGreater(r["target_minus_stock"],0)
        self.assertEqual(r["decision"],"different_wrong")
        self.assertLess(r["target_minus_winner"],0)
        self.assertFalse(r["directional_evidence"])

    def test_tie_uses_real_greedy_but_withholds_direction(self):
        r=result(fixture(RIGHT,"tie"))["observation"]
        self.assertEqual((r["decision"],r["tie_count"]),("tied_expected",2))
        self.assertTrue(r["strict_stopped"])
        self.assertFalse(r["directional_evidence"])
        with self.assertRaises(ValueError):
            result(fixture(WRONG,"tie"))

    def test_after_stop_does_not_rescue_miss(self):
        y=WRONG.copy()
        y[49:56]=RIGHT[49:56]
        r=result(fixture(y,"stock"))["observation"]
        self.assertEqual((r["fields"],r["stop_index"],r["first_changed_id"]),(6,48,49))
        self.assertFalse(r["seventh_field"] or r["eighth_field"] or r["strict_stopped"])
        self.assertGreater(r["all64_difference_count"],0)
        self.assertEqual(r["all64_difference_count"],r["post_both_stops_difference_count"])
        r=result(fixture(RIGHT[:55]+[220]*9))["observation"]
        self.assertIsNone(r["stop_index"])
        self.assertFalse(r["strict_stopped"] or r["correct_whole_prefix"])

    def test_partial_failure_is_terminal(self):
        rows,ref=fixture()
        for i in range(4):
            self.assertIsNone(result((rows[:i],ref))["observation"])
            rec={k:rows[i][k] for k in ("index","stage","name","profile","role","prompt")}
            rec["failure"]="orphan"
            held=rows[:i]+[rec]
            r=result((held,ref))
            self.assertEqual((r["held"],r["spent"]),("orphan",i+1))
            self.assertIsNone(r["observation"])
            with self.assertRaises(ValueError):
                result((held+[rows[i]],ref))

    def test_confounds(self):
        rows,ref=fixture()
        for i,path,value in ((1,"packet.state.observer.payload_sha256",pin("bogus")),
                (2,"packet.state.probe.prior",pin("other")),(1,"packet.state.probe.layer0",pin("cross")),
                (3,"packet.state.probe.input_position",32746),(2,"packet.layer.repair.visited",X["GROUPS"]*63),
                (3,"packet.layer.repair.input_query",pin("changed")),(3,"packet.layer.repair.sampled",0),(1,"packet.layer.repair.applied",1),
                (2,"packet.layer.repair.before",pin("change")),(3,"packet.state.observer.step",42),
                (0,"profile",G["OLD"]),(3,"packet.state.observer.ring",0),(3,"packet.state.observer.cpu_argmax",23),
                (2,"primary.exact",False),(3,"primary.visible_ids",64),(1,"supplied_history",True),
                (1,"assisted",True),(2,"full_scan_clean",False),(2,"supervised",False),(3,"elapsed_ns",45),
                (2,"ledger_peak",12),(2,"process_peak",12<<30),(2,"packet.layer.source",pin("drift"))):
            changed=deepcopy(rows)
            elem=changed[i]
            parts=path.split(".")
            for field in parts[:-1]:
                elem=elem[field]
            elem[parts[-1]]=value
            with self.subTest(path=path),self.assertRaises(ValueError):
                result((changed,ref))

    def test_wrong_history_and_forced_tail(self):
        ids=RIGHT[:]
        ids[41]+=1
        with self.assertRaises(ValueError):
            result(fixture(ids))
        rows,ref=fixture()
        y=RIGHT[:]
        y[-1]+=1
        rows[-1]=fixture(y)[0][-1]
        with self.assertRaises(ValueError):
            result((rows,ref))
        with self.assertRaises(ValueError):
            result((rows[::-1],ref))


if __name__=="__main__":
    unittest.main()
