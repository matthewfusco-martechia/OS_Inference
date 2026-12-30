"""Check report layout, evidence links, denominators and labels using archived measurements."""
from html.parser import HTMLParser
from pathlib import Path
from hashlib import sha256
import runpy
import unittest

R = runpy.run_path(str(Path(__file__).resolve().with_name("report.py")))
ROOT = R["ROOT"]


class Parse(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids,self.anchors,self.files,self.stack = [],[],[],[]

    def handle_starttag(self,tag,attrs):
        take = dict(attrs)
        if tag not in {"meta","br","input","hr","link","img"}:
            self.stack.append(tag)
        if "id" in take:
            self.ids.append(take["id"])
        if tag=="a":
            href = take["href"]
            if href.startswith("#"):
                self.anchors.append(href[1:])
            else:
                self.files.append(href)
        if tag in ("img","link","script","iframe","object","form") or any(k.startswith("on") for k in take):
            raise ValueError("not a standalone local report")

    def handle_endtag(self,tag):
        if self.stack.pop()!=tag:
            raise ValueError("unbalanced markup")


class RecallComparison(unittest.TestCase):
    def setUp(self):
        self.t=runpy.run_path(str(R["B"]["SRC"]/"ProjectRecallReadback/test_check.py"))
        self.ctx=self.t["Tests"]()
        self.addCleanup(self.ctx.doCleanups)
        self.ctx.setUp()

    def test_render_and_link(self):
        c=self.ctx
        c.through(12)
        d,summary,_=c.verified()
        b=R["B"]
        self.assertEqual(summary,b["recall_check"](c.root,c.plan,d,c.pin,d["evidence_sha256"],False))
        html=R["recall_view"]("fixture-01",d)
        for s in ("All four","12 of 12","First change at 48","First change at 42","View replay",
                  "Only the answer before the first stop","official then literal"):
            self.assertIn(s,html)
        self.assertEqual(37,len(b["entries"](c.root,"recall-groups")))
        (c.root/"12.attempt.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            b["entries"](c.root,"recall-groups")

    def test_skip_on_eos(self):
        c=self.ctx
        c.through(2)
        ids=self.t["T"]["fixture"](c.s,2)["token_ids"]
        ids[48]=151645
        c.emit(2,ids)
        d,summary,_=c.verified()
        b=R["B"]
        self.assertEqual(summary,b["recall_check"](c.root,c.plan,d,c.pin,d["evidence_sha256"],True))
        html=R["recall_view"]("fixture-01",d)
        self.assertIn("9 skipped",html)
        self.assertIn("7/8",html)
        with self.assertRaises(ValueError):
            b["recall_check"](c.root,c.plan,d,c.pin,d["evidence_sha256"],False)


class OlderKeysOffline(unittest.TestCase):
    """Synthetic result streams and command inspection only. No active trial inventory."""
    def setUp(self):
        self.f=runpy.run_path(str(R["HERE"].parent/"ProjectOlderKeys/test_study.py"))
        self.x=self.f["Suite"]()
        self.x.setUp()
        self.addCleanup(self.x.doCleanups)
        self.b=R["B"]

    def test_scope_stops_inventory_and_rendering(self):
        from copy import deepcopy
        c=self.x.chain()
        for i in range(3):
            self.x.emit(c,i)
        good=c.replay()
        show=lambda d:R["older_keys"]("fixture",d)
        for text in ("6/8","8/8","32,746","3 of 3","382.5 MiB","5.90625 MiB","history by 48"):
            self.assertIn(text,show(good))
        for edit in (lambda d:d.update(release_qualified=True),lambda d:d.update(assisted=True),
                     lambda d:d.update(timing_eligible=True),lambda d:d.update(pending=[3]),
                     lambda d:d["cases"][0]["token_ids"].__setitem__(63,99),
                     lambda d:d["cases"][0].update(correct_positions=7),
                     lambda d:d["cases"][2]["state"].update(stop_callback_ns=0),
                     lambda d:d["cases"][1]["state"].update(cut_sha256="1"*64),
                     lambda d:d["cases"][2]["state"]["ledger"].update(reserve_bytes=0),
                     lambda d:d["cases"][2]["state"].update(changed_samples=0),
                     lambda d:d["cases"][2]["comparison"].update(same_first_48_ids=True),
                     lambda d:d["cases"][2]["comparison"].update(first_changed_cut_plane=23)):
            broken=deepcopy(good)
            edit(broken)
            with self.assertRaises(ValueError):
                show(broken)
        self.assertEqual(len(self.b["entries"](c.root,"older-keys")),10)
        (c.root/"03.attempt.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            self.b["entries"](c.root,"older-keys")
        first=self.x.chain("first")
        (first.root/"00.attempt.json").write_bytes(self.b["encode"](
            dict(index=0,plan=first.pin,previous=first.pin)))
        self.assertIn("1 of 3",show(first.replay()))
        neg=self.x.chain("negative")
        for i in range(3):
            self.x.emit(neg,i,self.x.study.anchor)
        stopped=neg.replay()
        self.assertIn("birch not recovered",show(stopped))
        with self.assertRaises(ValueError):
            show(dict(stopped,first_failure=None))

    def test_registered_parent_flags_and_spent_process(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        b=self.b
        c=self.x.chain()
        self.x.emit(c,0)
        self.x.emit(c,1,self.x.study.correct("sham"))
        stopped=c.replay()
        self.assertEqual(stopped["pending"],[2])
        plan=c.plan
        def lookup(root,pin,evidence,kinds,allow_stopped=False):
            kind=kinds[0]
            if kind in ("choice-margin","list-order"):
                return [str(root/("choice-01" if kind=="choice-margin" else "order-01")/"data"),pin,evidence]
            self.assertTrue(allow_stopped)
            label="early-02" if kind=="early-keys" else "value-example"
            link=plan["keys" if kind=="early-keys" else "values"]
            self.assertEqual((pin,evidence),(link["pin"],link["evidence"]))
            return [str(root/label/"data"),pin,evidence]
        def read(path):
            if path.parent.name in ("early-02","value-example") and path.name=="index.json":
                return b["encode"](dict(study=dict(stopped=True)))
            if path.name=="plan.json" and path.parent.parent.name in ("early-02","value-example"):
                link=plan["keys" if path.parent.parent.name=="early-02" else "values"]
                return b["encode"](dict(stage=link["stage"],registered_cli=dict(k32=link["binary"]),keys=plan["keys"]))
            return b["read"](path)
        meta=dict(kind="older-keys",pin=c.pin,evidence=stopped["evidence_sha256"],stopped=True)
        proc=SimpleNamespace(returncode=1,stdout=b["encode"](stopped))
        with patch.dict(b["replay"].__globals__,prior=lookup,read=read),patch("subprocess.run",return_value=proc) as call:
            self.assertEqual(b["replay"](c.root,meta,Path("test-tokenizer")),stopped)
            cmd=call.call_args.args[0]
            self.assertEqual(cmd[4:6],["replay",str(c.root)])
            self.assertIn("--partial",cmd)
            for key in ("keys","values"):
                i=cmd.index("--"+key)
                self.assertEqual(cmd[i+2:i+4],[plan[key]["pin"],plan[key]["evidence"]])
            self.assertEqual(cmd[-2:],["--tokenizer","test-tokenizer"])
            for bad in (dict(plan,jobs=plan["jobs"]*2),dict(plan,cut=32747),
                        dict(plan,keys=dict(plan["keys"],holds=[])),dict(plan,choice_index="a"*64),
                        dict(plan,parent_evidence="0"*64),dict(plan,layers=list(range(6)))):
                with self.assertRaises(ValueError):
                    b["older_parents"](b["EVIDENCE"],bad)
            proc.returncode=0
            with self.assertRaises(ValueError):
                b["replay"](c.root,meta,Path("test-tokenizer"))


class MemoryScreens(unittest.TestCase):
    def test_phase_report(self):
        mock=runpy.run_path(str(R["HERE"].parent/"ProjectRestoreCapCheck/test_study.py"))
        case=mock["Linked"]()
        self.addCleanup(case.doCleanups)
        case.setUp()
        for suffix,stop in (("pass",False),("limit",True)):
            path=case.root/suffix
            pin,doc=mock["create"](path,32704,case.parents,case.ref,stop)
            R["B"]["service_check"](doc,pin,doc["evidence"],stop,True)
            page=R["warmed"]({"trial":("restore-cap",{},doc)})
            self.assertIn("192 MiB",page)
            self.assertIn("54.46 MiB" if stop else "2,430.0",page)
            self.assertIn("Earlier stock failure",page)
            with self.assertRaises(ValueError):
                R["B"]["service_check"](doc,pin,doc["evidence"],stop)
            with self.assertRaises(ValueError):
                R["B"]["service_check"](dict(doc,live_admission=True),pin,doc["evidence"],stop,True)
            self.assertEqual(len(R["B"]["entries"](path,"restore-cap")),16 if stop else 23)

    def test_joint_denominator(self):
        mock=runpy.run_path(str(R["HERE"].parent/"ProjectWarmContinuity/test_review.py"))
        args=mock["make_fixture"]()
        result=mock["R"]["review"](*args)
        page=R["joint_service"](result)
        for sentence in ("100 pairs","continued progress in 0","original p95 decision"):
            self.assertIn(sentence,page)
        self.assertEqual(R["joint_service"](dict(result,latency_usable=False)),"")


class FitOperandOffline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b=R["B"]
        cls.v=runpy.run_path(str(R["HERE"].parent/"ProjectFitOperand/review.py"))

    def fixture(self,order):
        from tempfile import TemporaryDirectory
        tmp=TemporaryDirectory(dir=R["HERE"])
        self.addCleanup(tmp.cleanup)
        folder=Path(tmp.name).resolve()
        d=self.v
        plan=d["encode"](d["plan"]("f"*64,d["digest"]((d["HERE"]/"study.py").read_bytes())))
        pin=d["digest"](plan)
        answer=d["answer"](order)
        raw=d["encode"](dict(pin=pin,exit=0,stderr=False,state="captured",response=answer))
        (folder/"plan.json").write_bytes(plan)
        (folder/"attempt.json").write_bytes(d["encode"](d["attempt"](pin)))
        (folder/"result.json").write_bytes(raw)
        return folder,dict(kind="fit-operand",pin=pin,evidence=d["seal"](pin,raw),stopped=False)

    def test_two_synthetic_orders(self):
        for order,label in (("prefill_one_round","one final BF16"),("prefill_split_round","after the product")):
            folder,m=self.fixture(order)
            doc=self.b["replay"](folder,m,None)
            s=self.b["derived"](m["kind"],doc)
            self.assertNotIn("binary",s)
            self.assertFalse(s["release_qualified"] or s["timing_eligible"] or s["model_executed"])
            body=R["fit_operand_view"]("fit-operand-01",doc)
            self.assertIn(label,body)
            self.assertIn("No model",body)
            self.assertIn("31 of 64",body)
            self.assertIn("12,288",body)

    def test_disallow_stopped_foreign_and_extra_files(self):
        folder,m=self.fixture("prefill_one_round")
        for bad in (dict(m,stopped=True),dict(m,evidence="a"*64),dict(m,pin="a"*64)):
            self.assertRaises(ValueError,self.b["replay"],folder,bad,None)
        (folder/"label.json").write_bytes(b"{}")
        self.assertRaises(ValueError,self.b["replay"],folder,m,None)

    def test_wrong_native_word_with_new_digest(self):
        folder,m=self.fixture("prefill_split_round")
        d=self.v
        raw=d["parse"]((folder/"result.json").read_bytes())
        raw["response"]["rows"][1]["witness"]["unpack_uint32"][0]^=1
        raw=d["encode"](raw)
        (folder/"result.json").write_bytes(raw)
        m["evidence"]=d["seal"](m["pin"],raw)
        self.assertRaises(ValueError,self.b["replay"],folder,m,None)


class ReceiverDrain(unittest.TestCase):
    """Synthetic counters from the CPU fixture. Never inspect an unsealed capture."""
    @classmethod
    def setUpClass(cls):
        cls.b=R["B"]
        cls.f=runpy.run_path(str(R["HERE"].parent/"ProjectReceiverDrain/test_drain.py"))
        cls.parent="c-screen-32704-01"
        cls.name="receiver-drain-test"

    def fixture(self,miss=False,unequal=False,wire_only=False):
        from tempfile import TemporaryDirectory
        from shutil import copytree
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name).resolve()
        bank=root/"evidence"
        copytree(ROOT/"evidence"/self.parent,bank/self.parent)
        q=self.b["parse"]((ROOT/"catalog.json").read_bytes())["studies"][self.parent]
        catalog={self.parent:q}
        d=bank/self.name/"data"
        d.mkdir(parents=True)
        f=self.f
        emit=f["encode"]
        pin=f["PIN"]
        (d/"plan.json").write_bytes(emit(f["PLAN"]))
        rows=f["panel"]()
        if miss:
            f["receipt"](rows[2])["after"]["cached_bytes"]+=1
        if wire_only:
            # Reverse the CPU fixture's synthetic resident/dirty effect. At those same polls
            # lower only the mapped wired term, with total wired falling by the same amount.
            for j in (1,2):
                f["receipt"](rows[j])["peak_resident_bytes"]=f["receipt"](rows[0])["peak_resident_bytes"]
                for base,trial in zip(rows[0]["trace"]["samples"],rows[j]["trace"]["samples"],strict=True):
                    b,t=base["rows"]["TOTAL"],trial["rows"]["TOTAL"]
                    amount=b["resident_bytes"]-t["resident_bytes"]
                    t["resident_bytes"]+=amount
                    t["dirty_bytes"]+=amount
                    t["wired_bytes"]-=amount
                    trial["rows"]["mapped file"]["wired_bytes"]-=amount
        if unequal:
            for key in ("before","after"):
                f["receipt"](rows[1])[key]["cached_bytes"]-=512<<20
        for i,row in enumerate(rows):
            (d/f"0{i}.json").write_bytes(emit(row))
        doc,registry=f["U"]["collect"](d,pin,f["RAW"])
        (d/"registry.json").write_bytes(emit(registry))
        (d/"verified.json").write_bytes(emit(doc))
        meta=dict(kind="receiver-drain",pin=pin,evidence=f["digest"](emit(registry)),stopped=False)
        files=self.b["generate"](d,meta,None)
        for k,raw in files.items():
            (d.parent/k).write_bytes(raw)
        stamp=f["digest"](files["index.json"])
        catalog[self.name]=self.b["verify"](d.parent,stamp,None)
        return root,meta,catalog

    def load(self,root,catalog):
        raw=self.b["encode"](dict(schema=1,studies=catalog))
        (root/"catalog.json").write_bytes(raw)
        return R["load"](self.b["receipt"](raw),root)

    def test_sealed_memory_and_miss_render(self):
        for missed in (False,True):
            root,meta,catalog=self.fixture(missed)
            bank=self.load(root,catalog)
            s=bank[self.name][1]
            self.assertEqual(s["mechanism_passed"],not missed)
            self.assertFalse(s["release_qualified"] or s["quality_passed"])
            account=R["ACCOUNT"]["combine"]({self.name:bank[self.name]})
            self.assertEqual(account["dated"],4)
            self.assertEqual(account["total_ns"],sum(r["elapsed_ns"] for r in bank[self.name][2]["runs"]))
            html=R["queues"](bank)
            self.assertIn("Control 3 vs clear 2 · "+("missed pool" if missed else "passed"),html)
            self.assertIn("A repeated the wrong answer four times",html)
            parser=Parse()
            parser.feed(html)
            self.assertFalse(parser.stack)
            with self.assertRaises(ValueError):
                R["queues"]({self.name:bank[self.name]})

    def test_unmatched_start_is_visible_without_moving_the_goal(self):
        root,_,catalog=self.fixture(unequal=True)
        bank=self.load(root,catalog)
        self.assertTrue(bank[self.name][1]["mechanism_passed"])
        self.assertIn("512.00 MiB cached",R["queues"](bank))

    def test_mapped_only_pass_is_not_a_resident_saving(self):
        root,_,catalog=self.fixture(wire_only=True)
        bank=self.load(root,catalog)
        _,s,r=bank[self.name]
        self.assertTrue(r["mechanism_passed"])
        self.assertEqual(len(s["counters"]),6)
        for point in s["counters"]:
            self.assertTrue(point["mapped_only"])
            self.assertEqual([point["change"][k] for k in ("peak","mapped_wired","excess")],[512<<20]*3)
            self.assertEqual([point["change"][k] for k in ("resident","dirty","max_resident","max_dirty")],[0]*4)
        html=R["queues"](bank)
        self.assertIn("Only the mapped excess changed the estimate",html)
        self.assertIn("Sampled resident and dirty maxima were unchanged",html)
        self.assertIn("3 vs 2 · B private chunk",html)
        self.assertNotIn("Only the mapped excess",R["receiver_explanation"](
                R["receiver_counters"](self.f["assess"](self.f["panel"]()),self.f["panel"]())))
        r["runs"][0]["private_chunk"]["peak_ns"]+=1
        records=[self.b["parse"]((root/"evidence"/self.name/"data"/f"0{i}.json").read_bytes()) for i in range(4)]
        with self.assertRaises(ValueError):
            R["receiver_counters"](r,records)

    def test_missing_changed_or_unlinked(self):
        root,meta,catalog=self.fixture()
        entry=catalog[self.parent]
        for bad in [None,dict(entry,stopped=True),dict(entry,measurements=44),
                    dict(entry,stamp="0"*64),dict(entry,registration="0"*64),dict(entry,kind="interactive")]:
            fake={self.name:catalog[self.name]}
            if bad:
                fake[self.parent]=bad
            with self.assertRaises(ValueError):
                self.load(root,fake)
        bank=root/"evidence"
        for doc in (bank/self.parent/"data/24.json",bank/self.name/"data/02.json"):
            raw=doc.read_bytes()
            doc.write_bytes(raw+b" ")
            with self.assertRaises(ValueError):
                self.load(root,catalog)
            doc.write_bytes(raw)

    def test_stopped_partial_or_forged_success(self):
        root,meta,catalog=self.fixture(True)
        study=root/"evidence"/self.name
        with self.assertRaises(ValueError):
            self.b["validate_meta"](dict(meta,stopped=True))
        with self.assertRaises(ValueError):
            self.b["replay"](study/"data",dict(meta,evidence="f"*64),None)
        for key in ("verified.json","summary.json"):
            obj=self.b["parse"]((study/key).read_bytes())
            obj["mechanism_passed"]=True
            (study/key).write_bytes(self.b["encode"](obj))
        ix=self.b["parse"]((study/"index.json").read_bytes())
        ix.update(report_sha256=self.b["receipt"]((study/"verified.json").read_bytes()),
                  summary_sha256=self.b["receipt"]((study/"summary.json").read_bytes()))
        raw=self.b["encode"](ix)
        (study/"index.json").write_bytes(raw)
        catalog[self.name]["stamp"]=self.b["receipt"](raw)
        with self.assertRaises(ValueError):
            self.load(root,catalog)
        (study/"data/03.json").rename(study/"data/03.started")
        with self.assertRaises(ValueError):
            self.b["entries"](study/"data","receiver-drain",True)


class Staggered(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f=runpy.run_path(str(R["HERE"].parent/"ProjectStaggeredAttention/test_stagger.py"))
        cls.kind="staggered-attention"

    def trial(self,rows,**fields):
        return dict(self.f["analyze"](rows,**fields),pin=self.f["PIN"],evidence_sha256="a"*64)

    def test_recompute_both_orders_and_growth(self):
        import copy
        render=R["staggered_attention"]
        r=self.trial(self.f["events"]())
        self.assertTrue(r["advance_to_first_reads"])
        self.assertIn("424,364,544",render("example",r))
        changes=[lambda d:d["by_shape"][3]["times"]["resident"].pop(),
                 lambda d:d["long_totals"].update(useful_ops=0),
                 lambda d:d["long_by_order"]["resident_first"].update(faster=False),
                 lambda d:d.update(promotion=True),lambda d:d.update(advance_to_first_reads=False),
                 lambda d:d["clock"].update(swapouts=1),lambda d:d["progress"].update(fp32_words=0),
                 lambda d:d["by_shape"][4]["peak_growth_bytes"].update(staggered=1)]
        for mutate in changes:
            bad=copy.deepcopy(r)
            mutate(bad)
            with self.assertRaises(ValueError):
                render("example",bad)
        rows=list(self.f["events"]())
        rows[7]["peak"]+=1
        growth=self.trial(rows)
        self.assertFalse(growth["advance_to_first_reads"])
        self.assertIn("allocation growth",render("example",growth))
        for order in (0,1):
            rows=list(self.f["events"]())
            for row in rows:
                if row.get("event")=="sample" and row["method"]=="staggered":
                    row["ns"]=100 if (row["trial"]//2 in (0,3,5,6))==bool(order) else 60
            result=self.trial(rows)
            self.assertEqual(result["long_totals"]["saved_pct"],20)
            self.assertIn("timing gate failed",render("example",result))
            with self.assertRaises(ValueError):
                render("example",dict(result,advance_to_first_reads=True))

    def test_rejected_diagnostic_never_becomes_timing(self):
        rows=list(self.f["events"]())[:4]
        rows[-1]["bad32"]=1
        result=self.trial(rows,exit=1)
        snippet=R["staggered_attention"]("example",result)
        self.assertIn("No timing comparison",snippet)
        self.assertNotIn("<table>",snippet)
        for fields in (dict(complete=True),dict(failures=[]),dict(advance_to_first_reads=True),
                       dict(long_totals={}),dict(trailing_bytes=1)):
            with self.assertRaises(ValueError):
                R["staggered_attention"]("example",dict(result,**fields))

    def test_cpu_catalog_and_raw_replay(self):
        self.check_attention_receipts("staggered")

    def test_direct_read_catalog_and_raw_replay(self):
        self.f=runpy.run_path(str(R["HERE"].parent/"ProjectAttentionSchedule/test_schedule.py"))
        self.kind="slab-schedule"
        self.f["s"]=dict(self.f["S"],encode=self.f["G"]["encode"])
        self.check_attention_receipts("scheduled")

    def test_slab_identity_cannot_swap_clocks(self):
        import copy
        self.f=runpy.run_path(str(R["HERE"].parent/"ProjectAttentionSchedule/test_schedule.py"))
        r=self.trial(self.f["events"]())
        show=R["staggered_attention"]
        self.assertIn("216,971,776",show("cpu",r,"slab-schedule"))
        self.assertRaises(ValueError,show,"cpu",r)
        for edit in (lambda d:d.update(reader_authorized=True),
                     lambda d:d.update(study="wrong"),
                     lambda d:d["progress"].update(fp32_words=424364544),
                     lambda d:d["long_by_order"]["scheduled_first"].update(faster=False),
                     lambda d:d["by_shape"][4]["times"]["scheduled"].pop(),
                     lambda d:d["by_shape"][4]["peak_growth_bytes"].update(scheduled=1)):
            trial=copy.deepcopy(r)
            edit(trial)
            self.assertRaises(ValueError,show,"cpu",trial,"slab-schedule")

    def check_attention_receipts(self,method):
        import tempfile
        b=R["B"]
        s=self.f["s"]
        plan=s["encode"](s["layout"](s["meta"],"c"*64,s["OBJECTS"]))
        pin=s["digest"](plan)
        for attempt in ("passed","negative","rejected","interrupted","launch_error"):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp).resolve()
                slot=root/"raw"/"records"
                slot.mkdir(parents=True)
                (slot/"plan.json").write_bytes(plan)
                rows=list(self.f["events"]())
                if attempt=="negative":
                    for row in rows:
                        if row["event"]=="sample" and row["method"]==method:
                            row["ns"]=110
                elif attempt=="launch_error":
                    rows=[]
                elif attempt!="passed":
                    rows=rows[:4]
                    if attempt=="rejected":
                        rows[-1]["bad_route"]=1
                packet=self.f["frame"](rows,pin,exit="launch_error" if attempt=="launch_error" else int(attempt=="rejected"))
                if self.kind=="slab-schedule":
                    self.assertEqual(packet[2],pin)
                samples,clock=packet[:2]
                (slot/"samples.jsonl").write_bytes(samples)
                if attempt!="interrupted":
                    (slot/"clock.json").write_bytes(s["encode"](clock))
                stopped=attempt not in ("passed","negative")
                raw=s["replay"](slot.parent,pin,partial=stopped)
                meta=dict(kind=self.kind,pin=pin,evidence=raw["evidence_sha256"],stopped=stopped)
                bank=root/"evidence"
                stamp=b["add"](bank,"cpu",meta,slot.parent,None)
                registration=b["verify"](bank/"cpu",stamp,None)
                doc=b["encode"](dict(schema=1,studies=dict(cpu=registration)))
                (root/"catalog.json").write_bytes(doc)
                loaded=R["load"](b["receipt"](doc),root)
                self.assertEqual(loaded["cpu"][2],raw)
                self.assertEqual(raw["advance_to_first_reads"],attempt=="passed")
                self.assertIn("evidence/cpu/verified.json",R["fresh"](loaded))
                occupancy=R["ACCOUNT"]["combine"](loaded)
                self.assertEqual(occupancy["undated"],int(attempt not in ("interrupted","launch_error")))
                if attempt not in ("interrupted","launch_error"):
                    self.assertIn("History attention probes",occupancy["groups"])
                target=bank/"cpu"/"data/records/samples.jsonl"
                target.write_bytes(samples.replace(b'"head": 7',b'"head": 8',1) if samples else b"{}\n")
                with self.assertRaises(ValueError):
                    R["load"](b["receipt"](doc),root)
                with self.assertRaises(ValueError):
                    b["stagger_check"](raw,pin,meta["evidence"],not stopped,self.kind)
                (slot/"samples.jsonl").write_bytes(samples+b"{")
                with self.assertRaises(ValueError):
                    b["entries"](slot.parent,self.kind)


class UnrelatedRepeat(unittest.TestCase):
    """CPU fixtures mutate only public clocks. Never start the combined host."""

    @classmethod
    def setUpClass(cls):
        cls.module=runpy.run_path(str(R["HERE"].parent/"ProjectUnrelatedRepeat/test_study.py"))
        fixture=cls.module["Check"]
        fixture.setUpClass()
        cls.addClassCleanup(fixture.doClassCleanups)
        cls.f=fixture()
        cls.kind="unrelated-repeat"

    def test_repeat_preserves_prior_and_flags_swap_hold(self):
        import copy
        runs=copy.deepcopy(self.f.synthetic)
        summary=self.f.audit(runs)
        self.assertIsNone(summary["failure"])
        summary["stamp"]="c"*64
        html=R["unrelated_repeat"]("example",summary)
        Parse().feed(html)
        for text in ("17.84% increase still fails","FIFO first","Priority first","Over 10%","8/12",
                     "83,024 pages","1,048.5 s","No p95 or release credit."):
            self.assertIn(text,html)
        for edit in (lambda x:x.update(p95_eligible=True), lambda x:x.update(correct_stops=12),
                     lambda x:x["original"].update(completion_guard=True),
                     lambda x:x["runs"][1].update(arm="10"),
                     lambda x:x["comparison"]["pairs"][0].update(within_10pct=True)):
            bad=copy.deepcopy(summary)
            edit(bad)
            with self.assertRaises(ValueError):
                R["unrelated_repeat"]("example",bad)
        for sample in runs[3]["vm"]:
            sample["swapouts_pages"]+=23
        for k in ("swap_before","swap_after"):
            runs[3][k]+=23
        held=dict(self.f.audit(runs),stamp="d"*64)
        self.assertTrue(held["complete"])
        html=R["unrelated_repeat"]("example",held)
        self.assertIn("Comparison withheld",html)
        self.assertNotIn("FIFO first",html)
        with self.assertRaises(ValueError):
            R["unrelated_repeat"]("example",dict(held,comparison=summary["comparison"]))

    def test_import_complete_interrupted_and_failed(self):
        import shutil,tempfile
        b=R["B"]
        m=self.module["S"]
        parent=self.module["R"]["PARENT"]
        for status in ("complete","interrupted","failed"):
            with self.subTest(status=status),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp).resolve()
                folder=root/"raw"
                count=4 if status=="complete" else int(status=="interrupted")
                prior=self.f.save(folder,count)
                if count<4:
                    marker=m["link"](self.f.plan,self.f.pin,count,prior)
                    (folder/f"{count:02}.started").write_bytes(b["encode"](marker))
                    if status=="failed":
                        (folder/f"{count:02}.failed").write_bytes(b["encode"](dict(marker,reason="swap protection")))
                data=root/"sealed"
                doc=m["seal"](self.f.base,folder,self.f.pin,data)
                meta=dict(kind=self.kind,pin=doc["pin"],evidence=doc["stamp"],stopped=count<4)
                with self.assertRaises(ValueError):
                    b["unrelated_check"](doc,self.f.pin,doc["stamp"],count==4)
                bank=root/"evidence"
                stamp=b["add"](bank,"cpu",meta,data,None)
                reg=b["verify"](bank/"cpu",stamp,None)
                shutil.copytree(parent,bank/parent.name)
                u=self.module["R"]
                old=dict(registration=u["PLAN"],stamp=u["INDEX"],kind="combined",measurements=45,stopped=False)
                raw=b["encode"](dict(schema=1,studies={"cpu":reg,parent.name:old}))
                (root/"catalog.json").write_bytes(raw)
                loaded=R["load"](b["receipt"](raw),root)
                self.assertEqual(doc,loaded["cpu"][2])
                display=R["queues"](loaded)
                self.assertIn("evidence/cpu/verified.json",display)
                self.assertEqual("Stopped at slot" in display,count<4)
                self.assertNotIn("0/0 correct stops",display)
                clock=R["ACCOUNT"]["combine"]({"cpu":loaded["cpu"]})
                self.assertEqual(clock["dated"],count)
                self.assertEqual(clock["total_ns"],sum(q["process_ns"] for q in doc["runs"]))
                (bank/"cpu"/"data"/"00.started").write_bytes(b"{}")
                with self.assertRaises(ValueError):
                    R["load"](b["receipt"](raw),root)


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pin = sha256((ROOT/"catalog.json").read_bytes()).hexdigest()
        cls.bank = R["load"](cls.pin)
        cls.output = R["render"](cls.bank,cls.pin).decode()

    def test_matching_histories_keep_the_final_field_conditional(self):
        name="history-01"
        kind,s,r=self.bank[name]
        self.assertEqual(kind,"matched-history")
        check=s["history_check"]
        self.assertTrue(check["matched_checked"])
        self.assertFalse(check["changes_unassisted_score"])
        self.assertEqual(check["continuation"],dict(compared=7,first_wrong=None,terminal_compared=True))
        self.assertEqual(sum(x["prior_ids_required"] for x in r["rows"]),173)
        def counts(rows):
            return tuple(sum(x.get(key,0) for x in rows)
                         for key in ("decisions","g64_correct","k32_correct"))
        areas=check["partition"]
        self.assertEqual({key:counts(list(table.values())) for key,table in areas.items()},
                         dict(neither_changed=(12,8,12),only_g64_changed=(149,146,148),
                              both_changed=(7,6,7)))
        self.assertEqual([counts([table[role] for table in areas.values()]) for role in
                          ("first_digit","later_digit","separator","terminal")],
                         [(24,19,24),(120,117,120),(20,20,19),(4,4,4)])
        fragment=R["known_prefix"](name,r,check)
        for phrase in ("six greedy digits","no extra credit","173 checked predictions"):
            self.assertIn(phrase,fragment)
        self.assertIn(fragment,self.output)

    def test_two_unlaunched_precision_controls_stay_unscored(self):
        for name,kind,count in [("oldv-01","older-values",2),("g-history-01","generated-history",8)]:
            found,_,doc=self.bank[name]
            self.assertEqual(found,kind)
            self.assertEqual(doc["pending"],list(range(1,count+1)))
            self.assertFalse(any(doc[k] for k in ("complete","triplets","timing_eligible","release_qualified",
                                                   "assisted","supplied_history","eligible_for_unseen")))
            self.assertTrue(doc["original_gate_unchanged"])
            self.assertTrue(R["reference_load_stop"](doc))
            self.assertFalse(R["reference_load_stop"](dict(doc,cases=[dict(doc["cases"][0],token_ids=[42])])))
            view=R["older_keys"](name,doc,True) if count==2 else R["history_precision"](name,doc)
            Parse().feed(view)
            self.assertIn("No prediction, accuracy score or timing",view)
            self.assertIn(f"{count} later requests stayed unrun",view)
            self.assertNotIn("<table",view)
            self.assertIn(view,self.output)

    def test_unchanged_chat_projection_retains_slower_completions(self):
        name="rti-32704-01"
        kind,summary,doc=self.bank[name]
        self.assertEqual(kind,"restore-probe")
        self.assertTrue(doc["complete"] and doc["final_row_confirmed"])
        self.assertEqual((doc["forced_ids"],len(doc["agent_quality_failures"])),(1984,3))
        self.assertFalse(any(doc[k] for k in ("timing_eligible","eligible_for_release","quality_gain",
                                               "chat_quality_assessed","live_admission")))
        self.assertEqual([j["arm"] for j in doc["jobs"]],["off","stock","full","tail64","tail64","full"])
        self.assertTrue(all(j["capped_parent_match"] for j in doc["jobs"]))
        probes=[j["probe"] for j in doc["jobs"][2:]]
        self.assertEqual(len(set(x["sha256"] for x in probes)),1)
        self.assertEqual([x["head_rows"] for x in probes],[2048,64,64,2048])
        self.assertTrue(all(x["bf16_words"]==151936 for x in probes))
        for k,(a,b) in enumerate(((0,1),(3,2))):
            full,tail=probes[a],probes[b]
            self.assertEqual(full["peak_mlx_bytes"]-tail["peak_mlx_bytes"],150855652)
            self.assertLess(tail["chat_first_ns"],full["chat_first_ns"])
            self.assertGreater(tail["elapsed_ns"],full["elapsed_ns"])
            self.assertEqual(full["sampled_peak_bytes"]-tail["sampled_peak_bytes"],[219561840,27279072][k])
        page=R["warmed"]({name:(kind,summary,doc)})
        Parse().feed(page)
        for term in ("+94.427","+109.608","-83.000","+22.413","-526.100","-19.157",
                     "Whole process ms saved","Each order ran once","No first-read"):
            self.assertIn(term,page)

    def test_busy_edit_probes_never_count_as_memory_or_answer_observations(self):
        for number,readings in (("01",[17,16,16]),("02",[44,36,32])):
            name="rch-32704-"+number
            kind,summary,doc=self.bank[name]
            self.assertEqual(kind,"restore-probe")
            self.assertEqual((doc["jobs"],doc["forced_ids"],doc["complete"]),([],0,False))
            self.assertEqual(doc["terminal"]["reason"],"busy")
            self.assertEqual(doc["terminal"]["failed_guard"]["gpu_busy_pct"],readings)
            page=R["warmed"]({name:(kind,summary,doc)})
            Parse().feed(page)
            for phrase in ("No completed process",", ".join(f"{n}%" for n in readings),
                           "No process peak was recorded","No paired conclusion"):
                self.assertIn(phrase,page)
            for phrase in ("Each checked row","0 sampled bytes","<table"):
                self.assertNotIn(phrase,page)

    def test_parity_checks_raw_signed_zero_and_withholds_dispatch(self):
        v=runpy.run_path(str(R["HERE"].parent/"ProjectMatrixParity/test_trial.py"))
        p=v["P"]
        row=v["artificial"]("mapping",1)
        doc=p["classify"]([row])
        doc["observed_on_ac"]=True
        html=R["matrix_parity"]("test",doc)
        Parse().feed(html)
        for s in ("Exact control failed","1 of 10","row 0, column 1","1 of 512","Keep the standard path"):
            self.assertIn(s,html)
        with self.assertRaises(ValueError):
            R["matrix_parity"]("test",dict(doc,dispatch=True))
        doc=p["classify"]([],dict(name="mapping",arm="sme",code=0,problem="timeout"))
        doc["observed_on_ac"]=False
        html=R["matrix_parity"]("test",doc)
        for s in ("0 of 10","Power or swap","No arithmetic conclusion","timeout"):
            self.assertIn(s,html)

    def test_combined_screen_keeps_failed_guard_and_two_comparators(self):
        name="c-screen-32704-01"
        kind,s,r=self.bank[name]
        self.assertEqual(kind,"combined")
        rendered=R["queue_screen"](name,s,r)
        Parse().feed(rendered)
        for label in ("Hold the matched-arrival test.","17.84% increase","139.547 s","118.419 s",
                      "107.08 s","61.10 s","−42.93%","+6.10%","5.67 MiB","30,660"):
            self.assertIn(label,rendered)
        self.assertIn("Unrelated · short chat · read after 250 ms · Completion limit exceeded",self.output)
        with self.assertRaises(ValueError):
            R["queue_screen"](name,dict(s,eligibility_for_matched_arrivals=True),r)
        with self.assertRaises(ValueError):
            R["queue_screen"](name,s,dict(r,complete=False))

    def test_late_warm_requires_actual_digits(self):
        h=runpy.run_path(str(R["HERE"].parent/"ProjectLateWarm/test_study.py"))
        cls=h["Late"]
        cls.setUpClass()
        self.addCleanup(cls.doClassCleanups)
        a=cls()
        d=a.summarize(a.rows)
        self.assertIn("2/2 depths",R["late_warm"]("trial",d))
        d=a.summarize([h["capture"](a.study.original,a.p,a.pin,i,k) for i,k in enumerate((28,27))])
        output=R["late_warm"]("trial",d)
        self.assertIn("0/2 depths",output)
        self.assertIn("Only the stop remained",output)
        self.assertIn("Agent already finished",output)
        d["summary"]["late_feedback_verified"]=True
        with self.assertRaises(ValueError):
            R["late_warm"]("trial",d)

    def test_document(self):
        p = Parse()
        p.feed(self.output)
        p.close()
        self.assertFalse(p.stack)
        self.assertEqual(len(p.ids),len(set(p.ids)))
        self.assertTrue(p.anchors and set(p.anchors)<=set(p.ids))
        for file in p.files:
            f = ROOT/file
            self.assertTrue(f.is_file() and f.resolve().is_relative_to(ROOT))
        for name in self.bank:
            self.assertIn(f"evidence/{name}/verified.json",p.files)
        self.assertLess(len(self.output.encode()),10**6)

    def test_anchors(self):
        for term in ("20.39 s","205.6 ms","14.57 s","787.5 MiB","517.5 MiB",
                     "1,062","9.73 GiB","+48.68%","+42.86%","+68.80%","+61.85%","−0.67%","+0.67%"):
            self.assertIn(term,self.output)
        self.assertNotIn("/Users/",self.output)

    def test_service_missing_code_and_empty_slot_differ(self):
        panel=R["answer_service"]({})
        for part in ("0 / 22","22 / 22","24 / 24","0 / 3","3 / 3","22</td><td>0",
                     "0.453 s","0.693 s","No complete K32 shared condition"):
            self.assertIn(part,panel)
        self.assertIn("did the last code disappear?",self.output)
        if "Same 14 commands per profile" in self.output:
            for entry in ("14 / 21","21 / 21","12 / 18","18 / 18","1,597.50","1,686.25",
                          "All seven extra successes repeat one question"):
                self.assertIn(entry,self.output)
        with self.assertRaisesRegex(ValueError,"unsafe"):
            R["answer_service"]({"bad":("shared-k32",{},dict(complete=True,failures=["bad"]))})
        with self.assertRaisesRegex(ValueError,"ambiguous"):
            R["answer_service"]({k:("receiver",{},dict(complete=True)) for k in ("one","two")})

    def test_stand_in_commands_have_no_live_authority(self):
        panel=R["launch_rehearsal"]()
        self.assertIn(panel,self.output)
        for phrase in ("16 stand-in commands","1,024 archived","4 separate dictionary",
                       "ordinary reader","No measured gain"):
            self.assertIn(phrase,panel)

    def test_native_width_gains_do_not_hide_a_slower_subset(self):
        name="widths-01"
        kind,_,doc=self.bank[name]
        self.assertEqual(kind,"native-width")
        self.assertTrue(doc["complete"])
        self.assertFalse(doc["no_mean_loss"] or doc["release_qualified"])
        self.assertEqual((doc["matched_ids"],doc["compared_ids"],doc["matched_through_stop"]),(1024,1024,16))
        for p,expected in (("g64",(28,48,4,7,2)),("k32",(47,48,7,8,0))):
            self.assertEqual(tuple(doc["profiles"][p][k] for k in
                             ("correct","fields","strict","stops","exit_misses")),expected)
        for clock in doc["clocks"].values():
            self.assertLess(clock["delta_pct"],0)
            self.assertFalse(clock["by_first"]["g64"]["no_mean_loss"])
            self.assertTrue(clock["by_first"]["k32"]["no_mean_loss"])
        self.assertEqual([k for k,v in doc["clocks"]["ttft_s"]["omit"].items() if not v["no_mean_loss"]],["chat"])
        page=R["native_widths"](name,doc)
        self.assertIn(page,self.output)
        Parse().feed(page)
        for term in ("A timing check did not hold","47 / 48","28 / 48","10.948","11.064","0 / 4",
                     "+1.23%","−3.06%","Polls missed at exit","cannot isolate an order effect"):
            self.assertIn(term,page)

    def test_public_key_matches_stop_but_private_key_only_does_not_stop(self):
        name="regions-32704-01"
        kind,_,doc=self.bank[name]
        self.assertEqual(kind,"key-regions")
        self.assertEqual((doc["verified"],doc["pending"],doc["complete"]),(7,[7],False))
        self.assertTrue(doc["controls_verified"])
        self.assertEqual([doc["totals"][k]["stopped_exact"] for k in ("GG","KK","KG","GK")],[1,2,2,0])
        self.assertTrue(all(v["recovered_without_loss"] is None for v in doc["mixed"].values()))
        for a,b in zip(doc["runs"][2:4],doc["runs"][4:6]):
            d=b["versus"]["KK"]
            self.assertEqual((b["quality"]["stop_index"],d["first_through_stop"],d["first_id"]),(27,None,32))
            self.assertEqual(a["evidence"]["public"]["canonical"],b["evidence"]["public"]["canonical"])
            self.assertNotEqual(a["evidence"]["stop"]["canonical"],b["evidence"]["stop"]["canonical"])
        last=doc["runs"][-1]
        self.assertEqual(last["versus"]["GG"]["losses"],["malformed","stop"])
        self.assertEqual((last["quality"]["malformed_runs"],last["quality"]["counts"]["correct"]),(1,4))
        panel=R["key_regions"](name,doc)
        self.assertIn(panel,self.output)
        self.assertIn("No recovery decision",panel)
        self.assertIn("the model never stopped",panel)
        self.assertIn("Δ KK all 64",panel)
        self.assertEqual(panel.count("<tr>"),8)
        for fields in [dict(pending=[]),dict(failures=doc["failures"][:1])]:
            with self.assertRaises(ValueError):
                R["key_regions"](name,dict(doc,**fields))
        rows=list(doc["runs"])
        row=rows[4]
        rows[4]=dict(row,versus=dict(row["versus"],KK=dict(row["versus"]["KK"],first_id=27)))
        with self.assertRaises(ValueError):
            R["key_regions"](name,dict(doc,runs=rows))

    def test_key_region_claim_requires_all_controls_and_no_new_losses(self):
        suite=runpy.run_path(str(R["HERE"].parent/"ProjectKeyRegions/test_regions.py"))["Replays"]
        suite.setUpClass()
        t=suite()
        t.setUp()
        try:
            t.write(t.records)
            doc=t.report()
            html=R["key_regions"]("sample",doc)
            self.assertIn("Only KG reproduced",html)
            self.assertEqual(html.count("<tr>"),9)
            doc["mixed"]["GK"]["recovered_without_loss"]=True
            with self.assertRaises(ValueError):
                R["key_regions"]("sample",doc)
            doc=t.report()
            doc["runs"][0]["quality"]["counts"].update(correct=1,missing=1)
            with self.assertRaises(ValueError):
                R["key_regions"]("sample",doc)
            doc=t.report()
            doc["runs"][-1]["versus"]["GG"]["losses"].append("exact")
            with self.assertRaises(ValueError):
                R["key_regions"]("sample",doc)
        finally:
            t.doCleanups()

    def test_same_totals_can_hide_different_correct_fields(self):
        report=runpy.run_path(str(R["HERE"].parent/"ProjectOrderGuard/guard.py"))["review"]()
        self.assertIn("Oak, Pine",R["order_guard"](report))
        report["ordered"]["profiles"]["k32"]["rows"]["sham"]["single_deletion"]="Elm"
        with self.assertRaises(ValueError):
            R["order_guard"](report)

    def test_sustained_long_never_awards_a_wrong_agent_reply(self):
        sim=runpy.run_path(str(R["HERE"].parent/"ProjectSustainedLong/test_study.py"))
        rows=[sim["measured"](i) for i in range(3)]
        doc=dict(runs=rows,summary=sim["Policy"].outcome(rows,sim["PLAN"]))
        html=R["repeated_long"]("example",doc)
        for text in ("6/8","Scheduling passed","quality gate remains closed"):
            self.assertIn(text,html)
        rows[2]["correct"]=8
        with self.assertRaises(ValueError):
            R["repeated_long"]("example",doc)

    def test_session_budget_accounts_for_observed_processes_only(self):
        env=runpy.run_path(str(R["HERE"].parent/"ProjectSessionPanels/test_check.py"))
        case=env["Budget"]
        self.addCleanup(case.doClassCleanups)
        case.setUpClass()
        t=case()
        self.addCleanup(t.doCleanups)
        b=R["B"]
        k="live-budget"
        for mode,n in (({},4),({"cut":True},1),({"wrapper":True},0)):
            triple=t.fixture(**mode)
            doc=t.raw(triple,bool(mode))
            root,pin,evidence=triple
            b["validate_meta"](dict(kind=k,pin=pin,evidence=evidence,stopped=bool(mode)))
            items=b["entries"](root,k)
            data=R["ACCOUNT"]["summarize"](k,items,lambda key:b["parse"](items[key]))
            self.assertEqual((len(data["undated_ns"]),data["windows"]),(n,[]))
            counts=b["derived"](k,doc)
            self.assertEqual(counts["verified"],n)
            self.assertEqual(counts["labels"].count("rejected"),int(bool(mode)))
            self.assertEqual(counts["untested"],4-n-int(bool(mode)))
            self.assertIn("No fallback",R["warmed"]({"example":(k,counts,doc)}))
        with self.assertRaises(ValueError):
            b["validate_meta"](dict(kind="long-handoff",pin=pin,evidence=evidence,stopped=True))

    def test_private_callbacks_never_grant_free_bytes(self):
        t=runpy.run_path(str(R["HERE"].parent/"ProjectPrivateDrain/test_probe.py"))["Probe"]()
        self.addCleanup(t.doCleanups)
        t.setUp()
        doc=t.replay()
        html=R["private_witness"]("sample",doc)
        self.assertIn("33,792 rows charged",html)
        for key,val in (("grant_bytes",1),("mutation_vetoes",0),("live_authority",True),
                        ("allocator_release_proven",True),("device_pin",doc["joint_pin"])):
            with self.assertRaises(ValueError):
                R["private_witness"]("sample",dict(doc,**{key:val}))

    def test_stopped_split_keeps_failed_joint_ancestor(self):
        f=runpy.run_path(str(R["HERE"].parent/"ProjectSplitPanel/test_check.py"))
        t=f["Panel"]()
        t.setUp()
        self.addCleanup(t.doCleanups)
        doc=t.f.finish(f["JOINT"])
        b=R["B"]
        m=dict(kind="history-split",pin=doc["plan_sha256"],evidence=doc["evidence_sha256"],stopped=True)
        b["validate_meta"](m)
        counts=b["derived"]("history-split",doc)
        self.assertEqual(counts["fields"],6)
        self.assertIn("Elm again",f["C"]["render"]("case",doc,R["link"],R["table"]))
        doc["prior_joint_failure"]=False
        self.assertRaises(ValueError,b["derived"],"history-split",doc)

    def test_completed_k32_and_wrapper_costs(self):
        b=R["B"]
        sim=runpy.run_path(str(R["HERE"].parent/"ProjectK32Completion/test_study.py"))
        c=sim["Study"]
        c.setUpClass()
        for complete in (False,True):
            t=c()
            self.addCleanup(t.doCleanups)
            t.setUp()
            if complete:
                doc=t.write(16)
            else:
                sim["outer"](t.root,t.pin,0,1)
                doc=sim["review"](t.root,t.pin,c.parent)[2]
            kind="k32-completion"
            m=dict(kind=kind,pin=t.pin,evidence=doc["evidence"],stopped=not complete)
            b["validate_meta"](m)
            api,_=b["quality_sources"](t.root,m,b["EVIDENCE"])
            items=b["entries"](t.root,kind)
            self.assertEqual(len(items),49 if complete else 2)
            account=R["ACCOUNT"]["summarize"](kind,items,lambda k:b["parse"](items[k]))
            self.assertEqual(len(account["undated_ns"]),16 if complete else 0)
            score=b["derived"](kind,doc)
            self.assertEqual(score["matched_ids"],644 if complete else 0)
            html=api["render"]("case",doc,R["table"],R["link"])
            self.assertIn("missed Elm twice" if complete else "outer before start",html)
            with self.assertRaises(ValueError):
                b["quality_sources"](t.root,m,b["EVIDENCE"],{})

    def test_no_selection_from_faster_incorrect_requests(self):
        panel=R["device_selection"]()
        self.assertIn("Keep the current policy",panel)
        self.assertIn("47.5 MiB",panel)
        self.assertIn("1,686.25",panel)
        self.assertIn("0.00",panel)
        self.assertIn("Capped",panel)
        self.assertIn("K32",panel)

    def test_pointwise_stops_cannot_be_repriced(self):
        import tempfile
        f=runpy.run_path(str(R["HERE"].parent/"ProjectPointwise/test_probe.py"))
        b=R["B"]
        for code in (20,21,0):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp).resolve()
                slot=root/"raw"/"records"
                slot.mkdir(parents=True)
                plan=f["enc"](f["R"]["layout"]("a"*64))
                raw,c=f["bundle"](f["events"]()[:{0:None,20:0,21:1}[code]],code)
                (slot/"plan.json").write_bytes(plan)
                (slot/"clock.json").write_bytes(f["enc"](c))
                (slot/"trials.jsonl").write_bytes(raw)
                pin=f["sha"](plan)
                expected=f["R"]["replay"](slot,pin)
                meta=dict(kind="pointwise",pin=pin,evidence=expected["evidence_sha256"],stopped=bool(code))
                self.assertRaises(ValueError,b["performance_replay"],slot.parent,dict(meta,stopped=not code))
                bank=root/"evidence"
                stamp=b["add"](bank,"case",meta,slot.parent,None)
                reg=b["verify"](bank/"case",stamp,None)
                doc=b["encode"](dict(schema=1,studies=dict(case=reg)))
                (root/"catalog.json").write_bytes(doc)
                data=R["load"](b["receipt"](doc),root)
                self.assertEqual(data["case"][2],expected)
                html=R["fresh"](data)
                self.assertIn("No speed comparison" if code else "262,144,000",html)
                self.assertEqual(len(data["case"][1]["occupancy"]["windows"]),1)
                (bank/"case"/"data/records/trials.jsonl").write_bytes(raw+b"{}\n")
                self.assertRaises(ValueError,R["load"],b["receipt"](doc),root)

    def test_k64_and_followup_scopes(self):
        root=R["HERE"].parent
        b=R["B"]
        sim=runpy.run_path(str(root/"ProjectDeviceMatrixPlan/test_view.py"))
        t=sim["Views"]()
        self.addCleanup(t.doCleanups)
        t.setUp()
        for stop in (True,False):
            f,p,s=t.use([] if stop else sim["F"]["rows"](400),partial=stop)
            result=b["performance_replay"](f,dict(kind="matrix-plan",pin=p,evidence=s,stopped=stop))
            html=R["matrix_plan"]("test",result)
            self.assertIn("No timings" if stop else "Modeled saving",html)
        sim=runpy.run_path(str(root/"ProjectTurnCommitTrial/test_trial.py"))
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp).resolve()
            sim["record"](d)
            doc,_=sim["A"]["review"](d,sim["PIN"])
            proof=b["performance_replay"](d,dict(kind="turn-window",pin=sim["PIN"],
                      evidence=doc["evidence_sha256"],stopped=False))
            html=R["turn_window"]("test",proof)
            self.assertIn("6 of 6",html)
            self.assertIn("original visibility failure",html)

    def test_repeated_answers_do_not_inflate_the_cohort(self):
        html=R["quality"](self.bank)
        for value in ("Which 32K questions improved?", "12 requests in 70 fixed-length and 28 natural",
                      "4/10","8/10","36/64","61/64","7 failed combinations","Only 1 ended"):
            self.assertIn(value,html)

    def test_32k_prompt_interruptions_reproduce_the_same_wrong_agent(self):
        import json
        name="w-prompt-32704-01"
        kind,s,r=self.bank[name]
        self.assertEqual((kind,s["profile"],s["n"],len(r["runs"])),("warm","prompt",32704,200))
        self.assertTrue(s["paired_p95_established"] and s["callback_guard"]["visibility_valid"])
        self.assertFalse(s["target_met"] or s["release_qualified"])
        self.assertEqual((s["swapouts"],s["missed_polls"],s["short_turns_between_samples"]),(0,0,8))
        self.assertEqual((s["matched_active_states"],s["correct_chats"],s["missed_target_arrivals"]),(400,200,0))
        self.assertAlmostEqual(s["peak_gib"],10.56213591248)
        for key,loaded in (("from_intended_arrival",294.660375),("from_submit",284.654875)):
            v=s[key]
            self.assertAlmostEqual(v["reference"]["p95_ms"],235.877041)
            self.assertAlmostEqual(v["agents"]["p95_ms"],loaded)
            self.assertGreater(min(v["ratio"],*v["delete_ten_range"]),1.10)
        joint=s["continuity"]["joint"]
        self.assertEqual((joint["post_chat_progress"],joint["timely_progress"],
                          joint["timely_progress_correct"]),(100,32,0))
        self.assertEqual([(p["attempts"],p["correct"],p["truncated"])
                          for p in s["correct_stop"]["panels"]],[(100,100,0),(300,200,0)])
        signatures=set()
        for study in (name,"w-generation-32704-01"):
            loaded=0
            for i,row in enumerate(self.bank[study][2]["runs"]):
                if row["mode"]=="alone":
                    continue
                loaded+=1
                self.assertEqual(row["task_exact"],dict(agent_a=False,agent_b=True,chat=True))
                entry=json.loads((ROOT/"evidence"/study/"data"/f"{i:02}.json").read_bytes())["events"][0]
                signatures.add(tuple((entry[k]["prompt_sha256"],tuple(entry[k]["ids"]),entry[k]["cache_sha256"])
                                     for k in ("agent_a","agent_b","chat")))
            self.assertEqual(loaded,100)
        self.assertEqual(len(signatures),1)
        page=R["warmed"]({name:(kind,s,r)})
        Parse().feed(page)
        for term in ("while reading","First visible text missed target","1.249×","200/300",
                     "continued progress in 0.","2.04 correct jobs per minute"):
            self.assertIn(term,page)

    def test_8k_generation_under_load_is_correct_but_misses_both_chat_limits(self):
        name="w-generation-8192-01"
        kind,s,r=self.bank[name]
        self.assertEqual((kind,s["profile"],s["n"],len(r["runs"])),("warm","generation",8192,200))
        self.assertEqual((s["matched_active_states"],s["exact_loaded_all"],s["total_loaded_all"]),(400,300,300))
        self.assertTrue(s["paired_p95_established"] and s["callback_guard"]["visibility_valid"])
        self.assertFalse(s["target_met"] or s["release_qualified"])
        self.assertEqual((s["swapouts"],s["missed_polls"],s["short_turns_between_samples"]),(0,0,61))
        self.assertLess(s["peak_gib"],12)
        self.assertEqual((s["resumed"],s["correct_chats"],s["missed_target_arrivals"]),(100,200,0))
        for key,loaded in (("from_intended_arrival",217.016250),("from_submit",217.004416)):
            v=s[key]
            self.assertAlmostEqual(v["reference"]["p95_ms"],181.814917)
            self.assertAlmostEqual(v["agents"]["p95_ms"],loaded)
            self.assertGreater(v["ratio"],1.10)
            self.assertGreater(min(v["delete_ten_range"]),1.10)
        self.assertEqual(s["continuity"]["joint"]["post_chat_progress"],100)
        self.assertEqual(s["continuity"]["joint"]["timely_progress_correct"],1)
        self.assertEqual([(p["attempts"],p["correct"],p["truncated"])
                          for p in s["correct_stop"]["panels"]],[(100,100,0),(300,300,0)])
        page=R["warmed"]({name:(kind,s,r)})
        Parse().feed(page)
        for term in ("during generation","First visible text missed target","1.194×","300/300",
                     "continued progress in 1.","12.34 correct jobs per minute"):
            self.assertIn(term,page)

    def test_second_window_does_not_fill_the_first_attempt(self):
        name="turn-window-02"
        _,_,row=self.bank[name]
        first=self.bank["turn-window-01"][2]
        self.assertEqual(first["pin"],row["pin"])
        self.assertNotEqual(first["evidence_sha256"],row["evidence_sha256"])
        self.assertNotEqual(first["failure"]["previous"],row["failure"]["previous"])
        self.assertEqual((first["verified"],row["verified"],row["expected"]),(12,1,15))
        self.assertEqual(row["failure"]["index"],1)
        self.assertEqual(row["failure"]["sample_count"],29)
        self.assertEqual(row["failure"]["peak"],12590662592)
        self.assertIsNone(row["failure"]["exit"])
        self.assertFalse(row["release_eligible"] or row["complete"] or row["original_gate_pass"])
        page=R["turn_window"](name,row)
        self.assertIn(page,self.output)
        for term in ("1 of 15","Process 2","29 samples","sampling","exit status unavailable","No timing credit"):
            self.assertIn(term,page)
        for key in ("timed_mean_ms","pairs","api_wins","service_signal"):
            with self.assertRaises(ValueError):
                R["turn_window"]("bad",dict(row,**{key:None}))

    def test_panel_cost_and_stopped_turn_are_separate(self):
        _,_,panel=self.bank["matrix-plan-01"]
        page=R["matrix_plan"]("matrix-plan-01",panel)
        for s in ("180.5 ms","270.7 ms","+49.97%","+46.86%","Modeled saving","0 / 6"):
            self.assertIn(s,page)
        for k in ("eligible_for_release","reader_test_authorized","ttft_measured"):
            with self.assertRaises(ValueError):
                R["matrix_plan"]("bad",dict(panel,**{k:True}))
        _,_,row=self.bank["turn-window-01"]
        display=R["turn_window"]("turn-window-01",row)
        for s in ("12 of 15","Process 13","26 samples","exit status unavailable","No timing credit"):
            self.assertIn(s,display)
        for change in (dict(verified=13),dict(expected=12),dict(timed_mean_ms={}),
                       dict(service_signal=False),dict(original_gate_pass=True)):
            with self.assertRaises(ValueError):
                R["turn_window"]("bad",dict(row,**change))

    def test_first_different_digit_remains_separate_from_assisted_continuation(self):
        s=R["stop_comparison"]()
        self.assertIn("3.375 logit units",s)
        self.assertIn("supplied space",s)
        self.assertIn("43–46",s)
        self.assertIn("separate free run",s)
        t=runpy.run_path(str(R["HERE"].parent/"ProjectDigitChoice/test_catalog.py"))["Test"]()
        self.addCleanup(t.doCleanups)
        d=t.simulate()
        self.assertIn("Both profiles placed",R["digit_view"]("sample",d))
        self.assertIn("No paired margin",R["digit_view"]("sample",t.simulate(1)))
        d["cases"][1]["decision"]["birch_minus_cedar"]["steps"]=555
        with self.assertRaises(ValueError):
            R["digit_view"]("sample",d)

    def test_both_digit_margins_exceed_one_bf16_step(self):
        kind,s,r=self.bank["digit-01"]
        self.assertEqual(kind,"digit-choice")
        a=s["recovery_audit"]
        self.assertEqual(a["digit_status"],"observed")
        m=a["margin_43"]
        self.assertTrue(m["neither_close"])
        self.assertEqual(m["comparison"],"strict_margin_reversal")
        for k,steps,raw in (("k32",21,5.25),("g32",16,4.0)):
            self.assertEqual(m["profiles"][k]["bf16_steps"],steps)
            self.assertEqual(m["profiles"][k]["raw_gap"],raw)
        html=R["digit_view"]("digit-01",r)
        self.assertIn("Neither profile",html)
        self.assertIn("+5.25",html)
        self.assertIn("<td>-4</td>",html)

    def test_choice_diagnostic_preserves_the_wrong_prefix(self):
        f=runpy.run_path(str(R["HERE"].parent/"ProjectChoiceMargin/test_study.py"))
        t=f["Replay"]()
        t.setUp()
        try:
            for i in range(6):
                t.add(i)
            doc=t.study.replay(t.root,t.pin)
            result=R["choices"]("sample",doc)
            self.assertEqual(result.count("<tr>"),7)
            self.assertEqual(result.count("Already wrong"),1)
            self.assertIn("Space vs 151645",result)
            self.assertIn("Space vs best stop",result)
            self.assertIn("cannot distinguish Birch from Cedar",result)
            for d in (doc["pairs"][2]["decisions"][1],doc["cases"][5]["decisions"][1]):
                d["space_minus_best_stop"]=dict(d["space_minus_best_stop"],raw=999999)
            with self.assertRaisesRegex(ValueError,"choice contrast"):
                R["choices"]("sample",doc)
            doc=t.study.replay(t.root,t.pin)
            first,second=doc["pairs"][1]["decisions"][0],doc["pairs"][2]["decisions"][0]
            old=second["payload_sha256"]
            for d in (second,doc["cases"][5]["decisions"][0]):
                d["payload_sha256"]=first["payload_sha256"]
            with self.assertRaisesRegex(ValueError,"choice (summaries|vector)"):
                R["choices"]("sample",doc)
            for d in (second,doc["cases"][5]["decisions"][0]):
                d["payload_sha256"]=old
            doc["pairs"][0]["decisions"][1]["prefix"]="correct"
            with self.assertRaises(ValueError):
                R["choices"]("sample",doc)
        finally:
            t.doCleanups()

    def test_late_receiver_checks_one_delivery_past_the_private_digit(self):
        f=runpy.run_path(str(R["HERE"].parent/"ProjectLateReceiver/test_study.py"))
        cls=f["Test"]
        cls.setUpClass()
        try:
            t=cls()
            t.setUp()
            try:
                for i,row in enumerate(t.rows):
                    doc=t.step(i,row)
                h=R["receiver_check"]("sample",doc,True)
                self.assertIn("Callback 22",h)
                self.assertEqual(h.count("<td>23</td>"),2)
                doc["runs"][-1]["feedback_delivery"]=22
                with self.assertRaises(ValueError):
                    R["receiver_check"]("sample",doc,True)
            finally:
                t.doCleanups()
        finally:
            cls.doClassCleanups()

    def test_private_turns_and_prompt_opportunities(self):
        src=R["HERE"].parent
        p=runpy.run_path(str(src/"ProjectPromptPolling/test_polling.py"))
        q=runpy.run_path(str(src/"ProjectPrivateService/test.py"))
        for n in (8192,32704,0):
            if n:
                rows,plan=q["rows"](n)
                kind="private-service"
                s=q["H"].outcome(rows,plan)
                expected="Last 32"
            else:
                kind="prompt-polling"
                rows=[p["replay"](i,p["fixture"](i)) for i in range(16)]
                s=p["P"].outcome(rows,dict(n=8192,profile="screen"))
                expected="Earlier pickup"
            doc=dict(runs=rows,summary=s)
            R["B"]["private_check"](kind,doc)
            h=R["private_view"]("sample",kind,s)
            self.assertIn(expected,h)
            self.assertIn("cannot qualify p95",h)
            self.assertEqual("Agent A still missed" in h,n==32704)
            s["matched_active_states"]-=1
            with self.assertRaises(ValueError):
                R["B"]["private_check"](kind,doc)

    def test_larger_product_and_attention_screen_scopes(self):
        base=R["HERE"].parent
        m=runpy.run_path(str(base/"ProjectPairedPanels/test_panels.py"))
        x=runpy.run_path(str(base/"ProjectMixedOperands/test_probe.py"))
        pin="3"*64
        r=dict(m["study"]["summarize"](*m["pack"](m["fixture"](),pin),pin),
               registration=pin,evidence_sha256="d"*64)
        self.assertIn("188,426,240",R["paired_panels"]("sample",r))
        r["advance_to_first_reads"]=not r["advance_to_first_reads"]
        with self.assertRaisesRegex(ValueError,"advancement"):
            R["paired_panels"]("sample",r)
        q=dict(x["p"]["summarize"](*x["trial"](x["rows"](),pin)),
               registration=pin,evidence_sha256="d"*64)
        self.assertIn("16,384",R["mixed_operands"]("sample",q))
        q["mixed_basis_sha256"]="d"*64
        with self.assertRaisesRegex(ValueError,"witness"):
            R["mixed_operands"]("sample",q)

    def test_host_scenario_is_not_dispatch_authority(self):
        h=R["launch_budget"]()
        self.assertIn(h,self.output)
        self.assertEqual(h.count("<tr>"),5)
        for x in ("+195.2","-61.4","16 fresh processes","401 samples","planning scenario"):
            self.assertIn(x,h)

    def test_memory_pairs_and_mismatched_evidence(self):
        import tempfile
        for kind,proj,test in (("launch-footprint","LaunchFootprint","footprint"),
                               ("tight-cache","TightCache","tight")):
            path=R["HERE"].parent/("Project"+proj)
            example=runpy.run_path(str(path/("test_"+test+".py")))
            study=runpy.run_path(str(path/"study.py"))
            with tempfile.TemporaryDirectory() as root:
                folder=Path(root).resolve()/"panel"
                example["records"](folder)
                p=example.get("PIN",example.get("pin"))
                _,_,doc=study["review"](folder,p)
                html=R["fresh_memory"]("sample",kind,doc)
                self.assertIn("512 matching predictions and 4 checked pairs",html)
                if kind=="tight-cache":
                    self.assertEqual(html.count("<tr>"),5)
                    doc["pairs"][0]["saved_capacity_bytes"]+=1
                else:
                    self.assertEqual(html.count("<tr>"),14)
                    doc["matched_pairs"][1]["current_minus_original_bytes"]["sampled_peak"]+=1
                    with self.assertRaisesRegex(ValueError,"wrong footprint delta"):
                        R["fresh_memory"]("sample",kind,doc)
                    doc["matched_pairs"][1]["current_minus_original_bytes"]["sampled_peak"]-=1
                    doc["rows"][0]["memory"]["allocation_bound_bytes"]=1
                with self.assertRaises(ValueError):
                    R["fresh_memory"]("sample",kind,doc)

    def test_handoff_budget_and_measured_intervals(self):
        panel=R["handoff_costs"]()
        self.assertIn(panel,self.output)
        self.assertEqual(panel.count("False fit"),2)
        for item in ("1,792.50","1,798.75","1,805.00","-5.00","44 admissions","1.682","4.064",
                     "237.324","232.988","No measured speedup"):
            self.assertIn(item,panel)

    def test_backend_clocks_and_different_outcomes(self):
        panel=R["backend_answers"]()
        self.assertIn(panel,self.output)
        self.assertEqual(panel.count("<tr>"),9)
        self.assertEqual(panel.count("Over 12"),1)
        for item in ("14.97 · Over 12","9 → 14","10 → 13","2 of 8","No stop",
                     "49.14 s","0.289</td><td>0.384","0.336</td><td>0.224",
                     "including IDs after the stop","Q4_K_M","backend-scorecard.json"):
            self.assertIn(item,panel)

    def test_three_prompts(self):
        measured=dict(advance=True,b=dict(original_ms=4600,resident_ms=4370,saved_pct=5,wins=6))
        by={str(j):1.0 for j in range(3)}
        scaled=dict(saved_pct=1,wins=4,passes=False,by_suffix=by,raw_by_suffix=by)
        s=dict(screen=measured,scaled=scaled,advance=False,controls=3,audits=3,matched_words=9060000768,
               timed=12,pair_gaps_s=[2,3,4,5,6,7],peak_gib=11.51)
        html=R["packed"]({"transfer":("prefix-check",s,{})})
        for word in ("three new private prompts · Hold","Scaled by A","9,060,000,768",
                     "2.0–7.0 s","Private input 3","4 / 6","6 / 6"):
            self.assertIn(word,html)

    def test_latency_guards(self):
        def both(ratio):
            entry=dict(pairs=1,control_mean=10,candidate_mean=10*ratio,candidate_over_control=ratio)
            return {"8192":dict(ttft_s=entry,forced_completion_s=entry)}
        profile=dict(prior_latency=both(1.06),latency=both(.90),both_orders=both(.98),
                     forced_ids_checked_against_first=1152,repeat_screen_passed=False)
        html=R["precision_clocks"](profile)
        for word in ("Initial","Reverse","Pooled","+6.00%","−10.00%","−2.00%","1,152","did not pass"):
            self.assertIn(word,html)
        gap=R["gaps"]({"mock":("warm",dict(pair_gaps_s=[3,50,105]),{})})
        self.assertIn("50.0 s",gap)
        self.assertIn("105.0 s",gap)
        self.assertIn("<td>1</td>",gap)

    def test_interrupt_probe_never_claims_a_tail(self):
        f=runpy.run_path(str(R["HERE"].parent/"ProjectGenerationInterrupt/test_study.py"))
        rows,p=f["panel"]()
        study=f["I"]
        def render():
            s=study.outcome(rows,p)
            return R["warmed"]({"probe":("generation-interrupt",s,dict(summary=s,runs=rows))})
        html=render()
        for term in ("4 of four","Advance to further tests","16/16 chats","wrong answer 8/8",
                     "neither p95 nor cancellation","Layer 8 and before submission"):
            self.assertIn(term,html)
        rows[1]["sampled_peak_bytes"]+=1
        self.assertIn("Hold",render())
        rows[1]["missed_polls"]=1
        self.assertIn("held on resource checks",render())
        rows[1]["missed_polls"]=0
        for key,change in (("task_exact",{"agent_a":True,"agent_b":True,"chat":True}),
                           ("published_slots",-1),("discarded_after_layers",40),("cut_encode_ns",None)):
            old=rows[3][key]
            rows[3][key]=change
            with self.assertRaisesRegex(ValueError,"witness"):
                render()
            rows[3][key]=old
        s=study.outcome(rows,p)
        with self.assertRaisesRegex(ValueError,"result"):
            R["interruption_panel"]("test",dict(s,advance=True),dict(summary=s,runs=rows))

    def test_private_check_report(self):
        fixture=runpy.run_path(str(ROOT.parents[2]/"Research/ProjectPathCheck/test_veto.py"))
        for n in (8192,32704):
            s=fixture["Veto"].outcome(*fixture["screen"](n))
            html=R["warmed"]({"sample":("veto",s,{})})
            for part in ("Since submission","Since signal","Discarded","4 of four",
                         "Also before submission","Advance","evidence/sample/verified.json"):
                self.assertIn(part,html)
            s["advance"]=False
            self.assertIn("Hold",R["warmed"]({"sample":("veto",s,{})}))

    def test_projection_intervals_reject_missing_time_and_wrong_pair_scopes(self):
        screen=runpy.run_path(str(R["HERE"].parent/"ProjectPackedDecision/decision.py"))
        plan,raw,report=screen["load"](screen["SHORT"],8192,screen["STAMPS"][8192])
        trial=screen["analyze"](plan,raw,report)
        evidence=dict(report["summary"],interval_review=trial)
        self.assertIn("Within chunks",R["packed_intervals"](evidence))
        trial["all_clean"]["mean_ms"]["within_chunks"]["stock"]-=1
        with self.assertRaisesRegex(ValueError,"missing projection"):
            R["packed_intervals"](evidence)
        trial["clean_pairs"].pop()
        with self.assertRaisesRegex(ValueError,"pair mismatch"):
            R["packed_intervals"](evidence)

    def test_negative_control(self):
        self.assertIn("0.014% less wait",self.output)
        self.assertIn("B full adjustment",self.output)
        self.assertIn("resident trials",self.output)
        self.assertEqual(R["sensitivity"](None),"")

    def test_distinct_history_never_turns_a_failed_control_into_success(self):
        result=dict(timing_eligible=False,release_qualified=False,complete=False,failures=[
                    dict(profile="fresh-t1",reasons=["control denied"])])
        html=R["distinct_check"]("test",result)
        self.assertIn("Hold after fresh-t1",html)
        self.assertNotIn("predictions matched",html)
        with self.assertRaises(ValueError):
            R["distinct_check"]("test",dict(result,release_qualified=True))
        result.update(complete=True,failures=[],matched_ids=467,cases=[
             dict(profile=k,matched_ids=m,cancelled=int(i>=4),final_private="chat_t0" if i in (0,4) else "chat_t1",
                  process=dict(sampled_peak_bytes=10781224 if not i else 10*2**30,samples=4),peak_mlx_bytes=8*2**30)
             for i,(k,m) in enumerate(zip(("fresh-t0","fresh-t1","layer","decode","cancel-chat","cancel-agent"),
                                           (7,7,126,126,123,78),strict=True))])
        html=R["distinct_check"]("test",result)
        for word in ("467 predictions","427.5 MiB","134 active rows","0.010 GiB","8.000 GiB",
                     "Process samples can miss","MLX peak",
                     "Cancelled chat</th><td>123</td><td>1</td><td>First",
                     "Cancelled agent</th><td>78</td><td>1</td><td>Second"):
            self.assertIn(word,html)
        with self.assertRaises(ValueError):
            R["distinct_check"]("test",dict(result,cases=result["cases"][:-1]))
        for field,value in (("peak_mlx_bytes",0),("process",dict(sampled_peak_bytes=1,samples=False))):
            bad=dict(result["cases"][0],**{field:value})
            with self.assertRaises(ValueError):
                R["distinct_check"]("test",dict(result,cases=[bad]+result["cases"][1:]))

    def test_sender_status(self):
        s=dict(n=8192,contract_verified=True,matched_agent_ids=168,matched_agent_states=6,served_chats=1,known_32k_a_errors=0,
               cancelled_chats=1,failed_chats=1,sampled_peak_bytes=10*2**30)
        view=R["safety"]({**self.bank,"example":("sender-device",s,{})})
        self.assertIn("Can both agents finish",view)
        self.assertIn("<td>Pass</td><td>168</td><td>6</td><td>1</td><td>1</td><td>1</td><td>10.00 GiB</td><td>0</td>",view)
        longer=dict(s,n=32704,known_32k_a_errors=3)
        again=R["safety"]({"other":("sender-device",longer,{})})
        self.assertIn("10.00 GiB</td><td>3</td>",again)
        self.assertIn("task failures",again)
        s["contract_verified"]=False
        self.assertIn("<td>Hold</td>",R["safety"]({"example":("sender-device",s,{})}))

    def test_schema_uses_earlier_answer(self):
        a=dict(case="archive_logbook",group="k32",unassisted=dict(correct=7))
        v=dict(case=a["case"],group=a["group"],intervened=True,unassisted_correct=2,
               structured_correct=8,final_slot="correct",verified=False,recovered_last_field=False)
        def show(rows):
            return R["recovery"]("example","schema",
                  dict(rows=rows,pairs=[v] if len(rows)==2 else [],failures=[{}] if not v["verified"] else []))
        self.assertIn("Incomplete pair",show([a]))
        view=show([a,a])
        self.assertIn("<td>7</td><td>Excluded</td><td>Excluded</td><td>Rejected",view)
        self.assertNotIn("Recovered",view)
        v.update(verified=True,unassisted_correct=7)
        self.assertIn("No recovery",show([a,a]))
        v.update(recovered_last_field=True)
        self.assertIn("<td>7</td><td>8</td><td>correct</td><td>Recovered",show([a,a]))
        with self.assertRaises(ValueError):
            show([a,dict(a,unassisted=dict(correct=6))])

    def test_gate_is_not_replaced_by_sensitivity(self):
        sample=dict(ttft_s=.2,decode_tps=20.,peak_bytes=1000)
        reading=dict(mlx=sample,oscilla=sample,speed_ratio=.968,speed_pass=False,
                     footprint_ratio=.294,claimed_identical_ids=64)
        long=dict(reading,speed_pass=None)
        run=dict(workloads=dict(coding_prompt=reading,context_16k=reading,context_32k=long),
                 failures=["context_16k speed"],follow_up=dict(first_text_s=.15,reused=16388,identical=1))
        summary=dict(stock_pass=False,aligned_id_matches=2890,decoded=dict(context_32k=dict(before_stop=5,n=5)))
        x=dict(prelaunch_gpu_above_15=2,missing_prelaunch_gpu=0,pairs_meeting_floor=2,omissions_meeting_floor=4)
        view=R["standard"](dict(comparison=run,summary=summary,sensitivity={"context_16k":x}))
        for text in ("Held","context_16k speed","No floor","2,890","29.4%","4 of five","0.9680×"):
            self.assertIn(text,view)

    def test_retained_chat_status_and_old_state(self):
        self.assertEqual(R["retained_checks"]({}),"")
        case=dict(profile="cancel-chat",matched_ids=180,child_commit=False,parent_commit=True,
                  held=dict(final=542638080),process=dict(sampled_peak_bytes=11<<30),contract_verified=True)
        other=dict(case,profile="cancel-agent",matched_ids=135,child_commit=True,parent_commit=False,
                   held=dict(final=23592960),contract_verified=False)
        view=R["retained_checks"]({"t":("retained",case,{}),"a":("retained",other,{})})
        for term in ("2 of 4","Previous","Both","Neither","22.5 MiB","517.5 MiB","11.00 GiB","Pass","Hold"):
            self.assertIn(term,view)

    def test_sustained_gate_holds_on_a_missing_resume(self):
        f=runpy.run_path(str(R["HERE"].parent/"ProjectSustainedChat/test_study.py"))
        policy=f["Policy"]
        rows=[]
        for j,(cmd,arm) in enumerate(zip(*policy.schedule(8192,"screen"),strict=True)):
            idle=j==1
            ws=[]
            for i in range(4):
                fault=j==0 and i==1
                ws.append(dict(index=i,ordinal=(8,16,16,8)[i],slot=None if idle else i%2,
                    status="cancelled" if fault else "served",chat_callbacks=4 if fault else 7,
                    agent_callbacks=0 if idle else 28,phase="direct" if idle else "resumed",
                    retained_kv_bytes=0 if idle else 401080320 if i==0 else 495<<20,
                    peak_required_kv_bytes=23592960 if idle else (495,607.5,720,720)[i]*2**20,
                    visible_ns=1000+j,terminal_ns=2000+j,first_callback_ns=1000+j))
            rows.append(dict(arm=arm,command=cmd,service_ns=60*10**9,windows=ws,native_resumed=not idle,
                 callbacks=(137,28,140)[j],completed_chats=(3,4,4)[j],completed_agents=0 if idle else 4,
                 resumes=0 if idle else 4,missed_polls=0,swapouts=0,sampled_below_12_gib=True,
                 peak_required_kv_bytes=ws[-1]["peak_required_kv_bytes"],
                 **{k:10<<30 for k in f["S"]["V"]["PEAKS"]}))
        def show():
            doc=dict(summary=policy.outcome(rows,f["PLAN"]),runs=rows)
            return R["repeated_chat"]("sample",doc)
        self.assertIn("8.00 correct tasks",show())
        rows[0]["windows"][1]["status"]="served"
        with self.assertRaisesRegex(ValueError,"retirement"):
            show()
        rows[0]["windows"][1]["status"]="cancelled"
        rows[2]["native_resumed"]=False
        self.assertIn("Functional gate missed",show())
        self.assertNotIn("8.00 correct tasks",show())

    def test_background_contract_ledger(self):
        s=dict(matched_ids=98,exact_turns=5,slot_checks=18,fresh_seed_reused=0,
               allocation_by_turn=[401080320,519045120,542638080,542638080,424673280],
               retained_chat_bytes=23592960,max_poll_gap_s=.9,contract_verified=False,
               process=dict(sampled_peak_bytes=11<<30,samples=81,missed_polls=1))
        view=R["background_check"]("fake",s)
        for value in ("98 predictions","Hold","517.5 MiB","22.5 MiB","405.0 MiB","0 reused rows","1 missed"):
            self.assertIn(value,view)
        self.assertNotIn("Verified for one session",view)
        with self.assertRaises(ValueError):
            R["background_check"]("bad",dict(s,allocation_by_turn=[]))

    def test_first_token_and_correctness_share_exactly_the_same_reads(self):
        from copy import deepcopy
        current={"ac-02":self.bank["ac-02"]}
        view=R["fresh_summary"]
        markup=view(current)
        for term in ("20.02%","16.89%","4.128 s","21.702 s","1 of 2 documents",
                     "0 of 2 documents","4 of 16 fields","30% checkpoint"):
            self.assertIn(term,markup)
        self.assertEqual(markup.count("See all four paired reads"),2)
        self.assertEqual(markup.count("Truncated"),2)
        for changes in (dict(tokens_sha256="a"*64),dict(reused=1),dict(swapout_pages=1),
                        dict(outcome="correct"),dict(ttft_s=0.1),dict(fields_correct=8)):
            c=deepcopy(current)
            c["ac-02"][1]["correct_latency"]["lengths"]["32704"]["current"]["records"][0].update(changes)
            with self.assertRaisesRegex(ValueError,"fresh summary"):
                view(c)

    def test_fresh_controls(self):
        html=R["fresh"](self.bank)
        for term in ("2.111–2.140×","6.436–7.283×","4 of 4 pairs","1,024 timed predictions",
                     "4 separate active-history audits","15 of 16","4 of 16","10.95 GiB"):
            self.assertIn(term,html)
        self.assertNotIn("pending",html)

    def test_timing_is_separate_from_arithmetic_sensitivity(self):
        times=self.bank["ac-02"][1]["timings"]
        view=R["arithmetic_cost"](times)
        for term in ("7.373 s","39.275 s","148.52 ms","1,295.92 ms","2.16 ms","hardware limit"):
            self.assertIn(term,view)
        with self.assertRaisesRegex(ValueError,"different AC controls"):
            R["arithmetic_cost"]({**times,"8192":dict(times["8192"],mean_original_s=1)})

    def test_cross_study_evidence(self):
        for value in ("1.80×","1.83×","29.07 s","29.41 s","585 resident calls",
                      "5 diverged only after a shared stop","4 differed earlier","726","426"):
            self.assertIn(value,self.output)
        with self.assertRaisesRegex(ValueError,"different AC control"):
            R["resident_cost"](dict(mean_current_s=12))

    def test_cross_cache_finding_requires_equivalent_prompts_and_both_losses(self):
        review=runpy.run_path(str(R["HERE"].parent/"ProjectPrecisionCrossover/review.py"))["review"]
        r=review()
        section=R["cache_crossover"](r)
        for term in ("47/48","46/48","14.24 GiB","lost Maple and Elm","exclude the logbook"):
            self.assertIn(term,section)
        self.assertIn(section,self.output)
        for update in (dict(matched_g64_ids=511),dict(k32_bf16_same_through_stop=8),dict(timing_eligible=True)):
            with self.assertRaises(ValueError):
                R["cache_crossover"](dict(r,**update))
        r["questions"][2]["bf16_lost"].pop()
        with self.assertRaisesRegex(ValueError,"field exchange"):
            R["cache_crossover"](r)

    def test_foreground_breakdown(self):
        suite=runpy.run_path(str(ROOT.parents[2]/"Research/ProjectWarmReview/test_review.py"))
        panel=suite["LinkedPanel"]()
        panel.setUp()
        try:
            detail=panel.panel(8192,"prompt")
            trial=dict(latency_review=detail,summary=dict(target_met=detail["target_met"]))
            block=R["warm_breakdown"](trial)
            for item in ("Chat 100/100","A 100/100","B 100/100","Mean idle","Largest increase"):
                self.assertIn(item,block)
            trial["summary"]["target_met"]=not detail["target_met"]
            with self.assertRaisesRegex(ValueError,"disagreeing"):
                R["warm_breakdown"](trial)
        finally:
            panel.doCleanups()

    def test_actual_follow_up(self):
        block=R["decode_probe"](self.bank)
        for value in ("202.3 ms","665.871 ms","199.036 ms","661.093 ms","194.714 ms",
                      "The original 424 ms miss still counts","follow16-01/verified.json"):
            self.assertIn(value,block)

    def test_only_26_row_dispatch_can_advance(self):
        shape=dict(stock_ms=10.,trimmed_ms=4.,wins=8,saved_pct=60.,compared_bf16=101,
                   advance_to_separate_trial=False)
        trial=dict(shapes={"26":dict(shape,wins=5),"42":shape},release_qualified=False)
        bank={"mock":("short-rows",{},trial)}
        view=R["decode_probe"](bank)
        self.assertIn("groups · Hold",view)
        self.assertIn("no first-token measurement",view)
        self.assertIn("5/8",view)
        trial["shapes"]["26"].update(wins=8,advance_to_separate_trial=True)
        self.assertIn("Test a full follow-up",R["decode_probe"](bank))
        shape["advance_to_separate_trial"]=True
        with self.assertRaises(ValueError):
            R["decode_probe"](bank)

    def test_masks_report_both_lengths_independently(self):
        def length(stats):
            return dict(stats=dict(all=stats))
        s=dict(lengths={"8192":length({"saved_pct":5}),"32704":length({"eligible":False})},
               advance_primary=True,primary_exact=False,all_exact=True,advance_lengths=[8192])
        report=R["probes"]({"mock":("word-decode",s,{})})
        for text in ("Packed word masks","−5.00%","Test 8K","Ineligible","<td>Yes</td>"):
            self.assertIn(text,report)
        s.update(advance_primary=False,all_exact=False,advance_lengths=[])
        self.assertIn("<td>No</td><td>Reject</td>",R["probes"]({"mock":("word-decode",s,{})}))

    def test_dictionary_is_distinct_from_failed_timing_study(self):
        _,_,audit=self.bank["dictionary-01"]
        _,_,stopped=self.bank["fast-k32-01"]
        self.assertFalse(stopped["complete"])
        self.assertTrue(audit["dictionary_pair_matched"] and audit["original_failure_preserved"])
        self.assertFalse(audit["timing_eligible"] or audit["release_qualified"])
        self.assertEqual(audit["rows"][0]["cache"],audit["rows"][1]["cache"])
        view=R["dictionary_audit"]("dictionary-01",audit)
        for item in ("11.02 GiB","10.70 GiB","0.809674 s","0.883814 s","diagnostic only"):
            self.assertIn(item,view)
        self.assertEqual(view.count("<td>8 / 8</td>"),2)

    def test_station_exchange_is_one_unscored_document(self):
        r=dict(documents=1,release_qualified=False,timing_eligible=False,eligible_for_unseen=False,
               complete=False,failures=[dict(index=3,codes=["anchor_drift"])],contrasts={})
        h=R["list_order"]("x",r)
        self.assertIn("launch 4 of six",h)
        self.assertIn("No comparison is scored",h)
        cases=[dict(arm=arm,name=question,slots=dict(Elm=dict(slot=2 if question=="exchange" else 8,
                  observed="correct" if question=="exchange" else "absent")),
                  correct_positions=7,visible_ids=48,stop=151645)
               for question in ("original","exchange","sham") for arm in ("g64","k32")]
        r.update(complete=True,failures=[],cases=cases,contrasts=dict(
            g64=dict(pattern="inconclusive"),k32=dict(pattern="late_omission_moves_to_cedar")))
        h=R["list_order"]("x",r)
        self.assertIn("do not isolate a cause",h)
        self.assertIn("Cedar was omitted when asked last",h)
        self.assertIn("No scores from the original study change",h)
        self.assertEqual(h.count("<td>7 / 8</td>"),6)
        for change in (dict(documents=6),dict(timing_eligible=True),dict(complete=False)):
            with self.assertRaises(ValueError):
                R["list_order"]("x",dict(r,**change))

    def test_planned_input_does_not_hide_new_deferrals(self):
        detail=R["ordering"]()
        self.assertIn(detail,self.output)
        for x in ("Offline projection","1,024","6 → 3","86,145","61,305","29/32","12/32",
                  "ticket 14","neither elapsed time nor process memory"):
            self.assertIn(x,detail)

    def test_decoder_hold_and_end_to_end_clock(self):
        entry=self.bank["shuffle-run-01"]
        block=R["decode_probe"]({"shuffle-run-01":entry})
        for item in ("16K generation with the new merge · Hold","4 of six","1,346","17,640",
                     "59 of 63","+220.36 ms","-40.18 ms","+180.19 ms","2 of six sooner",
                     "merge runs after the first ID","shuffle-run-01/verified.json"):
            self.assertIn(item,block)
        with self.assertRaisesRegex(ValueError,"clocks disagree"):
            R["decoder_screen"]("mock",dict(entry[2],mean_last_id_delta_ms=0.))

    def test_shuffle_cleared_first_gate(self):
        block=R["decode_probe"](self.bank)
        for item in ("SIMD shuffle · Eligible to test","484 of 504","117.04 µs","474.42","357.38",
                     "separate matched decoder comparison","shuffle-01/verified.json"):
            self.assertIn(item,block)

    def test_width_control_separates_interrupted_and_complete(self):
        r=dict(original_delta_pct=dict(ttft_s=10.71,forced_s=8.84),timing_diagnostic=None,
               failures=[dict(index=2,codes=["a<b"])])
        body=R["control8k"]("mock",r)
        for value in ("+10.71%","launch 3 of 20","a&lt;b","No timing comparison"):
            self.assertIn(value,body)
        clocks={k:dict(mean_delta_pct=-2.5) for k in ("ttft_s","forced_s","entry_to_first_s")}
        r.update(timing_diagnostic=dict(comparisons={k:dict(clocks=clocks) for k in ("AB","CD","AC","BD","AD")},
                                        warrants_follow_up_8k_only=False),failures=[])
        view=R["control8k"]("mock",r)
        for value in ("Hold","-2.50%","Entry to first ID","Packed K32 vs original G64"):
            self.assertIn(value,view)

    def test_lossless_operands_require_exact_accumulation_and_paid_conversion(self):
        h=runpy.run_path(str(R["HERE"].parent/"ProjectHalfExact/test_probe.py"))
        data=h["events"]()
        def raw(events):
            return dict(h["P"]["analyze"](events,0),pin="a"*64,evidence_sha256="f"*64,exit=0,
                        environment_verified=True,clock_missing=False,incomplete_event_bytes=0)
        page=lambda r:R["affine_backend"]({"sample":("half-exact",{},r)})
        clean=raw(data)
        for word in ("84,213,760","Including conversion","separate test with real weights"):
            self.assertIn(word,page(clean))
        self.assertIn("Keep the original",page(raw(h["events"](36))))
        data=data[:3]
        data[-1].update(first_step=1,bad32=1,fp32=[h["sealed"](1),h["sealed"](0)])
        bad=raw(data)
        for word in ("K=16","1 FP32 and 0 BF16","0 timing","No rate qualifies"):
            self.assertIn(word,page(bad))
        for change in (dict(promotion=True),dict(timing_commands_including_warmups=1),
                       dict(arithmetic_exact=True),dict(sensitivity=clean["sensitivity"])):
            with self.assertRaises(ValueError):
                page(dict(bad,**change))
        clean["results"][0]["charged"]["wins"]=5
        with self.assertRaises(ValueError):
            page(clean)

    def test_unrounded_history_does_not_erase_an_original_miss(self):
        h=runpy.run_path(str(R["HERE"].parent/"ProjectLayerHistory/test_study.py"))
        def one():
            x=h["Results"]()
            x.setUp()
            self.addCleanup(x.doCleanups)
            return x
        render=lambda x:R["layer_history"]("fixture",x)
        x=one()
        x.through(12)
        good=x.replay()
        for term in ("All four questions passed","6/8","7/8","8/8","12 of 12","Second dictionary"):
            self.assertIn(term,render(good))
        for change in (dict(supplied_history=True),dict(assisted=True),dict(timing_eligible=True),
                       dict(k32_pin="a"*64),dict(triplets=[])):
            with self.assertRaises(ValueError):
                render(dict(good,**change))
        good["cases"][1]["state"]["final_sha256"]="0"*64
        with self.assertRaises(ValueError):
            render(good)
        x=one()
        x.through(5)
        x.emit(5,h["R"]["anchor"]("sham"))
        stop=x.replay()
        self.assertIn("6 of 12",render(stop))
        self.assertIn("no positional gain",render(stop))
        self.assertNotIn("Exchange",render(stop))
        x=one()
        x.through(2)
        x.attempt(2)
        self.assertIn("interrupted",render(x.replay()))

    def test_private_feedback_uses_actual_pause_and_resume(self):
        check=runpy.run_path(str(R["HERE"].parent/"ProjectWarmParity/review.py"))
        doc=check["review"]()
        page=R["private_feedback"](doc)
        for term in ("4 of 8 (2 / 2)","21 K32","Pending","23"):
            self.assertIn(term,page)
        with self.assertRaises(ValueError):
            R["private_feedback"](dict(doc,transfer_of_g64_p95=True))
        with self.assertRaises(ValueError):
            R["private_feedback"](dict(doc,g64=dict(doc["g64"],after_private_feedback=8)))

    def test_late_drain_keeps_negative_memory_and_answer_outcomes(self):
        from tempfile import TemporaryDirectory
        h=runpy.run_path(str(R["HERE"].parent/"ProjectChunkDrain/test_chunk.py"))
        binder=R["B"]
        with TemporaryDirectory() as tmp:
            parent=Path(tmp).resolve()
            f=parent/"chunk"
            h["records"](f)
            pin=h["PIN"]
            report=h["D"]["review"](f,pin)[2]
            meta=dict(kind="chunk-drain",pin=pin,evidence=report["evidence"],stopped=False)
            verified=binder["generate"](f,meta,parent/"none")["verified.json"]
            self.assertEqual(binder["parse"](verified),report)
            page=lambda r:R["chunk_memory"]("mock",r)
            for phrase in ("9 waits","64 MiB","0/8","4/8","3%","161"):
                self.assertIn(phrase,page(report))
            for changed in (dict(first_passing_cadence=2),dict(allocation_bound_bytes=0),
                            dict(persistent_use=True),dict(pairs=[]),dict(adaptive_authority=True)):
                with self.assertRaises(ValueError):
                    page(dict(report,**changed))
            report["pairs"][0]["ttft_tax_percent"]=20
            with self.assertRaises(ValueError):
                page(report)
            d=parent/"failure"
            h["records"](d,count=1,mutate=lambda i,e:e["state"].update(active_sha256="7"*64))
            held=h["D"]["review"](d,pin)[2]
            self.assertIn("Stopped",page(held))
            self.assertIn("prior active sha256",page(held))

    def test_mixed_arithmetic_must_precede_speed(self):
        row=dict(words=5000,bad32=17,bad16=0,first_bad_k=16)
        data=dict(promotion=False,eligible_for_release=False,synthetic_only=True,
                  complete=False,failure="arithmetic_rejected",checks=[row],
                  timing_commands_including_warmups=0,timing_results=[])
        s=R["mixed_issue"]("trial",data)
        for word in ("K=16","5,000 positions","17 FP32 and 0 BF16","No speed measurements"):
            self.assertIn(word,s)
        with self.assertRaises(ValueError):
            R["mixed_issue"]("trial",dict(data,timing_commands_including_warmups=1))
        with self.assertRaises(ValueError):
            R["mixed_issue"]("trial",dict(data,promotion=True))
        clean=dict(row,bad32=0,first_bad_k=0)
        a={"median_gpu_ns":1_123_000}
        methods=dict(nax_nax=a,nax_classic=a,classic_classic=a)
        done=dict(data,checks=[clean]*6,complete=True,failure=None,
                  timing_commands_including_warmups=42,
                  timing_results=[dict(k=k,methods=methods) for k in (5120,17408)])
        self.assertIn("1.123 ms",R["mixed_issue"]("trial",done))

    def test_fragment_result_scopes_the_winner(self):
        stats=dict(resident_x2_ns=200_000_000,fragments_x2_ns=180_000_000,saved_pct=10)
        observed=dict(eligible_for_release=False,synthetic=True,inverse_words=602869760,exact=True,
                      long_totals=stats,long_by_order=dict(resident_first=stats,fragments_first=stats),
                      advance_to_first_reads=True)
        html=R["fragment_result"]("example",observed)
        for expected in ("Eligible for a separate","602,869,760","Standard first","Reordered first",
                         "100.00 ms","90.00 ms","−10.00%","15 long shapes"):
            self.assertIn(expected,html)
        self.assertIn("Hold",R["fragment_result"]("example",dict(observed,advance_to_first_reads=False)))
        self.assertNotIn("100.00 ms",R["fragment_result"]("example",dict(observed,exact=False)))
        with self.assertRaises(ValueError):
            R["fragment_result"]("example",dict(observed,eligible_for_release=True))

    def test_contiguous_arithmetic_and_layout_are_separate(self):
        absent=dict(status="not_run",repack_verified=False,layout_bound=False,encoded=False,
                    submitted=False,command_completed=False)
        bad=dict(status="numerical_failure",repack_verified=True,layout_bound=True,encoded=True,
                 submitted=True,command_completed=True,bad32=17,bad16=3,words=1024)
        result=dict(rows=[bad]+[absent]*7,complete=False,failure="numerical_failure")
        html=R["contiguous_backend"]("mock",result)
        for label in ("17 FP32 and 3 BF16","1,024","47.8125 MiB","5.46 GiB",
                      "Exact FP32 and BF16</th><td>0","Never started</th><td>7"):
            self.assertIn(label,html)
        result["rows"][0]=dict(absent,status="stopped_at_mps_encode",layout_bound=True,repack_verified=True)
        result["failure"]="stopped_at_mps_encode"
        html=R["contiguous_backend"]("mock",result)
        self.assertNotIn("disagreed",html)
        self.assertIn("Submitted</th><td>0",html)

    def test_layout_rejection_cannot_claim_numerical_or_speed_results(self):
        r=dict(failure="stopped_at_mps_layout",
               rows=[dict(status="stopped_at_mps_layout",m=2048,k=5120,n=17408)]+
                    [dict(status="not_run") for _ in range(7)])
        view=R["affine_backend"]({"mock":("affine",{},r)})
        for phrase in ("before the candidate","2,048 × 5,120 × 17,408","0 of 8","7 shapes","No candidate output"):
            self.assertIn(phrase,view)

    def test_no_speed_credit_for_matrix_counterexample(self):
        content=R["fresh"](self.bank)
        self.assertIn("same seven rounded intermediate products",content)
        self.assertIn("2⁻²⁵",content)
        self.assertIn("no speed credit",content)

    def test_k32_recheck_charges_wrong_answer_and_peak(self):
        data=self.bank["fast-k32-02"][2]
        html=R["fast_screen"]("fast-k32-02",data)
        for term in ("23/24 fields","3/4 strict","1,024 of 1,024","4 of 4 first waits",
                     "50.534 to 45.381 s","10.794 to 11.024 GiB","11.058 GiB",
                     "exit polls without a sample · 1"):
            self.assertIn(term,html)
        with self.assertRaises(ValueError):
            R["fast_screen"]("fast-k32-02",dict(data,confirmed_exit_misses=0))

    def test_k32_failed_launch_is_explicit(self):
        data=self.bank["fast-k32-01"][2]
        content=R["fast_screen"]("fast-k32-01",data)
        self.assertFalse(data["complete"])
        self.assertEqual(data["timed_pairs"],0)
        for label in ("448 of 448","3 of 3 completed audit pairs","eighth launch","no timed pair"):
            self.assertIn(label,content)
        self.assertNotIn("Mean first wait changed",content)

    def test_dictionary_preserves_the_prior_failure(self):
        review=dict(dictionary_pair_matched=False, rows=[dict(arm="native",codes=["poll_gap"],max_gap_s=1.501)])
        html=R["dictionary_audit"]("dictionary",review)
        for term in ("poll_gap","Unknown","1.501000 s","original fourth reference remains unverified"):
            self.assertIn(term,html)
        self.assertNotIn("Both launches matched",html)
        review["dictionary_pair_matched"]=True
        review["rows"]=[dict(arm=a,codes=[],matching_ids=64,max_gap_s=1.12) for a in ("native","reference")]
        html=R["dictionary_audit"]("dictionary",review)
        self.assertEqual(html.count("64 of 64"),2)
        self.assertIn("No timing or release decision changes",html)

    def test_overlap_is_two_questions_not_more_documents(self):
        info=self.bank["k32-02"][1]["matched_questions"]
        html=R["matched_questions"](info)
        self.assertEqual(info["all"],dict(frozen=[4,15,11,0],raw_slot=[10,15,5,0],anywhere=[11,15,4,0]))
        self.assertIn("from 0 to 1 of 2",html)
        self.assertIn("Count each question once",html)
        self.assertIn("four requested codes",html.lower())
        self.assertNotIn("different question set",self.output)

    def test_partial_digits_never_receive_additional_retrieval_credit(self):
        source=self.bank["k32-02"][2]["pairs"]
        (chat,)=[p["control"] for p in source if p["name"]=="chat" and p["n"]==32704]
        self.assertIn("3728415",chat["raw_runs"])
        self.assertIn("372841",chat["expected"].values())
        result=R["RECOVERY"]["decompose"]("chat",chat)
        self.assertEqual([result[k] for k in ("frozen","raw_slot","anywhere","malformed_runs")],[0,3,3,1])
        row=self.bank["panel-01"][2]["rows"][0]
        self.assertEqual(row["visible_text"].strip(),"8916352")
        self.assertEqual(row["details"]["kind"],"malformed")
        self.assertIsNone(row["details"]["other_station"])
        self.assertFalse(row["exact"])

    def test_held_probes(self):
        for text in ("232,243,200","70.69 µs","476 of 504","100 µs minimum",
                     "Shared attention follow-up stopped","4 of 4 fields","ACTIVE"):
            self.assertIn(text,self.output)

    def test_transfer_scheduling_is_separate_from_agent_accuracy(self):
        short = R["transition"]({"short": self.bank["t-edge-8192-01"]})
        long = R["transition"]({"long": self.bank["t-edge-32704-02"]})
        self.assertIn("Hold.",short)
        self.assertIn("36 of 36 total answers",short)
        self.assertIn("Screen passed.",long)
        self.assertIn("12 of 12 chats and 24 of 36 total answers",long)
        self.assertIn("672 IDs and 36 active states",long)

    def test_tiled_projection_report_excludes_end_to_end_gains(self):
        test=runpy.run_path(str(R["HERE"].parent/"ProjectPanelLocality/test_probe.py"))
        p=test["p"]
        doc=dict(p["summarize"](*test["sample"](test["synthetic"]())),
                 registration="a"*64,evidence_sha256="b"*64)
        memory=runpy.run_path(str(R["HERE"].parent/"ProjectPanelLocality/allocations.py"))["review"]
        rows=test["synthetic"]()
        doc["allocation_review"]=memory(test["sample"](rows)[0])
        self.assertIn("Review memory",R["tiles"]("locality-synthetic",doc))
        for row in rows[40:]:
            for series in row["times"].values():
                for x in series:
                    x[2]=1<<29
        sample=test["sample"](rows)
        doc.update(p["summarize"](*sample),allocation_review=memory(sample[0]))
        html=R["tiles"]("locality-synthetic",doc)
        self.assertIn("84 FP32 products",html)
        self.assertIn("1,200 BF16 outputs",html)
        self.assertIn("6.75 GiB",html)
        self.assertIn("Original first",html)
        self.assertIn("Tile first",html)
        self.assertIn("Storage review",html)
        self.assertIn("cannot qualify",html)
        with self.assertRaisesRegex(ValueError,"scope"):
            R["tiles"]("locality-synthetic",dict(doc,reader_test_authorized=True))

    def test_correct_work_preserves_denominators_and_failed_calls(self):
        import copy
        a=self.bank["c-smoke-8192-01"][1]["correct_work"]
        b=self.bank["c-smoke-32704-01"][1]["correct_work"]
        for data,expected in ((a,("8.63","12.19","10.06","7.45","1 / 1")),
                              (b,("1.06","1.03","2.10","1.96","0 / 1","50.52 s"))):
            html=R["correct_work"](data)
            for text in expected:
                self.assertIn(text,html)
            self.assertIn(html,self.output)
            self.assertIn("cannot establish p95",html)
        altered=copy.deepcopy(b)
        altered["arms"]["11"]["jobs"]["correct"]=3
        with self.assertRaisesRegex(ValueError,"incomplete queue"):
            R["correct_work"](altered)
        with self.assertRaisesRegex(ValueError,"evidence scope"):
            R["correct_work"](dict(a,p95_established=True))

    def test_early_keys_keep_the_first_stop_and_exact_trajectory(self):
        test=runpy.run_path(str(R["HERE"].parent/"ProjectEarlyRetrievalCheck/test_study.py"))
        for full in (False,True):
            sample=test["Records"]("test_complete_chain")
            self.addCleanup(sample.doCleanups)
            sample.setUp()
            sample.through(9 if full else 2)
            if not full:
                sample.emit(2,test["V"]["anchors"]("sham"))
            doc=sample.replay()
            html=R["early_keys"]("synthetic",doc)
            self.assertIn("Oak second",html)
            self.assertIn("All three orders" if full else "Stopped at launch 3",html)
            self.assertIn("No timing or deployment credit",html)
            self.assertEqual("Elm second" in html,full)
            doc["cases"][2]["comparison"]["first_difference"]=999
            with self.assertRaisesRegex(ValueError,"divergence"):
                R["early_keys"]("synthetic",doc)

    def test_value_comparison_requires_its_own_witness_and_negative_parent(self):
        test=runpy.run_path(str(R["HERE"].parent/"ProjectTailValues/test_study.py"))
        for full in (False,True):
            fixture=test["Test"]("test_complete_series")
            self.addCleanup(fixture.doCleanups)
            fixture.setUp()
            trial=fixture.fresh()
            for i in range(9 if full else 2):
                trial.emit(i)
            if not full:
                trial.emit(2,test["V"]["anchors"]("sham"))
            doc=trial.replay()
            html=R["early_keys"]("synthetic",doc,values=True)
            self.assertIn("prompt values",html)
            self.assertIn("key-only trial did not recover",html)
            self.assertIn("All three orders" if full else "Stopped at launch 3",html)
            self.assertNotIn("prompt keys help",html)
            doc["cases"][2]["value_tag"]=0xa511
            with self.assertRaisesRegex(ValueError,"value witness"):
                R["early_keys"]("synthetic",doc,values=True)

    def test_natural_clocks_keep_failures_and_caps(self):
        suite=runpy.run_path(str(R["HERE"].parent/"ProjectNaturalState/test_natural.py"))["Cases"]
        for n,code in ((16,0),(3,1),(8,None)):
            t=suite()
            t.setUp()
            try:
                t.write(n,last_code=code)
                doc=t.doc()
                html=R["natural_state"]("sample",doc)
                self.assertIn("All 16 observations" if n==16 else "Later requests deferred",html)
                self.assertIn("Wrong stop",html)
                doc["groups"]["32704/current"]["correct_stopped"]+=1
                with self.assertRaises(ValueError):
                    R["natural_state"]("sample",doc)
            finally:
                t.doCleanups()

    def test_new_backend_clock_comparison_needs_all_control_clocks(self):
        helper=runpy.run_path(str(Path(__file__).resolve().parents[1]/"ProjectClockAccuracy/test_score.py"))
        for n in (1,26,48):
            record=helper["report"](n,torn=n<48)
            raw=R["B"]["backend_check"](record,record["pin"],record["evidence"],n<48)
            score=R["B"]["supervised_clocks"](record,record["pin"],record["evidence"],n<48)
            self.assertEqual(raw,{k:v for k,v in score.items() if k!="supervision"})
            part=R["backend_clocks"]("example",score)
            self.assertIn("missing returns",part)
            self.assertIn("cannot establish a winner",part)
            self.assertTrue(all(g["guarded_correct"]==0 for g in score["supervision"]["groups"].values()))
            self.assertIn("Launch to text",part)
            self.assertIn("Right/min",part)
            self.assertIn("no matching three-way",part)
            if n<48:
                self.assertIn(f"Stopped at position {n} · {n+1} of 48",part)
                self.assertIn("interrupted",part)
            else:
                self.assertIn("All 48 positions accounted for",part)
                self.assertNotIn("7.50",part)
                fixture=runpy.run_path(str(R["HERE"].parent/"ProjectClockLimit/test_limit.py"))
                inputs=fixture["fixture"]()
                receipts=[fixture["BATCH"]]+[fixture["slot"](i) for i in range(3,48)]
                good=fixture["check"](inputs,receipts)
                checked=R["backend_clocks"]("example",dict(inputs[1],supervision=good))
                self.assertNotIn("missing returns",checked)
                self.assertIn("4 / 4",checked)
                self.assertIn("7.50",checked)
                receipts[-1]["returncode"]=1
                failed=fixture["check"](inputs,receipts)
                self.assertIn("supervisory failures 1",R["backend_clocks"]("example",dict(inputs[1],supervision=failed)))
            with self.assertRaisesRegex(ValueError,"terminal disposition"):
                R["B"]["backend_check"](record,record["pin"],record["evidence"],n==48)
            with self.assertRaisesRegex(ValueError,"unsupported backend"):
                R["backend_clocks"]("example",dict(score,eligible_for_claims=True))

    def test_rolling_activation_gate_and_separate_timing(self):
        data=runpy.run_path(str(Path(__file__).resolve().parents[1]/"ProjectPromptOverlap/test_probe.py"))
        core=data["p"]["summarize"](*data["samples"](data["records"]()))
        doc=dict(core,registration="a"*64,evidence_sha256="b"*64)
        out=R["rolling"]("fake",doc)
        self.assertIn("synthetic activations",out)
        self.assertIn("4.99%",out)
        v=doc["lengths"]["8192"]
        v["screen_pass"]=not v["screen_pass"]
        with self.assertRaisesRegex(ValueError,"prefetch decision"):
            R["rolling"]("fake",doc)

    def test_grouped_stop_and_promotion(self):
        data=runpy.run_path(str(Path(__file__).resolve().parents[1]/"ProjectCriticalPath/test_probe.py"))
        analyze=data["S"]["analyze"]
        def trial(obj,rc):
            return dict(analyze(obj,rc),pin="a"*64,evidence="b"*64,guarded=True,exit=rc)
        g=trial(data["fake"](),0)
        self.assertIn("Eligible for a separate test",R["grouped_decode"]("fake",g))
        g["wins"]=377
        with self.assertRaisesRegex(ValueError,"grouped decision"):
            R["grouped_decode"]("fake",g)
        h=trial(data["changed"](),3)
        self.assertIn("No timing qualifies",R["grouped_decode"]("fake",h))
        h["wins"]=1
        with self.assertRaisesRegex(ValueError,"grouped failure"):
            R["grouped_decode"]("fake",h)

    def test_shared_retrieval_checks_each_answer_before_pooling(self):
        part=R["shared_retrieval"](self.bank)
        self.assertIn(part,self.output)
        for phrase in ("5 / 5","6 / 8","4 / 8","1 / 2","8 / 8","2 / 2",
                       "only to agent B","delivery 22","Delivery 23","cannot prove erasure"):
            self.assertIn(phrase,part)
        complete=lambda tag:any(k==tag and doc["complete"] for k,s,doc in self.bank.values())
        self.assertEqual("in the verified forward K32 trials" in part,complete("shared-k32"))
        self.assertEqual("also passed in reverse order" in part,complete("receiver"))

    def test_cross_profile_veto_and_original_fields(self):
        text=R["field_stability"](self.bank)
        for word in ("Same 47 fields","43 prompt and profile","index 43","5/8","7/8","Cedar","Birch",
                     "No profile solved","BF16","Absent","At cap"):
            self.assertIn(word,text)
        self.assertIn(text,self.output)
        copy=dict(self.bank)
        k,s,f=copy.pop("order-01")
        self.assertEqual(R["field_stability"](copy),"")
        copy["order-01"]=(k,s,dict(f,complete=False))
        self.assertRaises(ValueError,R["field_stability"],copy)

    def test_unavailable_controls_never_equal_stopped_answers(self):
        source=runpy.run_path(str(R["HERE"].parent/"ProjectPrecisionJoin/test_review.py"))
        bank=source["public"]()
        self.assertEqual(R["precision_controls"](bank),"")
        rows=source["add"](bank)
        text=R["precision_controls"](bank)
        for phrase in ("1 of 1 comparable controls match","2 of 3 planned","birch_not_recovered"):
            self.assertIn(phrase,text)
        for r in rows[:2]:
            r["state"]["final_sha256"]="d"*64
        rows[1]["comparison"]["reference_final_sha256"]="d"*64
        text=R["precision_controls"](bank)
        self.assertIn("0 of 1 comparable controls match",text)
        self.assertIn("sham · final",text)

    def test_precision_changes_keep_original_slots_and_visible_codes_separate(self):
        part=R["precision_decision"](self.bank)
        for phrase in ("Confirmation on hold","the original cache placed 28 correctly",
                       "narrower key groups placed 47 correctly","increased from 4 to 7 across 8 requests",
                       "Only 7 requested codes","5 of 9 pairs agreed","All 64 IDs agreed in 0 pairs",
                       "<td>19</td><td>0</td><td>7</td><td>0</td>","8K mean first-ID",
                       "assisted stops add no credit"):
            self.assertIn(phrase,part)
        self.assertIn(part,self.output)
        from copy import deepcopy
        broken=dict(self.bank)
        broken["k32-02"]=deepcopy(broken["k32-02"])
        broken["k32-02"][2]["pairs"][0]["candidate"]["exact"]=False
        with self.assertRaises(ValueError):
            R["precision_decision"](broken)

    def test_order_totals_never_include_assisted_success(self):
        import copy
        data=self.bank["order-01"][1]["order_attribution"]
        html=R["order_attribution"](data)
        for text in ("12 / 24","14 / 24","21 / 24","22 / 24","1 / 3","index 42","index 48",
                     "No assisted run was made for that order"):
            self.assertIn(text,html)
        self.assertIn(html,self.output)
        altered=copy.deepcopy(data)
        altered["by_arm"]["k32"]["strict"]=2
        with self.assertRaisesRegex(ValueError,"unassisted"):
            R["order_attribution"](altered)
        altered=copy.deepcopy(data)
        altered["by_arm"]["k32"]["cases"]["sham"]["first_wrong_prefix_id_index"]=48
        with self.assertRaisesRegex(ValueError,"one-space bound"):
            R["order_attribution"](altered)

    def test_fresh_correctness_keeps_failed_turns_and_missing_stop_clocks(self):
        base=self.bank["ac-02"][1]["correct_latency"]
        html=R["correct_latency"](base)
        self.assertEqual(html.count("No success"),2)
        self.assertIn("10.355–12.715 s",html)
        self.assertIn("8.323–10.583 s",html)
        self.assertIn("Truncated",html)
        self.assertIn("They overlap",html)
        with self.assertRaises(ValueError):
            R["correct_latency"](dict(base,natural_stop_clocks=True))
        import copy
        incomplete=copy.deepcopy(base)
        incomplete["lengths"]["32704"]["current"]["records"].pop()
        with self.assertRaisesRegex(ValueError,"all fresh requests"):
            R["correct_latency"](incomplete)

    def test_restore_distinguishes_reservations_from_samples(self):
        from tempfile import TemporaryDirectory
        fixture=runpy.run_path(str(R["HERE"].parent/"ProjectRestoreFitCheck/test_study.py"))
        with TemporaryDirectory() as tmp:
            pin,doc=fixture["make"](Path(tmp).resolve()/"control",8192)
            doc["budget_check"]=R["B"]["fit_check"](doc,pin,doc["evidence"],False)
            html=R["warmed"]({"sample":("restore-fit",{},doc)})
            for label in ("90 MiB of reserved capacity","384 predictions","Peak GiB","To visible","unproven"):
                self.assertIn(label,html)
            with self.assertRaises(ValueError):
                R["restore_table"]("sample",dict(doc,budget_check=None))
            doc["processes"][4]["quality"]["exact"]=False
            with self.assertRaises(ValueError):
                R["restore_table"]("sample",doc)

    def test_admission_reports_overlapping_counters_without_authorizing_dispatch(self):
        probe=runpy.run_path(str(R["HERE"].parent/"ProjectAdmissionProbe/test_probe.py"))
        for n in (8192,32704):
            p,pin,items=probe["panel"](n)
            doc=probe["Study"](probe["CTX"]).summarize(p,pin,items)
            summary=doc["summary"]
            html=R["warmed"]({"sample":("admission",summary,doc)})
            self.assertIn("16 boundary samples",html)
            self.assertIn("Observed",html)
            self.assertIn(("7" if n==8192 else "5")+" of seven",html)
            self.assertIn("No certified scratch bound",html)
            obs=doc["runs"][2]["observation"]
            obs["final_active_delta_bytes"]+=1
            with self.assertRaisesRegex(ValueError,"boundary"):
                R["admission_table"]("sample",doc)
            obs["private_delta_equal"]=False
            with self.assertRaisesRegex(ValueError,"summary"):
                R["admission_table"]("sample",doc)
            summary.update(clean_observation=False,final_deltas_match_private_kv=False)
            self.assertIn("Hold",R["admission_table"]("sample",doc))
            summary["allocation_bound_bytes"]=1
            with self.assertRaisesRegex(ValueError,"observation scope"):
                R["admission_table"]("sample",doc)

    def test_accounting_cannot_clear_an_admission(self):
        mem=runpy.run_path(str(R["HERE"].parent/"ProjectMemoryObservations/test_review.py"))
        for n in (8192,32704):
            raw,pin,stamp=mem["archive"](n)
            obj=R["B"]["parse"](raw["verified.json"])
            meta=dict(pin=pin,evidence=stamp,kind="admission",stopped=False)
            floor=R["B"]["observed_charges"](raw,meta,obj)
            obj["observed_charges"]=floor
            self.assertIn("accounting minimum",R["admission_table"]("synthetic",obj))
            floor["authorized"]=True
            with self.assertRaisesRegex(ValueError,"accounting claim"):
                R["admission_table"]("synthetic",obj)

    def test_answer_suffixes_and_conditional_controls(self):
        q=runpy.run_path(str(R["HERE"].parent/"ProjectLossIsolation/review.py"))["review"]()
        self.assertIn("41 IDs",R["loss_table"](q))
        with self.assertRaises(ValueError):
            R["loss_table"](dict(q,changes_scores=True))
        test=runpy.run_path(str(R["HERE"].parent/"ProjectCrossHistory/test_study.py"))["CrossTests"]()
        self.addCleanup(test.doCleanups)
        test.setUp()
        path,pin=test.save("overlap",choices={3:22,4:17,5:151645,6:220})
        doc=test.r.replay(path,pin)
        with self.assertRaises(ValueError):
            R["cross_table"]("example",doc,None)
        info=dict(equal_proposals=49,stop=151645)
        self.assertIn("Supplied order",R["cross_table"]("example",doc,info))
        doc["contrasts"]["42"]["pattern"]="question"
        with self.assertRaises(ValueError):
            R["cross_table"]("example",doc,info)

    def test_restore_service_scope_and_failure(self):
        import tempfile
        from unittest.mock import patch
        from copy import deepcopy
        mock=runpy.run_path(str(R["HERE"].parent/"ProjectRestoreService/test_service.py"))
        with tempfile.TemporaryDirectory() as d,patch.dict(mock["C"],compound=mock["synthetic"]):
            f=Path(d).resolve()
            def fit(n,prior=None):
                folder=f/f"fit{n}"
                pin,v=mock["t"]["make"](folder,n,prior)
                return folder,pin,v["evidence"]
            short=fit(8192)
            parents=mock["s"]["prerequisite"](short,fit(32704,short),mock["ctx"])
            p,a=mock["panel"](f/"small",8192,parents)
            _,b=mock["panel"](f/"large",32704,parents,(f/"small",p,a["evidence"]))
            self.assertIn("2,112",R["service_table"]("small",a))
            for word in ("3,060.0","2,430.0","3,172.5","2,048","fresh-a","no chat score","replacement for A"):
                self.assertIn(word,R["warmed"]({"long":("restore-service",{},b)}))
            self.assertEqual(len(R["B"]["entries"](f/"large","restore-service")),23)
            bad=deepcopy(b)
            bad["jobs"][9]["deferred"]=[]
            with self.assertRaises(ValueError):
                R["service_table"]("bad",bad)
            with self.assertRaises(ValueError):
                R["service_table"]("bad",dict(b,agent_quality_failures=[]))
            b.update(complete=False,terminal=dict(b["terminal"],reason="postflight"))
            self.assertIn("No admission claim",R["service_table"]("stopped",b))

    def test_final_prompt_only_cannot_change_the_original_gate(self):
        mock=runpy.run_path(str(R["HERE"].parent/"ProjectQuestionPrecision/test_study.py"))
        case=mock["Evidence"]()
        self.addCleanup(case.doCleanups)
        case.setUp()
        packets=case.start()
        for i in range(9):
            packets.emit(i)
        doc=packets.replay()
        display=R["question_precision"]
        result=display("conditional",doc)
        for expected in ("Three orders","63 previous","9.84 MiB","6 / 8","7 / 8","8 / 8","speed credit"):
            self.assertIn(expected,result)
        for k in ("assisted","release_qualified","eligible_for_unseen","hardware_visits_measured"):
            with self.assertRaises(ValueError):
                display("credit",dict(doc,**{k:True}))
        doc["triplets"][0]["resource_observations"][2]["carry_owned"]-=1
        with self.assertRaises(ValueError):
            display("accounting",doc)

    def test_activation_is_an_upper_bound_and_preserves_failures(self):
        import tempfile
        probe=runpy.run_path(str(R["HERE"].parent/"ProjectActivationCheck/test_study.py"))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()/"source"
            probe["make"](root)
            v=probe["review"](root,probe["PIN"])[2]
            text=R["census"]("activation-test",v)
            for word in ("624","2496","0 / 8","2.933%","2.204%","no speed credit","Retire this shortcut"):
                self.assertIn(word,text)
            for key in ("timing_eligible","reuse_authorized","release_qualified"):
                with self.assertRaises(ValueError):
                    R["census"]("bad",dict(v,**{key:True}))
            v.update(verified=1,complete=False,retire_both=False,rows=v["rows"][:1],
                     failure=dict(phase="sampling",marker=dict(index=1)))
            self.assertIn("during sampling",R["census"]("stopped",v))
            v["rows"][0]["correct_positions"]=0
            with self.assertRaises(ValueError):
                R["census"]("drift",v)

    def test_terminal_wait_display_and_attempts(self):
        sample=runpy.run_path(str(R["HERE"].parent/"ProjectWarmCompletion/test_review.py"))
        for n in (8192,32704):
            obj=sample["REVIEW"](*sample["screen"](n))
            s=dict(profile="screen",n=n,correct_stop=obj)
            html=R["warm_stops"](s)
            self.assertIn("Process/min",html)
            self.assertEqual("no success" in html,n==32704)
            self.assertIn("528.0 ms" if n==32704 else "456.9 ms",html)
            obj["panels"][-1]["attempts"]-=1
            with self.assertRaises(ValueError):
                R["warm_stops"](s)

    def test_repeats_and_preloads_are_not_distinct_questions(self):
        report=runpy.run_path(str(R["HERE"].parent/"ProjectWarmAnswers/review.py"))["review"]()
        html=R["warm_answers"](report)
        self.assertIn("Three distinct requests",html)
        self.assertIn("0 / 12",html)
        self.assertIn("comparison is pending",html)
        report["g64"]["service_correct"]+=report["g64"]["preload_checks"]
        with self.assertRaises(ValueError):
            R["warm_answers"](report)

    def test_answer_coverage_on_the_collector_format(self):
        # A synthetic replay checks that the independent answer review accepts
        # the actual warm collector schema. Never append its data to the catalog.
        from tempfile import TemporaryDirectory
        fixture=runpy.run_path(str(R["HERE"].parent/"ProjectWarmKeys/test_study.py"))
        service,p,pin=fixture["screen"]()
        encode=fixture["encode"]
        reviewer=runpy.run_path(str(R["HERE"].parent/"ProjectWarmAnswers/review.py"))["review"]
        with TemporaryDirectory() as tmp:
            path=Path(tmp).resolve()
            (path/"plan.json").write_bytes(encode(p))
            for i in range(16):
                row=fixture["capture"](p,pin,i)
                (path/f"{i:02}.json").write_bytes(encode(row))
            report,registry=service.done(path,pin)
            (path/"registry.json").write_bytes(encode(registry))
            (path/"verified.json").write_bytes(encode(report))
            stamp=sha256(encode(registry)).hexdigest()
            actual=service.replay(path,stamp)
            evidence=reviewer(screen=(path,pin,stamp))
            self.assertTrue(evidence["k32_quality_verified"])
            self.assertIn("all three correct answers",R["warm_answers"](evidence))
            self.assertIn("0 of 12 loaded",R["warm_key_panel"]("sample",actual))

    def test_k32_warm_keeps_missed_service_and_cancel_separate(self):
        guard=dict(complete=True,release_qualified=False,paired_p95_established=False)
        pre=dict(guard,contract_verified=True,receiver="agent_b",cancelled_prefix_ids=4,
                 matched_active_states=3,revoked_calls=3,delivered_ids=63,removals=1,timing_eligible=False)
        panel=R["warm_key_panel"]
        self.assertIn("excluded from service",panel("unit",dict(summary=pre,runs=[{}])))
        with self.assertRaises(ValueError):
            panel("unit",dict(summary=dict(pre,revoked_calls=2),runs=[{}]))
        cell=dict(n=2,user_ms=382,submit_ms=370,queue_ms=93,last_s=64)
        data=dict(alone=cell,deadline=cell,decode=dict(cell,n=4))
        screen=dict(guard,profile="screen",n=32704,processes=16,loaded=12,standalone=4,all_correct=40,
                    matched_active_states=40,correct_chats=16,delivered_ids=784,warmup_ids=112,
                    warmup_reused=0,missed_polls=0,swapouts=0,eligible=True,peak_gib=11,
                    peak_required_kv_bytes=1805*2**20,timing_descriptive_only=True,
                    screen_pass=False,ordinary_delivered=False,use_one_for_generation=False,
                    means=dict(one=data,two=data))
        rows=[dict(mode="alone")]*4+[dict(mode="decode",on_time_service=i!=7) for i in range(12)]
        self.assertIn("1 of 12 loaded",panel("unit",dict(summary=screen,runs=rows)))
        for change in (dict(screen_pass=True),dict(ordinary_delivered=True),dict(delivered_ids=896),
                       dict(peak_gib=12),dict(paired_p95_established=True),dict(release_qualified=True)):
            with self.assertRaises(ValueError):
                panel("unit",dict(summary=dict(screen,**change),runs=rows))

    def test_warm_visibility_is_an_additional_timing_gate(self):
        sample=runpy.run_path(str(R["HERE"].parent/"ProjectVisibleCallback/test_review.py"))
        for n in (8192,32704):
            g=sample["review"](*sample["screen"](n))
            self.assertTrue(R["first_digit_guard"]("sample",g)[0])
            bad=dict(g,checked_jobs=39,issues=[{"reason":"late"}],original_target_met=True)
            text=R["warmed"]({"sample":("warm",dict(callback_guard=bad),{})})
            self.assertIn("39/40",text)
            self.assertIn("Original gate passed. Timing withheld",text)
            self.assertNotIn("Busy p95",text)
        self.assertFalse(R["first_digit_guard"]("sample",None)[0])

    def test_complete_arrivals_keep_both_failure_modes(self):
        fixture=runpy.run_path(str(R["HERE"].parent/"ProjectWarmCompletion/test_review.py"))
        p,r,_=fixture["simulated_tail"]()
        html=R["warm_arrivals"](r["summary"],r)
        self.assertIn("correct in 0/100 groups",html)
        self.assertIn("resumed 100 times",html)
        seen=[v for v in r["runs"] if v["mode"]!="alone"]
        seen[0].update(route="agent_b",on_time_service=False)
        seen[1].update(route="before_b",disposition="deferred",native_resumed=False,on_time_service=False)
        s=fixture["Warm"].outcome(r["runs"],p)
        html=R["warm_arrivals"](s,r)
        for text in ("2/100 chats missed","A served 98","B served 1","1 required","resumed 99"):
            self.assertIn(text,html)
        for fault in (dict(resumed=100),dict(missed_target_arrivals=1),dict(target_met=True),
                      dict(dispositions={"served":100}),dict(exact_loaded_all=300)):
            with self.assertRaises(ValueError):
                R["warm_arrivals"](dict(s,**fault),r)

    def test_resource_hold_preserves_counts_before_visible_gate(self):
        fixture=runpy.run_path(str(R["HERE"].parent/"ProjectWarmCompletion/test_review.py"))
        p,r,rows=fixture["screen"](32704)
        record=rows[0]["trace"]
        record["missed"].append(record["samples"].pop(0)["seconds"])
        r["runs"][0].update(samples=len(record["samples"]),missed_polls=1,other_missed_polls=1)
        r["summary"]=fixture["Warm"].outcome(r["runs"],p)
        s=dict(r["summary"],correct_stop=fixture["REVIEW"](p,r,rows))
        visible=runpy.run_path(str(R["HERE"].parent/"ProjectVisibleCallback/review.py"))["review"]
        s["callback_guard"]=visible(p,r,rows)
        html=R["warmed"]({"sample":("warm",s,r)})
        for text in ("40/40","resource hold","28/40 individual","1 missed memory"):
            self.assertIn(text,html)
        for text in ("Process/min","Busy p95","ms on average"):
            self.assertNotIn(text,html)
        with self.assertRaisesRegex(ValueError,"require resource"):
            R["warm_stops"](s)
        with self.assertRaisesRegex(ValueError,"resource hold"):
            R["warm_resources"]("sample",dict(s,eligible=True))
        s["correct_stop"]["panels"][0]["service_per_minute"]=1
        with self.assertRaisesRegex(ValueError,"credited held rate"):
            R["warm_resources"]("sample",s)

    def test_warm_peak_offsets_keep_the_original_gate(self):
        _,s,r = self.bank["v-screen-8192-02"]
        self.assertFalse(r["summary"]["advance"])
        self.assertEqual(len(r["summary"]["memory_regressions"]),3)
        loaded=[p for p in s["peak_pairs"] if p["mode"]=="decode"]
        self.assertEqual([(x["control"],x["candidate"]) for x in loaded],[(2,3),(4,5),(11,10),(13,12)])
        self.assertEqual(loaded[0]["resident"],(8650752,8781824,131072))
        self.assertEqual(loaded[2]["resident"],(-81920,-16384,65536))
        self.assertTrue(all(p["mlx"]==0 for p in loaded))
        self.assertEqual(len(s["peak_pairs"]),8)
        self.assertIn("RSS growth",R["peak_table"](s))
        self.assertIn("11 → 10",R["peak_table"](s))

    def test_memory_pair_bindings_and_growth(self):
        import json
        folder = ROOT/"evidence/v-screen-8192-02/data"
        markers = [json.loads((folder/f"{i:02}.json").read_bytes())["marker"] for i in range(16)]
        runs = self.bank["v-screen-8192-02"][2]["runs"]
        compare=R["PEAKS"]["compare"]
        for bad in (markers[:14],markers[::-1],markers[:2]+markers[3:4]+markers[2:3]+markers[4:]):
            with self.assertRaises(ValueError):
                compare("veto",runs,bad)
        bad=markers.copy()
        bad[0]=dict(bad[0],before=dict(bad[0]["before"],peak_footprint_bytes=2**40))
        with self.assertRaisesRegex(ValueError,"lifetime peak"):
            compare("veto",runs,bad)
        for kind in ("service","yield","postnorm"):
            arms=R["PEAKS"]["ARMS"][kind]
            changed=[dict(item,arm=arms[int(item["arm"]=="recheck")]) for item in runs]
            updated=[dict(item,arm=r["arm"]) for item,r in zip(markers,changed,strict=True)]
            self.assertEqual(compare(kind,changed,updated),compare("veto",runs,markers))
            with self.assertRaisesRegex(ValueError,"unmatched"):
                compare(kind,[changed[0]]+changed[:-1],[updated[0]]+updated[:-1])

    def test_layer_checks_hold_for_both_shortfall_and_memory(self):
        name="post-screen-8192-01"
        kind,summary,r=self.bank[name]
        self.assertEqual(kind,"postnorm")
        page=R["interruption_windows"](name,summary,r)
        for word in ("Hold","197.31","189.97","7.34 ms against a 10 ms minimum",
                     "Standalone lifetime RSS","6.59% against a 2% ceiling","32 of 32"):
            self.assertIn(word,page)
        for update in (dict(advance=True),dict(memory_regressions=[]),dict(mean_arrival_saved_ms=10.01)):
            with self.assertRaisesRegex(ValueError,"changed interruption decision"):
                R["interruption_windows"](name,dict(summary,**update),r)

    def test_service_report_shows_measured_centers_without_rescaling(self):
        name="s-screen-8192-01"
        kind,summary,verified=self.bank[name]
        self.assertEqual(kind,"service")
        self.assertEqual((summary["all_correct"],summary["matched_active_states"]),(32,32))
        self.assertFalse(summary["advance"])
        panel=R["warmed"]({name:(kind,summary,verified)})
        for word in ("private chat evaluation","193.4 ms","193.7 ms","174.1 ms","+0.61 ms",
                     "3 memory checks regressed","Hold",name):
            self.assertIn(word,panel)

    def test_new_state_pairs_bind_each_timed_request_without_a_speed_claim(self):
        name="state-02"
        kind,_,report=self.bank[name]
        self.assertEqual(kind,"timed-state")
        self.assertTrue(report["complete"])
        self.assertFalse(report["failure"] or report["adaptive_authority"] or
                         report["timing_eligible"] or report["release_qualified"])
        self.assertEqual((report["verified"],len(report["rows"])),(8,8))
        self.assertEqual(report["pin"],"3004ca66de3514d1d34f9be50850a25aaaad3a42e72d1fdb13ad8be7d22094e5")
        self.assertEqual(report["evidence"],"34f71fe5dbf3621809b1292e67818aa15420c9b4ff462ba9996030541875f5cc")
        self.assertNotEqual(report["evidence"],self.bank["state-01"][2]["evidence"])
        rows=report["rows"]
        self.assertEqual([x["correct_positions"] for x in rows],[8,8,7,7,0,0,4,4])
        self.assertEqual([x["exact_answer"] for x in rows],[True]*2+[False]*6)
        self.assertEqual([x["first_ns"] for x in rows],
                         [9106964042,8069449542,8065724875,9108068667,
                          44370270083,49288475125,50622227750,45577091208])
        for i,x in enumerate(rows):
            self.assertEqual(x["matched_ids"],64)
            self.assertFalse(x["issues"])
            self.assertEqual(x["active_bytes"],40*8*144*((8192 if i<4 else 32704)+63))
            for k in ("active_sha256","prompt_after_sha256","active_bytes","allocated_bytes"):
                self.assertEqual(x[k],rows[i^1][k])
            p=x["process"]
            self.assertLess(p["sampled_peak_bytes"],12<<30)
            self.assertEqual((p["missed_polls"],p["possible_exit_polls"],p["swapouts"]),
                             (int(i==7),int(i==7),0))
        self.assertEqual(len({x["active_sha256"] for x in rows}),4)
        page=R["timed_state"](name,report)
        self.assertIn("512 predictions in verified streams and 4 complete cache pairs",page)
        self.assertIn("cannot establish a speedup",page)
        self.assertIn(page,self.output)

    def test_process_high_water_and_timed_state_agree_without_adding_counters(self):
        kind,_,r=self.bank["footprint-02"]
        self.assertEqual((kind,r["disposition"],r["complete"]),("launch-footprint","NotBounded",True))
        self.assertEqual(r["pin"],"ef91a21d4ffceb57c410133f95b9486189d251db5b10c9ac8d667439ce00f890")
        self.assertEqual(r["evidence"],"333f1e00f29ef12679b334c1576e2fd287e15c73f8b9ce8a5c10b98305f1861a")
        self.assertIsNone(r["linked_timed_state"])
        self.assertFalse(r["adaptive_authority"] or r["timing_eligible"] or r["release_qualified"])
        src=R["HERE"].parent/"ProjectLaunchFootprint/study.py"
        f=runpy.run_path(str(src))
        ts=self.bank["state-02"][2]
        pair=f["link"](ROOT/"evidence/footprint-02/data",r["pin"],r["evidence"],
                       ROOT/"evidence/state-02/data",ts["pin"],ts["evidence"])["linked_timed_state"]
        self.assertEqual(pair,dict(pin=ts["pin"],evidence=ts["evidence"],matched_jobs=8,
                                   matched_ids=512,matched_active_digests=8,matched_prompt_digests=8))
        self.assertEqual([t["current_minus_original_bytes"]["peak_process_observation_bytes"]
                          for t in r["matched_pairs"]],[31916440,41009392,258981912,250577064])
        for x in r["rows"]:
            self.assertEqual(x["memory"]["final_task_peak_first_seen"]["footprint_peak"],"prepared")
            self.assertEqual((x["process"]["missed_polls"],x["process"]["swapouts"]),(0,0))
            self.assertLess(x["memory"]["peak_process_observation_bytes"],12<<30)
        page=R["fresh_memory"]("footprint-02",kind,r)
        for phrase in ("+246.98","+238.97","+147.59","+201.94","1,485.0","Do not add"):
            self.assertIn(phrase,page)
        self.assertIn(page,self.output)

    def test_earlier_values_alter_prefill_but_reproduce_the_same_wrong_end(self):
        from copy import deepcopy
        kind,summary,doc=self.bank["ev-01"]
        self.assertEqual(kind,"earlier-value")
        self.assertEqual(doc["plan_sha256"],"ccf7fda1beacd24be4341c7e56b9c0510d5dee4accbc941bed332af078e6f22f")
        self.assertEqual(doc["evidence_sha256"],"7d55dfec840c9248d39e98ab069bedc0011ee60f36cd8f9f020aac5f0018640f")
        self.assertEqual((summary["status"],summary["attempts"],summary["skipped"]),("scored_failure",3,0))
        self.assertFalse(any(doc[k] for k in ("complete","eligible_for_unseen","supplied_history",
                                              "assisted","timing_eligible","release_qualified")))
        self.assertTrue(doc["decision"]["prefix_42"])
        self.assertEqual(doc["decision"]["integrity_holds"],[])
        self.assertEqual([r["mode"] for r in doc["cases"]],["reference","rounded","value"])
        self.assertEqual([r["state"]["changed_key_words"] for r in doc["cases"]],[0]*3)
        self.assertEqual([r["state"]["changed_value_words"] for r in doc["cases"]],[0,0,9522389776])
        for key in ("prefill_sha256","final_sha256"):
            a,b,c=[r["state"][key] for r in doc["cases"]]
            self.assertEqual(a,b)
            self.assertNotEqual(a,c)
        self.assertEqual(len({tuple(row["token_ids"]) for row in doc["cases"]}),1)
        self.assertEqual([(r["official"],r["literal"],r["stop"],r["recovered"],r["through_first_stop"])
                          for r in summary["rows"]],[(6,6,48,False,None)]*3)
        api=runpy.run_path(str(R["B"]["SRC"]/R["B"]["KINDS"][kind]))
        view=api["render"]("ev-01",doc,R["link"],R["table"])
        for phrase in ("Recovery criterion missed","Earlier BF16 values","42 opening IDs","stop at 55"):
            self.assertIn(phrase,view)
        self.assertEqual(view.count("6/8"),7)
        for field,value in (("assisted",True),("eligible_for_unseen",True),("complete",True)):
            wrong=deepcopy(doc)
            wrong[field]=value
            with self.assertRaises(ValueError):
                api["validate"](wrong,doc["plan_sha256"],doc["evidence_sha256"],True)
        wrong=deepcopy(doc)
        wrong["cases"][2]["token_ids"][42]+=1
        with self.assertRaises(ValueError):
            api["validate"](wrong,doc["plan_sha256"],doc["evidence_sha256"],True)

    def test_earlier_pickup_preserves_the_absolute_memory_veto(self):
        from copy import deepcopy
        name="interrupt-32704-01"
        kind,s,r=self.bank[name]
        self.assertEqual((kind,r["pin"]),("generation-interrupt",
                          "a227be08afc22d2447c9665dfe8e1d2de04702d88571d1c9377a1493d7154974"))
        self.assertEqual((s["delivered_ids"],s["matched_active_states"],s["correct_chats"],s["all_correct"]),
                         (504,32,16,24))
        self.assertEqual(s["early_win_blocks"],[0,1,2,3])
        self.assertEqual(s["memory_regressions"],[["decode","lifetime_rss_bytes"],
                                                   ["decode","lifetime_footprint_bytes"]])
        self.assertFalse(s["advance"] or s["release_qualified"] or s["paired_p95_established"])
        self.assertTrue(s["progress_guard"] and s["completion_guard"] and s["complete"])
        page=R["interruption_panel"](name,s,r)
        for word in ("+45.36 ms","5.24 ms","11 → 10","44.495","0.061","283.427","238.067",
                     "+7.938","+7.891","+7.859","+7.812","-0.047","absolute peak veto","Hold"):
            self.assertIn(word,page)
        for key,mode in (("sampled",None),("resident",0),("footprint",2)):
            altered=deepcopy(s)
            p=altered["peak_pairs"][5]
            if mode is None:
                p[key]+=1
            else:
                x=list(p[key])
                x[mode]+=1
                p[key]=x
            with self.assertRaisesRegex(ValueError,"interruption clocks or peaks"):
                R["interruption_cost"](r["runs"],altered)
        for key in ("private_ns","intended_ns","initial_rss_bytes"):
            rows=deepcopy(r["runs"])
            rows[10][key]+=1
            with self.assertRaisesRegex(ValueError,"interruption clocks or peaks"):
                R["interruption_cost"](rows,s)

    def test_safety_replays_cancel_retry_and_isolates_edited_documents(self):
        name="c-safety-32704-01"
        kind,s,r=self.bank[name]
        self.assertEqual(kind,"combined")
        self.assertEqual(s["positions"]["edit_before"],(0,3,4,[5,6,6,6]))
        self.assertEqual(s["positions"]["agent_a"],(0,0,4,[6,6,6]))
        self.assertEqual(s["summary"]["exact"],30)
        self.assertEqual(s["summary"]["tasks"],48)
        html=R["queue_safety"](name,s,r)
        Parse().feed(html)
        for term in ("14 controls · 16 loaded groups","2,391 loaded predictions and 48 active states",
                     "A 0/16, B 14/16 and chat 16/16","private chat started fresh","30,660 authorized rows in 6",
                     "2 cancellations","10 groups deferred","11.100 GiB","0/4","3/4","diagnostic only"):
            self.assertIn(term,html)
        self.assertIn(html,self.output)

    def test_safety_rejects_unearned_sharing_and_incomplete_results(self):
        from copy import deepcopy
        name="c-safety-32704-01"
        _,s,r=self.bank[name]
        for index,k in ((14,"agent_b"),(16,"chat_short"),(17,"agent_b"),(24,"unrelated"),
                        (26,"changed_width"),(29,"edit_before")):
            changed=deepcopy(r)
            t=changed["runs"][index]["tasks"][k]
            t["reused"]=0 if t["reused"] else 30660
            with self.assertRaises(ValueError):
                R["queue_safety"](name,s,changed)
        for change in (dict(complete=False),dict(runs=r["runs"][:-1]),dict(matched_active_caches=49)):
            with self.assertRaises(ValueError):
                R["queue_safety"](name,s,dict(r,**change))

    def test_safety_rejects_changed_registry_binding(self):
        name="c-safety-32704-01"
        d=ROOT/"evidence"/name
        r=self.bank[name][2]
        m=R["json"].loads((d/"index.json").read_bytes())
        m["study"]["evidence"]="7"*64
        with self.assertRaisesRegex(ValueError,"wrong safety panel"):
            R["safety_replay"](d/"data",m,r)

    def test_fitted_answers_keep_both_stops_and_the_post_stop_difference(self):
        name="fit-trial-01"
        kind,s,r=self.bank[name]
        self.assertEqual(kind,"fit-trial")
        self.assertEqual(s["recovery_audit"]["status"],"complete")
        cases=r["cases"]
        self.assertEqual([x["state"]["first_difference"] for x in cases[2::3]],[42,None,48,60])
        self.assertEqual([x["state"]["stop_index"] for x in cases[2::3]],[55]*4)
        self.assertEqual([x["index"] for x in cases if x["exit_misses"]],[5])
        page=R["fitted_outcomes"](r)
        Parse().feed(page)
        self.assertIn(page,self.output)
        for label in ("2/4","4/4","29/32","32/32","kept 2","from 30/32","75.79%","48,640 bytes",
                      "after the stop","6,094,848","10.788 GiB","exit polls totaled 1",
                      "cannot establish a latency change"):
            self.assertIn(label,page)

    def test_fitted_chart_refuses_unverified_or_credited_replies(self):
        from copy import deepcopy
        r=self.bank["fit-trial-01"][2]
        for k in ("assisted","supplied_history","release_qualified","timing_eligible","eligible_for_unseen"):
            with self.assertRaises(ValueError):
                R["fitted_outcomes"](dict(r,**{k:True}))
        for i,k in ((1,"prefill_sha256"),(4,"final_sha256"),(11,"predictions_sha256")):
            changed=deepcopy(r)
            changed["cases"][i]["state"][k]="3"*64
            with self.assertRaises(ValueError):
                R["fitted_outcomes"](changed)
        with self.assertRaises(ValueError):
            R["fitted_outcomes"](dict(r,cases=r["cases"][:-1]))

    def test_8k_screen_keeps_interrupted_schedule_out_of_both_rates(self):
        name="c-screen-8192-02"
        kind,s,r=self.bank[name]
        self.assertEqual(kind,"combined")
        self.assertEqual(s["matches"],dict(predictions=2016,active_caches=96))
        self.assertEqual((r["verified"],r["summary"]["tasks"],r["summary"]["exact"]),(42,96,96))
        self.assertEqual([k for k,c in s["cells"].items() if not c["completion_guard"]],
                         ["agent_b.chat_long.decode-8"])
        self.assertTrue(all(c["priority_reduces_wait"] for c in s["cells"].values()))
        self.assertFalse(s["p95_established"] or s["eligibility_for_matched_arrivals"])
        for arm in s["correct_work"]["arms"].values():
            self.assertEqual(arm["jobs"]["correct"],24)
        html=R["queue_screen"](name,s,r)
        for x in ("33.44% increase","20.895 s","15.659 s","Hold the matched-arrival test.","6,144"):
            self.assertIn(x,html)
        self.assertIn(html,self.output)
        self.assertNotIn("c-screen-8192-01",self.bank)

    def test_two_tentative_writers_count_only_delivered_extensions(self):
        name="duo-8192-02"
        kind,_,r=self.bank[name]
        self.assertEqual(kind,"paired-pilot")
        view=runpy.run_path(str(R["B"]["SRC"]/"ProjectPairedPilot/panel.py"))
        s=view["summarize"](r)
        self.assertEqual(s["verdict"],"verified_parity")
        self.assertEqual((s["control_ids"],s["tentative_ids"],s["delivered_extra_ids"]),(440,452,12))
        self.assertEqual((s["verified"],s["drained_commands"],s["step_sampling_coverage"]),(10,10,10))
        self.assertFalse(s["service_eligible"] or r["timing_eligible"] or r["answer_quality_scored"])
        self.assertEqual([x["received_mask"] for x in r["runs"]],[3,3,3,3,0,0,2,2,1,1])
        html=view["render"](name,r,R["link"],R["table"])
        self.assertIn("Both orders and all local faults matched",html)
        self.assertIn(html,self.output)

    def test_k32_paired_diagnostic_retains_all_cells_and_one_wrong_number(self):
        kind,s,r=self.bank["diag-k32-02"]
        self.assertEqual(kind,"panel")
        self.assertEqual((r["complete"],r["processes"],r["failures"],r["phase"]),(True,32,[],"diagnostic"))
        self.assertTrue(r["paired_quality_preserved"])
        self.assertFalse(r["release_qualified"])
        detail=s["by_name"]
        self.assertEqual(detail["receipts"]["g64"]["evidence"],self.bank["panel-01"][2]["evidence_sha256"])
        self.assertEqual(detail["receipts"]["k32"]["evidence"],r["evidence_sha256"])
        docs=detail["documents"]
        self.assertEqual([len(d["matched"]) for d in docs],[4]*4)
        self.assertEqual([(d["document"],k,c["phase"]) for d in docs for k,c in d["matched"].items() if c["delta"]],
                         [(0,"E0","first_id"),(0,"E1","first_id"),(3,"E1","first_id")])
        self.assertEqual([(d["document"],k,c["kind"],c["first_digit_error"]) for d in docs
                          for k,c in d["k32"]["cells"].items() if not c["exact"]],[(1,"E0","wrong_six_digits",0)])
        self.assertEqual(sum(c["phase"]=="after_stop" for d in docs for c in d["matched"].values()),12)
        self.assertEqual([s["totals"][k]["exact"] for k in ("g64","k32")],[12,15])
        tt=s["matched_latency"]["32704"]["ttft_s"]
        self.assertEqual((tt["pairs"],tt["wins"]),(16,5))
        self.assertGreater(tt["candidate_over_control"],1)
        view=R["by_name"](detail)
        self.assertIn("K32</th><td>3 / 4</td><td>4 / 4</td><td>4 / 4</td><td>4 / 4",view)
        self.assertIn(view,self.output)

    def test_warm_ceiling_is_the_largest_possible_cap_in_nanoseconds(self):
        calc=R["queue_ceiling"]
        idle=[100]*100
        self.assertIsNone(calc(idle,[111]*5+[110]*95,[1]*100)["cap_ns"])
        self.assertEqual(calc(idle,[111]*6+[110]*94,[0]*100)["cap_ns"],-1)
        self.assertEqual(calc(idle,[111]*6+[110]*94,[1]*100)["cap_ns"],0)
        self.assertEqual(calc(idle,[125]*5+[115]*11+[109]*84,[8]*100)["cap_ns"],3)
        for i in range(28):
            x=[93+(t*13+i)%12 for t in range(100)]
            y=[101+(t*17+i)%23 for t in range(100)]
            q=[(t*t+i)%17 for t in range(100)]
            caps=[k for k in range(max(q)+1) if
                  10*sorted(v-z+min(k,z) for v,z in zip(y,q))[94]<=11*sorted(x)[94]]
            self.assertEqual(calc(x,y,q)["cap_ns"],None if max(q) in caps else max(caps,default=-1))
        for item in ([1]*99, [True]*100, [111]*100, [-1]*100):
            with self.assertRaises(ValueError):
                calc(idle,[111]*100,item)

    def test_warm_matrix_replays_four_distinct_cells(self):
        name="w-prompt-8192-01"
        bank={f"w-{job}-{n}-01":self.bank[f"w-{job}-{n}-01"]
              for n in (8192,32704) for job in ("prompt","generation")}
        kind,s,r=bank[name]
        page=R["warm_matrix"](bank)
        self.assertIn(page,self.output)
        Parse().feed(page)
        for term in ("1.932 / 11.940","23.920 / 23.929","20.256 / 20.268","8K reading",
                     "8K generating","32K reading","32K generating","Modeled queue cap"):
            self.assertIn(term,page)
        self.assertEqual(page.count("<th scope=\"row\">"),4)
        self.assertEqual(R["warm_matrix"]({k:v for k,v in bank.items() if k!=name}),"")
        for summary in (dict(s,callback_guard={}),dict(s,continuity={}),dict(s,correct_stop={})):
            self.assertIn("withheld",R["warm_matrix"]({**bank,name:(kind,summary,r)}))
        for summary in (dict(s,n=32704),dict(s,loaded=99),dict(s,exact_loaded_all=-1),
                        dict(s,continuity=dict(s["continuity"],pin="0"*64))):
            with self.assertRaises(ValueError):
                R["warm_matrix"]({**bank,name:(kind,summary,r)})

    def test_8k_prompt_fulfils_all_triples_but_queue_alone_cannot_meet_scheduled_p95(self):
        name="w-prompt-8192-01"
        kind,s,r=self.bank[name]
        self.assertEqual((kind,s["profile"],s["n"],len(r["runs"])),("warm","prompt",8192,200))
        self.assertEqual((s["matched_active_states"],s["exact_loaded_all"],s["total_loaded_all"]),(400,300,300))
        self.assertTrue(s["paired_p95_established"] and s["callback_guard"]["visibility_valid"])
        self.assertFalse(s["target_met"] or s["release_qualified"])
        self.assertEqual((s["swapouts"],s["missed_polls"],s["short_turns_between_samples"]),(0,0,47))
        self.assertAlmostEqual(s["peak_gib"],9.383347943425179)
        self.assertEqual((s["correct_chats"],s["missed_target_arrivals"]),(200,0))
        for key,loaded in (("from_intended_arrival",235.097875),("from_submit",225.448125)):
            v=s[key]
            self.assertAlmostEqual(v["reference"]["p95_ms"],183.504166)
            self.assertAlmostEqual(v["agents"]["p95_ms"],loaded)
            self.assertGreater(min(v["delete_ten_range"]),1.10)
        c=s["continuity"]
        self.assertEqual((c["joint"]["post_chat_progress"],c["joint"]["timely_progress_correct"]),(100,17))
        self.assertEqual([c["conditional_diagnostics"][k]["zero_queue_only"]["above_cutoff"]
                          for k in ("scheduled","submitted")],[7,3])
        self.assertEqual([(p["attempts"],p["correct"],p["truncated"])
                          for p in s["correct_stop"]["panels"]],[(100,100,0),(300,300,0)])
        self.assertEqual([p["roles"]["chat"]["scheduled"]["p95_ms"] for p in s["correct_stop"]["panels"]],
                         [384.9945,505.545583])
        page=R["warm_matrix"](self.bank)
        for term in ("Insufficient / 2.967","1.281× / 1.229×","300/300","17/100","12.14","9.383"):
            self.assertIn(term,page)

    def test_supervised_backend_keeps_the_seventh_process_and_refuses_a_ranking(self):
        name="observer-03"
        kind,s,r=self.bank[name]
        self.assertEqual(kind,"backend-clocks")
        self.assertEqual((r["observed"],r["terminal"],r["complete"]),(7,6,False))
        self.assertEqual((r["rows"][6]["arm"],r["rows"][6]["guard"],r["rows"][6]["elapsed_ns"]),
                         ("mlx","swap",2696207208))
        self.assertEqual(sum(row["elapsed_ns"] for row in r["rows"][:r["observed"]]),97899725626)
        self.assertEqual([v["archived_ids_match"] for v in r["rows"][:6]],[True]*6)
        score=r["scorecard"]
        outer=score["supervision"]
        self.assertEqual(outer["ledger_sha256"],"c1d04e4011ce02dbc7fcf6eee5014ca5bc6bbbd3c394620dec22f568f6958b61")
        self.assertFalse(outer["release"] or outer["eligible_for_claims"] or outer["observer_complete"])
        for arm,n,failed in (("original",1,0),("llama",2,0),("mlx",0,1)):
            row=outer["groups"]["8192/forced/"+arm]
            self.assertEqual((row["guarded_valid"],row["guarded_correct"],row["outer"]["failed"]),(2,n,failed))
        self.assertEqual(sum(row["guarded_valid"] for row in outer["groups"].values()),6)
        self.assertEqual(sum(row["guarded_correct"] for row in outer["groups"].values()),3)
        self.assertFalse(any(g["complete"] for g in score["groups"].values()))
        page=R["backend_clocks"](name,score)
        self.assertIn(page,self.output)
        for label in ("7 of 48 accounted for","supervisory failures 1","program · swap",
                      "These observations cannot establish a winner"):
            self.assertIn(label,page)
        with self.assertRaisesRegex(ValueError,"unsupported backend claim"):
            R["backend_clocks"](name,dict(score,eligible_for_claims=True))
        with self.assertRaisesRegex(ValueError,"supervisor identity"):
            R["backend_clocks"](name,dict(score,supervision=dict(outer,evidence="f"*64)))

    def test_timed_state_requires_both_digests_and_scored_answers(self):
        from tempfile import TemporaryDirectory
        f=runpy.run_path(str(R["HERE"].parent/"ProjectTimedState/test_state.py"))
        with TemporaryDirectory() as folder:
            data=Path(folder).resolve()/"receipts"
            f["records"](data)
            self.assertEqual(len(R["B"]["entries"](data,"timed-state")),17)
            doc=f["review"](data,f["PIN"])[2]
            html=R["timed_state"]("sample",doc)
            for word in ("512 predictions","4 complete cache pairs","0 / 8","Audit after drain"):
                self.assertIn(word,html)
            for key,bad in (("correct_positions",8),("matched_ids",63),("active_sha256","c"*64),
                            ("prompt_after_sha256","f"*64),("allocated_bytes",1)):
                old=doc["rows"][7][key]
                doc["rows"][7][key]=bad
                with self.assertRaises(ValueError):
                    R["timed_state"]("sample",doc)
                doc["rows"][7][key]=old
            stop=dict(doc,complete=False,failure=dict(phase="sampling"),rows=[],verified=0)
            self.assertIn("Stopped at request 1 of eight",R["timed_state"]("sample",stop))

    def test_own_history_preserves_negative_and_payload(self):
        f=runpy.run_path(str(R["HERE"].parent/"ProjectGeneratedHistory/test_study.py"))
        for passed in (True,False):
            sim=f["Test"]()
            self.addCleanup(sim.doCleanups)
            sim.setUp()
            c=sim.start()
            for i in range(9 if passed else 3):
                c.emit(i,None if passed else f["V"]["anchors"]("sham"))
            r=c.study.seal(c.root,c.pin,sim.root/"sealed")
            txt=R["history_precision"]("history",r)
            self.assertIn("All three orders" if passed else "Stopped at request 3 of nine",txt)
            self.assertEqual(len(R["B"]["entries"](sim.root/"sealed","generated-history")),28 if passed else 10)
            r["triplets"][0]["observations"][1]["witness_bytes"]-=1
            with self.assertRaisesRegex(ValueError,"accounting"):
                R["history_precision"]("history",r)

    def test_panel_links_exact_control_and_clips_unsafe_results(self):
        base = dict(plan_sha256="a",evidence_sha256="b",qualification={},complete=True,failures=[])
        trial = dict(base,qualification={"diagnostic":dict(plan="a",evidence="b")},complete=False,
                     failures=[dict(name="test",quality_loss=True)])
        samples = dict(base=({},base),other=({},dict(base,evidence_sha256="c")),
                       trial=({},trial),unsafe=({},dict(trial,failures=[dict(memory=True)])),
                       stopped=({},dict(base,complete=False)))
        R["panel_contrasts"](samples,lambda k:k,lambda *parts:parts)
        self.assertEqual(samples["trial"][0]["by_name"],("base","trial",True))
        self.assertEqual(samples["other"][0]["by_name"],("other",None,False))
        for k in ("unsafe","stopped"):
            self.assertNotIn("by_name",samples[k][0])
            self.assertIn("withheld",samples[k][0]["contrast_note"])
        for controls in ({},{"a":({},base),"b":({},base)}):
            data = dict(controls,trial=({},trial))
            R["panel_contrasts"](data,self.fail,self.fail)
            self.assertIn("withheld",data["trial"][0]["contrast_note"])

    def test_crossed_positions(self):
        summary=self.bank["panel-01"][1]["by_name"]
        view=R["by_name"](summary)
        self.assertIn("preserves 512 IDs on each side",view)
        self.assertIn("G64</th><td>2 / 4</td><td>2 / 4</td><td>4 / 4</td><td>4 / 4",view)
        # A stopped pairing must restrict both denominators to the same matched cells.
        mini=dict(receipts={"g64":{},"k32":{}},documents=[
                  dict(g64=dict(cells={"E0":{"exact":True},"A1":{"exact":True}}),
                       k32=dict(cells={"E0":{"exact":False}}),matched={"E0":{}})])
        clipped=R["by_name"](mini)
        self.assertIn("G64</th><td>1 / 1</td><td>—</td><td>—</td><td>—",clipped)
        self.assertIn("K32</th><td>0 / 1</td>",clipped)

    def test_conditioned_comparisons(self):
        part=runpy.run_path(str(Path(__file__).resolve().parents[1]/"ProjectConditionalReview/review.py"))
        result=part["review"]()
        with self.assertRaises(ValueError):
            R["history_changes"](result)
        for group in result["partition"].values():
            for row in group.values():
                row.update(g64_correct=0,k32_correct=0)
        result.update(matched_checked=True)
        html=R["history_changes"](result)
        self.assertIn("G64 only</th><td>149",html)
        self.assertIn("Both</th><td>7",html)
        self.assertIn("Neither</th><td>12",html)
        self.assertNotIn("six greedy digits",html)
        result.update(continuation=dict(compared=7))
        self.assertIn("six greedy digits",R["history_changes"](result))

    def test_conditional_counts(self):
        row=dict(both=3,g64_only=2,k32_only=1,neither=4,different=[0])
        report=dict(complete=True,failures=[],rows=[dict(prior_ids_required=17)],
                    pairs=[dict(by_role=dict(first_digit=row),after_first_correction={})])
        html=R["known_prefix"]("example",report)
        self.assertIn("17 checked predictions",html)
        self.assertIn("First digit</td><td>3</td><td>2</td><td>1</td><td>4</td><td>10",html)
        self.assertNotIn("After the first correction",html)
        for key in (dict(complete=False),dict(failures=[1])):
            self.assertIn("stopped",R["known_prefix"]("example",dict(report,**key)))

    def test_confirmation_guard(self):
        view=R["raw_fields"](self.bank)
        for text in ("28 / 48","37 / 48","40 / 48","47 / 48","7 / 8","Confirmation blocked",
                     "446.4 s","The initial 8K pair was slower","Elm was requested last",
                     "All 19 gains came from 4 replies","For 15 gains","39 distinct requested codes",
                     "G64 printed 34 and K32 printed 38"):
            self.assertIn(text,view)
        self.assertNotIn("Eligible to request independent confirmation",view)
        self.assertEqual(R["raw_fields"]({}),"")

    def test_rejections(self):
        with self.assertRaises(ValueError):
            R["load"]("f"*64)
        with self.assertRaises(ValueError):
            R["table"](["a","b"],[["a"]])
        with self.assertRaises(ValueError):
            R["bars"]("Latency",[("Before",1),("After",-1)],str)


if __name__=="__main__":
    unittest.main()
