"""Model-free import and corruption checks with the sealed matrix records."""
from pathlib import Path
import runpy
import tempfile
import unittest

M = runpy.run_path(str(Path(__file__).resolve().with_name("catalog.py")))
VERIFY,CHECK,ADD = (M[k] for k in ("verify","all_studies","add"))
SRC = M["SRC"]/"ProjectDeviceMatrix/evidence/mtx-02"
META = dict(kind="device",pin="cb353bb71cc16446d444846fbcc22bf01396a38addd9d33f749e1aa4bd3bc6a9",
            evidence="3230d90ba25cf77ab590958071a66903a3be5f4e4fc6349b50de8d7c69e9fcb6",stopped=False)


class Book(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.bank = self.root/"evidence"
        self.d = self.bank/"first"
        self.fake = self.root/"does-not-exist"
        self.pin = ADD(self.bank,"first",META,SRC,self.fake)

    def test_linked_service_parents_are_required_in_order(self):
        from unittest.mock import patch
        def linked(n):
            return dict(size=n,pin=("a" if n==8192 else "b")*64,evidence="e"*64)
        v=dict(size=8192,fit=[linked(8192),linked(32704)],short=None)
        resolve=M["service_parents"]
        with self.assertRaisesRegex(ValueError,"missing or ambiguous"):
            resolve(self.bank,v)
        def parent(root,pin,evidence,kinds):
            self.assertEqual(root,self.bank)
            return [kinds[0],pin,evidence]
        with patch.dict(resolve.__globals__,prior=parent):
            a=resolve(self.bank,v)
            self.assertEqual(a[::4],["--fit8","--fit32"])
            self.assertEqual(a[1::4],["restore-fit","restore-fit"])
            with self.assertRaises(ValueError):
                resolve(self.bank,dict(v,size=32704))
            with self.assertRaises(ValueError):
                resolve(self.bank,dict(v,fit=list(reversed(v["fit"]))))
            b=resolve(self.bank,dict(v,size=32704,short=linked(8192)))
            self.assertEqual(b[:-4],a)
            self.assertEqual(b[-4:-2],["--short","restore-service"])

    def test_activation_pair_and_stopped_receipt(self):
        helper=runpy.run_path(str(M["SRC"]/"ProjectActivationCheck/test_study.py"))
        pin=helper["PIN"]
        for count in (2,1,0):
            src=self.root/f"diagnostic-{count}"
            last=helper["make"](src,count)
            if count<2:
                marker=helper["T"]["marker"](pin,last,count)
                helper["put"](src/f"0{count}.started",marker)
                helper["put"](src/f"0{count}.failure.json",
                              dict(marker=marker,phase="busy",exit_code=None,peak_bytes=0,sample_count=0))
            report=helper["review"](src,pin)[2]
            meta=dict(kind="activation-counts",pin=pin,evidence=report["evidence"],stopped=count<2)
            self.assertEqual(M["replay"](src,meta,self.fake),report)
            self.assertEqual(len(M["entries"](src,meta["kind"])),1+min(count+1,2)*2)
            with self.assertRaises(ValueError):
                M["activation_check"](report,pin,meta["evidence"],not meta["stopped"])
            helper["put"](src/"private-input.json",[123])
            with self.assertRaisesRegex(ValueError,"activation inventory"):
                M["entries"](src,meta["kind"])

    def test_fit_scope_and_private_exports(self):
        test=runpy.run_path(str(M["SRC"]/"ProjectRestoreFitCheck/test_study.py"))
        src=self.root/"fitted"
        pin,doc=test["make"](src,8192)
        stamp=doc["evidence"]
        check=M["fit_check"]
        self.assertEqual(len(M["entries"](src,"restore-fit")),15)
        self.assertEqual(check(doc,pin,stamp,False)["edit_at"]["charged_bytes_removed"],90<<20)
        with self.assertRaises(ValueError):
            check(dict(doc,timing_eligible=True),pin,stamp,False)
        with self.assertRaises(ValueError):
            check(doc,pin,stamp,True)
        doc["comparisons"]["baseline"]["extra_read_bytes"]+=1
        with self.assertRaisesRegex(ValueError,"comparison drift"):
            check(doc,pin,stamp,False)
        (src/"secret.prefix").write_text("unexpected")
        with self.assertRaisesRegex(ValueError,"inventory"):
            M["entries"](src,"restore-fit")

    def test_tile_review_checks_retained_output_volumes(self):
        test=runpy.run_path(str(M["SRC"]/"ProjectPanelLocality/test_probe.py"))
        review=runpy.run_path(str(M["SRC"]/"ProjectPanelLocality/allocations.py"))["review"]
        rows=test["synthetic"]()
        report=review(test["sample"](rows)[0])
        for n,width,expected in (("8192",2048,285212672),("32704",2044,142327808)):
            items=report[n]["below_nominal"]
            self.assertEqual(len(items),120)
            full=[v for v in items if v["m"]==width and v["series"]=="all"]
            self.assertEqual({v["nominal_output_bytes"] for v in full},{expected})
        with self.assertRaises(ValueError):
            review(test["sample"](rows[:-1])[0])

    def test_replay_never_promotes_a_locality_measurement(self):
        test=runpy.run_path(str(M["SRC"]/"ProjectPanelLocality/test_probe.py"))
        p=test["p"]
        pin="c"*64
        stamp="d"*64
        doc=dict(p["summarize"](*test["sample"](test["synthetic"](),pin)),
                 registration=pin,evidence_sha256=stamp)
        M["tile_check"](doc,pin,stamp)
        with self.assertRaisesRegex(ValueError,"scope"):
            M["tile_check"](dict(doc,reader_test_authorized=True),pin,stamp)
        doc["lengths"]["8192"]["scenarios"]["chunk_major"]["charged_ns"]-=1
        with self.assertRaisesRegex(ValueError,"charge drift"):
            M["tile_check"](doc,pin,stamp)

    def test_unacknowledged_release_is_excluded(self):
        excluded=runpy.run_path(str(M["HERE"]/"exclusions.py"))
        name="bg-8192-01"
        src=excluded["ROOT"]/name
        kind,n,pin=excluded["STOPS"][name]
        material=excluded["inventory"](src,kind,n,pin)
        self.assertEqual(set(material),{"plan.json","started"})
        self.assertEqual(n,0)
        with self.assertRaisesRegex(ValueError,"host file inventory"):
            M["entries"](src,"background")
        slot=self.root/"copy"
        slot.mkdir()
        for file,body in material.items():
            (slot/file).write_bytes(body)
        (slot/"started").write_text("0"*64+"\\n")
        with self.assertRaisesRegex(ValueError,"start marker"):
            excluded["inventory"](slot,kind,n,pin)
        (slot/"started").write_bytes(material["started"])
        (slot/"trace.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"extra or incomplete"):
            excluded["inventory"](slot,kind,n,pin)

    def test_stopped_only(self):
        control=dict(META,kind="prefix-rejection")
        with self.assertRaisesRegex(ValueError,"rejected control"):
            M["validate_meta"](control)
        M["validate_meta"](dict(control,stopped=True))
        with self.assertRaisesRegex(ValueError,"invalid premature"):
            M["validate_meta"](dict(META,kind="merge",stopped=True))

    def test_measured_operation_domains(self):
        for kind in ("word-decode","short-rows"):
            M["validate_meta"](dict(META,kind=kind))
            with self.assertRaisesRegex(ValueError,"invalid premature"):
                M["validate_meta"](dict(META,kind=kind,stopped=True))
        with self.assertRaisesRegex(ValueError,"standard decode inventory"):
            M["entries"](self.d/"data","short-rows")
        with self.assertRaisesRegex(ValueError,"matrix inventory"):
            M["entries"](M["EVIDENCE"]/"shuffle-01/data","word-decode")
        self.assertEqual(len(M["entries"](self.d/"data","word-decode")),3)

    def test_full(self):
        out = CHECK(self.bank,self.fake)
        digest = M["receipt"](out)
        (self.root/"catalog.json").write_bytes(out)
        self.assertEqual(CHECK(self.bank,self.fake,digest),out)
        self.assertEqual(VERIFY(self.d,self.pin,self.fake)["measurements"],3)
        with self.assertRaises(ValueError):
            ADD(self.bank,"first",META,SRC,self.fake)
        for var in (dict(META,kind="shell"),dict(META,stopped=True),dict(META,extra=0)):
            with self.assertRaises(ValueError):
                ADD(self.bank,"second",var,SRC,self.fake)
        with self.assertRaises(ValueError):
            ADD(self.bank,"../other",META,SRC,self.fake)
        with self.assertRaises(ValueError):
            CHECK(self.bank,self.fake,"1"*64)
        (self.bank/"extra").mkdir()
        with self.assertRaises(ValueError):
            CHECK(self.bank,self.fake,digest)

    def test_k32_load_must_follow_control_and_reverse(self):
        from unittest.mock import patch
        resolve=M["warm_key_parents"]
        v=dict(profile="contract",parent=dict(pin="1"*64,stamp="2"*64),
               receiver=dict(pin="3"*64,stamp="4"*64),control=None)
        with self.assertRaisesRegex(ValueError,"missing or ambiguous"):
            resolve(self.bank,v)
        def parent(root,pin,evidence,kinds):
            self.assertEqual(root,self.bank)
            return [kinds[0],pin,evidence]
        with patch.dict(resolve.__globals__,prior=parent):
            self.assertEqual(resolve(self.bank,v)[1::4],["shared-k32","receiver"])
            for bad in (dict(v,profile="screen"),dict(v,profile="prompt"),dict(v,control=v["receiver"])):
                with self.assertRaises(ValueError):
                    resolve(self.bank,bad)
            new=dict(v,profile="screen",control=dict(pin="5"*64,stamp="6"*64))
            self.assertEqual(resolve(self.bank,new)[1::4],["shared-k32","receiver","warm-keys"])

    def test_single_warm_parent(self):
        find=M["screen_for_warm"]
        def record(label,n,profile):
            directory=self.bank/label
            (directory/"data").mkdir(parents=True)
            raw=M["encode"](dict(n=n,profile=profile))
            (directory/"data"/"plan.json").write_bytes(raw)
            study=dict(META,kind="warm",pin=M["receipt"](raw))
            (directory/"index.json").write_bytes(M["encode"](dict(study=study)))
        record("trial",8192,"prompt")
        record("long",32704,"screen")
        with self.assertRaises(ValueError):
            find(self.bank,8192)
        record("short",8192,"screen")
        self.assertEqual(find(self.bank,8192)[0],self.bank/"short/data")
        record("again",8192,"screen")
        with self.assertRaises(ValueError):
            find(self.bank,8192)
        (self.bank/"short/data/plan.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            find(self.bank,32704)

    def test_receipts(self):
        for name in ("summary.json","index.json","verified.json"):
            f = self.d/name
            data = f.read_bytes()
            f.write_bytes(data+b"\n")
            with self.assertRaises(ValueError):
                VERIFY(self.d,self.pin,self.fake)
            f.write_bytes(data)
        with self.assertRaises(ValueError):
            VERIFY(self.d,"0"*64,self.fake)

    def test_dictionary_inventory(self):
        data=self.root/"dictionary"
        data.mkdir()
        for f in ("plan","00.attempt","00.capture","00.review","01.attempt","01.review"):
            (data/(f+".json")).write_bytes(b"{}")
        self.assertEqual(len(M["entries"](data,"dictionary")),6)
        for extra in ("00.stderr","02.attempt.json","01.trace.json","private.json"):
            (data/extra).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError,"dictionary audit inventory"):
                M["entries"](data,"dictionary")
            (data/extra).unlink()
        (data/"00.attempt.json").unlink()
        with self.assertRaisesRegex(ValueError,"dictionary audit inventory"):
            M["entries"](data,"dictionary")

    def test_spent_launch_inventory(self):
        for k,n in M["ATTEMPTS"].items():
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp).resolve()
                for p in ("plan.json","00.started",f"{n-1:02}.failure.json"):
                    (folder/p).write_bytes(b"{}")
                self.assertEqual(len(M["entries"](folder,k)),3)
                for p in ("00.stderr","0.started",f"{n:02}.json","outside"):
                    with self.subTest(kind=k,filename=p):
                        (folder/p).write_bytes(b"{}")
                        with self.assertRaises(ValueError):
                            M["entries"](folder,k)
                        (folder/p).unlink()

    def test_panel_stop_on_loss_in_both_orders(self):
        check = M["panel_endpoint"]
        for order in (["g64","k32"],["k32","g64"]):
            for reason in ("lost","lost_checks","raw_slot_losses"):
                rows = [dict(name="seen", group=g, sampled_peak_gib=10.5, foreign_markers=[])
                        for g in order]
                pair = dict(name="seen", lost=[], lost_checks=[], raw_slot_losses=[])
                doc = dict(plan_sha256="pin", release_qualified=False, complete=True,
                           qualification={"diagnostic":{}}, rows=rows, processes=2,
                           pairs=[pair], failures=[], paired_quality_preserved=True)
                check(doc,"pin",False)
                pair[reason] = ["first loss"]
                with self.assertRaises(ValueError):
                    check(doc,"pin",False)
                doc.update(failures=[dict(name="seen",quality_loss=True)],
                           complete=False,paired_quality_preserved=False)
                check(doc,"pin",True)
                doc["rows"].append(dict(rows[0],name="later"))
                doc["processes"] += 1
                with self.assertRaisesRegex(ValueError,"after failed panel pair"):
                    check(doc,"pin",True)

    def test_panel_stop_on_single_job(self):
        check = M["panel_endpoint"]
        for memory, foreign in ((12,[]),(11,["wrong owner"])):
            row = dict(name="seen",group="g64",sampled_peak_gib=memory,foreign_markers=foreign)
            doc = dict(plan_sha256="pin",release_qualified=False,complete=False,
                       qualification={},rows=[row],processes=1,pairs=[],
                       failures=[dict(name="seen",group="g64",privacy=foreign,memory=memory>=12)],
                       paired_quality_preserved=False)
            check(doc,"pin",True)
            doc["rows"].append(dict(row,name="later"))
            doc["processes"] = 2
            with self.assertRaisesRegex(ValueError,"after failed panel job"):
                check(doc,"pin",True)

    def test_linkage(self):
        parent = dict(plan=META["pin"],evidence=META["evidence"])
        pk,sk = META["pin"],META["evidence"]
        # Use the flat plan layout of a quality replay without staging a model.
        def fake_quality(path):
            (path/"data/plan.json").write_bytes((path/"data/records/plan.json").read_bytes())
            (path/"index.json").write_bytes(M["encode"](dict(study=dict(META,kind="selective"))))
        fake_quality(self.d)
        self.assertEqual(M["prior"](self.bank,pk,sk,("selective",)),[str(self.d/"data"),pk,sk])
        self.assertEqual(M["parents"](self.bank,"repeat",dict(first_pin=pk,first_evidence=sk)),
                         ["--first",str(self.d/"data"),"--first-pin",pk,"--first-evidence",sk])
        for kind in ("schema","active-kv","fast-k32","native-width"):
            self.assertEqual(M["parents"](self.bank,kind,dict(screen=parent)),
                             ["--screen",str(self.d/"data"),pk,sk])
            with self.assertRaises(ValueError):
                M["parents"](self.bank,kind,dict(screen=dict(parent,plan="f"*64)))
        (self.d/"index.json").write_bytes(M["encode"](dict(study=dict(META,kind="selective",stopped=True))))
        for kind in ("schema","active-kv"):
            self.assertEqual(M["parents"](self.bank,kind,dict(screen=parent)),
                             ["--screen",str(self.d/"data"),pk,sk])
        for kind in ("fast-k32","native-width"):
            with self.assertRaises(ValueError):
                M["parents"](self.bank,kind,dict(screen=parent))
        fake_quality(self.d)
        for pin,stamp,kinds in ((pk,"8"*64,("selective",)),("../bad",sk,("selective",)),(pk,sk,("panel",))):
            with self.assertRaises(ValueError):
                M["prior"](self.bank,pin,stamp,kinds)
        for typ,plan in (
            ("panel",dict(phase="confirmation",qualification={})),
            ("panel",dict(phase="diagnostic",qualification=dict(seen=parent))),
            ("panel",dict(phase="trial",qualification={})),
            ("repeat",dict(first_pin=pk,first_evidence="8"*64))):
            with self.assertRaises(ValueError):
                M["parents"](self.bank,typ,plan)
        self.assertEqual(M["parents"](self.bank,"panel",dict(phase="diagnostic",qualification={})),[])
        ADD(self.bank,"again",META,SRC,self.fake)
        fake_quality(self.bank/"again")
        with self.assertRaises(ValueError):
            M["prior"](self.bank,pk,sk,("selective",))

    def test_paths(self):
        for bad in (b"{}",b"/Users/" + b"local-user",b"/private/log"):
            f = self.d/"data"/"records"/"accidental.json"
            f.write_bytes(bad)
            with self.assertRaises(ValueError):
                VERIFY(self.d,self.pin,self.fake)
            if bad!=b"{}":
                with self.assertRaises(ValueError):
                    M["read"](f)
            f.unlink()
        sample = self.d/"data"/"records"/"clock.json"
        original = self.root/"original.json"
        sample.rename(original)
        sample.symlink_to(original)
        with self.assertRaises(ValueError):
            VERIFY(self.d,self.pin,self.fake)

    def test_parser(self):
        for bad in (b'{"x":1,"x":1}',b'{"s":NaN}',b'{"s":Infinity}',b'{}{}'):
            with self.assertRaises(ValueError):
                M["parse"](bad)


if __name__=="__main__":
    unittest.main()
