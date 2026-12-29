"""Portable checks with disposable synthetic records in this directory only."""
from copy import deepcopy
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
C=runpy.run_path(str(HERE/"check.py"))
B=runpy.run_path(str(HERE.parent/"ProjectLiveBudget/test_budget.py"))
H=runpy.run_path(str(HERE.parent/"ProjectLongHandoff/test_study.py"))
LIVE,LONG=C["LIVE"],C["LONG"]
LB,LH=map(C["supervisor"],(LIVE,LONG))


def html(kind,doc,name="test-01"):
    def table(header,rows):
        if any(len(row)!=len(header) for row in rows):
            raise ValueError("column count")
        return " ".join(header)+" "+" ".join(v for r in rows for v in r)
    return C["view"](kind,name,doc,lambda s:"link/"+s,table)


class Budget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t=tempfile.TemporaryDirectory(dir=HERE)
        cls.addClassCleanup(t.cleanup)
        cls.dir=Path(t.name)
        cls.parents=dict(zip(("timed","footprint","natural"),B["parents"](cls.dir),strict=True))
        dummy=cls.dummy=B["Cases"]()
        dummy.p=B["L"]["linked"](*cls.parents.values(),B["decode"])
        dummy.pin=B["digest"](B["enc"](dummy.p))

    def fixture(self,cut=False,wrapper=False):
        d=tempfile.TemporaryDirectory(dir=self.dir)
        self.addCleanup(d.cleanup)
        def refuse(data):
            proof=data["proof"]
            proof.update(ready=None,send_ns=None,sent_ns=None)
            p=proof["pre"]
            p["raw"]["pressure_pct"]=31
            p["report"]=LB["G"]["evaluate"](self.dummy.p["jobs"][1],p["raw"],B["BASE"],50,False)
            event=data["observation"]
            del event["event"]
            event.update(failure="observer",spent_ns=100)
        if wrapper:
            root=self.dummy.panel(Path(d.name),end=0)
            LB["outer"](root,self.dummy.pin,0,1)
        elif cut:
            root=self.dummy.panel(Path(d.name),refuse,end=2,rc=1)
        else:
            root=self.dummy.panel(Path(d.name))
        doc=LB["review"](root,self.dummy.pin,self.dummy.p,B["decode"])[2]
        return root,self.dummy.pin,doc["evidence"]

    def raw(self,triple,stopped=False,parents=None):
        with patch.dict(LB["N"],decoder=lambda _:(None,B["decode"])):
            return C["replay"](LIVE,*triple,self.parents if parents is None else parents,HERE,stopped)

    def test_live_budget(self):
        t=self.fixture()
        doc=self.raw(t)
        status=C["validate"](LIVE,doc,*t[1:],False)
        self.assertEqual((status["correct"],status["wrong"]),(2,2))
        self.assertEqual(status["status"],"not_bounded")
        self.assertIn("2 verified wrong",html(LIVE,doc))
        for edit in (lambda d:d["rows"][2].update(outcome="correct_stop"),
                     lambda d:d["rows"][3].update(exact=True),
                     lambda d:d["rows"][2].update(launch_to_correct_ns=1),
                     lambda d:d["groups"][1].update(fallback_executed=True),
                     lambda d:d["rows"][0]["ready"]["report"].update(dispatch_allowed=True),
                     lambda d:d.update(adaptive_authority=True),
                     lambda d:d["session"]["files"].pop("01.outer")):
            bad=deepcopy(doc)
            edit(bad)
            with self.assertRaises(ValueError):
                C["validate"](LIVE,bad,*t[1:],False)
        with self.assertRaises(ValueError):
            self.raw(t,True)
        with self.assertRaises(ValueError):
            html(LIVE,doc,"../test")

    def test_real_refusal_replay(self):
        t=self.fixture(cut=True)
        doc=self.raw(t,True)
        s=C["validate"](LIVE,doc,*t[1:],True)
        self.assertEqual((s["status"],s["attempted"],s["untested"]),("veto",2,2))
        self.assertIn("spawn veto",html(LIVE,doc))
        self.assertIn("pressure",html(LIVE,doc))
        self.assertIn("untested",html(LIVE,doc))
        for field,bad in (("received",1),("action","go_sent"),("budget_issues",[])):
            forged=deepcopy(doc)
            forged["rows"][1][field]=bad
            with self.assertRaises(ValueError):
                C["validate"](LIVE,forged,*t[1:],True)
        with self.assertRaises(ValueError):
            self.raw(t)
        t=self.fixture(wrapper=True)
        self.assertEqual(C["validate"](LIVE,self.raw(t,True),*t[1:],True)["status"],"stopped")

    def test_inventory_and_lineage(self):
        t=self.fixture()
        for bad in (dict(self.parents,timed=self.parents["natural"]),
                    dict(self.parents,spurious=self.parents["natural"]),{}):
            with self.assertRaises(ValueError):
                self.raw(t,False,bad)
        with self.assertRaises(ValueError):
            self.raw((*t[:2],"0"*64))
        names=[p.name for p in t[0].iterdir()]
        for bad in (names+["00.outer"],names+["00.stderr"],names[1:]+["unexpected"],
                    [n for n in names if n!="01.started"],[n for n in names if n!="03.outer"]):
            with self.assertRaises(ValueError):
                C["inventory"](LIVE,bad)
        # A clean prefix left after deleting the rest is never a stopped study.
        for f in t[0].iterdir():
            if f.name.startswith("03."):
                f.unlink()
        doc=LB["review"](t[0],t[1],self.dummy.p,B["decode"])[2]
        with self.assertRaises(ValueError):
            self.raw((*t[:2],doc["evidence"]),True)

    def test_parent_payload(self):
        # Use a disposable replacement of the plan bytes with no changes to any public record.
        t=self.fixture()
        changed=t[0].parent/"changed"
        changed.mkdir()
        original,x,y=self.parents["footprint"]
        (changed/"plan.json").write_bytes((original/"plan.json").read_bytes())
        with self.assertRaises((OSError,ValueError)):
            self.raw(t,parents=dict(self.parents,footprint=(changed,x,y)))


class Long(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d=tempfile.TemporaryDirectory(dir=HERE)
        cls.addClassCleanup(d.cleanup)
        cls.root=Path(d.name)
        def folder(label):
            p=cls.root/label
            p.mkdir()
            return p
        # The digit decoder and reverse ancestor stand-in stay confined to the
        # test. Exercise the actual K32 cancellation, 16-job and 3-job replays.
        F=H["F"]
        history=patch.dict(LH["W"]["prepare"].__globals__,history=lambda *args:(F["links"](),set()))
        context=patch.dict(LH["L"]["S"],context=lambda *a:H["CTX"])
        for mock in (history,context):
            mock.start()
            cls.addClassCleanup(mock.stop)
        rx=folder("receiver")
        pp,rr=F["reverse"]()
        (rx/"plan.json").write_bytes(H["pack"](pp))
        parent=(LH["G"]["BANK"]/"sharedk32-32704-01/data",LH["G"]["SHARED_PLAN"],LH["G"]["SHARED_STAMP"])
        receiver=(rx,rr["pin"],rr["stamp"])
        control,p,_,r=F["contract"]()
        ct=H["seal"](control,p,[r],folder("contract"))[0]
        warm=LH["W"]["prepare"](H["CTX"],parent,receiver,ct)
        p=warm.plan(F["binary"],32704,"screen")
        pin=H["digest"](H["pack"](p))
        rows=[F["capture"](p,pin,i) for i in range(16)]
        screen=H["seal"](warm,p,rows,folder("warm"))[0]
        service=LH["prepare"](HERE,parent,receiver,ct,screen)
        cls.plan=service.plan("e"*64,32704,"screen")
        cls.parents=dict(parent=parent,receiver=receiver,control=ct,screen=screen,short=LH["SHORT"],
                         g64=(LH["G"]["BANK"]/"w-screen-32704-01/data",LH["G"]["G64"],LH["W"]["G64_STAMP"]))
        short=LH["records"](service,LH["SHORT"][0],LH["SHORT"][2],3)
        fakes=H["synthetic"](short,service,cls.plan)
        cls.pass_triple=H["seal"](service,cls.plan,fakes,folder("all"))[0]
        fakes[2]["events"][0]["after"]["peak_mlx_bytes"]=12<<30
        cls.hold_triple=H["seal"](service,cls.plan,fakes,folder("hold"))[0]

    def test_service(self):
        for triple,expected in ((self.pass_triple,"functional"),(self.hold_triple,"hold")):
            doc=C["replay"](LONG,*triple,self.parents,HERE)
            s=C["validate"](LONG,doc,*triple[1:],False)
            self.assertEqual((s["status"],s["correct"],s["cancelled"]),(expected,19,1))
            self.assertIn("1,900.00 MiB",html(LONG,doc))
            self.assertEqual("on hold" in html(LONG,doc),expected=="hold")
            with self.assertRaises(ValueError):
                C["validate"](LONG,doc,*triple[1:],True)
            doc["runs"][0]["cancelled"]=0
            with self.assertRaises(ValueError):
                C["validate"](LONG,doc,*triple[1:],False)

    def test_ancestor_roles(self):
        roles=C["requirements"](LONG,self.plan)
        self.assertEqual(set(roles),set(self.parents))
        self.assertEqual(roles["short"][0],"sustained-chat")
        self.assertEqual(roles["screen"][0],"warm-keys")
        for bad in (dict(self.parents,control=self.parents["screen"]),
                    dict(self.parents,short=self.parents["g64"]),{}):
            with self.assertRaises(ValueError):
                C["replay"](LONG,*self.pass_triple,bad,HERE)
        with self.assertRaises(ValueError):
            C["requirements"](LONG,dict(self.plan,control=self.plan["screen"]))

    def test_optional_sustained_control(self):
        a,b=self.root/"g64",self.root/"contrast"
        a.mkdir()
        b.mkdir()
        g=LH["D"]["Study"](H["CTX"],LH["SHORT"])
        p=g.plan("a"*64,32704,"screen")
        rows=H["earlier"]([H["U"]["scenario"](i) for i in range(3)],g,p)
        for r in rows:
            r["events"]=H["F"]["F"]["delay"](r["events"],1,10)
            r["trace"]["samples"][1]["seconds"]+=.000001
        comparison=H["seal"](g,p,rows,a)[0]
        parents=dict(self.parents,sustained_g64=comparison)
        study=LH["prepare"](HERE,*(parents[k] for k in
                               ("parent","receiver","control","screen","sustained_g64")))
        p=study.plan("e"*64,32704,"screen")
        short=LH["records"](study,LH["SHORT"][0],LH["SHORT"][2],3)
        t=H["seal"](study,p,H["synthetic"](short,study,p),b)[0]
        x=C["replay"](LONG,*t,parents,HERE)
        self.assertIn("four wrong A",html(LONG,x))
        with self.assertRaises(ValueError):
            C["replay"](LONG,*t,self.parents,HERE)

    def test_unsealed(self):
        root,pin,stamp=self.pass_triple
        for bad in (["plan.json","00.json"],[p.name for p in root.iterdir()]+["01.json"]):
            with self.assertRaises(ValueError):
                C["inventory"](LONG,bad)
        with self.assertRaises(ValueError):
            C["replay"](LONG,root,pin,"0"*64,self.parents,HERE)


if __name__=="__main__":
    unittest.main()
