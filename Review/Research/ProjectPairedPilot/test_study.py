"""Portable tamper, stoppage and ledger tests. Real source anchors, synthetic processes only."""
from argparse import ArgumentParser, Namespace
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import runpy
import unittest

HERE=Path(__file__).resolve().parent
M=runpy.run_path(str(HERE/"study.py"))
A=M["A"]
ROOT=M["ROOT"]
API=runpy.run_path(str(ROOT/"scripts/project/registration.py"))
ap=ArgumentParser(add_help=False)
ap.add_argument("--tokenizer",type=Path)
opt,rest=ap.parse_known_args()
sha,encode,Trial=M["digest"],M["encode"],M["Trial"]


def stub(names):
    return {k:sha(k.encode()) for k in names}


def fake_build():
    return dict(schema=1,stage_sha256=M["STAGE"],binary=sha(b"test"),objects=stub(A["OBJECTS"]),
                release=A["release_reference"](),release_rechecked=True)


def dummy(i,p,pin):
    e=deepcopy(A["C"]["mock"](i))
    def scale(r,k=""):
        if isinstance(r,dict):
            return {a:scale(v,a) for a,v in r.items()}
        if isinstance(r,list):
            return [scale(v,k) for v in r]
        if k.endswith("_ns"):
            return r*5_000_000+1000*i
        return r
    e=scale(e)
    start=(10+i*4)*10**9
    elapsed=3_100_000_000
    def memory(n):
        return dict(dirty_bytes=n,resident_bytes=n,wired_bytes=0,reclaimable_bytes=0,
                    swapped_or_compressed_bytes=0,clean_bytes=0)
    samples=[dict(seconds=j*.75+i*.0001,rows={"TOTAL":memory((10<<30)+i),"mapped file":memory(8<<30)})
             for j in range(1,5)]
    t=dict(attempted=4,binary_sha256=p["binary_sha256"],command=M["CMD"][i],elapsed_s=elapsed*1e-9,
           wall_s=elapsed*1e-9,power_start="AC Power",power_end="AC Power",samples=samples,
           sampled_peak_bytes=(10<<30)+i,missed=[],swapouts=0)
    return dict(pin=pin,index=i,started_ns=start,ended_ns=start+elapsed,elapsed_ns=elapsed,
                ack_ns=3050000000,swap_before=7,swap_after=7,events=[e],trace=t)


class Synthetic(Trial):
    def __init__(self):
        self.reg=API
        self.parse=API["parse"]


class Pilot(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out=Path(temp.name).resolve()
        self.root=self.out/"source"
        self.root.mkdir()
        self.t=Synthetic()
        self.p=self.t.plan(fake_build())
        raw=encode(self.p)
        self.pin=self.last=sha(raw)
        (self.root/"plan.json").write_bytes(raw)

    def emit(self,i,key="ok",transform=None):
        link=dict(index=i,pin=self.pin,previous=self.last,command=M["CMD"][i])
        (self.root/f"{i:02}.started").write_bytes(encode(link))
        if key=="open":
            return
        if key=="ok":
            r=dummy(i,self.p,self.pin)
            if transform:
                transform(r)
            raw=encode(r)
            dest=f"{i:02}.json"
        else:
            raw=encode(dict(link,reason=key))
            dest=f"{i:02}.failure.json"
        self.last=sha(raw)
        (self.root/dest).write_bytes(raw)

    def result(self):
        return self.t.inspect(self.root,self.pin)[-1]

    def export(self):
        return self.t.seal(Namespace(root=self.root,pin=self.pin,out=self.out/"sealed"))

    def test_two_orders_and_negative_cases(self):
        self.assertEqual(self.result()["attempted"],0)
        for i in range(10):
            self.emit(i)
        d=self.export()
        self.assertEqual((d["verified"],d["matched_control_ids"],d["matched_replacement_ids"]),(10,440,452))
        self.assertEqual(d["sampled_peak_bytes"],(10<<30)+9)
        self.assertEqual(d["max_lifetime_bytes"],3<<30)
        self.assertEqual([r["step_samples"] for r in d["runs"]],[2]*10)
        self.assertTrue(d["complete"])
        self.assertFalse(d["dispatch"] or d["release"] or d["timing_eligible"] or d["answer_quality_scored"])
        with self.assertRaises(ValueError):
            self.export()
        with self.assertRaises(ValueError):
            self.t.inspect(self.root,"0"*64)
        (self.root/"01.started").write_bytes((self.root/"00.started").read_bytes())
        with self.assertRaises(ValueError):
            self.result()

    def test_no_result_after_started(self):
        self.emit(0)
        with self.assertRaises(ValueError):
            self.export()
        self.emit(1,"open")
        d=self.export()
        self.assertEqual(d["failures"],[dict(index=1,reason="interrupted")])
        self.assertEqual(d["verified"],1)
        self.emit(2)
        with self.assertRaises(ValueError):
            self.result()

    def test_failure_stays_out_of_successes(self):
        self.emit(0,"resources")
        d=self.export()
        self.assertFalse(d["complete"])
        self.assertEqual(d["attempted"],1)
        self.assertIsNone(d["sampled_peak_bytes"])
        self.assertEqual(d["matched_control_ids"],0)
        self.assertEqual(d["pending"],list(range(1,10)))

    def test_unknown_fields_and_extra_result(self):
        self.emit(0,"open")
        (self.root/"00.failure.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            self.result()
        (self.root/"00.json").write_bytes(encode(dummy(0,self.p,self.pin)))
        with self.assertRaises(ValueError):
            self.result()

    def test_aborted_drain_classified(self):
        from unittest.mock import Mock,patch
        import subprocess
        eof="missing or oversized host response"
        def report(child):
            return M["receive_checked"](child,{},0,None,0)
        with patch.dict(M["R"],receive=Mock(side_effect=ValueError(eof))):
            for status,reason in [(78,"native drain quarantined"),(1,eof),(0,eof),
                                  (subprocess.TimeoutExpired("reader",.2),eof)]:
                child=Mock()
                if type(status) is int:
                    child.wait.return_value=status
                else:
                    child.wait.side_effect=status
                with self.subTest(status=status),self.assertRaisesRegex(ValueError,reason):
                    report(child)
                child.wait.assert_called_once_with(timeout=.2)
        with patch.dict(M["R"],receive=Mock(side_effect=ValueError("power"))):
            child=Mock()
            with self.assertRaisesRegex(ValueError,"power"):
                report(child)
            child.wait.assert_not_called()

    def test_build_object_binding(self):
        doc=fake_build()
        for obj in doc["release"]:
            alternate=deepcopy(doc)
            alternate["release"][obj]=sha(("altered "+obj).encode())
            with self.subTest(object=obj),self.assertRaises(ValueError):
                self.t.plan(alternate)
        for k in ("objects","release"):
            d=deepcopy(doc)
            d[k].pop(next(iter(d[k])))
            with self.assertRaises(ValueError):
                self.t.plan(d)
        for field in ("stage_sha256","binary"):
            with self.assertRaises(ValueError):
                self.t.plan(dict(doc,**{field:"0"*64}))

    def test_observation_fail_closed(self):
        def run(r,seen=None):
            return M["observation"](API["classic"],self.p,self.pin,0,r,None,0,set() if seen is None else seen)
        def record():
            return dummy(0,self.p,self.pin)
        a=record()
        seen=set()
        run(a,seen)
        with self.assertRaises(ValueError):
            run(a,seen)
        for change in (lambda a:a.update(swap_after=8),lambda a:a.update(index=False),
                       lambda a:a.update(ack_ns=2499000000),lambda a:a.update(ended_ns=100000),
                       lambda a:a["trace"].update(power_end="Battery Power"),
                       lambda a:a["trace"].update(attempted=5,missed=[.1]),
                       lambda a:a["trace"].update(command=M["CMD"][1]),
                       lambda a:a["trace"].update(sampled_peak_bytes=1),
                       lambda a:a["events"][0]["counts"].update(submitted=1),
                       lambda a:a["trace"]["samples"][3].update(seconds=3.07),
                       lambda a:a["events"][0].update(peak_mlx_bytes=12<<30)):
            a=record()
            change(a)
            with self.assertRaises(ValueError):
                run(a)

    def test_wrong_binary_or_stale_arm(self):
        self.emit(0,transform=lambda x:x["trace"].update(binary_sha256="1"*64))
        with self.assertRaises(ValueError):
            self.result()

    @unittest.skipUnless(opt.tokenizer,"optional manifest regeneration")
    def test_real_fixture_identity(self):
        ctx=M["S"]["context"](ROOT,opt.tokenizer)
        self.assertEqual(Trial(ctx).plan(fake_build()),self.p)
        self.assertEqual([r["ids"][-1] for r in self.p["targets"]],[18,22])
        for i in range(10):
            self.emit(i)
        report=self.export()
        sealed=self.out/"sealed"
        self.assertEqual(M["replay"](sealed,self.pin,report["stamp"],opt.tokenizer),report)
        with self.assertRaises(ValueError):
            M["replay"](sealed,self.pin,self.pin,opt.tokenizer)


if __name__=="__main__":
    unittest.main(argv=["test_study.py",*rest])
