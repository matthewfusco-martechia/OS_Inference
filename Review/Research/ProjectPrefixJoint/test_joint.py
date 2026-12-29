"""Small public fixture tests. No dependency checkout, compiler, lock, model or device."""
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
J = SimpleNamespace(**runpy.run_path(str(HERE/"probe.py")))
dump,sha = J.dump,J.sha


def clock(i):
    return dict(power="AC Power",swapouts_pages=17,monotonic_ns=i,unix_ns=i+100)


def binaries(sources,pair):
    return {k:dict(exe=c*64,source=sources[k]) for k,c in zip(("g64","k32"),pair,strict=True)}


def parent():
    _,_,host = J.F.archives()
    p = J.P.plan(host,binaries(J.S.DEVICE,"ab"))
    pin = sha(dump(p))
    rows = [dict(layout=k,binary=p["built"][k]["exe"],pin=pin,start=clock(2*i+1),
                 end=clock(2*i+2),power_checks=2,lines=J.P.expected(k))
            for i,k in enumerate(("g64","k32"))]
    return p,rows


def joint(prior):
    p = J.plan(prior,binaries(J.S.SOURCES,"cd"))
    pin = sha(dump(p))
    rows = [dict(layout=k,order=o,binary=p["built"][k]["exe"],pin=pin,start=clock(2*i+5),
                 end=clock(2*i+6),power_checks=2,lines=J.expected(k,o),
                 memory=dict(zip(J.MEMORY,[1600<<20,1555<<20,15<<20,1610<<20],strict=True)))
            for i,(k,o) in enumerate(J.CASES)]
    return p,rows


def folder(path,p,rows):
    path.mkdir()
    stamp,evidence = sha(dump(p)),sha(dump(rows))
    (path/"plan.json").write_bytes(dump(p))
    (path/"steps.json").write_bytes(dump(rows))
    (path/"seal.sha256").write_bytes((evidence+"\n").encode())
    return path,stamp,evidence


class Probe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory(prefix=".cpu-",dir=HERE)
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.parent = folder(cls.root/"prior",*parent())
        cls.prior = J.prerequisite(*cls.parent)
        cls.plan,cls.rows = joint(cls.prior)
        cls.receipt = folder(cls.root/"joint",cls.plan,cls.rows)
        cls.pin = cls.receipt[1]

    def verify(self,rows):
        return J.verify(self.plan,self.pin,self.prior,rows)

    def test_compact_linked_pair(self):
        with patch.object(J.S,"products",side_effect=AssertionError), \
             patch.object(J.S,"render",side_effect=AssertionError), \
             patch.object(J.F,"locked",side_effect=AssertionError):
            r = J.replay(*self.receipt,*self.parent)
        self.assertEqual(r["checked_bytes_per_api"],5_819_596_800)
        self.assertEqual(r["active_bytes_per_api"],5_808_230_400)
        self.assertEqual(r["blits"],960)
        self.assertEqual(r["registry_takes"],r["successful_unmaps"])
        self.assertEqual((r["synthetic_acks"],r["withheld_acks"],r["grant_bytes"]),(4,4,0))
        self.assertFalse(r["live_authority"] or r["model"] or r["release_qualified"] or r["timing_eligible"])
        self.assertLess(sum(x.stat().st_size for x in self.receipt[0].iterdir()),16*1024)
        self.assertNotIn(str(HERE).encode(),dump(self.plan))

    def test_independent_geometry(self):
        for k,payload,private,blocked in (("g64",1350,112.5,3015),("k32",1425,118.75,3182.5)):
            m = int(payload*2**20)
            t = int(private*2**20)
            b = int(blocked*2**20)
            self.assertGreater(b,2560<<20)
            self.assertLess(b-m,2560<<20)
            for order in ("mlx_first","metal_first"):
                lines = J.expected(k,order)
                self.assertEqual(lines[1],"abort 600 2044 30660 30720")
                self.assertEqual(lines.count(f"bridge 3 {m+t} 0 {t} {b} 1"),3)
                self.assertEqual(lines.count(f"bridge 4 {m+t} {m} {t} {b-m} 0"),1)
                self.assertEqual(lines[13],f"bridge 4 {m+t} 0 {t} {b-m} 0")
                self.assertEqual(lines[14],"bridge 1 0 0 0 0 0")
                self.assertEqual(lines[5 if order=="metal_first" else 7],f"blit 240 {m}")
                self.assertEqual(lines[8],"record 3 1 0 240 0 240 1 1 0")
                self.assertEqual(lines[12],"record 4 1 0 240 0 240 1 1 1")

    def test_trace_corruption(self):
        for i,row in enumerate(self.rows):
            for j in range(len(row["lines"])):
                rows = deepcopy(self.rows)
                rows[i]["lines"][j] += " 0"
                with self.subTest(i=i,j=j), self.assertRaises(ValueError):
                    self.verify(rows)
        for rows in ([],self.rows[:-1],self.rows[::-1],self.rows+[self.rows[-1]],self.rows[:2]*2):
            with self.assertRaises(ValueError):
                self.verify(rows)
        self.assertIsNone(J.verify(self.plan,self.pin,self.prior,self.rows[:2],complete=False))

    def test_measures(self):
        for key in J.MEMORY:
            for value in (0,True,1.5,4<<30):
                rows = deepcopy(self.rows)
                rows[0]["memory"][key] = value
                with self.assertRaises(ValueError):
                    self.verify(rows)
        rows = deepcopy(self.rows)
        rows[0]["memory"]["metal_max_observed"] -= 1
        with self.assertRaises(ValueError):
            self.verify(rows)
        for key in J.MEMORY:
            rows[0]["memory"][key] = (4<<30)-1
        self.assertEqual(self.verify(rows)["max_observed_bytes"],rows[0]["memory"])

    def test_noncanonical_stdout(self):
        row = self.rows[0]
        data = ("\n".join(row["lines"])+"\nmemory 1650000000 1650000000 15728640\n").encode()
        lines,m = J.parse_stdout("g64","mlx_first",data,1650000000)
        self.assertEqual(lines,row["lines"])
        self.assertEqual(m["metal_max_observed"],15<<20)
        for raw in (data[:-1],data+b"0",data+b"\n",data.replace(b"\n",b"\r\n"),
                    data.replace(b"memory 1",b"memory 01"),data.replace(b"15728640",b"15728639")):
            with self.assertRaises(ValueError):
                J.parse_stdout("g64","mlx_first",raw,1650000000)

    def test_boundaries_and_substitution(self):
        for patch_ in ({"pin":"0"*64},{"order":"metal_first"},{"binary":"b"*64},
                       {"power_checks":True},{"power_checks":1},{"layout":"k32"},{"path":"x"}):
            rows = deepcopy(self.rows)
            rows[0].update(patch_)
            with self.assertRaises(ValueError):
                self.verify(rows)
        for key,value in (("power","Battery Power"),("swapouts_pages",18),("monotonic_ns",5),
                          ("unix_ns",104),("unix_ns",200_000_008),("monotonic_ns",1<<64)):
            rows = deepcopy(self.rows)
            rows[1]["start"][key] = value
            with self.assertRaises(ValueError):
                self.verify(rows)
        rows = deepcopy(self.rows)
        rows[0]["start"]["unix_ns"] = 104
        with self.assertRaises(ValueError):
            self.verify(rows)

    def test_external_pins_required(self):
        for i in (1,2,4,5):
            args = list(self.receipt+self.parent)
            args[i] = "0"*64
            with self.assertRaises(ValueError):
                J.replay(*args)
        with TemporaryDirectory(dir=HERE) as tmp:
            p,rows = parent()
            rows[0]["lines"][-1] = "loss 1 0 0"
            bad = folder(Path(tmp)/"bad",p,rows)
            with self.assertRaises(ValueError):
                J.prerequisite(*bad)
            b = deepcopy(self.rows)
            b[2]["lines"].pop()
            bad = folder(Path(tmp)/"incomplete",self.plan,b)
            with self.assertRaises(ValueError):
                J.replay(*bad,*self.parent)
            b = deepcopy(self.rows)
            forged = dict(self.plan,live_authority=True)
            for row in b:
                row["pin"] = sha(dump(forged))
            bad = folder(Path(tmp)/"wrong",forged,b)
            with self.assertRaises(ValueError):
                J.replay(*bad,*self.parent)

    def test_cannot_stage_before_parent(self):
        with patch.object(J.F,"locked",side_effect=AssertionError), \
             patch.object(J.S,"compile_one",side_effect=AssertionError):
            slot = self.root/"forbidden"
            with self.assertRaises(ValueError):
                J.build(slot,(self.parent[0],self.parent[1],"f"*64))
            self.assertFalse(slot.exists())
        for c in ("aa","ab","cc"):
            with self.assertRaises(ValueError):
                J.plan(self.prior,binaries(J.S.SOURCES,c))

    def test_scope_of_tap(self):
        joint = (HERE/"Joint.cpp").read_text()
        self.assertEqual(joint.count("osc_prefix_create_observed("),1)
        self.assertEqual(joint.count("osc_live_begin("),1)
        self.assertEqual(joint.count("osc_prefix_inspect("),2)
        for key in ("osc_prefix_take(","osc_prefix_watch(","osc_live_publish(","munmap("):
            self.assertNotIn(key,joint)
        self.assertEqual(J.S.SWITCH["PrefixBridge.cpp"],
                         ["-Dosc_prefix_create_observed=joint_observe_create"])
        self.assertNotIn("ProjectPrefix.cpp",J.S.SWITCH)
        self.assertNotIn("PrefixDrain.cpp",J.S.SWITCH)


if __name__=="__main__":
    unittest.main()
