"""Run in-place without staging or compiling. Fixtures contain no real token IDs."""
from copy import deepcopy
import hashlib
from pathlib import Path
import runpy
import sys
import unittest

HERE=Path(__file__).resolve().parent
C=runpy.run_path(str(HERE/"check.py"))
S,L,Q=C["S"],C["L"],C["Q"]
sizes,paid,bill,threshold=(L[k] for k in ("sizes","owned","bill","threshold"))
P,LIM,MIB=16384,2560<<20,1<<20
PARENT=None
if "--parent" in sys.argv:
    i=sys.argv.index("--parent")
    PARENT=Path(sys.argv[i+1])
    del sys.argv[i:i+2]


def bank(pitch, extra=0):
    return [v+(P if i<extra else 0) for i,v in enumerate(sizes(pitch))]


def exercise(pitch, i, consumer):
    # One allocation at a time. The writer follows LongContext.hpp's two
    # group indices. The checker independently uses reader head strides.
    plane=i%6
    groups=4 if plane<3 else 2
    element=(64//groups if plane%3==0 else 2)
    width=(64,8,8,64,4,4)[plane]
    capacity=sizes(pitch)[i]
    raw=bytearray([255])*(capacity+P+32)
    data=memoryview(raw)[16:-16]
    for head in range(8):
        word=bytes([head])+bytes([i])*(width-1)
        start=head*pitch*width
        data[start:start+2048*width]=word*2048
    for pos in range(2048,2303):
        for tile in range(8*groups):
            head=tile//groups
            dest=(head*consumer+pos)*groups+tile%groups
            start=dest*element
            data[start:start+element]=bytes((pos%253,head*4+tile%groups))*(element//2)
    digest=hashlib.sha256()
    for head in range(8):
        block=data[head*pitch*width:(head+1)*pitch*width]
        base=(bytes([head])+bytes([i])*(width-1))*2048
        if block[:2048*width]!=base:
            raise ValueError("overwrote another head")
        suffix=b"".join(bytes((pos%253,head*4+g))*(element//2)
                        for pos in range(2048,2303) for g in range(groups))
        if block[2048*width:2303*width]!=suffix:
            raise ValueError("wrong append")
        if block[2303*width:]!=bytes([255])*((pitch-2303)*width):
            raise ValueError("touched last or spare row")
        digest.update(block[:2303*width])
    if any(v!=255 for v in raw[:16]+raw[16+8*pitch*width:]):
        raise ValueError("page or allocation guard")
    return digest.digest()


class Geometry(unittest.TestCase):
    def test_every_layer_plane_head_and_last_row(self):
        for i in range(240):
            self.assertEqual(exercise(2304,i,2304),exercise(2560,i,2560))

    def test_metadata_must_not_take_the_padded_pitch(self):
        for i in (4,5,238,239):
            with self.assertRaises(ValueError):
                exercise(2304,i,2560)

    def test_geometry_bounds(self):
        self.assertEqual(sizes(2304)[:6],tuple(P*x for x in (72,9,9,72,5,5)))
        self.assertEqual(2304*8*4,73728)
        for p,mib in ((2304,107.5),(2560,118.75),(16896,783.75)):
            self.assertEqual(paid(p,bank(p)),mib*MIB)
            self.assertEqual(paid(p,bank(p,240)),(mib+3.75)*MIB)
            for idx in (0,2,3,4,5,239):
                for n in (0,False,1.5,bank(p)[idx]-1,bank(p)[idx]+1,bank(p)[idx]+2*P):
                    a=bank(p)
                    a[idx]=n
                    self.assertRaises(ValueError,paid,p,a)
            self.assertRaises(ValueError,paid,p,bank(p)[:-1])

    def test_every_method_and_reserve(self):
        for method,exact,maximum in (("stock",2565,2576.25),("tight",2553.75,2565),("copies",2560,2571.25)):
            for future,more in (("reserve",0),("stock_max",3.75)):
                p=L["CAPACITY"][method]
                all_exact=dict(a=bank(16896),ticket=bank(p),b=bank(16896))
                q=bill(method,future=future,**all_exact)
                self.assertEqual(q["bytes"],(exact+more)*MIB)
                self.assertEqual(q["future"],(118.75+more)*MIB)
                self.assertEqual(q["copies"],(6.25 if method=="copies" else 0)*MIB)
                self.assertEqual(bill(method,future=future)["bytes"],(maximum+more)*MIB)
                # At the unchanged cap, a larger method stays denied. Never
                # lower its charge or increase the ceiling to create a pass.
                if q["bytes"]<=LIM:
                    carry=LIM-q["bytes"]
                    self.assertTrue(bill(method,**all_exact,future=future,extra=carry)["within_kv_only"])
                    self.assertFalse(bill(method,**all_exact,future=future,extra=carry+1)["within_kv_only"])
                else:
                    self.assertFalse(q["within_kv_only"])
                # Unedited shape fits every method. Charge a retained debit
                # through the exact last byte and then exceed it by one.
                options = dict(future=future,matched=30660)
                headroom=bill(method,**options)["remaining"]
                self.assertGreater(headroom,0)
                self.assertTrue(bill(method,extra=headroom,**options)["within_kv_only"])
                self.assertFalse(bill(method,extra=headroom+1,**options)["within_kv_only"])
                # Same method on the earlier nested call. A is paused once,
                # the active ticket spends that reserve, no B yet.
                during_a=q["mapping"]+q["a"]+q["copies"]+q["ticket"]
                self.assertTrue(threshold(during_a,ceiling=during_a)["within_kv_only"])
                self.assertFalse(threshold(during_a,1,ceiling=during_a)["within_kv_only"])

    def test_b_requires_a_real_incoming_bound(self):
        for a_slack in (0,73,160):
            exact=dict(a=bank(16896,a_slack),ticket=bank(2304,160-a_slack))
            quote=bill("tight",future="reserve",**exact)
            self.assertEqual(quote["bytes"],LIM)
            self.assertFalse(quote["b_known"])
            self.assertFalse(bill("tight",future="reserve",extra=1,**exact)["within_kv_only"])
            self.assertFalse(bill("tight",future="reserve",ceiling=LIM-1,**exact)["within_kv_only"])
        exact=dict(a=bank(16896),ticket=bank(2304))
        self.assertEqual(bill("tight",future="stock_max",**exact)["remaining"],-int(1.25*MIB))
        self.assertRaises(ValueError,bill,"tight",future="none")
        for n,e,c in ((LIM,0,LIM+1),(LIM,-1,LIM),(LIM,False,LIM),((1<<64)-1,1,LIM)):
            self.assertRaises(ValueError,threshold,n,e,c)


def fixture():
    pin,stamp,h="a"*64,"e"*64,"c"*64
    q=runpy.run_path(str(HERE.parent/"ProjectRestoreKeyQuality/quality.py"))
    calls=q["_expected"](32704,4)[0]
    t=dict(role="chat",slot=2,status="served",length=2048,limit=256,
           ids=[0]*256,prompt_sha256="f"*64,usage=dict(active_tokens=2303,allocated_bytes=L["RESERVE"],
           current_private_bytes=112017920,private_bytes=112017920,reused=0,prefix_used=0,shared_tokens=0,
           cache_sha256=h))
    row=dict(plan=pin,turns=[t],admissions=calls,disk={},boundary=0,fit=False,snapshots=[{},{"2":h}],
             action="fresh-chat",run="32704-service-04",size=32704)
    report=dict(pin=pin,evidence=stamp,complete=True,size=32704,forced_ids=512,profile=S["S"]["PROFILE"],
                quality_prerequisite=True,fresh_only=True,jobs=[{}]*4+[dict(match_sha256=Q["fingerprints"](row))],
                quality=dict(complete=True,eligible=True,misses=[],ticket_scored=False,
                    cases={k:dict(k32=dict(strict_stop=True)) for k in S["S"]["JOBS"][:4]}))
    return report,row,pin,stamp


class Parity(unittest.TestCase):
    def test_incomplete_and_wrong_edited_parent(self):
        report,row,pin,evidence=fixture()
        C["parent"](report,row,pin,evidence)
        for change in ({"forced_ids":511},{"complete":False},{"jobs":[]},{"quality_prerequisite":False},
                       {"evidence":"b"*64}):
            self.assertRaises(ValueError,C["parent"],dict(report,**change),row,pin,evidence)
        report["quality"]["cases"]["fresh-edited-b"]["k32"]["strict_stop"]=False
        self.assertRaises(ValueError,C["parent"],report,row,pin,evidence)

    def test_no_hidden_changes_to_receipts_or_lifetime(self):
        _,ref,_,_=fixture()
        for arm,pitch in (("stock",2560),("tight",2304)):
            row=deepcopy(ref)
            row.update(chat_pitch=arm,owner_bytes=bank(pitch,29))
            active=sum(row["owner_bytes"])
            row["turns"][0]["usage"]["allocated_bytes"]=active
            for k in ("tail_bytes","extra_bytes","peak_bytes","required_bytes"):
                row["admissions"][0][k]=sum(sizes(pitch))+L["SLACK"]
            saved=deepcopy(row)
            self.assertFalse(C["compare"](ref,row,arm,active)["live_admission"])
            self.assertEqual(row,saved)
            self.assertRaises(ValueError,C["compare"],ref,row,arm,active+1)
            for change in ("shared_rows","charged","state","ids","reserve","authority","stage"):
                bad=deepcopy(row)
                if change=="shared_rows": bad["admissions"][0]["shared_rows"]=2044
                if change=="charged": bad["owner_bytes"][5]+=1
                if change=="state": bad["snapshots"][1]["2"]="b"*64
                if change=="ids": bad["turns"][0]["ids"][-1]=1
                if change=="reserve": bad["admissions"][0]["chat_reserve_bytes"]-=1
                if change=="authority": bad["turns"][0]["usage"]["cache_sha256"]="c"*63+"0"
                if change=="stage": bad["admissions"][0]["tail_bytes"]-=1
                self.assertRaises(ValueError,C["compare"],ref,bad,arm,active)

    def test_pins(self):
        S["proof"]()
        self.assertRaises(ValueError,S["overlay"],{})


@unittest.skipUnless(PARENT,"pass --parent for native-source render")
class Source(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files=S["render"](PARENT)
        cls.base=S["S"]["render"](S["S"]["F"]["inventory"](PARENT))

    def test_original_math_and_geometry(self):
        core=S["C"]
        for key in ("Engine.cpp","Metal/LongContext.hpp","Metal/ProjectAttention.hpp"):
            self.assertEqual(self.files[core+key],self.base[core+key])
        reader=self.files[S["R"]].decode()
        self.assertIn("let pitch = ordinary ? rows",reader)
        self.assertIn("try roots.verify(tensors)",reader)
        self.assertIn("let ticket = Array(a.prefix(2048))",self.files[S["H"]].decode())
        source=self.files[S["P"]].decode()
        for term in ("a.offset() == 0","buffer->allocatedSize() == actual",
                     "prior.object != buffer","owner_before","owners->consumed = true",
                     "owners->aligned.data()","a.buffer_size()","reader == model"):
            self.assertIn(term,source)
        backend=self.files[S["M"]].decode()
        self.assertIn("plane.bytes == kv[i].bytes + pad",backend)
        self.assertIn("view.hazardTrackingMode != MTLHazardTrackingModeUntracked",backend)
        self.assertIn("require(bytes <= device.maxBufferLength",backend)
        self.assertIn("PARAM(capacity)",backend)
        self.assertIn("index == 4,",self.files[S["H"]].decode())
        self.assertNotIn("runner.restorePrefix",self.files[S["H"]].decode())

    def test_parent_drift(self):
        for k in (S["P"],S["H"],S["M"],S["R"]):
            self.assertRaises(ValueError,S["overlay"],{**self.base,k:self.base[k]+b"\n"})


if __name__=="__main__":
    unittest.main()
