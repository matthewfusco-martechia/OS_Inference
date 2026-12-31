from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest
import runpy

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import review as r
import emit


def fixture():
    rows=[]
    for i,name in enumerate(r.ORDER):
        base=1000*(i+1)
        starts=[0,170,340,510] if name=="control" else [0,70,200,270]
        ticks=[[base+s+10*z,base+s+10*z+10] for s in starts for z in range(17)]
        rows.append(dict(index=i,path=name,fixed="1"*64,outputs="2"*64,wall=[base,base+1,base+5,
                         base+700,base+(720 if name=="control" else 715)],
                         cpu=[base,base+700],gpu=[base,base+700],ticks=ticks))
    return rows


def encoded(rows):
    return b"".join((json.dumps(row)+"\n").encode() for row in rows)


def result(rows,**kw):
    payload=encoded(rows)
    summary=dict(ok=True,buffers=r.BYTES,fixed="1"*64,outputs="2"*64,
                 elapsed_ns=[row["wall"][-1]-row["wall"][0] for row in rows])
    settings=dict(trace_sha=sha256(payload).hexdigest(),workload="a"*64,
                  peak=4<<30,checks=dict.fromkeys(runpy.run_path(str(r.BASE))["REQUIRED"],True))
    settings.update(kw)
    return r.review(payload,summary,**settings)


class Tests(unittest.TestCase):
    def test_trace(self):
        rows=fixture()
        report=result(rows)
        self.assertTrue(report["faster_in_both"])
        self.assertTrue(report["incremental_intersection_both"])
        self.assertFalse(report["demonstrated_simultaneous_arithmetic"])
        self.assertFalse(report["whole_request_eligible"])
        self.assertEqual(report["windows"][0]["intersection_ticks"],0)
        rows[1]["wall"][-1]+=7
        self.assertFalse(result(rows)["faster_in_both"])

    def test_union(self):
        self.assertEqual(r.union([[1,9],[1,3],[3,8],[6,11],[13,16]]),13)
        rows=fixture()
        ticks=rows[1]["ticks"]
        ticks[19]=ticks[18][:]
        self.assertLessEqual(result(rows)["windows"][1]["intersection_ticks"],40)

    def test_refusals(self):
        for kw in ({"checks":{}},{"peak":12<<30},{"trace_sha":"a"*64},{"workload":"0"*64}):
            with self.assertRaises(ValueError):
                result(fixture(),**kw)
        for mutation in [lambda z:z.pop(),lambda z:z[0]["ticks"].pop(),
                         lambda z:z[1].update(index=True),lambda z:z[2].update(path="control"),
                         lambda z:z[1].update(outputs="3"*64),lambda z:z[3].update(fixed="4"*64),
                         lambda z:z[1]["ticks"].__setitem__(8,[2010,2020]),
                         lambda z:z[3]["gpu"].__setitem__(1,4100),
                         lambda z:z[2]["ticks"][0].__setitem__(0,False),
                         lambda z:z[2]["ticks"][4].__setitem__(1,r.MAX),
                         lambda z:z[2]["ticks"][34].__setitem__(0,3130)]:
            rows=fixture()
            mutation(rows)
            with self.assertRaises(ValueError):
                result(rows)

    def test_memory(self):
        sizes=[256,2*r.T,2*r.T,2*r.T,2*r.T,4*r.F]
        for n,k in [(5120,5120),(1024,5120),(1024,5120),(5120,5120),
                    (17408,5120),(17408,5120),(5120,17408)]*2:
            sizes.extend([n*k//2,n*k//32,n*k//32])
            blocks=[(x+(n//64)*(y&3)) for y in range(32) for x in range(n//64)]
            swizzle=[(v//4,4*(j//(n//64*4))+(v&3)) for j,v in enumerate(blocks)]
            self.assertEqual(sorted(swizzle),[(x,y) for x in range(n//64) for y in range(32)])
        for j in range(4):
            sizes += [2*r.T]*9+[2*r.V]*3+[r.V,r.V//16,r.V//16]+[2*r.V*(1+j%2)]*2+[2*r.F]*4
        self.assertEqual(len(sizes),132)
        self.assertEqual(sum(sizes)+512*len(sizes),r.BYTES)
        self.assertLess(r.BYTES,3<<30)

    def test_sources(self):
        self.assertEqual(sha256(emit.attention().encode()).hexdigest(),emit.DIGEST["attention"])
        self.assertRaises(ValueError,emit.packed,Path(__file__),True)
        host=(HERE/"service.mm").read_text()
        self.assertLess(host.index("getchar()=='G'"),host.index("MTLCreateSystemDefaultDevice"))
        self.assertIn("reference==actual",host)
        self.assertIn("resolveCounterRange",host)
        self.assertIn("need(!row[0]",host)
        self.assertIn("t.report(i,actual)",host)
        self.assertNotIn("GPUStartTime",host)


if __name__=="__main__":
    unittest.main()
