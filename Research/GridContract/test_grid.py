"""Synthetic integer and descriptor checks. No subprocess or framework needed."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
G = runpy.run_path(str(HERE/"contract.py"))
wave,owners,prove = (G[k] for k in ("wave","owners","prove"))
OWNER_HASH = "50450784a26191e88fe13487dbc3bd5f40c1571f4212176fa67ac9286792e343"


def inputs(w):
    planes = list(G["planes"](w))
    total = sum(p.size for p in planes)
    views = []
    offset = 0
    for p in planes:
        views.append(G["View"]((700,38,w),p,1,offset,total))
        offset+=p.size
    return dict(w=w,generation=700,layer=38,views=views,completed=G["dependencies"](w),
                grid=(149504,4,1),threads=(32,4,1),scale_bits=0x3db504f3,
                ensure_row_contiguous=False,base_tile=w.baseTile,
                cache_pitch=9728 if w.n==8192 else 33792)


def old_jobs(w):
    c = w.past//G["WIDTH"][w.n]
    b = w.baseTile
    return Grid.prior["jobs"](w.n,c,b-8,b,b+8)


class Grid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prior = G["source"](ROOT)

    def test_sources_and_all_54_waves(self):
        r = G["report"](ROOT,True)
        self.assertEqual(r["owners_sha256"],OWNER_HASH)
        self.assertFalse(r["launch_allowed"] or r["timing"] or r["reader_allowed"])
        for n,nw,bad,missing,att in [(8192,9,26112,34816,23587840),
                                    (32704,45,130560,1061888,117652480)]:
            data=r["lengths"][n]
            self.assertEqual((data["waves"],data["groups"]),(nw,nw*4672))
            self.assertEqual(data["invalid_absolute_projection_groups"],bad)
            self.assertEqual(data["missing_if_ragged_projection_words"],missing)
            self.assertEqual(data["words"]["attention"],att)
            self.assertEqual(data["canary_words"],nw*5120)
            self.assertEqual([x["wave"] for x in data["records"]],[list(w) for w in G["waves"](n)])
            self.assertEqual(len(data["records"]),nw)
            for role in ("gate","up","paired"):
                enabled=(role=="paired")== (n==32704)
                self.assertEqual(data["words"][role],nw*512*17408 if enabled else 0)

    def test_invert_every_address_and_complete_shapes(self):
        for n in (8192,32704):
            total = 0
            for w in G["waves"](n):
                G["guard"](**inputs(w))
                seen = set()
                for i,o in enumerate(owners(w)):
                    if o.role==1:
                        t = o.tileY*8 + o.tileX-w.baseTile
                        j = ((t+1)*4672-1)//320
                        self.assertLessEqual(o.row+o.rows,w.attentionRows)
                        if o.row==448:
                            for lane in range(128):
                                seen.add(w.attentionRows*5120+128*o.tileY+lane)
                    else:
                        cols = 272 if n==8192 else 544
                        p = (2176 if o.role==3 else 0)+4*((o.tileY//4)*cols+o.tileX)+o.tileY%4
                        j = (p*4672)//4352
                        self.assertEqual(o.rows,64)
                        self.assertLess(o.tileY,8)
                    self.assertEqual(j,i)
                    total+=1
                self.assertEqual(seen,set(range(w.attentionRows*5120,(w.attentionRows+1)*5120)))
                self.assertEqual(len(seen),5120)
            self.assertEqual(total,42048 if n==8192 else 210240)
            # The first attention band and last projection are standalone.
            for past in {w.past for w in G["waves"](n)}:
                seq=[wave(n,past,b) for b in range(3)]
                q=list(range(512))
                post=[]
                for w in seq:
                    q.extend(range(w.baseTile*64,w.baseTile*64+w.attentionRows))
                    post.extend(range(w.baseTile*64-512,w.baseTile*64))
                post.extend(range(1536,w.qL))
                self.assertEqual(q,list(range(w.qL)))
                self.assertEqual(post,q)

    def test_ragged_extent_and_offset(self):
        for n,past,tail in ((8192,6144,511),(32704,30660,507),(32704,2044,508)):
            w=wave(n,past,2)
            self.assertEqual((w.postRows,w.attentionRows),(512,tail))
            for change in (dict(attentionRows=512),dict(postRows=tail),dict(baseTile=25),
                           dict(kL=w.kL-1),dict(qL=tail),dict(postRows=512.0)):
                with self.assertRaises(ValueError):
                    list(owners(w._replace(**change)))
            batch=list(owners(w))
            a=next(i for i,o in enumerate(batch) if o.role==1 and o.row==448)
            p=next(i for i,o in enumerate(batch) if o.role!=1 and o.row==448)
            for i,change in ((p,dict(rows=tail-448)),(p,dict(tileY=23)),(p,dict(row=1472)),
                             (a,dict(rows=64)),(a,dict(tileX=7)),(a,dict(column=128)),
                             (a,dict(role=True))):
                bad=batch.copy()
                bad[i]=bad[i]._replace(**change)
                with self.assertRaises(ValueError):
                    prove(w,bad,old_jobs(w))

    def test_reordered_duplicate_missing_or_previous_wave(self):
        for n in (8192,32704):
            w=wave(n,G["WIDTH"][n],1)
            batch=list(owners(w))
            for bad in ([batch[1],batch[0]]+batch[2:],[batch[1]]+batch[1:],
                        batch[:-1],batch+[batch[0]],owners(wave(n,w.past,0))):
                with self.assertRaises(ValueError):
                    prove(w,bad,old_jobs(w))

    def test_false_strides_shape_order_and_buffer_alias(self):
        for n in (8192,32704):
            w=wave(n,n-G["WIDTH"][n],2)
            args=inputs(w)
            views=args["views"]
            passes=G["guard"]
            passes(**args)
            q,k,v,post=views[:4]
            other=(1,8,w.kL,128) if n==32704 else (1,w.kL,8,128)
            def layout(x,**kw):
                return x._replace(plane=x.plane._replace(**kw))
            for i,bad in ((0,layout(q,strides=(5120*w.qL,128*w.qL,128,1))),
                          (1,layout(k,shape=other)),(2,v._replace(offset=k.offset)),
                          (3,layout(post,origin=post.plane.origin+512)),
                          (3,layout(post,shape=(1,w.attentionRows,5120))),
                          (4,layout(views[4],dtype="bf16")),(5,layout(views[5],strides=(81,1))),
                          (6,views[6]._replace(offset=3)),(10,views[10]._replace(offset=0)),
                          (-1,views[-1]._replace(capacity=views[-1].capacity-1)),
                          (10,layout(views[10],shape=(1,w.attentionRows,40,128))),
                          (3,post._replace(provenance=(700,37,w))),
                          (3,post._replace(provenance=(700,38,wave(n,w.past,1))))):
                trial=views.copy()
                trial[i]=bad
                with self.assertRaises(ValueError):
                    passes(**dict(args,views=trial))
            for bad in (views[:-1],views+[views[-1]],views[:1]+[v,k]+views[3:],
                        views[:4]+views[7:10]+views[4:7]+views[10:]):
                with self.assertRaises(ValueError):
                    passes(**dict(args,views=bad))

    def test_wrong_prerequisite_or_grid(self):
        w=wave(32704,30660,1)
        a=inputs(w)
        done=a["completed"]
        for change in (dict(generation=701),dict(layer=39),dict(threads=(128,1,1)),
                       dict(cache_pitch=32768),dict(grid=(4672,1,1)),dict(scale_bits=0),
                       dict(base_tile=8),dict(ensure_row_contiguous=True),
                       dict(completed=done[:-1]),dict(completed=done[1:]),
                       dict(completed=done[:1]+done),
                       dict(completed=done[:-2]+done[-2:][::-1])):
            with self.assertRaises(ValueError):
                G["guard"](**dict(a,**change))
        for args in ((8192,0,0),(32704,2048,0),(8192,8192,0),(32704,2044,3),(8192,2048,False)):
            self.assertRaises(ValueError,wave,*args)

    def test_reject_one_source_pin(self):
        with patch.dict(G["PINS"],{G["SCHEDULE"]:"f"*64}),self.assertRaisesRegex(ValueError,"pin"):
            G["source"](ROOT)
        with patch.dict(G["STAGES"],{32704:"0"*64}),self.assertRaisesRegex(ValueError,"stage drift"):
            G["source"](ROOT)


if __name__=="__main__":
    p=ArgumentParser(add_help=False)
    p.add_argument("--repo",type=Path,default=ROOT)
    args,remaining=p.parse_known_args()
    ROOT=args.repo.resolve(strict=True)
    unittest.main(argv=[__file__,*remaining])
