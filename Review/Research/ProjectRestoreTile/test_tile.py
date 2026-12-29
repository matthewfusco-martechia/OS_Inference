"""Offline synthetic records. Optional --parent checks the actual source stage, never compiles."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
PARENT = None
if "--parent" in sys.argv:
    k = sys.argv.index("--parent")
    PARENT = Path(sys.argv[k+1])
    del sys.argv[k:k+2]
S=runpy.run_path(str(HERE/"stage.py"))
R=runpy.run_path(str(HERE/"review.py"))
C=R["C"]
analyze,strip,consensus=map(R.get,("analyze","strip_marks","consensus"))
PIN="eba7417df4b4f340bb6d54180c69a7124a867c77f2acd3a949c81deb9aa563b8"


def trial(arm=None):
    # No tokenization or data from the measurement. A fixed legal service order.
    calls,disk,roles,boundary=C["expected"](32704,6)
    times=((120,150,210,230),(100,400,500,530),(600,650,710,720))
    snaps,active,turns=[{}],{},[]
    private=0
    for j,role in enumerate(roles):
        n,limit,used,slot=(2048,256,0,2) if j==0 else (32704,64,30660,j-1)
        start,first,last,end=times[j]
        h=str(j+1)*64
        active[str(slot)]=h
        size=(n+limit-1-used)*46080
        private+=size
        if j:
            snaps.append(active.copy())
        usage=dict(reused=used,prefix_used=used,shared_tokens=30660,active_tokens=n+limit-1,
                   current_private_bytes=size,private_bytes=private,cache_sha256=h,
                   allocated_bytes=(30720+2560*(j+1))*46080)
        turns.append(dict(role=role,slot=slot,length=n,limit=limit,status="served",
                          prompt_sha256=str(7+j)*64,ids=[41+j]*limit,usage=usage,
                          start_ns=start,first_ns=first,last_ns=last,end_ns=end))
    row=dict(schema=1,size=32704,run="32704-service-06",action="stock",fit=False,
             plan=R["PIN"] if not arm else "e"*64,admissions=calls,disk=disk,boundary=boundary,
             done_ns=999,entry_offset_ns=3000,turns=turns,snapshots=snaps,peak_mlx_bytes=1<<30)
    if arm:
        rows=2048 if arm=="full" else 64
        row.update(tile=dict(arm=arm,slot=2,head_rows=rows,offset=2048-rows,input_rows=2048,
                             vocab=151936,bf16_words=151936,sha256="b"*64,
                             check_start_ns=128,check_end_ns=143))
    marks=[]
    for i,t in enumerate((10,20,30,40,90,110,240,540,580,740,None,None,1100,1200)):
        if t:
            marks.append(dict(point=i,offset_ns=3000+t,active=1<<20,cache=1<<20,
                              peak=1<<30,limit=(4096 if i in (0,13) else 192)<<20,rss_high=1<<30))
    def counter(v):
        return dict(dirty_bytes=v,swapped_or_compressed_bytes=0,clean_bytes=0,
                    reclaimable_bytes=0,resident_bytes=v,wired_bytes=0)
    sample=dict(seconds=3150/1e9,rows={"TOTAL":counter(2<<30),"mapped file":counter(1<<20)})
    return dict(row=row,elapsed_ns=4500,trace=dict(samples=[sample],sampled_peak_bytes=2<<30),
                phases=dict(marks=marks,peak_bytes=2<<30,poll_ns=3150,malformed=False))


class Contract(unittest.TestCase):
    def test_same_service(self):
        x,y=trial("full"),trial("tail64")
        original=deepcopy(x)
        stripped=strip(x["row"])
        self.assertNotIn("tile",stripped)
        stripped["turns"][0]["ids"][0]+=1
        self.assertEqual(x,original)
        a,b=analyze(x,trial()),analyze(y,trial())
        self.assertEqual(consensus([a,b,b,a]),"b"*64)
        self.assertFalse(b["promotion"])
        self.assertEqual([b[k] for k in ("check_ns","chat_first_ns","chat_last_ns","chat_ns")],[15,30,90,110])
        for broken in ([],[a,a],[b],[a,dict(b,sha256="d"*64)],[a,dict(b,matched_parent=False)]):
            with self.assertRaises(ValueError):
                consensus(broken)

    def test_wrong_activation(self):
        row=trial("full")["row"]
        for args in [(8192,6,"full"),(32704,5,"full"),(32704,7,"full"),(32704,9,"full"),
                     (32704,6,"tail64"),(32704,6.0,"full"),(32704,6,""),(32704,6,"other")]:
            with self.assertRaises(ValueError):
                strip(row,*args)
        with self.assertRaises(ValueError):
            strip(trial()["row"])

    def test_receipt_changes(self):
        for key,bad in (("head_rows",32),("input_rows",160),("offset",0),("slot",1),
                        ("bf16_words",151935),("vocab",151934),("extra",1),("sha256","0"*64),
                        ("check_end_ns",150),("check_start_ns",120),("check_end_ns",3129),
                        ("check_end_ns",143.0),("check_start_ns",144)):
            rec=trial("tail64")
            rec["row"]["tile"][key]=bad
            with self.assertRaises(ValueError,msg=key):
                analyze(rec,trial())
        for change in (
            lambda r:r["row"].update(plan=R["PIN"]),
            lambda r:r["row"].update(boundary=32704),
            lambda r:r["row"]["turns"][1]["ids"].__setitem__(-1,87),
            lambda r:r["row"]["turns"][0].update(prompt_sha256="d"*64),
            lambda r:r["row"]["turns"][0]["usage"].update(active_tokens=2304),
            lambda r:r["row"]["admissions"][2].update(in_flight_bytes=0),
            lambda r:r["row"]["snapshots"][-1].update({"1":"a"*64}),
            lambda r:r["phases"]["marks"][5].update(offset_ns=3121),
            lambda r:r["trace"].update(sampled_peak_bytes=12<<30),
            lambda r:r["row"]["turns"].reverse(),
        ):
            rec=trial("tail64")
            change(rec)
            with self.assertRaises(ValueError):
                analyze(rec,trial())
        ref=trial()
        ref["row"]["turns"][2]["usage"]["cache_sha256"]="a"*64
        ref["row"]["snapshots"][-1]["1"]="a"*64
        with self.assertRaisesRegex(ValueError,"parent identity"):
            analyze(trial("tail64"),ref)

    def test_tile_mapping(self):
        # QuantizedMatrixMultiplication::eval_gpu -> qmm_splitk -> qmm -> qmm_nax, if available.
        for m in (64,2048):
            self.assertGreaterEqual(m,13)
            self.assertEqual(max(1,512//((m//32)*(151936//32))),1)
            self.assertGreater(m,32)
            self.assertEqual((m%64,151936%64,5120%64),(0,0,0))
            self.assertEqual((2048-m)+(m//64-1)*64,1984)
            self.assertEqual((m-1)%64,63)
            self.assertEqual(((2048-m)*5120*2)%16384,0)
        self.assertEqual((2048-64)*151936*2,602882048)

    def test_audit_source(self):
        swift=S["proof"]().decode()
        self.assertIn("n == 32704, index == 6",swift)
        self.assertIn("guard let value else { return nil }",swift)
        self.assertIn("let choice = Arm(rawValue: value)",swift)
        self.assertIn("case full, tail64",swift)
        self.assertIn("hidden[0..., 1984..<2048, 0...]",swift)
        self.assertIn("qwen.model(input.tokens, cache: cache)",swift)
        self.assertIn("cache.allSatisfy({ $0.offset == 2048 })",swift)
        self.assertIn("result = original()",swift)
        src=swift[swift.index("func confirm"):]
        ordered=["eval(row)","let begin","row.asData","bytes.count == 2 * vocab",
                 "for i in 0..<vocab","bits & 0x7f80 != 0x7f80","SHA256.hash(data: bytes)",
                 "let end = DispatchTime.now().uptimeNanoseconds - entry"]
        self.assertEqual([src.index(k) for k in ordered],sorted(src.index(k) for k in ordered))
        self.assertNotIn("switch arm",src)
        self.assertLess(S["SELECT"].index("try tile.confirm(row)"),S["SELECT"].index("argMax(row"))
        data=bytearray(151936*2)
        def digest():
            if any(data[i]&0x7f==0x7f and data[i-1]&0x80 for i in range(1,len(data),2)):
                raise ValueError("nonfinite")
            return sha256(data).hexdigest()
        baseline=digest()
        data[-2:]=b"\x00\x80"
        self.assertNotEqual(baseline,digest())  # signed zero, same argmax
        for bits in (0x7f80,0xff80,0x7fc0,0xff81):
            data[-2:]=bits.to_bytes(2,"little")
            with self.assertRaises(ValueError):
                digest()

    def test_inventory(self):
        self.assertEqual(S["digest"](S["encode"](S["receipt"]())),PIN)
        obj=dict(schema=1,binary="b"*64,release_rechecked=True,stage_sha256=PIN,
                 objects={k:"c"*64 for k in S["R"]["OBJECTS"]},
                 release={k:"d"*64 for k in S["R"]["RELEASE"]})
        self.assertEqual(S["validate_build"](obj),obj)
        with self.assertRaises(ValueError):
            S["validate_build"](dict(obj,stage_sha256=S["CAP_STAGE"]))
        with self.assertRaises(ValueError):
            S["validate_build"](dict(obj,release={}))

    @unittest.skipUnless(PARENT,"supply --parent for local source composition")
    def test_sources(self):
        src=S["F"]["inventory"](PARENT)
        base=S["C"]["render"](src)
        fields=S["render"](src)
        self.assertEqual(S["tree"](fields),S["SOURCE"])
        self.assertEqual({k for k in fields if base[k]!=fields[k]},{S[k] for k in ("BUILD","HOST","READER")})
        host=fields[S["HOST"]].decode()
        self.assertLess(host.index("RestoreTile.select("),host.index("CheckpointLease("))
        self.assertIn("let ticket = Array(a.prefix(2048))",host)
        with TemporaryDirectory(dir=HERE) as tmp:
            dest=Path(tmp)/"isolated"
            self.assertEqual(S["stage"](PARENT,dest),S["receipt"]())
            with self.assertRaises(ValueError):
                S["stage"](PARENT,dest)
            with (dest/S["READER"]).open("ab") as f:
                f.write(b" ")
            with self.assertRaises(ValueError):
                S["check"](PARENT,dest)


if __name__=="__main__":
    unittest.main()
