"""No model, build, device, execution harness or input prompts."""
import copy
import runpy
import struct
import unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
V=runpy.run_path(str(HERE/"verify.py"))
A=V["A"]
X=V["MIXED"]
S=V["helper"](HERE/"stage.py",V["SOURCE"])
TEST=V["helper"](HERE.parent/"MixedStateAudit/test_audit.py",
    "8fd509b63f9a617465ccf76a1e58ef29532f9cd7ceb341d2221a0b69573de071")
N,F,P,T=32704,32767,33792,512


def arena(profile):
    before,_=TEST["owners"](profile)
    out=[]
    p=0x100000000
    for *_,w,_ in V["MAP"][profile]:
        size=8*T*w
        out.append((p if size else 0,size))
        p+=size
    return before,out,(p,262144)


def records(name):
    items=[]
    for profile,observe in V["ORDER"]:
        layers=4 if profile==X else 0
        row=TEST["fake"](name,profile)
        row["counts"]=dict(observe=observe,pitch=T,consumed=63,tail_bytes=T*A["ROW_BYTES"][profile],
                           tap_bytes=262144,decode_samples=6048*observe,direct_calls=layers,
                           history_calls=16*layers,replay_count=layers*observe,
                           sensitive_count=layers*observe,copy_bytes=layers*22528*observe)
        items.append(row)
    return items


class Source(unittest.TestCase):
    def test_pins_and_scoped_drain(self):
        files=S["sources"]()
        self.assertEqual(V["audit_sources"](files),V["RECEIPT"])
        engine=files["Sources/OscillaEngine/Engine.cpp"].decode()
        self.assertIn('error = "Use the isolated tail ABI"',engine)
        self.assertIn('gpu.begin(kv, 512, first, packed, *split)',engine)
        self.assertIn("require(queued==63 && m->prefix.size()==32767",engine)
        self.assertIn("try { m->gpu->finish(); }",engine)
        self.assertIn('require(spans[i-1].second<=spans[i].first',engine)
        metal=files["Sources/OscillaEngine/Metal/MetalBackend.mm"].decode()
        self.assertIn("p->privatePosition==step",metal)
        self.assertIn("position==32704u+step",metal)
        self.assertLess(metal.index("[cb waitUntilCompleted]",metal.index("void finish()")),metal.index("taps = nil;",metal.index("void finish()")))
        reader=files["Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift"].decode()
        self.assertIn("withExtendedLifetime((tensors,tail))",reader)
        self.assertIn("padding(after) == unused",reader)
        self.assertIn("zip(tensors,now).allSatisfy",reader)
        self.assertIn("guard try attend(v[.ellipsis, ..<32704, 0...]) == output",reader)
        self.assertIn("32703..<32704,0...] = v[.ellipsis,32703..<32704",reader)
        self.assertLess(reader.index("try audit.runSplit"),reader.index("try sample.verify"))

    def test_mutable_borrow_and_prefix_writer(self):
        files=S["sources"]()
        for path,a,b,msg in [
            ("Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift",
             b"UnsafeRawPointer(ptr)",b"UnsafeMutableRawPointer(mutating:ptr)","mutable borrow"),
            ("Sources/OscillaEngine/Metal/MetalBackend.mm",
             b"dispatch(append4, {keys,values,cache[j]",b"dispatch(append4, {keys,values,projectCache[j]","unsafe append"),
            ("Sources/OscillaEngine/Metal/MetalBackend.mm",
             b"PARAM(capacity),PARAM(privatePosition)",b"PARAM(capacity),PARAM(position)","unsafe append"),
            ("Sources/OscillaEngine/Metal/LongContext.hpp",b"device const ushort *pkc",b"device ushort *pkc","changed translation")]:
            with self.subTest(reason=msg):
                changed=dict(files)
                changed[path]=files[path].replace(a,b,1)
                self.assertNotEqual(changed[path],files[path])
                with self.assertRaisesRegex(ValueError,msg):
                    V["audit_sources"](changed)

    def test_observer_arithmetic(self):
        name="Sources/OscillaEngine/Metal/LongContext.hpp"
        metal=S["sources"]()[name].decode()
        tap=runpy.run_path(str(HERE/"native.py"))["TAP"]
        def kernel(n):
            i=metal.index("kernel void "+n+"(")
            return metal[i:metal.index("\n}",i)]
        for off,on in (("osc_cache_attention4_gqa5","osc_watch_packed"),("osc_exact_value_gqa5","osc_watch_value")):
            self.assertEqual(kernel(on).count(tap),1)
            self.assertEqual(kernel(off),kernel(on).replace(tap,"").replace(on,off))
            self.assertIn("source ? group.x * 33792u + t : group.x * capacity + (t - 32704u)",kernel(on))
            self.assertLess(kernel(on).index("as_type<uint>(val[j])"),kernel(on).index("val * weight"))
        original=TEST["B"]["sources"]()[name].decode()
        for n in ("osc_exact_value_append","osc_cache_append4","osc_yarn"):
            self.assertIn(kernel(n),original)


class Layout(unittest.TestCase):
    def test_append_coverage(self):
        self.assertEqual(V["prove_writes"]("k32"),63*48640)
        self.assertEqual(V["prove_writes"](X),63*54528)
        # Redirect the last append to the prior row. Exact arithmetic must reject it.
        env=V["prove_writes"].__globals__
        old=env["locate"]
        try:
            env["locate"]=lambda p,d,h,t,w: old(p,d,h,t-(t==F-1),w)
            with self.assertRaisesRegex(ValueError,"translation"): V["prove_writes"](X)
        finally:
            env["locate"]=old

    def test_scoped_pages(self):
        for profile,count,row,need in (("k32",240,48640,2152333312),(X,232,54528,2468962304)):
            a,b,c=arena(profile)
            self.assertEqual(V["validate_maps"](profile,a,b,c),2*count+1)
            swapped=b.copy()
            swapped[1],swapped[2]=swapped[2],swapped[1]
            with self.assertRaises(ValueError):V["validate_maps"](profile,a,swapped,c)
            with self.assertRaises(ValueError):V["validate_maps"](profile,a,b,(c[0]+16384,c[1]))
            intruder=a.copy()
            intruder[0]=(b[0][0],a[0][1])
            with self.assertRaisesRegex(ValueError,"overlapping"):V["validate_maps"](profile,intruder,b,c)
            cost=V["charge"](profile)
            self.assertEqual([cost[k] for k in ("prompt","tail","reserved","required")],[P*row,T*row,2560*row,need])
            self.assertEqual(cost["headroom"]+need,2560<<20)
            for i,p,size in [(0,a[0][0],b[0][1]),(1,b[0][0],b[1][1]),(0,c[0],b[0][1]),
                             (0,0,b[0][1]),(1,1,b[1][1]),(0,2**64-16384,b[0][1]),(0,b[0][0],b[0][1]+16384)]:
                alt=b.copy()
                alt[i]=(p,size)
                with self.assertRaises(ValueError):
                    V["validate_maps"](profile,a,alt,c)
        b[34]=(1234,0)
        with self.assertRaises(ValueError):
            V["validate_maps"](X,a,b,c)

    def test_logical_boundaries(self):
        locate=V["locate"]
        for profile,m in V["MAP"].items():
            for d,_,_,_,w,_ in m:
                if not w:
                    with self.assertRaises(ValueError): locate(profile,d,0,N)
                    continue
                for h in (0,7):
                    self.assertEqual(locate(profile,d,h,N-1),("prefix",(P*h+N-1)*w,w))
                    with self.assertRaises(ValueError): locate(profile,d,h,N-1,True)
                    for step in (0,1,62):
                        self.assertEqual(locate(profile,d,h,N+step,True),("tail",(T*h+step)*w,w))
                    with self.assertRaises(ValueError): locate(profile,d,h,F)
        for d,h,t in ((-1,0,N),(240,0,N),(3,8,N),(3,0,-1),(False,0,1)):
            with self.assertRaises(ValueError):locate(X,d,h,t)

    def test_per_head_reconstruction(self):
        for profile in ("k32",X):
            entry=V["MAP"][profile][4]  # V scales
            w=entry[4]
            prefix=bytearray(P*8*w)
            tail=bytearray(b"\xff"*(T*8*w))
            full=bytearray(len(prefix))
            for h in range(8):
                active=bytes((h+1,63))*(N*w//2)
                suffix=bytes((h+10,64))*(63*w//2)
                prefix[P*h*w:(P*h+N)*w]=active
                tail[T*h*w:(T*h+63)*w]=suffix
                full[P*h*w:(P*h+F)*w]=active+suffix
            prompt="1"*64
            target=A["plane_hash"](profile,prompt,F,entry,full)
            self.assertEqual(V["final_plane"](profile,prompt,4,prefix,tail),target)
            for j in (0,(T*7+62)*w):
                bad=tail.copy()
                bad[j:j+2]=b"\xff\xff"
                with self.assertRaises(ValueError):V["final_plane"](profile,prompt,4,prefix,bad)
            tail[63*w]=0
            with self.assertRaises(ValueError):V["final_plane"](profile,prompt,4,prefix,tail)

    def test_lane_roles_and_poison(self):
        one=b"\x80\x3f"
        parts=[b"\x21"*64,one*4,bytes(8),b"\x43"*64,one*2,bytes(4)]
        bits=V["lane_bits"]
        self.assertEqual(bits(parts,31),(0x3f800000,0x40000000)*2+(0x40400000,0x40800000)*2)
        dense=struct.pack("<4H",0x8000,0,0x3f80,0xbf80)*32
        self.assertEqual(bits(parts[:3]+[dense],9)[4:],(0x80000000,0,0x3f800000,0xbf800000))
        parts[1]=one*3+b"\xff\xff"
        with self.assertRaises(ValueError):bits(parts,31)
        with self.assertRaises(ValueError):bits(parts,32)

    def test_dead_packed_or_dense_destination(self):
        for d in (0,33):
            w=V["MAP"][X][d][4]
            tail=bytearray(b"\xff"*(T*8*w))
            if d==33: tail[:63*w]=bytes(63*w)
            with self.assertRaisesRegex(ValueError,"zero dense|untouched packed"):
                V["final_plane"](X,"1"*64,d,bytes(P*8*w),tail)

    def test_decode_samples(self):
        check=V["verify_taps"]
        buf=bytearray(b"\xff"*262144)
        self.assertEqual(check(buf),0)
        def expected(layer,h,row,lane):
            return tuple(0x3f000000+row+h*32768+layer*524288+lane*8+j for j in range(8))
        for section,layer in enumerate((5,15,25,35)):
            for step in range(63):
                for h in range(8):
                    lane=(13*step+h)&31
                    for which,row in enumerate(((503*step+131*h)%30660,N+step-1,N+step)):
                        at=section*65536+40*(24*step+3*h+which)
                        struct.pack_into("<10I",buf,at,*expected(layer,h,row,lane),row,lane)
        self.assertEqual(check(buf,expected),6048)
        with self.assertRaises(ValueError):check(buf)
        for at in (0,16,32,36,60480,65536+40,3*65536+60479,len(buf)-1):
            wrong=buf.copy()
            wrong[at]^=1
            with self.assertRaises(ValueError):check(wrong,expected)
        buf[:4]=b"\xff"*4
        with self.assertRaisesRegex(ValueError,"nonfinite"):check(buf,expected)


class Gate(unittest.TestCase):
    def test_same_build_parity_and_partial(self):
        rows=records("baseline")
        for step in range(5):
            r=V["validate"]("baseline",rows[:step])
            self.assertEqual(r["complete"],step==4)
            self.assertEqual(r["observer_pairs"],step//2)
            self.assertFalse(r["eligible"] or r["launch_allowed"])
            self.assertIsNone(r["first_hold"])
        rows[3]["ids"][-1]^=1
        rows[3]["state"]["predictions_sha256"]=A["R"]["stamp"](rows[3]["ids"])
        self.assertEqual(V["validate"]("baseline",rows)["first_hold"]["reason"],"observer drift")

    def test_changed_state_and_counts(self):
        base=records("exchange")
        for i,field,value in ((0,"observe",1),(1,"decode_samples",6047),(1,"consumed",64),
                              (2,"history_calls",63),(2,"replay_count",True),(3,"sensitive_count",3),
                              (3,"raw_words",[1]),(3,"copy_bytes",1024)):
            rows=copy.deepcopy(base[:i+1])
            rows[i]["counts"][field]=value
            self.assertEqual(V["validate"]("exchange",rows)["first_hold"]["index"],i)
        for i,phase,slot in ((0,"final",0),(1,"prefill",0),(2,"prefill",32),(3,"final",231)):
            rows=copy.deepcopy(base[:i+1])
            TEST["set_plane"](rows[i],phase,slot,"a"*64)
            self.assertEqual(V["validate"]("exchange",rows)["first_hold"]["index"],i)

    def test_no_advance_after_miss(self):
        for name in ("original","sham"):
            rows=records(name)
            partial=V["validate"](name,rows[:3])
            self.assertFalse(partial["control"]["through_stop_exact"])
            self.assertFalse(partial["candidate"]["through_stop_exact"])
            self.assertEqual(partial["first_hold"]["index"],2)
            with self.assertRaisesRegex(ValueError,"continued"):V["validate"](name,rows)
        with self.assertRaises(ValueError):V["validate"]("unregistered",[])


if __name__=="__main__":
    unittest.main()
