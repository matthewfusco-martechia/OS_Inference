"""Read-only generator checks, synthetic BF16 storage and public control hashes."""
import copy
from pathlib import Path
import runpy
import struct
import unittest

HERE=Path(__file__).resolve().parent
V=runpy.run_path(str(HERE/"verify.py"))
P,S=V["P"],V["S"]
X=P["MIXED"]
T=V["pinned"](HERE.parent/"MixedTailOwnership/test_tail.py",
              "38aef573fc98b0f61bf68e4fb9ee1fa5b10f870c70f558f7cc1e22b50e02a093")
ONE=b"\x80\x3f"


def packet(name):
    data=T["records"](name)
    for row,arm in zip(data,V["ORDER"]):
        row["writes"]=V["required"](*arm)
    return data


def expected(layer,head,t,lane):
    return (0x3f800000,)*8


def taps(on=True,markers=True,want=expected):
    b=bytearray(b"\xff"*(4*65536))
    if on:
        for layer in (5,15,25,35):
            base=(layer//10)*65536
            for j in range(504):
                step,h=divmod(j,8)
                lane=(step*13+h)&31
                for i,t in enumerate(((step*503+h*131)%30660,32703+step,32704+step)):
                    struct.pack_into("<10I",b,base+120*j+40*i,*want(layer,h,t,lane),t,lane)
                if markers:
                    struct.pack_into("<II",b,base+60480+8*j,128,0)
            if markers:
                for j,n in enumerate([2044]*15+[2043,1]):
                    struct.pack_into("<II",b,base+64512+8*j,1024*n,0)
    return b


class Composition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files=S["sources"]()

    def test_derivation(self):
        original=S["parent"]()
        self.assertEqual(V["audit_sources"](self.files),V["RECEIPT"])
        self.assertEqual({k for k in original if original[k]!=self.files[k]},
                         {S[n] for n in ("KERNEL","BACKEND","SESSION","READER")})
        self.assertEqual(set(self.files)-set(original),{S["CORE"]+name for name in S["SUPPORT"]})
        self.assertEqual(self.files[S["KERNEL"]].replace(S["PROBE"].encode(),b""),original[S["KERNEL"]])
        wrong={**self.files,S["BACKEND"]:original[S["BACKEND"]]}
        with self.assertRaises(ValueError):V["audit_sources"](wrong)
        with self.assertRaises(ValueError):S["once"]("xx","x","")

    def test_actual_store_and_use_order(self):
        m=self.files[S["BACKEND"]].decode()
        a=m.index("dispatch(exactAppend")
        insert=m.index(S["CALL"])
        self.assertLess(a,insert)
        self.assertEqual(m.index("dispatch(watch ? watchDense"),insert+len(S["CALL"])+16)
        self.assertIn("valueRow,cache[j+3]",S["CALL"])
        self.assertIn("PARAM(position)",S["CALL"])
        self.assertIn("watch = observe && i%10==5",m)
        self.assertEqual(m.count("dispatch(checkDenseWrite"),1)
        self.assertIn("device const ushort *projected",S["PROBE"])
        self.assertIn("device const ushort *stored",S["PROBE"])
        self.assertIn("15120u + 2u*(step*8u + group.x)",S["PROBE"])
        self.assertIn("uint(inputWord != storedWord)",S["PROBE"])
        r=self.files[S["READER"]].decode()
        self.assertLess(r.index("proof.seal(layer.innerState()[3])"),r.index("try audit.runSplit"))
        self.assertLess(r.index("tail.prepareWrites("),r.index("try native(tail)"))
        self.assertLess(r.index("try native(tail)"),r.index("try tail.checkedWrites("))
        self.assertIn("guard finalHash.finalize() == sourceHash.finalize()",r)
        self.assertIn("if let proof = writeProof",r)
        self.assertIn("sourceHash.update(data: before.data)\n        store()",r)
        self.assertNotIn("UnsafeMutableRawPointer(mutating:",r[r.index("final class PromptReader {"):])

    def test_all_native_words_and_slack(self):
        # Different index expressions in producer and observer. Compare both
        # with the intended dense physical suffix for every work item.
        append={(g//2,(64*g+2*lane)%128+i):64*g+2*lane+i
                for g in range(16) for lane in range(32) for i in (0,1)}
        self.assertEqual(len(append),1024)
        pairs=set()
        for step in range(63):
            for h in range(8):
                for lane in range(32):
                    for c in (0,32,64,96):
                        src=h*128+lane+c
                        self.assertEqual(src,append[h,lane+c])
                        dest=(h*512+step)*128+lane+c
                        self.assertLess(dest,8*512*128)
                        pairs.add(dest)
        self.assertEqual(len(pairs)*4,258048)
        self.assertEqual((V["START"],V["HOST"],V["END"]),(60480,64512,64648))
        self.assertEqual(65536-V["END"],888)

    def test_charges(self):
        for a in V["ORDER"][:-1]:
            self.assertEqual(V["budget"](*a)["extra"],0)
        b=V["budget"](X,1)
        self.assertEqual([b["parent"],b["extra"],b["required"],b["remaining"]],
                         [2468962304,4210688,2473172992,211181568])
        self.assertEqual(V["required"](X,1)["prefill_words"],sum(V["CHUNKS"])*8*128*4)


class DataProof(unittest.TestCase):
    def test_original_and_final_sequence(self):
        heads=[struct.pack("<H",0x3f80+i)*128 for i in range(8)]
        original=b"".join(heads)
        self.assertEqual(V["check_snapshot"](original,heads),1024)
        with self.assertRaises(ValueError):V["check_snapshot"](original,heads[::-1])
        seq=[heads,heads[::-1]]
        chunks=[b"".join(x) for x in seq]
        self.assertEqual(V["check_seal"](chunks,seq),2)
        # A later write overwrites one previously completed slice.
        seq[0][1]=heads[0]
        with self.assertRaisesRegex(ValueError,"previous chunk"):V["check_seal"](chunks,seq)
        self.assertEqual(V["compare_words"](b"\x00\x00",b"\x00\x80"),(1,1))
        self.assertEqual(V["compare_words"](b"\xff\xff",b"\xff\xff"),(0,0))

    def test_self_consistent_wrong_write(self):
        # The old read proof matches its destination, even after drift from V.
        projected=ONE*1024
        suffix=bytearray(b"\xff"*(512*2048))
        for h in range(8):
            off=h*512*256
            suffix[off:off+256]=ONE*128
        self.assertEqual(V["decoded_heads"](projected,suffix,32704),[(128,0)]*8)
        suffix[0]^=1
        def wrong_bits(layer,h,t,lane):
            if (layer,h,t,lane)==(5,0,32704,0):
                packed=[b"\x11"*64,ONE*4,bytes(8),suffix[:256]]
                return P["lane_bits"](packed,0)
            return expected(layer,h,t,lane)
        self.assertEqual(P["verify_taps"](taps(markers=False,want=wrong_bits),wrong_bits),6048)
        observed=V["decoded_heads"](projected,suffix,32704)
        self.assertEqual(observed[0],(128,1))
        b=taps(want=wrong_bits)
        struct.pack_into("<II",b,60480,*observed[0])
        with self.assertRaisesRegex(ValueError,"decode incomplete"):
            V["read_markers"](X,1,b,wrong_bits)
        with self.assertRaisesRegex(ValueError,"BF16 store"):
            V["check_snapshot"](projected,[suffix[:256]]+[ONE*128]*7)

    def test_boundary_and_poison(self):
        src=ONE*1024
        suffix=bytearray(b"\xff"*(512*2048))
        for h in range(8):
            off=(h*512+62)*256
            suffix[off:off+256]=ONE*128
        self.assertEqual(V["decoded_heads"](src,suffix,32766),[(128,0)]*8)
        self.assertEqual(V["decoded_heads"](src,suffix,32765),[(0,128)]*8)
        for t in (32703,32767):
            with self.assertRaises(ValueError):V["decoded_heads"](src,suffix,t)

    def test_every_marker_and_guard(self):
        blob=taps()
        self.assertEqual(V["read_markers"](X,1,blob,expected),V["required"](X,1))
        for offset in (0,60480,60484,64511,64512,64516,64647,64648,65535,
                       65536+60484,2*65536+64512,3*65536+64508):
            bad=blob.copy()
            bad[offset]^=1
            with self.assertRaises(ValueError):V["read_markers"](X,1,bad,expected)
        with self.assertRaises(ValueError):V["read_markers"]("k32",1,blob,expected)
        with self.assertRaises(ValueError):V["read_markers"](X,0,blob)
        with self.assertRaises(ValueError):V["read_markers"](X,1,taps(markers=False),expected)
        V["read_markers"]("k32",1,taps(markers=False),expected)
        V["read_markers"](X,0,taps(on=False))


class Receipt(unittest.TestCase):
    def test_every_count(self):
        group=packet("baseline")
        for key in group[3]["writes"]:
            with self.subTest(key=key):
                rows=copy.deepcopy(group)
                rows[3]["writes"][key]+=1
                hold=V["validate"]("baseline",rows)
                self.assertEqual(hold["first_hold"],dict(index=3,reason="invalid write evidence"))
                self.assertFalse(hold["write_verified"])
        for i in range(3):
            rows=copy.deepcopy(group[:i+1])
            rows[i]["writes"]["sealed_layers"]=False
            self.assertEqual(V["validate"]("baseline",rows)["first_hold"]["index"],i)

    def test_partial_and_untrusted(self):
        group=packet("exchange")
        for k in range(5):
            r=V["validate"]("exchange",group[:k])
            self.assertEqual(r["write_verified"],k==4)
            self.assertFalse(r["launch_allowed"] or r["eligible"])
        group[3]["writes"]["raw_words"]=[]
        self.assertFalse(V["validate"]("exchange",group)["complete"])
        del group[1]["writes"]
        with self.assertRaises(ValueError):V["validate"]("exchange",group)

    def test_parent_state_and_answer_vetoes(self):
        rows=packet("baseline")
        rows[-1]["counts"]["decode_samples"]-=1
        self.assertFalse(V["validate"]("baseline",rows)["write_verified"])
        rows=packet("baseline")
        T["TEST"]["set_plane"](rows[3],"final",100,"a"*64)
        self.assertEqual(V["validate"]("baseline",rows)["first_hold"]["reason"],"observer drift")
        rows=packet("original")
        self.assertEqual(V["validate"]("original",rows[:3])["first_hold"]["reason"],
                         "answer loss or incomplete recovery")
        with self.assertRaises(ValueError):V["validate"]("original",rows)


if __name__=="__main__":
    unittest.main()
