"""Public controls and synthetic mutations. No model, executable or private files."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
A = runpy.run_path(str(HERE/"check.py"))
B = runpy.run_path(str(HERE/"bind.py"))
X = A["MIXED"]
N,F,P = A["N"],A["FINAL"],A["PITCH"]
BASE = A["anchors"]()


def fake(name,profile="k32"):
    """Synthetic envelope only. Use public K32 planes or fabricated test hashes."""
    ref = BASE[name]
    q = ref["score"]["prompt"]
    count = 240 if profile=="k32" else 232
    def phase(stage,n):
        h = list(ref["kv"][stage]["planes"])
        if profile==X:
            start = 33 if n==N else 0
            h = h[:start]+[sha256(f"synthetic {name} {stage} {i}".encode()).hexdigest()
                           for i in range(start,count)]
        return A["mark"](profile,q,n,h)
    pre,end = phase("prefill",N),phase("final",F)
    state = dict(schema=1,profile=profile,checkpoint=A["CHECKPOINT"],prompt_sha256=q,
                 predictions_sha256=ref["score"]["ids"],pitch=P,cursor=F,callbacks=64,
                 map_sha256=A["layout_hash"](profile),descriptors=240,tensors=count,
                 owner_passes=2,dense_written_heads=2016 if profile==X else 0,
                 mapped_bytes=P*(54528 if profile==X else 48640),
                 prefill=pre,prefix_after_decode=pre["sha256"],final=end)
    return dict(ids=list(ref["ids"]),state=state)


def set_plane(record,phase,i,value):
    s = record["state"]
    h = s[phase]["planes"]
    h[i] = value
    s[phase] = A["mark"](s["profile"],s["prompt_sha256"],N if phase=="prefill" else F,h)
    if phase=="prefill":
        s["prefix_after_decode"] = s[phase]["sha256"]


def owners(profile):
    pointers,geometry = [],[]
    pos = 0x200000
    for d,t,layer,role,width,dtype in A["mapping"](profile):
        n = 8*P*width
        pointers.append((pos if n else 0,n))
        if width:
            cols = width//(4 if dtype=="u32" else 2)
            geometry.append([object(),pos,n,dtype,[1,8,P,cols],[P*cols,cols,1]])
            pos += n
    return pointers,geometry


class Storage(unittest.TestCase):
    def test_empty_slots_and_alignment(self):
        for profile,count in (("k32",240),(X,232)):
            entries = A["mapping"](profile)
            self.assertEqual([t for d,t,*_ in entries if t>=0],list(range(count)))
            ptr,geo=owners(profile)
            self.assertEqual(A["owner_check"](profile,ptr,geo,geo),P*A["ROW_BYTES"][profile])
        self.assertEqual([x[0] for x in entries if x[1]<0],[34,35,94,95,154,155,214,215])
        self.assertEqual(entries[33],(33,33,5,"VD",256,"bf16"))
        self.assertEqual(entries[36],(36,34,6,"KC",64,"u32"))
        self.assertEqual(entries[-1],(239,231,39,"VB",4,"bf16"))

    def test_moved_or_replaced_owners(self):
        ptr,geo=owners(X)
        for i,col,val in [(33,0,object()),(34,0,geo[0][0]),(33,1,geo[33][1]+16384),
                          (33,2,geo[33][2]-16384),(33,3,"u32"),(33,4,[1,8,P,16]),(33,5,[128,128,1])]:
            after = [x.copy() for x in geo]
            after[i][col] = val
            with self.assertRaises(ValueError):
                A["owner_check"](X,ptr,geo,after)
        for i,value in ((34,ptr[0]),(33,(ptr[32][0],ptr[33][1])),(35,(1,0)),(36,(3,ptr[36][1]))):
            alt = ptr.copy()
            alt[i] = value
            with self.assertRaises(ValueError):
                A["owner_check"](X,alt,geo,geo)

    def test_bf16_bits_and_unwritten_head_row(self):
        before = bytes(63*256)
        after = bytearray((b"\x80\x3f"+bytes(254))*63)
        good = A["dense_tail"](before,after)
        after[3] = 0x80  # -0 in place of +0 is a real bit difference.
        self.assertNotEqual(A["dense_tail"](before,after),good)
        for word in (0x7fc0,0xff80,0x7f80,0x8000,0):
            bad=after.copy()
            bad[-256:] = word.to_bytes(2,"little")*128
            with self.assertRaises(ValueError):
                A["dense_tail"](before,bad)
        with self.assertRaises(ValueError):
            A["dense_tail"](after,after)

    def test_pitch_boundaries_and_role_tags(self):
        h = BASE["baseline"]["score"]["prompt"]
        entry=A["mapping"](X)[4]
        buf=bytearray(P*8*4)
        raw=lambda n:A["plane_hash"](X,h,n,entry,buf)
        a,b=raw(N),raw(F)
        self.assertEqual(a,A["plane_hash"]("k32",h,N,entry,buf))
        for head in range(8):
            buf[4*(P*head+F)]=11
        self.assertEqual((a,b),(raw(N),raw(F)))
        buf[4*(P*7+F)-1]=42
        self.assertEqual(raw(N),a)
        self.assertNotEqual(raw(F),b)
        buf[4*(P*7+N)-1]=17
        self.assertNotEqual(raw(N),a)
        self.assertNotEqual(raw(N),A["plane_hash"](X,h,N,A["mapping"](X)[5],buf))
        with self.assertRaises(ValueError):
            A["plane_hash"](X,h,N,A["mapping"](X)[34],buf)
        for i in range(34):
            tag=lambda profile:A["prefix"](profile,h,N,A["mapping"](profile)[i])
            self.assertEqual(tag(X)==tag("k32"),i<33)


class State(unittest.TestCase):
    def test_all_archived_pairs_and_unchanged_misses(self):
        self.assertEqual(tuple(BASE),("baseline","held_out_dictionary","original","sham","exchange"))
        for name in BASE:
            control = fake(name)
            for phase in ("prefill","final"):
                self.assertEqual(control["state"][phase],BASE[name]["kv"][phase])
            r = A["validate"](name,control,fake(name,X))
            self.assertFalse(r["launch_allowed"] or r["release_qualified"])
            self.assertEqual(r["control"],r["candidate"])
            self.assertEqual(r["control"]["through_stop_exact"],name not in ("original","sham"))

    def test_control_64_ids_and_full_planes(self):
        name = "original"
        for phase,i in (("prefill",220),("final",239)):
            drift=fake(name)
            set_plane(drift,phase,i,"1"*64)
            with self.assertRaises(ValueError):
                A["validate"](name,drift)
        altered=fake(name)
        altered["ids"][-1]+=1
        altered["state"]["predictions_sha256"]=A["R"]["stamp"](altered["ids"])
        with self.assertRaises(ValueError):
            A["validate"](name,altered,fake(name,X))

    def test_reframed_or_borrowed_planes(self):
        name="sham"
        for phase,i,val in (("prefill",32,"1"*64),("prefill",33,BASE[name]["kv"]["prefill"]["planes"][33]),
                            ("final",231,BASE[name]["kv"]["final"]["planes"][239])):
            changed=fake(name,X)
            set_plane(changed,phase,i,val)
            with self.assertRaises(ValueError):
                A["validate"](name,fake(name),changed)
        with self.assertRaises(ValueError):
            A["validate"](name,fake(name),fake("original",X))

    def test_broken_receipts(self):
        name="baseline"
        for k,v in (("map_sha256","d"*64),("callbacks",63),("cursor",F-1),("owner_passes",1),
                    ("cursor",F+1),("tensors",240),("descriptors",232),("dense_written_heads",2015),
                    ("schema",True),("prefix_after_decode","e"*64),("mapped_bytes",48640*P),
                    ("profile","k32"),("unexpected",1)):
            bad=fake(name,X)
            bad["state"][k]=v
            with self.assertRaises(ValueError):
                A["validate"](name,fake(name),bad)
        with self.assertRaises(ValueError):
            A["validate"]("unknown",{})
        with self.assertRaises(ValueError):
            A["validate"](name,{},fake(name,X))

    def test_forced_tail_and_visible_changes(self):
        name="exchange"
        x=fake(name,X)
        for i,ok in ((63,True),(0,False)):
            edited=deepcopy(x)
            edited["ids"][i]+=1
            edited["state"]["predictions_sha256"]=A["R"]["stamp"](edited["ids"])
            result=A["validate"](name,fake(name),edited)["candidate"]
            self.assertEqual(result["through_stop_exact"],ok)
            self.assertEqual(result["first_changed_id"],i)


class Source(unittest.TestCase):
    def test_manifest_and_reader(self):
        f=B["sources"]()
        s=f[B["KIT"]+"PromptReader.swift"].decode()
        for marker in ("@MIXED@","@CONTROL@","@PROMPTS@"):
            self.assertNotIn(marker,s)
        self.assertIn("osc_generate(native, prompt, prompt.count, mapped, mapped.count",s)
        self.assertIn("osc_reusable(native, stream, stream.count)",s)
        self.assertIn("return try views[t].withUnsafeBytes",s)
        self.assertIn("pair.0 === pair.1",s)
        self.assertIn("gpu.finish();\n        require(queued==63 && m->prefix.size()==32767",
                      f[B["BASE"]+"Engine.cpp"].decode())
        self.assertIn("guard fixed, !independent",f[B["SESSION"]].decode())
        receipt=B["receipt"]()
        self.assertFalse(receipt["compiled"] or receipt["launch_allowed"])
        raw=(json.dumps(receipt,sort_keys=True,indent=2)+"\n").encode()
        self.assertEqual(sha256(raw).hexdigest(),"51dfc55a4de272ed5c0c281c28d04346d5cc449b927a377f201e91c0a5941e1b")


if __name__=="__main__":
    unittest.main()
