"""No native commands, actual prompts, user data or model reads."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
with patch("subprocess.Popen",side_effect=AssertionError("native command")):
    R = runpy.run_path(str(HERE/"readback.py"))
    S,M = R["S"],R["M"]
    F = S["sources"]()
    manifest = S["manifest"]()
    _,PUBLIC = M["baseline"]()
sha,encode = S["digest"],S["canonical"]
PIN = sha(encode(manifest))


def source(name):
    value, = [x for k,x in F.items() if k.endswith("/"+name)]
    return value.decode()


def marks(w,n):
    hashes = [sha(encode([i,w,n])) for i in range(240)]
    hdr = f'oscilla-kv-v1|{S["CHECKPOINT"]}|{S["PROMPT"]}|32704|{n}|40|8|4|32|{w}\n'
    h = sha((hdr+"root\n"+"\n".join(hashes)+"\n").encode())
    return dict(active_tokens=n,active_bytes=n*(48640 if w==64 else 51200),sha256=h,planes=hashes)


def simulated():
    # Only published scored outputs. Simulated plane hashes cannot satisfy the
    # public-boundary audit. Inject an isolated, matching anchor set for unit tests.
    refs = deepcopy(PUBLIC)
    jobs = []
    for i,(p,d,on) in enumerate(R["ORDER"]):
        a = refs[p]
        ids = list(a["token_ids"])
        pre = marks(d,32704)
        final = marks(d,32767)
        a["state"].update(prefill_sha256=pre["sha256"],final_sha256=final["sha256"])
        row = M["row_bytes"](d)
        state = dict(schema=1,profile=f"{p}-{d}",checkpoint=S["CHECKPOINT"],pitch=33792,
                     prompt_sha256=S["PROMPT"],predictions_sha256=M["digest_ids"](ids),
                     map_sha256=S["mapping"](d),descriptors=240,tensors=240,mapped_bytes=33792*row,
                     callbacks=64,cursor=32767,owner_passes=2,tail_heads=20160,native_write_words=2580480*int(on),
                     prefill=pre,final=final,prefix_after_decode=pre["sha256"])
        counts = dict(observe=int(on),pitch=512,consumed=63,tail_bytes=512*row,
                      tap_bytes=1359872 if on else 1048576, decode_samples=60160 if on else 0)
        layer = dict(p=p,d=d,appends=680,first=39,earlier=585,singleton=40,earlier_heads=76527360,
                     singleton_heads=10464960,samples=[18720,1280] if on else [0,0],
                     writes=1339555840 if on else 0,tape_peak=33792*(576 if p==64 else 640),
                     p_planes=list(pre["planes"]),source=sha(encode([d,1])),
                     singleton_output=sha(encode([d,2])),mlx_peak=10<<30)
        if on:
            bits = {key:0x3f00 for key in R["ALLOWED"]}
            b = a["decision"]
            bits.update({b[k]["id"]:b[k]["bf16"] for k in ("birch","cedar")})
            selected = [[t,x,sum(v>x for v in bits.values()),list(bits.values()).count(x)]
                        for t,x in bits.items()]
            state["observer"] = dict(index=43,step=42,ring=0,finite=151936,cpu_argmax=ids[43],
                witness=[32746,32747,2**32-1,1,ids[43],ids[42],ids[43]],selected=selected,
                outside_max=0x3e00,outside_first=0,bands=[0]*6+[151936-13],
                payload_sha256=b["payload_sha256"])
        body = dict(ids=ids,callback_ns=list(range(1,65)),counts=counts,state=state,layer=layer)
        jobs.append(dict(index=i,stage=PIN,p=p,d=d,observe=on,packet=R["packet"](encode(body)),
                         supervised=True,process_peak=11<<30,ledger_peak=M["budget"](p)["required"],failures=[]))
    return jobs,refs


class Composition(unittest.TestCase):
    def test_output_and_pins(self):
        self.assertEqual(13,len(F))
        self.assertEqual({k:sha(v) for k,v in F.items()},manifest["output"])
        self.assertEqual("fc5bbdeb33a8731672f81e5d728831e996500f086fa5bbb6dc5cd5fe622b9741",PIN)
        self.assertEqual(len([k for k in manifest["commands"][-1] if k.startswith("work/objects/")]),20)
        self.assertFalse(manifest["cross_authorized"])
        self.assertFalse(manifest["performance_eligible"])
        self.assertEqual(set(manifest["controls"]),{"32","64"})
        self.assertEqual(len(manifest["reports"]),8)

    def test_source_pinning(self):
        with patch.dict(S["INPUTS"],{S["TAIL"]:"a"*64}):
            with self.assertRaises(ValueError):
                S["sources"]()

    def test_scope(self):
        q = source("Command.swift")
        self.assertIn('["64-64", "32-32"].contains(mode)',q)
        self.assertIn("limit: 64, fixed: true, independent: false",q)
        self.assertIn("OS_VALUE_OBSERVE",q)
        self.assertIn("OS_VALUE_CHECKPOINT",q)
        self.assertIn("line.count <= 65536",q)
        self.assertIn("supervisor checks both",q)
        for v in ("32-64","64-32","k32-vbf4","held_out_dictionary","exchange","sham","baseline"):
            self.assertNotIn('"'+v+'"',q)
        self.assertIn(S["PROMPT"],q)
        for piece in F.values():
            self.assertNotIn(b"@PROJECT@",piece)
            self.assertNotIn(b"OS_RESEARCH_VALUE",piece)
            self.assertNotIn(b"OS_TAIL_OBSERVE",piece)

    def test_same_operator(self):
        r = source("PromptReader.swift")
        for v in ("private let norm: RMSNorm","layout.promptWidth == layout.decoderWidth",
                  "for j in 0..<17", "one ? 32703", "if index == 39 && !one",
                  "mask:one ? .none : .causal", "let logits = head(norm(hidden[16]))",
                  "cache.update(keys:k,values:v)", "return ChunkKVCache(q,narrowValues ? 32 : 64)",
                  "cache.innerState().suffix(3)", "if step == 0 && which == 1",
                  "prefix == before, padding(after) == unused", "observed = TokenSink",
                  "ChoiceMargin.read", "words[5] == Int(ids[42])"):
            self.assertIn(v,r)
        for stale in ("DenseValueLayer","model.nextTokenLogits(","model.prepare(\n","@BLOCKS@","ActiveKV."):
            self.assertNotIn(stale,r)

    def test_native_cursor(self):
        m = source("MetalBackend.mm")
        k = source("LongContext.hpp")
        e = source("Engine.cpp")
        self.assertIn("p->privatePosition==step",m)
        self.assertIn("size(c.kv_heads*4,2) : size(c.kv_heads*2,3)",m)
        self.assertIn("position == 32704 + step && p->forced == -1",m)
        self.assertIn("observe && step == 42",m)
        anchors = ["dispatch(narrow ? append32","dispatch(verifyWrite","dispatch(observe ?",
                   "dispatch(argmax","[cb blitCommandEncoder]","[cb commit]"]
        self.assertEqual(sorted(m.index(k) for k in anchors),[m.index(k) for k in anchors])
        self.assertIn("queued==63 && m->prefix.size()==32767",e)
        self.assertIn("split->observe ? 311296 : 0",e)
        self.assertEqual(k.count("float4 val = osc_unpack_narrow(source ? pvc"),2)
        self.assertEqual(k.count("float4 val = osc_unpack4(source ? pvc"),2)
        self.assertEqual(k.count("step != 0u"),2)
        self.assertIn("result[6048u + step] = seal",k)
        self.assertNotIn("osc_exact_value",k)

    def test_tap_offsets(self):
        for layer in range(40):
            base = layer*24576
            reads = {base+16*((t*8+h)*3+r) for t in range(63) for h in range(8)
                     for r in range(3) if r!=1 or t>0}
            self.assertEqual(len(reads),1504)
            self.assertEqual(min(reads),base)
            self.assertEqual(max(reads)+16,base+6048*4)
            self.assertLess(base+(6048+63)*4,base+24576)
        self.assertLess(24576*40,1<<20)
        self.assertLess(151936*2+28,311296)


class Replay(unittest.TestCase):
    def setUp(self):
        self.jobs,self.refs = simulated()

    def audit(self,rows):
        return R["_audit"](rows,PIN,self.refs)

    def test_both_diagnostic_only(self):
        report = self.audit(self.jobs)
        self.assertTrue(report["reproduced_diagonals"])
        self.assertFalse(report["cross_authorized"])
        self.assertEqual([r["missed"] for r in report["reviewed"]],[["Elm"]]*2+[["Birch"]]*2)
        self.assertEqual([r["stop_index"] for r in report["reviewed"]],[48,48,55,55])
        self.assertFalse(any(r["official_exact"] for r in report["reviewed"]))
        for i in range(4):
            self.assertFalse(self.audit(self.jobs[:i])["reproduced_diagonals"])

    def test_fake_fails_public(self):
        with self.assertRaises(ValueError):
            R["audit"](self.jobs,PIN)
        with self.assertRaises(ValueError):
            R["audit"]([],"b"*64)

    def test_receipt(self):
        for raw in (b'{}',b'{}\n{}\n',b'{"i":0,"i":0}\n',b'[]\n',b'{"x":NaN}\n',
                    b' '*65536+b'{}\n'):
            with self.assertRaises(ValueError):
                R["packet"](raw)

    def test_spent(self):
        for i in range(4):
            failed = dict(self.jobs[i],supervised=False,failures=["interrupted"],packet=None,
                          ledger_peak=None,process_peak=None)
            prefix = self.jobs[:i]+[failed]
            self.assertEqual(self.audit(prefix)["failed"]["index"],i)
            self.assertEqual(self.audit(prefix)["pending"],list(range(i+1,4)))
            with self.assertRaises(ValueError):
                self.audit(prefix + self.jobs[i:])

    def test_mutations(self):
        for path,bad in [
            (("stage",),"0"*64),(("observe",),1),(("d",),32),(("process_peak",),12<<30),
            (("ledger_peak",),1),(("ledger_peak",),M["CAP"]+1),(("supervised",),False),
            (("packet","ids",63),-1),(("packet","ids",48),220),(("packet","callback_ns",42),1),
            (("packet","counts","decode_samples"),60480),(("packet","layer","p"),32),
            (("packet","layer","appends"),640),(("packet","layer","singleton"),39),
            (("packet","layer","writes"),0),(("packet","layer","source"),"d"*64),
            (("packet","layer","p_planes",239),"b"*64),(("packet","layer","samples",1),0),
            (("packet","state","observer","witness",5),987),
            (("packet","state","observer","payload_sha256"),"e"*64),
            (("packet","state","observer","selected",4,3),2),
            (("packet","state","observer","bands",0),1),
            (("packet","state","prefix_after_decode"),"e"*64),
            (("packet","state","prefill","planes",2),"d"*64),
            (("packet","state","final","active_tokens"),32768),
            (("packet","state","final","planes"),[]),
            (("packet","state","native_write_words"),0),
            (("packet","state","prompt_sha256"),"b"*64),
        ]:
            with self.subTest(path=path):
                rows = deepcopy(self.jobs[:2])
                q = rows[1]
                for key in path[:-1]:
                    q = q[key]
                q[path[-1]] = bad
                with self.assertRaises(ValueError):
                    self.audit(rows)

    def test_order(self):
        for seq in ([1],[2,3],[0,0],[0,1,3],[0,1,2,3,0]):
            with self.assertRaises(ValueError):
                self.audit([self.jobs[i] for i in seq])


if __name__=="__main__":
    unittest.main()
