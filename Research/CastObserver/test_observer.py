"""Only public scored metadata and synthetic mutations. No device, model or native worker."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


with patch("subprocess.Popen",side_effect=AssertionError("disabled")):
    R=runpy.run_path(str(Path(__file__).with_name("review.py")))
    S=R["S"]
    FILES,PLAN=S["compose"]()
    RAW={Path(k).name:v.decode() for k,v in FILES.items()}
    PIN=S["pin"](PLAN)


def pages(seq):
    return sum((n+16383)//16384*16384 for n in seq)


def call(ref):
    return dict(stock=deepcopy(ref),alternate=deepcopy(ref),shadow_sha256=ref["payload_sha256"],
        first=-1,changed=0,shifted_inputs=[],layers=[[0,0,5120,45024,45024] for _ in range(40)])


def move(x,winner):
    a=x["alternate"]
    rows={z[0]:z for z in a["selected"]}
    old=a["cpu_argmax"]
    rows[old][1:],rows[winner][1:]=rows[winner][1:],rows[old][1:]
    a["cpu_argmax"]=a["witness"][4]=a["witness"][6]=winner
    a["payload_sha256"]="9"*64
    x["first"]=5*5120+258
    x["changed"]=9
    x["shifted_inputs"]=[6,40]
    x["layers"][5]=[0,3,258,810,810]
    x["layers"][6]=[31,6,0,199,101]


def synthetic(i):
    name,on=S["JOBS"][i]
    a=R["ANCHORS"][name]
    seq=R["BASE"]+(R["FORK"] if on else ())
    c=dict(native=[len(seq),sum(seq),pages(seq),483,0],backing=R["PROMPT"],mlx_peak=10<<30)
    if on:
        c.update(calls=[call(v) for v in a["records"]],fork_bytes=[pages(R["FORK"]),R["TAIL"]*2])
    k=a["active"]
    state=dict(schema=1,profile="k32",checkpoint=k["checkpoint"],pitch=33792,
               prompt_sha256=a["prompt"],predictions_sha256=PLAN["controls"][name]["predictions"],
               map_sha256=R["MAP"],descriptors=240,tensors=240,mapped_bytes=R["PROMPT"],
               callbacks=64,cursor=32767,owner_passes=2,dense_written_heads=0,cast=c,
               **{s:deepcopy(k[s]) for s in ("prefill","final","prefix_after_decode")})
    packet=dict(ids=a["ids"][:],state=state,callback_ns=list(range(1,65)),
                counts=dict(observe=0,pitch=512,consumed=63,tail_bytes=R["TAIL"],
                    tap_bytes=S["TAPS"][on],decode_samples=0,direct_calls=0,history_calls=0,
                    replay_count=0,sensitive_count=0,copy_bytes=0),
                writes=dict.fromkeys(("prefill_chunks","prefill_words","sealed_layers",
                  "prefill_mismatches","decode_heads","decode_words","decode_mismatches",
                  "source_copy_bytes","marker_bytes"),0))
    return dict(index=i,case=name,observe=on,stage=PIN,packet=packet,supervised=True,
                process_peak=11<<30,ledger_peak=R["charge"](on,c),failures=[])


class Tests(unittest.TestCase):
    def test_composition(self):
        with patch("subprocess.Popen",side_effect=AssertionError("disabled")):
            self.assertEqual(S["compose"](),(FILES,PLAN))
        self.assertEqual(len(FILES),13)
        self.assertEqual(len(PLAN["objects"]),20)
        self.assertFalse(PLAN["launch_authorized"])
        self.assertEqual(PLAN["schedule"],[S["environment"](i) for i in range(6)])
        self.assertEqual([n for n,on in S["JOBS"] if not on],["sham","original","exchange"])
        self.assertEqual(PLAN["native_steps"],[41,47])
        self.assertEqual(PLAN["predictions"],[42,48])
        self.assertEqual(set(PLAN["prompts"]),set(S["ORDERS"]))
        for filename in ("Command.swift","PromptReader.swift"):
            for value in PLAN["prompts"].values():
                self.assertIn(value,RAW[filename])
        self.assertNotIn("held_out_dictionary",RAW["Command.swift"])
        self.assertNotIn("ActiveKV.",RAW["PromptReader.swift"])
        self.assertEqual(PLAN["files"],{k:S["digest"](v) for k,v in FILES.items()})
        with self.assertRaises(ValueError):
            S["read"](S["ROOT"]/S["PASS"],"a"*64)
        with self.assertRaises(ValueError):
            S["environment"](6)

    def test_feedback_and_dual_merge(self):
        m=RAW["MetalBackend.mm"]
        shader=RAW["LongContext.hpp"]
        self.assertEqual(m.count("dispatch(argmax,"),1)
        self.assertIn("Buffer dest = path ? forks[path-1].tokens : tokens;",m)
        self.assertIn("return ((uint32_t *)results.contents)[s]",m)
        self.assertLess(m.index("toBuffer:f.cache[j]"),m.index("dispatch(append4,"))
        self.assertLess(m.index("dispatch(castVerify,"),m.index("proj(l.out,att,"))
        self.assertIn("taps.length==castBytes",m)
        self.assertIn("p->forced==-1 && p->blocks==256",m)
        self.assertIn("step==41 || step==47",m)
        self.assertNotIn("projectCache[j],PARAM(capacity)",m)
        self.assertIn("queued < i + 2",RAW["Engine.cpp"])
        self.assertIn("require(emit(context, token)",RAW["Engine.cpp"])
        self.assertIn("const float operand = keep ? raw : float(bfloat(raw));",shader)
        self.assertIn("o[i] += factor * operand",shader)
        self.assertIn("used[i]!=(keep ? v : rounded)",shader)
        self.assertIn("v!=shadow[i]",shader)
        self.assertIn("if first == -1",RAW["PromptReader.swift"])
        self.assertIn("count==u32(r+4), minimum==u32(r+8)",RAW["PromptReader.swift"])
        self.assertEqual(278528+2*(3*311296+80*(2048+20480)),S["TAPS"][1])

    def test_first_word_independent(self):
        # Exercise the same lane-to-word bijection as the private CPU rescan
        # against an independent linear scan, including the second stride.
        for seed in ([],[0],[31],[32],[4095],[4096],[5119],[4096,29,31,4635]):
            words=[x in seed for x in range(5120)]
            expected=next((i for i,d in enumerate(words) if d),5120)
            groups=[[w for lane in range(32) for w in range(g*32+lane,5120,4096)
                     if words[w]] for g in range(128)]
            self.assertEqual(min(min(v,default=5120) for v in groups),expected)
            n=sum(map(len,groups))
            self.assertEqual(n,len(seed))
            x=[[0,0,5120,10,10] for _ in range(40)]
            x[39]=[0,n,expected,10,10]
            self.assertEqual(R["merged"](x),(39*5120+expected if n else -1,n))

    def test_status_flags(self):
        v=[[0,0,5120,101,101] for _ in range(40)]
        v[7]=[0,1,0,9,9]
        for g in (0,7,8):
            for flag in (1,2,4,8,16,32,64,128):
                bad=deepcopy(v)
                bad[g][0]=flag
                if g>7 and flag<32:
                    self.assertEqual(R["merged"](bad),(7*5120,1))
                else:
                    with self.subTest(g=g,flag=flag), self.assertRaises(ValueError):
                        R["merged"](bad)
        for row in ([0,1,5120,1,1],[0,2,5119,1,1],[0,1,0,8,9],[0,0,5120,0,0],
                    [0,0,5120,1310721,1310721],[False,0,5120,1,1]):
            with self.assertRaises(ValueError):
                R["merged"]([row]+v[1:])

    def test_conditioned_outcomes(self):
        records=[synthetic(i) for i in range(6)]
        # Hypothetical target flips at the two misses, then harm on exchange.
        for i,j,t in ((3,0,17),(3,1,220),(4,1,220),(5,1,151645)):
            move(records[i]["packet"]["state"]["cast"]["calls"][j],t)
        doc=R["audit"](records,PIN)
        self.assertTrue(doc["complete"])
        self.assertFalse(any(doc[k] for k in ("official_override","performance_eligible",
                                              "release_eligible","launch_authorized")))
        x=doc["reviewed"][3:]
        self.assertEqual([v["stock_fields"] for v in x],[6,7,8])
        self.assertEqual([v["stop"] for v in x],[48,48,55])
        self.assertEqual([a["outcome"] for v in x for a in v["calls"]],
           ["conditional_target_switch","already_wrong","unchanged_merge",
            "conditional_target_switch","unchanged_merge","adverse_switch"])
        self.assertEqual(x[0]["calls"][0]["first"],dict(layer=5,head=2,channel=2))
        self.assertEqual(x[0]["calls"][0]["compared_unrounded_words"],6*1310720)

    def test_hidden_input_drift(self):
        c=synthetic(3)["packet"]["state"]["cast"]["calls"][0]
        move(c,17)
        for invalid in ([0,40],[5,40],[6],[40,40],[33,41],[40,33],[]):
            c["shifted_inputs"]=invalid
            with self.assertRaises(ValueError):
                R["compare"](c,R["ANCHORS"]["sham"],0)
        self.assertIn("if(sampled && path==0)",RAW["MetalBackend.mm"])
        self.assertIn("if layer == 40 { break }",RAW["PromptReader.swift"])

    def test_third_choice(self):
        c=synthetic(3)["packet"]["state"]["cast"]["calls"][0]
        c["layers"][0][1:3]=[1,32]
        c.update(first=32,changed=1,shifted_inputs=[40])
        a=c["alternate"]
        a["cpu_argmax"]=a["witness"][4]=a["witness"][6]=27
        a["payload_sha256"]="2"*64
        a["outside_first"]=10
        a["outside_max"]=max(x[1] for x in a["selected"])+1
        a["bands"][0]+=1
        a["bands"][-1]-=1
        for z in a["selected"]:
            z[2]+=1
        view=R["compare"](c,R["ANCHORS"]["sham"],0)
        self.assertEqual(view["outcome"],"different_wrong")
        a["outside_first"]=9
        with self.assertRaises(ValueError):
            R["compare"](c,R["ANCHORS"]["sham"],0)

    def test_cap_and_pipe(self):
        for i in (0,3):
            p=synthetic(i)["packet"]
            raw=S["canonical"](p)
            self.assertEqual(R["packet"](raw),p)
            for bad in (raw+raw,raw[:-1],raw+b" ",b'{"x":1,"x":2}\n',b"x"*65536+b"\n"):
                with self.assertRaises(ValueError):
                    R["packet"](bad)
        r=synthetic(3)["packet"]["state"]["cast"]
        for key,value in (("native",synthetic(0)["packet"]["state"]["cast"]["native"]),
                          ("mlx_peak",12<<30),("backing",2560<<20),
                          ("fork_bytes",[66<<20,47<<20]),("fork_bytes",[81<<20,48<<20])):
            with self.assertRaises(ValueError):
                R["charge"](True,{**r,key:value})

    def test_reject_changed_controls(self):
        p=synthetic(3)["packet"]
        for field,value in [(("ids",63),-1),(("ids",48),220),(("callback_ns",46),45),
            (("state","prompt_sha256"),PLAN["prompts"]["original"]),
            (("state","final","planes",239),"0"*64),(("state","prefill","planes",0),"3"*64),
            (("state","prefix_after_decode"),"b"*64),(("counts","consumed"),62),
            (("state","cast","calls",0,"stock","step"),42),
            (("state","cast","calls",0,"stock","selected",0,1),0),
            (("state","cast","calls",0,"shadow_sha256"),"a"*64),
            (("state","cast","calls",0,"alternate","witness",5),-1),
            (("state","cast","calls",0,"alternate","payload_sha256"),"b"*64),
            (("state","cast","calls",1,"layers"),[]),(("state","cast","calls",1,"first"),0)]:
            x=deepcopy(p)
            d=x
            for k in field[:-1]:
                d=d[k]
            d[field[-1]]=value
            with self.subTest(field=field), self.assertRaises(ValueError):
                R["one"](3,x)

    def test_partial_and_holds(self):
        records=[synthetic(i) for i in range(6)]
        first=records[:1]
        self.assertEqual(R["audit"](first,PIN)["pending"],[1,2,3,4,5])
        failure=dict(first[0],failures=["resource"],supervised=False,packet=None)
        self.assertEqual(R["audit"]([failure],PIN)["failed"],dict(index=0,reasons=["resource"]))
        for seq in ([failure,records[1]],[records[3]],first*2,records+[records[0]],
                    [dict(first[0],process_peak=12<<30)],[dict(first[0],ledger_peak=1)]):
            with self.assertRaises(ValueError):
                R["audit"](seq,PIN)
        with self.assertRaises(ValueError):
            R["audit"]([],"a"*64)


if __name__=="__main__":
    with patch("subprocess.Popen",side_effect=AssertionError("disabled")):
        unittest.main()
