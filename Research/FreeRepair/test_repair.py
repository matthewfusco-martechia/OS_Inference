"""Source-only composition, arithmetic and synthetic receipt tests."""
from copy import deepcopy
from pathlib import Path
import runpy
import struct
import sys
import unittest

if __name__=="__main__":
    def source_only(event,args):
        if event.startswith(("subprocess.","socket.")):
            raise AssertionError("unexpected external action")
        if event=="open" and str(args[0]).endswith((".json",".jsonl",".safetensors",".bin",".npz")):
            raise AssertionError("no data files")
    sys.addaudithook(source_only)

X=runpy.run_path(str(Path(__file__).with_name("verify.py")))
T,F,B,R,V,P,S=(X[k] for k in ("T","F","B","R","V","P","S"))
pin=S["pin"]
sizes=[4<<30]*2
stage=pin("synthetic only")


def rankings(ids):
    choices=sorted(set(P["ALLOWED"])|{ids[43]})
    votes=[[k,0x3f80,0,1] if k==ids[43] else [k,0,1,151935] for k in choices]
    return dict(index=43,step=42,ring=0,witness=[32746,32747,4294967295,1,ids[43],ids[42],ids[43]],
                cpu_argmax=ids[43],finite=151936,selected=votes,bands=[0,0,0,151936-len(choices),0],
                outside_max=0,outside_first=0,payload_sha256=pin(ids))


def stream(name,role):
    target=[str(810000+j) for j in range(4 if name=="baseline" else 8)]
    visible=list(target)
    if role in ("reference","shadow"):
        if name=="original":
            visible.pop()
        elif name=="sham":
            visible[-2]="505050"
            visible.pop()
    ids=[220 if c==" " else 15+int(c) for c in " ".join(visible)]+[151645]
    return target,ids+[713]*(64-len(ids))


def mark(pr,n,tag):
    return V["mark"]("k32",pr,32704,n,[pin((pr,n,tag,j)) for j in range(240)])


def trace(i,ids=None):
    name,role=T["SCHEDULE"][i]
    pr=S["PROMPTS"][name]
    on=int(role in ("shadow","observed"))
    applied=role in ("change","observed")
    built=role!="reference"
    side=pin((pr,"side")) if built else ""
    changed=[int(built)*4096*(j+1) for j in range(40)]
    proof=dict(schema=1,profile=T["PROFILE"],role=role,bytes=int(built)*X["PHYSICAL"],
               before=side,after=side,spans=680,confirmed=680*on,changed=changed,
               visited=X["GROUPS"]*63*int(applied),applied=sum(changed)*63*int(applied),
               sampled=int(applied)*on)
    gold,normal=stream(name,role)
    if ids is None:
        ids=normal
    pre=mark(pr,32704,"prompt")
    final=mark(pr,32767,F["stamp"](ids[:-1]+[0]))
    state=dict(schema=1,profile="64-64",checkpoint=P["CKPT"],pitch=33792,
               prompt_sha256=pr,predictions_sha256=F["stamp"](ids),map_sha256=S["D"]["mapping"](64),
               descriptors=240,tensors=240,mapped_bytes=33792*48640,callbacks=64,cursor=32767,
               owner_passes=2,tail_heads=20160,native_write_words=40*63*1024*on,prefill=pre,
               prefix_after_decode=pre["sha256"],final=final)
    if on:
        state["observer"]=rankings(ids)
    cnt=dict(observe=on,pitch=512,consumed=63,tail_bytes=512*48640,tap_bytes=(1<<20)+on*311296,
             decode_samples=40*8*(63*3-1)*on)
    w,h,held,tape,pitch=sum(sizes),B["HIDDEN"],B["HELD"],8*33792*72,33792*48640
    win=[[0,w,w],[w,w+h,w+h],[w+h,w+h+pitch,w+h+pitch+tape],[w+h+pitch,w+pitch,w+pitch]]
    native=[25,sum(B["SIZES"]),11567104,483+int(built),0]
    backing=dict(schema=1,weights=w,pool_limit=0,pool_end=0,held_min=held,held_checks=680,plane_checks=40,
                 layer_bytes=pitch//40+tape,prompt_bytes=pitch,windows=win,peak=w+h+pitch+tape,native=native)
    layer=dict(p=64,d=64,appends=680,first=39,earlier=585,singleton=40,
               earlier_heads=76527360,singleton_heads=10464960,samples=[585*32*on,40*32*on],
               writes=40*32704*1024*on,tape_peak=tape,p_planes=deepcopy(pre["planes"]),source=pin((pr,"source")),
               singleton_output=pin((pr,"singleton")),mlx_peak=backing["peak"],backing=backing,repair=proof)
    pkt=dict(ids=ids,state=state,counts=cnt,layer=layer,callback_ns=list(range(1,65)))
    g=F["grade"](ids,gold)
    primary=dict(exact=g["exact"],positions=sum(g["position"]),visible=g["visible"],stop=g["stop"],
                 assisted=False,foreign=False)
    return dict(index=i,stage=stage,name=name,role=role,prompt=pr,packet=pkt,primary=primary,
                process_peak=11<<30,elapsed_ns=350,ledger_peak=X["charge"](pkt,role,sizes)["ledger_peak"])


def controls():
    result={}
    for i,k in enumerate(F["ALL"]):
        target,ids=stream(k,"reference")
        pr=S["PROMPTS"].get(k,pin(i))
        old=None
        if k in S["PROMPTS"]:
            old=X["signals"](trace(4*i)["packet"],pr,"reference",350)[0]
        result[k]=dict(target=target,ids=ids,grade=F["grade"](ids,target),prompt=pr,kv=old)
    return result


class Composition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old=S["parent"]()
        cls.files,cls.info=T["compose"]()

    def test_inventory(self):
        self.assertEqual(pin({k:S["sha"](v) for k,v in self.old.items()}),T["OLD_FILES"])
        self.assertEqual(pin(self.info),pin(T["compose"]()[1]))
        self.assertEqual(len(self.files),13)
        self.assertEqual(sum(self.old[k]!=v for k,v in self.files.items()),7)
        self.assertEqual(len(self.info["objects"]),20)
        self.assertEqual(self.info["release"],"f3ca968e2cc2ba4a29bf74b7bbef517c19f3d0f2971be7edc0f065ab4840eaf6")
        self.assertFalse(self.info["launch_allowed"])
        self.assertEqual(self.info["side_bytes"],sum(8*33792*8 for _ in range(40)))
        self.assertEqual(P["CKPT"],self.info["checkpoint"])

    def test_safety_on_source_change(self):
        with self.assertRaises(ValueError):
            S["bind"](T["compose"],OLD_FILES=pin("changed"))()
        with self.assertRaises(ValueError):
            T["reader"](self.old[S["PACKED"]].decode().replace("innerState","inner_STATE")
                        .replace("let ok = withExtendedLifetime","let ok = Try"))
        with self.assertRaises(ValueError):
            T["N"]["metal"]("kernel void osc_cache_attention4_gqa5(\n) {\n}")
        for i in (-1,True,20):
            with self.assertRaises(ValueError):
                T["environment"](i)

    def test_explicit_roles(self):
        for i,(key,role) in enumerate(T["SCHEDULE"]):
            self.assertEqual((key,role),(F["FIRST"][i//4],F["ROLES"][i%4]))
            env=self.info["conditions"][i]
            self.assertEqual([env[k] for k in ("OS_VALUE_PHASE","OS_VALUE_CASE","OS_FREE_REPAIR",
                              "OS_VALUE_OBSERVE")],["64-64",key,role,str(i%2)])
        host=self.files[S["COMMAND"]].decode()
        for k,v in S["PROMPTS"].items():
            self.assertIn(f'"{k}": "{v}"',host)
        self.assertIn('args.count == 7',host)
        self.assertIn('mode == "64-64"',host)
        self.assertNotIn('32-32',host)
        self.assertIn("result.ids.count == 64",host)

    def test_untouched_stock_and_unique_injection(self):
        k=S["CORE"]+"Metal/LongContext.hpp"
        old,new=self.old[k].decode(),self.files[k].decode()
        n=T["N"]
        injection=(X["HERE"]/"Inject.metal.in").read_text().rstrip()
        self.assertTrue(new.startswith(old.split(')metal";')[0]))
        for name in ("osc_cache_attention4_gqa5","osc_watch_packed"):
            control=n["kernel"](old,name)
            self.assertEqual(n["kernel"](new,name),control)
            changed=n["kernel"](new,"repair_"+name)
            self.assertEqual(changed.count(injection),1)
            self.assertIn("const bool source = t < 32704u;",changed)
            self.assertIn("if (source)",injection)
            self.assertIn("simd_shuffle(pair,ushort(lane & 16u))",injection)
            self.assertLess(changed.index(injection),changed.index("acc[i] = acc[i] * prev"))
            restored=changed.replace("repair_"+name,name).replace(n["ARGS"],"").replace(n["COUNTERS"],"")
            restored=restored.replace("    uint coverage=0u, present=0u, changed=0u, badWords=0u;\n","")
            self.assertEqual(restored.replace("\n"+injection,""),control)
        self.assertEqual(new.count("simd_sum(coverage)"),2)

    def test_ownership_and_counter_placement(self):
        core=S["CORE"]
        native=self.files[core+"Engine.cpp"].decode()
        backend=self.files[core+"Metal/MetalBackend.mm"].decode()
        swift=self.files[S["PACKED"]].decode()
        self.assertIn("if (split->fix)",native)
        self.assertIn("claim(split->fix->data",native)
        self.assertIn("p+n<=lo || hi<=p",native)
        self.assertIn("if (old!=UINT32_MAX)",native)
        self.assertIn("corrections = nil;",backend)
        self.assertIn("if (applyV)",backend)
        self.assertIn("dispatch(observe ? sparseWatch : sparseV",backend)
        self.assertIn("Ref(taps,983040u+(i*63u+step)*16u)",backend)
        self.assertLess(40*24576+40*63*16,1048576-40)
        self.assertIn("try fixes.append(raw,index,j,start,m,cache.innerState(),tape)",swift)
        self.assertIn("guard try inspect(tape,true) == selected",swift)
        self.assertIn("before == after",swift)
        self.assertLess(swift.index("try repair.prepare("),swift.index("try native(tail)"))
        self.assertLess(swift.index("try native(tail)"),swift.index("try tail.verify("))
        self.assertIn("try repair.expected(stock,layer,pos,c)",swift)
        self.assertIn("Memory.bufferSize([a]) == a.nbytes",swift)


class Arithmetic(unittest.TestCase):
    def test_selector_and_metal_lanes(self):
        def independently(x,pack):
            codes,a,b=pack
            raw=struct.pack("<8I",*codes)
            qs=[(raw[i//2]>>(4*(i%2)))&15 for i in range(64)]
            y=[R["f32"](q*R["normal"](a)+R["normal"](b)) for q in qs]
            worst=0.
            entry=0
            for j in reversed(range(64)):
                err=abs(R["f32"](R["normal"](x[j])-y[j]))
                if err>0 and err>=worst:
                    entry=0x80000000|(j<<16)|x[j]
                    worst=err
            return entry
        groups=list(R["F"]["synthetic"]())
        for i in range(0,160,2):
            x=groups[i]+groups[i+1]
            packed=R["pack64"](x)
            entry=independently(x,packed)
            a,b=R["verify"](x,packed,entry)
            for offset in (0,16):
                result=a.copy()
                for lane in range(offset,offset+16):
                    if entry and ((entry>>18)&15)==lane&15:
                        j=(lane&15)*4+((entry>>16)&3)
                        result[j]=R["normal"](entry&65535)
                self.assertEqual(result,b)
        self.assertEqual(independently([0]*64,([0]*8,0x3f80,0)),0)
        self.assertEqual(independently([0x3f80]*64,([0]*8,0x3f80,0)),0x80003f80)
        with self.assertRaises(ValueError):
            R["verify"]([0x3f80]*64,([0]*8,0x3f80,0),0x80013f80)

    def test_safety_and_counterexample(self):
        self.assertEqual(R["offset"](39,7,32703,31)+4,X["PHYSICAL"]-1088*8)
        with self.assertRaises(ValueError):
            R["offset"](39,7,32704,0)
        case=R["falsify"]()
        self.assertEqual(case["equal_weight_output"],dict(target=.5,stock=.5,change=.625))
        self.assertEqual(R["charge"](2,81920)["headroom"],23674880)
        self.assertFalse(R["charge"](3)["fits"])


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank=controls()
        cls.records=[trace(i) for i in range(20)]

    def assess(self,rows):
        return X["_assess"](rows,stage,sizes,self.bank)

    def test_scored_controls_and_unreleased_frontier(self):
        r=self.assess(self.records)
        self.assertTrue(r["checked_first_five"])
        f=r["frontier"]
        self.assertEqual(f["status"],"pending")
        self.assertEqual(f["witnessed_pairs"],5)
        self.assertEqual(f["missing_candidate_answers"],5)
        for k,positions in [(8,7),(12,6)]:
            baseline=f["rows"][k]["grade"]
            self.assertEqual((baseline["positions"],baseline["visible"],baseline["strict"]),(positions,48,False))
        self.assertEqual(f["rows"][10]["grade"]["first_difference"],48)
        self.assertEqual(f["rows"][14]["grade"]["first_difference"],42)
        self.assertFalse(any(r[k] for k in ("release_eligible","timing_eligible","launch_allowed")))
        self.assertFalse(f["dispatch_allowed"])
        with self.assertRaises(ValueError):
            self.assess(self.records+[self.records[0]])

    def test_no_credit_after_failure(self):
        rows=deepcopy(self.records[:11])
        rows[-1]=trace(10,self.bank["original"]["ids"])
        f=self.assess(rows)["frontier"]
        self.assertEqual(f["first_hold"]["kind"],"quality")
        self.assertEqual(f["spent"],11)
        self.assertEqual(f["witnessed_pairs"],2)
        self.assertEqual(f["rows"][-1]["grade"]["positions"],7)
        with self.assertRaises(ValueError):
            self.assess(rows+[self.records[11]])

    def test_sham_same_64_despite_changed_operands(self):
        # A nonzero replacement count is compatible with a complete failure
        # to change any proposal. The old sham error remains fully visible.
        rows=self.records[:14]+[trace(14,self.bank["sham"]["ids"])]
        self.assertEqual(rows[-1]["packet"]["layer"]["repair"]["applied"],211599360)
        f=self.assess(rows)["frontier"]
        self.assertEqual(f["first_hold"]["kind"],"quality")
        g=f["rows"][-1]["grade"]
        self.assertEqual((g["positions"],g["raw"],g["visible"],g["strict"]),(6,6,48,False))
        self.assertIsNone(g["first_difference"])
        self.assertIn(15,f["untested_indices"])

    def test_no_technical_credit_for_equivalent_wrong_state(self):
        r=deepcopy(self.records[10])
        r["packet"]["state"]["final"]=deepcopy(self.records[8]["packet"]["state"]["final"])
        f=self.assess(self.records[:10]+[r])["frontier"]
        self.assertEqual(f["first_hold"]["kind"],"technical")

    def test_missing_historical_state(self):
        prior=deepcopy(self.bank)
        prior["sham"]["kv"]=None
        with self.assertRaises(ValueError):
            X["_assess"]([],stage,sizes,prior)

    def test_partial_and_guard_stops(self):
        for n in (0,1,3,4,11):
            self.assertFalse(self.assess(self.records[:n])["checked_first_five"])
        row=self.records[2]
        failure={k:row[k] for k in "index stage role name prompt".split()}
        rows=self.records[:2]+[dict(failure,failure="orphan")]
        f=self.assess(rows)["frontier"]
        self.assertEqual(f["first_hold"],dict(index=2,kind="technical",reason="orphan"))
        with self.assertRaises(ValueError):
            self.assess(rows+[self.records[3]])

    def test_role_and_source_binding(self):
        for k,v in (("role","change"),("prompt",pin(0)),("name","exchange"),("index",False),("stage",pin(1))):
            with self.subTest(k=k),self.assertRaises(ValueError):
                self.assess([dict(self.records[0],**{k:v})])
        with self.assertRaises(ValueError):
            self.assess(self.records[:1]+self.records[2:3])

    def test_full_parity_even_after_stop(self):
        ids=self.records[0]["packet"]["ids"].copy()
        ids[-1]+=1
        for j in (0,1,3):
            f=self.assess(self.records[:j]+[trace(j,ids)])["frontier"]
            self.assertEqual(f["first_hold"]["kind"],"technical")
        f=self.assess(self.records[:2]+[trace(2,ids),trace(3,ids)])["frontier"]
        self.assertTrue(f["rows"][2]["grade"]["post_stop_only"])
        self.assertEqual(f["observed_strict"],1)

    def test_historical_and_observer_state(self):
        for i in (0,1,3):
            r=deepcopy(self.records[i])
            r["packet"]["state"]["final"]=mark(r["prompt"],32767,"wrong state")
            f=self.assess(self.records[:i]+[r])["frontier"]
            self.assertEqual(f["first_hold"]["kind"],"technical")
        r=deepcopy(self.records[2])
        pre=mark(r["prompt"],32704,"shifted")
        r["packet"]["state"].update(prefill=pre,prefix_after_decode=pre["sha256"])
        r["packet"]["layer"]["p_planes"]=pre["planes"]
        with self.assertRaises(ValueError):
            self.assess(self.records[:2]+[r])

    def test_tripwires(self):
        for path,value in (("state.cursor",32768),("state.callbacks",63),("state.owner_passes",1),
           ("state.prefix_after_decode",pin("drift")),("state.final.sha256",pin("bad")),
           ("state.native_write_words",0),("state.observer.cpu_argmax",15),
           ("layer.writes",0),("layer.singleton",39),("layer.source",pin("drift")),
           ("layer.earlier",584),("layer.singleton_output",pin("drift")),("layer.sampled",True),
           ("counts.decode_samples",0),("counts.consumed",62),("callback_ns",[1]*64),
           ("layer.repair.visited",1),("layer.repair.applied",1),("layer.repair.sampled",0),
           ("layer.repair.confirmed",679),("layer.repair.before",pin("altered")),
           ("layer.repair.bytes",0),("layer.repair.changed",[4096*i for i in range(40,0,-1)]),
           ("layer.backing.held_checks",679),("layer.backing.peak",1),
           ("layer.backing.native",[25,sum(B["SIZES"]),11567104,483,0])):
            row=deepcopy(self.records[3])
            obj=row["packet"]
            fields=path.split(".")
            for field in fields[:-1]:
                obj=obj[field]
            obj[fields[-1]]=value
            with self.subTest(path=path),self.assertRaises(ValueError):
                self.assess(self.records[:3]+[row])

    def test_charge(self):
        row=deepcopy(self.records[1])
        a=row["packet"]["layer"]["backing"]["native"]
        a[-1]=23674880
        orig=a[:]
        bill=X["charge"](row["packet"],"shadow",sizes)
        self.assertEqual(a,orig)
        self.assertEqual(bill["ledger_peak"],2560<<20)
        row["ledger_peak"]=bill["ledger_peak"]
        self.assess([self.records[0],row])
        a[-1]+=16384
        row["ledger_peak"]+=16384
        with self.assertRaises(ValueError):
            self.assess([self.records[0],row])
        for k,v in (("process_peak",12<<30),("ledger_peak",0),("elapsed_ns",63)):
            with self.assertRaises(ValueError):
                self.assess([dict(self.records[0],**{k:v})])

    def test_custody_and_scores(self):
        for key,value in (("assisted",True),("foreign",True),("stop",151643),
                          ("positions",3),("visible",64),("exact",1)):
            row=deepcopy(self.records[2])
            row["primary"][key]=value
            f=self.assess(self.records[:2]+[row])["frontier"]
            self.assertEqual(f["first_hold"]["kind"],"technical")
        row=deepcopy(self.records[2])
        p=row["packet"]["layer"]["repair"]
        p["before"]=p["after"]=pin("other")
        with self.assertRaises(ValueError):
            self.assess(self.records[:2]+[row])


if __name__=="__main__":
    unittest.main()
