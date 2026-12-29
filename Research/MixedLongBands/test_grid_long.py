"""Pure Python source, ownership, prior-binding and transcript checks."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
C = runpy.run_path(str(HERE/"check.py"))
S = C["S"]
encode,digest = C["encode"],C["digest"]
SHORT,A,B,M = [(c*64,d*64,0) for c,d in ("12","34","56","78")]


def populated(rows):
    # Maximal positive counts. The stream represents a synthetic verifier
    # fixture and makes no assertion that any physical word was produced.
    rows = deepcopy(list(rows))
    for e in rows:
        if "peak" in e:
            e["peak"] = (12<<30)-1
        if "extra" in e:
            e["extra"] = [e["fp32_words"]]*2
        if "fp32_extra" in e:
            e["fp32_extra"] = list(e["fp32"])
    return rows


def raw(rows):
    return b"".join(map(encode,rows))


def make_prior(root,prior,mixed,stream):
    def row(slot):
        return dict(verified=True,spent=True,phase="checked",exit_code=0,status=0,interrupt=False,
                    reason=None,timing=False,reader_allowed=False,plan=slot[0],terminal=slot[1],
                    outer_code=0,samples=2,sampled_peak=1024)
    def arm(slot,n,registered,public,result):
        return dict(row(slot),n=n,stage=registered,public_stage=public,build_outer=0,
                    short_plan=SHORT[0],short_terminal=SHORT[1],events_sha256=result["sha256"],
                    numerical=dict(result,stage=registered))
    # Invoke each of the prior three band replay implementations on fictitious
    # events, binding the two serial summaries to the private wrapper identities.
    a = prior["SHORT"]
    plan = a["plan"]()
    stream_a = raw(populated(a["expected"](plan["source"])))
    record = a["replay"](stream_a,plan["stage"],digest(stream_a),0,0)
    small = arm(A,8192,mixed["S"]["PRIVATE"],plan["stage"],record)
    h,source = prior["identity"]()
    stream_b = raw(populated(prior["expected"](source)))
    large = arm(B,32704,S["PRIVATE"],h,prior["replay"](stream_b,h,digest(stream_b),0,0))
    key,_,_,events = mixed["load"](root)
    stream_m = raw(populated(events))
    observed = arm(M,8192,key,key,mixed["replay"](stream_m,key,digest(stream_m),0,0,root))
    observed.update(grid_sha=stream,grid_rc=0,launch_allowed=False)
    for x in (large,observed):
        x.update(serial_plan=A[0],serial_terminal=A[1])
    h = digest(b"synthetic short")
    short = dict(row(SHORT),files={"events.private":dict(size=15,sha256=h),
                 "stderr.private":dict(size=0,sha256=digest(b""))},
                 numerical=dict(stage=a["S"]["PARENT"],decision="synthetic_numerical_pass",
                                failures=[],checked_events=32,expected_events=32,output_bf16=31452160,
                                fp32=92998656,child_code=0,outer_code=0,timing=False,
                                reader_allowed=False,sha256=h))
    return short,small,large,observed


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = S["render"](ROOT)
        cls.real = C["load"](ROOT)
        cls.pin,cls.meta,cls.prior,cls.mixed,records = cls.real
        cls.rows = populated(records)
        cls.stream = cls.meta["host_stream"]
        cls.parents = make_prior(ROOT,cls.prior,cls.mixed,cls.stream)
        cls.swift = cls.files["Probe.swift"].decode()
        cls.shader = cls.files["AdjacentSource.swift"].decode()

    def replay(self,rows,child=0,outer=0,tail=b"",pin=None):
        data = raw(rows)+tail
        with patch.dict(C["replay"].__globals__,load=lambda root:self.real):
            return C["replay"](data,pin or self.pin,digest(data),child,outer,ROOT)

    def test_full_and_outer_authority(self):
        data = raw(self.rows)
        self.assertEqual(len(data),52659)
        r = C["replay"](data,self.pin,digest(data),0,0,ROOT)
        self.assertEqual(r["failures"],[])
        self.assertEqual(r["decision"],"synthetic_fused_adjacent_match")
        for k,v in dict(groups_per_grid_variant=210240,expected_events=258,checked_events=258,
                        checked_waves=45,live_bf16=1475556352,auxiliary_bf16=1067423744,
                        projection_diagnostic_fp32=1381371904,mixed_live_pair_fp32=802160640,
                        plain_activation_bf16=401080320,next_attention_bf16=117652480,
                        coordinate_trace_extra=397797120).items():
            self.assertEqual(r[k],v)
        self.assertFalse(r["launch_allowed"] or r["reader_allowed"] or r["timing"])
        self.assertEqual(self.replay(self.rows,0,1)["failures"],["outer guard"])
        self.assertEqual(self.replay(self.rows,1,0)["failures"],["child"])
        self.assertEqual(self.replay([],1,1)["decision"],"stop")
        self.assertIn("partial",self.replay(self.rows,tail=b"{")["failures"])
        self.assertRaises(ValueError,self.replay,self.rows,False)
        self.assertRaises(ValueError,self.replay,self.rows,pin=S["PUBLIC"])
        self.assertRaises(ValueError,C["replay"],data,self.pin,digest(b""),0,0,ROOT)
        self.assertRaises(ValueError,self.replay,self.rows,tail=b"x"*15000)

    def stop(self,event,**changes):
        i = next(i for i,r in enumerate(self.rows) if r["event"]==event)
        failed = dict(self.rows[i],**changes)
        events = self.rows[:i]+[failed,dict(event="stop",reason="plain mismatch")]
        result = self.replay(events,1,1)
        self.assertEqual(result["decision"],"stop")
        self.assertEqual(result["checked_events"],i)
        self.assertTrue(any(str(i)+"." in x for x in result["failures"]))
        return result

    def test_nonzero_or_partial_never_passes(self):
        self.stop("wave",plain=[1,0])
        self.stop("wave",plain=[0,1])
        self.stop("wave",owner="0"*64)
        self.stop("wave",guards=[0,0,0,1])
        self.stop("wave",peak=12<<30)
        self.stop("oracle",diff=1)
        self.stop("coordinate_trace",extra=[0,0])
        self.stop("coordinate_trace",bad_route=1)
        self.stop("chain",serial16=[0]*8+[1])
        self.stop("chain",serial32=[0,0,1,0])
        self.stop("chain",casts=[0,1,0,0])
        self.stop("chain",fp32_extra=[1,0,1,1])
        r = self.stop("chain",diff32=[0,0,1,0])
        self.assertEqual((r["checked_waves"],r["mixed_live_pair_fp32"]),(1,0))
        self.stop("join",serial_diff=1)
        changed = deepcopy(self.rows)
        first = next(r for r in changed if r["event"]=="chain")
        first["fp32_extra"][1] -= 1
        self.assertRaises(ValueError,self.replay,changed)

    def test_order_and_tail(self):
        wave = [i for i,r in enumerate(self.rows) if r["event"]=="wave"]
        self.assertEqual([self.rows[i]["rows"] for i in wave],[512,512,507]+[512,512,508]*14)
        for index,k,v in [(2,"rows",508),(5,"rows",507),(0,"post",507),(0,"base",0),
                           (1,"totals",512*17408),(0,"band",True),(0,"plain",[False,0])]:
            changed = deepcopy(self.rows)
            changed[wave[index]][k]=v
            self.assertRaises(ValueError,self.replay,changed)
        self.assertRaises(ValueError,self.replay,self.rows[1:])
        self.assertRaises(ValueError,self.replay,self.rows+[self.rows[-1]])

    def test_ancestry_and_no_header_read_on_refusal(self):
        short,small,large,mixed = self.parents
        calls = []
        def serial(n,*slot):
            self.assertEqual(slot,A if n==8192 else B)
            return small if n==8192 else large
        def observed(n,*slot):
            self.assertEqual((n,*slot),(8192,*M))
            return mixed
        def read(name):
            calls.append(name)
            return b"unauthorized"
        def compose(slot=M,pin=None,grid=None):
            return S["compose"](pin or self.pin,SHORT,A,B,slot,grid or (self.stream,0),
                                lambda *s:short,serial,observed,read,ROOT)
        # Freeze only the already validated source graphs for repeated mutations.
        graph = S["reviewed"](ROOT)
        m = graph[0]
        predecessor = m["reviewed"](ROOT)
        with patch.dict(S["compose"].__globals__,render=lambda root:self.files,reviewed=lambda root:graph),\
                patch.dict(m["ancestors"].__globals__,reviewed=lambda root:predecessor):
            for obj,change in [(short,dict(verified=False)),(small,dict(short_plan=A[0])),
                (large,dict(serial_terminal=M[1])),(mixed,dict(serial_plan=B[0])),
                (large,dict(short_terminal=B[1])),(mixed,dict(grid_sha="1"*64)),
                (mixed,dict(grid_rc=False)),(mixed,dict(stage=S["PUBLIC"])),
                (large,dict(public_stage=S["PRIVATE"])),(large,dict(build_outer=1)),
                (mixed,dict(outer_code=1)),(large,dict(sampled_peak=12<<30)),
                (large["numerical"],dict(coordinate_trace_extra=0)),
                (mixed["numerical"],dict(fp32_extra=[0,12,12,12])),
                (mixed["numerical"],dict(checked_waves=8))]:
                with self.subTest(change=change),patch.dict(obj,change):
                    self.assertRaises(ValueError,compose)
            self.assertRaises(ValueError,compose,(A[0],M[1],0))
            self.assertRaises(ValueError,compose,(*M[:2],1))
            self.assertRaises(ValueError,compose,pin="f"*64)
            self.assertRaises(ValueError,compose,grid=(self.stream,1))
            self.assertEqual(calls,[])
            self.assertRaisesRegex(ValueError,"private headers",compose)
            self.assertEqual(calls,sorted(self.meta["external"]))

    def test_bodies_and_no_implicit_origin(self):
        def source(name):
            return self.shader.split("static let "+name+' = ###"""\n')[1].split('\n"""###')[0]
        a,b = source("observed"),source("plain")
        for text in (a,b):
            for token in ("threadgroup bfloat16_t rhsTiles[2 * 64 * 72];",
                          "uint3(job.tileX, job.tileY, 0u)","osc_grid_owner(32704u",
                          "if (job.role == 1u)","else if (job.role == 4u)",
                          "threadgroup_position_in_grid","osc_adj32::osc_long_band",
                          "m5_gate_up_swiglu<bfloat16_t, 64, 4, bfloat16_t, 64, 64, 64, 16>"):
                self.assertEqual(text.count(token),1)
            self.assertEqual(text.count("keyDense_shape[1]"),3)
            self.assertNotIn("return;",text)
        self.assertEqual(S["call"](a).replace("gateCheck, upCheck, ",""),S["call"](b))
        self.assertEqual(S["call"](b),S["call"](self.files["LongFusion.swift"].decode()))
        self.assertEqual(a.count("threadgroup_barrier(mem_flags::mem_device)"),3)
        self.assertEqual(a.count("tag["),7)
        self.assertIn("lane < 32u",a)
        self.assertIn("17408u + job.column + j % 32u",a)
        for fragment in ("threadgroup_barrier","sentinel","Check","tag[","-13.0f"):
            self.assertNotIn(fragment,b)

    def test_active_chain_and_strides(self):
        p = self.swift
        for mark in ("[128,5120,1]","[1024,128,1]","cap == 33792","[1,512,5120]",
                     "LongBand.eligible(a[0],[a[1],a[2]],start,band+1,scale)",
                     "let active = try issue(post)","let down = project(3,active)",
                     "fp = try liveTotals(part,weights,pairFP)","[o,pair[0],pair[1],d]",
                     "pending = (start,band+1,live[0])","return live[1]","return ([next,active],totals)",
                     "disjoint(a+result+plain)","gateAudit.store_rows","upAudit.store_rows",
                     'env["OS_MIXED_LONG_GATE"] == "1"'):
            self.assertIn(mark,p)
        self.assertEqual(p.count("M5AttentionNext.convert("),1)
        self.assertEqual(p.count("exchange(q,token,post"),1)
        self.assertNotIn("exchange(q,expanded",p)
        self.assertNotIn("pending = (start,band+1,plain",p)

    def test_manifest_and_guards(self):
        self.assertEqual(self.pin,digest(self.files["manifest.json"]))
        source = self.meta["sources"]
        missing = set(source)-set(self.files)
        self.assertEqual(missing,{"M5PackedSource.swift","M5UnifiedFusionSource.swift"})
        for name,pin in source.items():
            if name not in missing:
                self.assertEqual(digest(self.files[name]),pin)
            if name!="build.sh":
                self.assertIn(pin+"  "+name,self.files["build.sh"].decode())
        self.assertEqual(self.meta["objects"],
                         "c083903016483a147a20146c136e32a000ef6cbd002d86e48a48e61d780ad4ac")
        self.assertEqual(self.files["build.sh"].count(b".o\n"),22)
        self.assertEqual((self.meta["pitch"],self.meta["scratch_bytes"]),(33792,18432))
        self.assertEqual(len(self.meta["waves"]),15)
        self.assertEqual(len({h for seq in self.meta["waves"].values() for h in seq}),4)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--repo",type=Path,default=ROOT)
    opts,rest = p.parse_known_args()
    ROOT = opts.repo.resolve(strict=True)
    unittest.main(argv=["test_grid_long.py",*rest])
