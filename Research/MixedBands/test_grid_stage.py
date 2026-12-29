"""CPU-only source and synthetic rejection fixtures. No framework or executable."""
from argparse import ArgumentParser
import json
from pathlib import Path
import runpy
from struct import pack, unpack
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
C = runpy.run_path(str(HERE/"check.py"))
S = C["S"]
digest,encode = S["digest"], S["encode"]
SHORT, BAND = ("1"*64,"2"*64,0), ("3"*64,"4"*64,0)
GRID = (S["STREAM"],0)


def make_prior():
    h=digest(b"dummy parent")
    serial=dict(verified=True,spent=True,phase="checked",status=0,exit_code=0,
                interrupt=False,reason=None,samples=2,sampled_peak=1234,timing=False,
                reader_allowed=False,plan=BAND[0],terminal=BAND[1],outer_code=0)
    short=dict(serial,plan=SHORT[0],terminal=SHORT[1],
               files={"events.private":dict(size=12,sha256=h),
                      "stderr.private":dict(size=0,sha256=digest(b""))},
               numerical=dict(stage=Test.serial["PARENT"],decision="synthetic_numerical_pass",
                              failures=[],checked_events=32,expected_events=32,output_bf16=31452160,
                              fp32=92998656,child_code=0,outer_code=0,timing=False,
                              reader_allowed=False,sha256=h))
    serial.update(n=8192,build_outer=0,stage=S["PRIVATE"],public_stage=S["PUBLIC"],
                  events_sha256=h,short_plan=SHORT[0],short_terminal=SHORT[1],
                  numerical=dict(decision="synthetic_chain_match",stage=S["PRIVATE"],sha256=h,
                     failures=[],checked_events=39,expected_events=39,bf16=509524992,fp32=276779008,
                     fp32_extra=[13,13,13,13],child=0,outer=0,timing=False,reader_allowed=False))
    return short,serial


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.serial,cls.old,_,cls.owner,cls.hashes = S["reviewed"](ROOT)
        cls.files = S["render"](ROOT)
        cls.phase,cls.meta,_,cls.rows = C["load"](ROOT)
        for i,r in enumerate(cls.rows):
            if "peak" in r:
                r["peak"]=1000000+i
            if "fp32_extra" in r:
                r["fp32_extra"]=[r["rows"]*x for x in (1,2,3,4)]

    def play(self,rows,child=0,outer=0,suffix=b""):
        raw = b"".join(map(encode,rows))+suffix
        return C["replay"](raw,self.phase,digest(raw),child,outer,ROOT)

    def stop(self,key,value,event="wave"):
        i = next(i for i,x in enumerate(self.rows) if x["event"]==event)
        r = self.play(self.rows[:i]+[dict(self.rows[i],**{key:value}),
                       dict(event="stop",reason="mixed diagnostic")],1,1)
        self.assertEqual(r["decision"],"stop")
        self.assertEqual(r["checked_events"],i)
        self.assertTrue(any(f"{i}.{key}" in a for a in r["failures"]))

    def test_complete_and_stopped(self):
        r=self.play(self.rows)
        self.assertEqual((r["decision"],r["failures"],r["checked_events"]),
                         ("synthetic_adjacent_match",[],48))
        self.assertEqual(r["fp32_extra"],[6143,12286,18429,24572])
        self.assertEqual(r["groups_per_grid_variant"],42048)
        self.assertEqual(r["gate_up_words_per_grid_variant"],160432128)
        self.assertFalse(r["timing"] or r["reader_allowed"] or r["launch_allowed"])
        self.assertEqual(self.play(self.rows,0,1)["failures"],["outer guard"])
        self.assertEqual(self.play(self.rows,1,0)["failures"],["child"])
        self.assertEqual(self.play(self.rows,0,0,b"{")["decision"],"stop")
        self.assertIn("incomplete",self.play([])["failures"])
        self.assertRaises(ValueError,self.play,self.rows,False)
        self.assertRaises(ValueError,self.play,self.rows+[self.rows[-1]])

    def test_finite_words_guards_and_auxiliary(self):
        self.stop("diff",[0,1])
        self.stop("guards",[0,0,0,0,1,0])
        self.stop("finite",False)
        self.stop("owners",["0"*64]*2)
        self.stop("serial16",[0]*8+[1],"chain")
        self.stop("serial32",[0,0,1,0],"chain")
        self.stop("diff32",[0,1,0,0],"chain")
        self.stop("fp32_extra",[1,2,0,4],"chain")
        self.stop("serial_diff",1,"join")

    def test_order_width_and_wrong_evidence(self):
        self.assertRaises(ValueError,self.play,self.rows[1:])
        for k,v in (("rows",511),("base",16),("post",511),("start",2048)):
            rows = list(self.rows)
            i=next(i for i,r in enumerate(rows) if r["event"]=="wave")
            rows[i]=dict(rows[i],**{k:v})
            self.assertRaises(ValueError,self.play,rows)
        self.assertRaises(ValueError,C["replay"],b"",self.phase,"0"*64,0,0,ROOT)
        self.assertRaises(ValueError,C["replay"],b"",S["PUBLIC"],digest(b""),0,0,ROOT)
        self.assertRaises(ValueError,self.play,[self.rows[0],dict(self.rows[1],peak=True)])
        self.assertIn("1.allocator",self.play([self.rows[0],dict(self.rows[1],peak=12<<30)])["failures"])

    def test_private_ancestry_before_source_read(self):
        a,b=make_prior()
        calls=[]
        def full(*args):
            self.assertEqual(args,SHORT)
            return a
        def band(*args):
            self.assertEqual(args,(8192,*BAND))
            return b
        def read(name):
            calls.append(name)
            return b"not an authorized header"
        def compose(grid=GRID):
            return S["compose"](self.phase,SHORT,BAND,grid,full,band,read,ROOT)
        for grid in ((GRID[0],False),(GRID[0],1),("0"*64,0)):
            self.assertRaises(ValueError,compose,grid)
        for obj,mutation in [(a,{"verified":False}), (b,{"short_terminal":"8"*64}),
                             (b,{"build_outer":1}), (b,{"public_stage":S["PRIVATE"]}),
                             (b,{"terminal":"a"*64}), (b,{"samples":0}),
                             (b["numerical"],{"fp32_extra":[0,13,13,13]})]:
            with patch.dict(obj,mutation):
                self.assertRaises(ValueError,compose)
        self.assertEqual(calls,[])
        self.assertRaisesRegex(ValueError,"packed source",compose)
        self.assertEqual(calls,["sourcem5fused/M5PackedSource.swift"])

    def test_headers_and_group_barriers(self):
        generated=self.files["AdjacentSource.swift"].decode()
        self.assertEqual(generated.count(self.owner),1)
        live,fp=(generated.split('static let '+k+' = ###"""\n')[1].split('\n"""###')[0]
                 for k in ("live","totals"))
        self.assertEqual(live.replace("bfloat16_t, 64, 4, bfloat16_t,","bfloat16_t, 64, 4, float,")
            .replace("device bfloat16_t* dst","device float* dst")
            .replace("64u] = bfloat16_t(sentinel);","64u] = float(sentinel);")
            .replace("dst[512u * 17408u + job.column + lane] = bfloat16_t(-13.0f);",
                     "dst[512u * 17408u + job.column + lane] = float(-13.0f);")
            .replace("^ 0u;","^ 0xffffffffu;"),fp)
        for body in (live,fp):
            self.assertEqual(body.count("rhsTiles[2 * 64 * 72]"),1)
            self.assertEqual(body.count("threadgroup_barrier("),3)
            self.assertEqual(body.count("tag["),7)
            self.assertIn("const uint3 block = uint3(job.tileX, job.tileY, 0u);",body)
            self.assertEqual(body.count("threadgroup_position_in_grid"),1)
            self.assertNotIn("return;",body)
            self.assertLess(body.index("rhsTiles["),body.index("if (job.role"))
            self.assertLess(body.index("qmm_t_nax_staged_impl<"),body.rindex("threadgroup_barrier"))
            self.assertLess(body.rindex("threadgroup_barrier"),body.index("if (lane == 0u)"))
        original=self.old["ShortSources.swift"].decode().split('#line 1 "Short_band.metal"')[1].split('\n"""###')[0]
        self.assertEqual(generated.count(original),1)
        self.assertNotIn("namespace metal {",generated)
        self.assertNotIn("threadgroup bfloat16_t",original)
        self.assertRaises(ValueError,S["attention"],self.old["ShortSources.swift"].decode().replace("threadgroup_barrier","dummy"))

    def test_nine_owner_streams_and_poison_rectangles(self):
        grid=runpy.run_path(str(ROOT/S["GRID"]))
        # Each projection lane writes one of 128 residue classes modulo 128.
        self.assertEqual({(j//64,j%64) for lane in range(128) for j in range(lane,4096,128)},
                         {(r,c) for r in range(64) for c in range(64)})
        for wave in grid["waves"](8192):
            words=[x for o in grid["owners"](wave) for x in o]
            m=wave.baseTile//8-1
            for mask in (0,0xffffffff):
                salt=wave.past^(wave.baseTile<<20)^mask
                tags=pack("<32704I",*(x^salt for x in words))
                found=unpack("<32704I",tags)
                actual=digest(pack("<32704I",*(x^salt for x in found)))
                self.assertEqual(actual,self.hashes[wave.past][m])
                self.assertNotEqual(digest(tags),actual)

    def test_helper_interface_only(self):
        # Structural tokens only, not a generated header and never an accepted input.
        argument = "uint3 tid [[threadgroup_position_in_grid]],"
        barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);"
        tokens = ["METAL_FUNC void qmm_t_nax_staged_impl(",argument,"){","BK_padded",
                  "const int y_row = tid.y * BM;","const int y_col = tid.x * BN;",
                  barrier,"BaseNAXFrag::mma(",barrier,"if (rows <= 0)","return;","}"]
        text="\n".join(tokens)
        S["packed_shape"](text)
        self.assertRaises(ValueError,S["packed_check"],text.encode())
        for bad in (text.replace(argument,"uint3 tid,"),text.replace("BK_padded","tid.z BK_padded"),
                    text.replace("BK_padded","threadgroup_position_in_grid.x BK_padded"),
                    text.replace("tid.y","tid.x"),text.replace(barrier,"",1),
                    text.replace("BK_padded","return; BK_padded")):
            self.assertRaises(ValueError,S["packed_shape"],bad)

    def test_control_and_live_flow(self):
        for key in set(self.old)-{"manifest.json","build.sh","Probe.swift"}:
            self.assertEqual(self.files[key],self.old[key])
        self.assertEqual(set(self.meta["sources"])-set(self.files),{"M5PackedSource.swift"})
        self.assertEqual(self.meta["objects"],json.loads(self.old["manifest.json"])["objects"])
        t=self.files["Probe.swift"].decode()
        self.assertEqual(t.count("MLXFast.scaledDotProductAttention("),1)
        self.assertEqual(t.count("try exchange(q,expanded,post,weights"),1)
        self.assertIn("pending = (start,band+1,live[0])",t)
        self.assertIn("return (live[1],live[2])",t)
        self.assertIn("part = try chain(current,slice,norm,weights,true)",t)
        self.assertIn("fp[1] = pairFP[0]",t)
        self.assertIn("pending == nil, pieces.count == 4",t)
        self.assertIn('env["OS_MIXED_BAND_GATE"] == "1"',t)
        self.assertIn("ensureRowContiguous: false",t)
        self.assertIn("disjoint(inputs+result)",t)
        self.assertNotIn("ensureRowContiguous: true",t)
        self.assertNotIn("DispatchTime",t)
        self.assertNotIn("MLXLLM",t)


if __name__=="__main__":
    p=ArgumentParser(add_help=False)
    p.add_argument("--repo",type=Path,default=ROOT)
    args,other=p.parse_known_args()
    ROOT=args.repo.resolve(strict=True)
    unittest.main(argv=[__file__,*other])
