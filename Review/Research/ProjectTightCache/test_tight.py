"""Geometry, negative receipt checks and in-memory differential against the frozen build."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE/"study.py"))
T,S,G = P["T"],P["S"],P["G"]
fixtures = P["load"](S["PARENT"]/"test_state.py","f7c07452fafc1d138ecd32107bc61da5b70a9ed6f462f5bc12ad7dda91c51aba")
build = dict(schema=1,stage=S["STAGE_PIN"],sources=S["SOURCE_PIN"],inputs=S["A"]["INPUTS"],
             binaries={"m5extended":"6"*64,"m5attnl":"7"*64})
plan = P["registration"](build)
jobs = plan["jobs"]
enc,digest,put = P["enc"],P["digest"],P["put"]
pin = digest(enc(plan))
sources = engine = cache = None


def event(i,previous=pin):
    job=jobs[i]
    e=fixtures["event"](T["JOBS"].index(job["archive"]),previous)
    e["process"].update(binary_sha256=job["binary"],spawn_ns=(10**9+i*100)*10**9)
    e["allocated_bytes"]=job["allocated"]
    e["state"].update(pitch=job["pitch"],allocated_bytes=job["allocated"],
                      tight_request=job["tight"],tight_decision=job["tight"],page_bytes=16384,
                      aligned_planes=240,prompt_offset=job["n"],active_offset=job["n"]+63)
    fixtures["restamp"](e,job)
    return e


def records(root,count=8,edit=None):
    root.mkdir(mode=0o700)
    put(root/"plan.json",plan)
    previous=pin
    for i in range(count):
        mark=P["marker"](pin,previous,i)
        put(root/f"{i:02}.started",mark)
        e=event(i,previous)
        if edit and i+1==count:
            edit(e)
            fixtures["restamp"](e,jobs[i])
        value=dict(marker=mark,event=e)
        put(root/f"{i:02}.json",value)
        previous=digest(enc(value))
    return previous


class Geometry(unittest.TestCase):
    def test_extent_and_lookahead(self):
        for n,cap in ((8192,8704),(32704,32768)):
            data=G["model"](n)
            for pitch in (cap,cap+1024):
                facts=G["walk"](n,pitch)
                self.assertEqual(facts["last_write"],n+62)
                self.assertEqual(facts["active_rows"],n+63)
                self.assertEqual(facts["allocated"],pitch*46080)
                self.assertEqual(facts["allocated"],80*facts["code_plane"]+160*facts["metadata_plane"])
                self.assertEqual(facts["projected_kv"],facts["allocated"]+(2560*46080))
                self.assertGreater(facts["kv_margin"],0)
                self.assertEqual(facts["code_plane"]%16384,0)
                self.assertEqual(facts["metadata_plane"]%16384,0)
                # Both GQA5 and generic reads are bounded by length. Check
                # every partition's last row at every actual submitted step.
                for length in range(n+1,n+64):
                    for blocks in (128,256):
                        last=[b+(length-1-b)//blocks*blocks for b in range(blocks)]
                        self.assertEqual(max(last),length-1)
                        self.assertLess(7*pitch+max(last),8*pitch)
                # Each cache append covers exactly 8 heads and both G64 groups.
                for position in (n,n+62):
                    slots=[((i//2)*pitch+position)*2+i%2 for i in range(16)]
                    self.assertEqual(len(set(slots)),16)
                    self.assertTrue(all(v//2%pitch==position for v in slots))
                    self.assertLess(8*max(slots)+7,facts["code_plane"]//4)
                    self.assertLess(max(slots),facts["metadata_plane"]//2)
            self.assertEqual(data["tight"]["spare_rows"],449 if n==8192 else 1)
            for bad in (cap-512,cap-1,cap+256,n+63):
                self.assertRaises(ValueError,G["walk"],n,bad)

    def test_continuation_loss(self):
        for n in (8192,32704):
            entry=G["model"](n)
            follow=entry["continuation_example"]
            self.assertEqual(entry["saved_allocated"],45<<20)
            self.assertEqual(follow["logical_prefix_read_and_write"],(n+63)*92160)
            self.assertEqual(follow["extra_after_growth"],23592960)
            self.assertLess(entry["tight"]["pitch"],follow["next_prompt"]+64)
            self.assertGreaterEqual(entry["stock"]["pitch"],follow["next_prompt"]+64)

    def test_mismatched_storage_pitch(self):
        # Scaled-down plane with distinct active words and distinct padding.
        def stamp(pitch,active,wrong=False):
            h=sha256()
            for i in range(240):
                size=64 if i%3==0 else 4
                plane=bytearray([pitch]*(8*size*pitch))
                for head in range(8):
                    for row in range(5):
                        p=(head*pitch+row)*size
                        plane[p:p+size]=bytes([(17*i+head+row)%256])*size
                for head in range(8):
                    p=head*(active if wrong else pitch)*size
                    h.update(plane[p:p+active*size])
            return h.digest()
        for used in (4,5):
            self.assertEqual(stamp(6,used),stamp(8,used))
            self.assertNotEqual(stamp(6,used),stamp(6,used,True))


class Protocol(unittest.TestCase):
    def test_pairs_and_replay(self):
        self.assertEqual([j["tight"] for j in jobs],[0,1,1,0]*2)
        self.assertEqual([j["pitch"] for j in jobs],[9728,8704,8704,9728,33792,32768,32768,33792])
        self.assertEqual([j["binary"] for j in jobs],["6"*64]*4+["7"*64]*4)
        with TemporaryDirectory(dir=HERE) as d:
            root=Path(d)/"private"
            records(root)
            sealed=Path(d)/"sealed"
            out=P["seal"](root,pin,sealed)
            self.assertEqual(P["review"](sealed,pin)[2],out)
            self.assertEqual(len(out["pairs"]),4)
            self.assertEqual(sum(row["matched_ids"] for row in out["rows"]),512)
            self.assertEqual([r["correct_positions"] for r in out["rows"]],[8,8,7,7,0,0,4,4])
            self.assertTrue(all(pair["saved_capacity_bytes"]==45<<20 for pair in out["pairs"]))
            self.assertFalse(out["timing_eligible"] or out["adaptive_authority"] or out["persistent_use"])
            self.assertRaises(ValueError,P["review"],sealed,"a"*64)
        for binaries in ({"ref":"a"*64},{"m5extended":"a"*64,"m5attnl":"a"*64}):
            self.assertRaises(ValueError,P["registration"],dict(build,binaries=binaries))

    def test_stock_bypass(self):
        e=event(1)
        e["allocated_bytes"]=jobs[0]["allocated"]
        e["state"].update(tight_decision=2,pitch=9728,allocated_bytes=e["allocated_bytes"])
        fixtures["restamp"](e,jobs[1])
        row,_=P["validate"](e,jobs[1],pin,0)
        self.assertEqual(row["issues"],["stock_bypass"])
        self.assertEqual(row["pitch"],9728)

    def test_ledger_and_attestation_failures(self):
        for key,value in (("pitch",9728),("tight_decision",0),("aligned_planes",239),("page_bytes",4096),
                          ("active_offset",8256),("prompt_offset",8191),("active_bytes",0),
                          ("key_group",32),("reused",1),("tight_request",False)):
            e=event(1)
            e["state"][key]=value
            fixtures["restamp"](e,jobs[1])
            self.assertRaises(ValueError,P["validate"],e,jobs[1],pin,0)
        for key,value in (("power_end","Battery"),("swapouts",1),("binary_sha256","d"*64)):
            e=event(1)
            e["process"][key]=value
            self.assertRaises(ValueError,P["validate"],e,jobs[1],pin,0)
        for key in ("prompt_after_sha256","active_sha256"):
            with TemporaryDirectory(dir=HERE) as d:
                root=Path(d)/"records"
                records(root,4,lambda x:x["state"].update({key:"9"*64}))
                r=P["review"](root,pin)[2]
                self.assertIn("paired_"+key,r["failure"]["issues"])
                self.assertEqual(len(r["pairs"]),1)
                with patch("subprocess.Popen",side_effect=AssertionError):
                    self.assertRaises(ValueError,P["launch"],SimpleNamespace(folder=root,pin=pin,index=4))

    def test_inert_environment(self):
        for i in (0,1):
            j=jobs[i]
            seen=[]
            def stop(tmp,cli,env,*args):
                seen.append(env["OS_TIGHT_CACHE"])
                self.assertEqual(env["OS_TIMED_STATE"],"1")
                raise InterruptedError()
            with TemporaryDirectory(dir=HERE) as d, patch.dict(T,measure=stop), \
                 patch.dict(T["lib"]["work"],tokenizer=lambda x:None), \
                 patch.dict(T["capture"].__globals__,stimulus=lambda t,j:[0]), \
                 patch.dict(T["A"],before_launch=lambda _:None,guard=lambda *a:None), \
                 patch("subprocess.Popen",side_effect=AssertionError):
                self.assertRaises(InterruptedError,P["capture"],Path(d),None,Path(d),j,pin,{},0)
            self.assertEqual(seen,[str(j["tight"])])


class Sources(unittest.TestCase):
    def test_private_overlay(self):
        template=S["read"](HERE/"TightCache.swift.in",S["TEMPLATE"]).decode()
        for text in ('["OS_TIGHT_CACHE"] ?? "0"', "expected == ids","reused == 0","!consumed",
                     "UInt(bitPattern: p) % UInt(page)","buffer.bytes % page == 0","decision = 2; return false"):
            self.assertIn(text,template)
        self.assertRaises(ValueError,S["generate"],{})
        if sources is None:
            self.skipTest("pass --sources for frozen private Swift")
        f=S["sources"](sources)
        self.assertEqual(digest(enc(S["hashes"](f))),S["SOURCE_PIN"])
        old=S["T"]["sources"](sources)[0]
        for route,target in S["NAMES"].items():
            src="source"+S["T"]["NAMES"][route]+"/"
            dst="source"+target+"/"
            for name,original in old.items():
                if name.startswith(src) and name.split("/")[-1].startswith("M5"):
                    self.assertEqual(f[dst+name[len(src):]],original)
            original=old[src+"PromptReader.swift"].decode()
            candidate=f[dst+"PromptReader.swift"].decode()
            for start,end in (("        let suffix =", "        // Cache arrays own"),
                              ("        let ok = withExtendedLifetime", "        let at = DispatchTime")):
                self.assertEqual(original[original.index(start):original.index(end)],
                                 candidate[candidate.index(start):candidate.index(end)])
            self.assertLess(candidate.index("tightCache.inspect"),candidate.index("osc_generate("))
            self.assertEqual(candidate.count("total + 1024"),1)
            timed=f[dst+"TimedState.swift"].decode()
            self.assertEqual(timed.split("    func hashes(")[1],old[src+"TimedState.swift"].decode().split("    func hashes(")[1])
        self.assertIn(b"rows >= n + 64",f["sourcetc32/PromptReader.swift"])
        self.assertIn(b"start <= capacity - m",f["sourcetc32/M5AttentionNext.swift"])

    def test_inspection_sources(self):
        if engine is None or cache is None:
            self.skipTest("optional local native and MLX implementation snapshots")
        for file,h,terms in (
            (engine/"Engine.cpp","855a36323653e9f8be6705763ac4dae2a32e29d4886b0b7c92782ce19b2b0d5d",
             ("limit <= capacity - (count - reused)","queued < limit - 1 && queued < i + 2")),
            (engine/"Metal/MetalBackend.mm","ab5e01fed3e5d182209bdfb7639af682331743c9273ecf4d0eb34e5b44674a16",
             ("p->count = position + 1","bytes % getpagesize() == 0")),
            (engine/"Metal/LongContext.hpp","7a001f5cb98c58af5a7bfb7d172794cf451b231507006e8a9cfe1a4ce196937c",
             ("* capacity + position","t < length; t += count")),
            (cache,"52698df945620eb29763d97b80b75bba5bd9c1e763e817c5df99b63925532da8",
             ("(prev + numSteps) > self.keys!.0.dim(-2)","prev ..< offset"))):
            data=S["read"](file,h).decode()
            self.assertTrue(all(t in data for t in terms))


if __name__=="__main__":
    parser=ArgumentParser()
    for key in ("sources","engine","cache"):
        parser.add_argument("--"+key,type=Path)
    a,extra=parser.parse_known_args()
    sources,engine,cache=(x.resolve() if x else None for x in (a.sources,a.engine,a.cache))
    unittest.main(argv=["test_tight",*extra])
