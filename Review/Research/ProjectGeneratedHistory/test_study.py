"""Offline fixtures, invented processes and digests. No checkpoint, registration or child process."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
s = runpy.run_path(str(HERE/"study.py"))
R,S,V = (s[k] for k in ("R","S","V"))
encode,digest,write = (s[k] for k in ("encode","digest","write"))
s["read"](HERE.parent/"ProjectEarlyRetrieval/test_review.py",
          "f5b5976fdcf95b003db8df7c4bc7bb4f3d9c5351b7ccfd717f907a53477c351b")
Q = s["O"]["trusted"](HERE.parent/"ProjectQuestionPrecision/test_study.py",
                  "e03009bdc9eae0cf3af3ab51c83784b367058ff369fb6815da8666f7151c792d")
F,T,h = Q["F"],Q["T"],Q["h"]
PARENT = None


def convert(row,name,mode):
    ids = row["token_ids"]
    del row["early_keys"]
    live = mode!="reference"
    m = dict(schema=1,mode=mode,prompt_sha256=V["PROMPTS"][name],first_decode=32704,last_decode=32766,
             first_packed=h("packed",name),mlx_prefill_peak_bytes=4<<30,
             sidecar_bytes=10321920 if live else 0,witness_bytes=10485760 if live else 0)
    if live:
        change = int(mode=="bf16")
        m.update(layer_zero=[h("layer0",i,t) for i,t in enumerate(ids[:63])],
                 first_generated=h("generated",name),first_boundary=h("bounds",name),
                 consumed=digest(V["compact"](ids[:63])),prior_pairs=624960,boundary_pairs=40320,
                 witness=h("witness",name,mode),capture=h("captured",name,ids[:63]),
                 changed_k=[0]+[change]*62,changed_v=[0]+[2*change]*62)
    row.update(generated_history=m,callback_ns=[500000000+round(1e9*i/63) for i in range(64)])
    return row


class Fixture(s["Study"]):
    correct = F["FixtureStudy"].correct

    def __init__(self,previous,info,end):
        self.__dict__.update(vars(previous))
        self.question,self.after = info,end

    def describe(self,job,row,proc):
        # As in the pinned synthetic parent, only the second prompt-hash
        # check is bypassed. The synthetic IDs are still reconstructed.
        return super().describe(job,dict(row,prompt_ids=None,text=None),proc)


class Chain(T["Chain"]):
    def __init__(self,folder,q):
        info,end = s["negative"](q.study,q.root,q.pin,q.replay()["evidence_sha256"])
        self.study,self.root = Fixture(q.study,info,end),folder
        self.root.mkdir()
        self.plan = self.study.plan({"k32":"c"*64})
        self.pin = self.previous = digest(encode(self.plan))
        write(folder/"plan.json",encode(self.plan))

    def emit(self,i,ids=None,edit=None):
        def patch(row,t):
            t.update(binary_sha256="c"*64,spawn_ns=t["spawn_ns"]+90*10**9,
                     before=dict(cpu_idle_pct=[1,3],gpu_busy_pct=15))
            convert(row,*s["E"]["SCHEDULE"][i])
            if edit:
                edit(row,t)
        F["Records"].emit(self,i,ids,patch)


class Test(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        keys = T["Chain"](self.root/"k",F["FixtureStudy"]())
        for i in range(3):
            keys.emit(i,V["anchors"]("sham"))
        values = keys.child(self.root/"v")
        for i in range(3):
            values.emit(i,V["anchors"]("sham"))
        self.q = Q["Chain"](self.root/"q",values)
        for i in range(2):
            self.q.emit(i)

    def start(self):
        self.q.emit(2,V["anchors"]("sham"))
        return Chain(self.root/"history",self.q)

    def test_chain_and_replay(self):
        c = self.start()
        for i in range(9):
            c.emit(i)
        out = self.root/"sealed"
        r = c.study.seal(c.root,c.pin,out)
        self.assertEqual(c.study.replay(out,c.pin,r["evidence_sha256"]),r)
        self.assertTrue(r["complete"])
        self.assertFalse(any(r[x] for x in ("assisted","timing_eligible","supplied_history",
                                             "release_qualified","eligible_for_unseen")))
        self.assertEqual([x["correct_positions"] for x in r["cases"]],[6,6,8,7,7,8,8,8,8])
        self.assertEqual([x["comparison"]["first_difference"] for x in r["triplets"]],[42,48,57])
        self.assertEqual([x["comparison"]["through_prediction"] for x in r["triplets"]],[42,48,55])
        self.assertEqual([r["cases"][j]["first_difference_through_stop"] for j in (2,5,8)],[42,48,None])
        self.assertEqual(r["triplets"][0]["quality"]["changes"]["anywhere"]["gained"],["Birch"])
        self.assertEqual(r["triplets"][0]["quality"]["changes"]["official"]["gained"],["Birch","Elm"])
        self.assertEqual(r["cases"][2]["state"]["stop_callback_ns"],r["cases"][2]["callback_ns"][55])
        self.assertEqual(r["parent_pin"],self.q.pin)
        self.assertNotIn(str(self.root),encode(r).decode())
        for i in range(9):
            row = s["parse"]((out/f"{i:02}.result.json").read_bytes())
            self.assertIsNone(row["prompt_ids"])
            self.assertIsNone(row["text"])
        for pin,sha in ((self.q.pin,r["evidence_sha256"]),(c.pin,"1"*64)):
            with self.assertRaises(ValueError):
                c.study.replay(out,pin,sha)

    def test_unfinished_or_nonmechanistic_parent(self):
        with self.assertRaises(ValueError):
            Chain(self.root/"bad",self.q)
        self.q.emit(2,V["anchors"]("sham"),change=None)
        with self.assertRaises(ValueError):
            Chain(self.root/"bad",self.q)

    def test_resource_failure_in_parent(self):
        self.q.emit(2,V["anchors"]("sham"),edit=lambda r,t:r.update(phys_footprint_peak_bytes=12<<30))
        with self.assertRaises(ValueError):
            Chain(self.root/"bad",self.q)

    def test_spent(self):
        c = self.start()
        write(c.root/"00.attempt.json",encode(dict(plan=c.pin,previous=c.pin,index=0)))
        self.assertEqual(c.replay()["failures"][0]["codes"],["interrupted"])
        write(c.root/"00.failure.json",encode(dict(phase="collect",code="load")))
        r = c.study.seal(c.root,c.pin,self.root/"spent")
        self.assertEqual(r["failures"],[dict(index=0,codes=["load"])])
        with self.assertRaises(FileExistsError):
            c.emit(0)

    def test_preserves_negative_then_halts(self):
        c = self.start()
        for i in range(3):
            c.emit(i,V["anchors"]("sham"))
        r = c.study.seal(c.root,c.pin,self.root/"negative")
        a = r["cases"][2]
        self.assertFalse(r["complete"])
        self.assertEqual(a["token_ids"],V["anchors"]("sham"))
        self.assertEqual((a["state"]["stop_index"],a["correct_positions"]),(48,6))
        self.assertIn("birch_not_recovered",a["failures"])
        self.assertEqual(r["pending"],list(range(3,9)))
        c.emit(3)
        with self.assertRaisesRegex(ValueError,"continued after failure"):
            c.replay()

    def test_real_loss_held(self):
        c = self.start()
        c.emit(0)
        c.emit(1)
        c.emit(2,c.study.correct("sham",7))
        f = c.replay()["cases"][2]["failures"]
        self.assertIn("supplemental_retention_hold",f)
        self.assertIn("incomplete_or_changed_format",f)

    def test_different_stop_and_no_stop(self):
        c = self.start()
        for j,token in enumerate((151643,198)):
            if j:
                c = Chain(self.root/"again",self.q)
            c.emit(0)
            c.emit(1)
            ids = c.study.correct("sham")
            ids[55] = token
            c.emit(2,ids)
            r = c.replay()["cases"][2]
            self.assertIn("ordinary_stop_changed",r["failures"])
            self.assertEqual(r["stop"],None if j else 151643)

    def test_early_evidence_preserved(self):
        c = self.start()
        c.emit(0)
        c.emit(1)
        ids = c.study.correct("sham")
        ids[1] = 21 if ids[1]!=21 else 22
        c.emit(2,ids)
        row = c.study.seal(c.root,c.pin,self.root/"early")["cases"][2]
        self.assertEqual(row["first_difference_from_order"],1)
        self.assertEqual(row["first_difference_callback_ns"],row["callback_ns"][1])
        self.assertTrue({"state_mismatch","prefix_shift"}<=set(row["failures"]))

    def test_wrong_parent_evidence_or_reused_cli(self):
        c = self.start()
        with self.assertRaises(ValueError):
            s["negative"](self.q.study,self.q.root,self.q.pin,"d"*64)
        for h in (c.study.question,c.study.keys,c.study.values):
            with self.assertRaises(ValueError):
                c.study.plan({"k32":h["binary"]})

    def test_no_history_bypass_on_source_drift(self):
        c = self.start()
        c.emit(0)
        c.emit(1)
        c.emit(2,edit=lambda r,t:r["generated_history"].update(changed_v=[0]*63))
        self.assertEqual(c.replay()["cases"][2]["failures"],["no_witness"])

    def test_after_stop_anchor(self):
        c = self.start()
        ids = V["anchors"]("sham")
        ids[63] = 23 if ids[63]!=23 else 22
        c.emit(0,ids)
        self.assertIn("anchor_drift",c.replay()["failures"][0]["codes"])

    def test_prior_drift(self):
        c = self.start()
        c.emit(0,edit=lambda r,t:Q["change_plane"](r,"final",12))
        self.assertIn("prior_state_drift",c.replay()["failures"][0]["codes"])

    def test_bad_guard(self):
        c = self.start()
        c.emit(0,edit=lambda r,t:t["before"].update(gpu_busy_pct=16))
        with self.assertRaisesRegex(ValueError,"prelaunch load"):
            c.replay()

    def test_peak(self):
        c = self.start()
        c.emit(0,edit=lambda r,t:r["generated_history"].update(mlx_prefill_peak_bytes=12<<30))
        self.assertIn("high_water",c.replay()["failures"][0]["codes"])


class Invariants(unittest.TestCase):
    def rows(self):
        result = []
        for mode in V["MODES"]:
            row = convert(F["helpers"]["fixture"]("sham",mode),"sham",mode)
            row.update(ttft_s=.5,first_text_s=.51,decode_tps=63)
            result.append(row)
        return result

    def test_word_and_address_coverage(self):
        self.assertEqual((R["PAYLOAD"],R["WITNESS"]),(10321920,10485760))
        slots = set()
        for step in range(63):
            slots.add(63*64+step)
            self.assertEqual(set(range(32704,32704+step)),
                             {t for t in range(32703,32705+step) if t>=32704 and t+1<32705+step})
            for col in range(step+2):
                slots.add(step*64+col)
                if col in (0,step+1):
                    continue
                for part in (0,1):
                    for head in range(8):
                        shader = ((col-1)*2048+part*1024+head*128+4*(step%32)+step//32)*2
                        host = (col-1)*4096+part*2048+head*256+8*(step%32)+2*(step//32)
                        self.assertEqual(shader,host)
                        self.assertLess(host+1,63*4096)
        self.assertEqual(len(slots),63+sum(range(2,65)))
        self.assertEqual((R["PAIRS"],R["BOUNDARY"]),(624960,40320))

    def test_layout_or_dependency_error(self):
        base = self.rows()
        self.assertTrue(R["compare"]("sham",*base)["controls_match"])
        for i,path,value in [
            (0,("witness_bytes",),1),(1,("sidecar_bytes",),0),(2,("first_decode",),32703),
            (2,("last_decode",),32767),(1,("prior_pairs",),624959),(2,("boundary_pairs",),0),
            (1,("changed_k",1),1),(2,("changed_k",0),1),(2,("changed_v",1),321),
            (2,("changed_k",2),False),(1,("first_generated",),h("bad")),(2,("first_packed",),h("bad")),
            (2,("consumed",),h("bad")),(2,("first_boundary",),h("bad")),
            (2,("layer_zero",45),h("changed")),(2,("mode",),"shadow"),(1,("prompt_sha256",),h("bad")),
            (2,("witness",),base[1]["generated_history"]["witness"]),
            (2,("changed_v",),[0]*48+[1]*15)]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                rows = deepcopy(base)
                p = rows[i]["generated_history"]
                for key in path[:-1]:
                    p = p[key]
                p[path[-1]] = value
                R["compare"]("sham",*rows)
        for i,k,j in ((1,"final",45),(2,"prefill",219),(2,"final",5)):
            with self.assertRaises(ValueError):
                rows = deepcopy(base)
                Q["change_plane"](rows[i],k,j)
                R["compare"]("sham",*rows)

    def test_early_change(self):
        for i in (0,1):
            a,b,_ = self.rows()
            ids = a["token_ids"].copy()
            ids[i] = 17 if ids[i]!=17 else 20
            c = convert(F["helpers"]["fixture"]("sham","bf16",ids),"sham","bf16")
            c.update(ttft_s=.5,first_text_s=.51,decode_tps=63)
            with self.assertRaisesRegex(ValueError,"before eligible"):
                R["compare"]("sham",a,b,c)

    def test_clocks(self):
        for tick in (0,17,63):
            rows = self.rows()
            rows[2]["callback_ns"][tick] += 17000000
            with self.assertRaises(ValueError):
                R["compare"]("sham",*rows)
        rows = self.rows()
        rows[2]["first_text_s"] = .54
        with self.assertRaisesRegex(ValueError,"first digit visibility"):
            R["compare"]("sham",*rows)

    def test_no_assistance(self):
        for name in S["TEMPLATES"]:
            text = (HERE/name).read_text()
            self.assertFalse(any(x in text for x in ("sham","Birch","Elm","Hazel","151645","151643","teacher")))
        check = s["bind"](s["invoke"],subprocess=SimpleNamespace(Popen=lambda a,env:env))
        for mode in V["MODES"]:
            env = check([],env=dict(OS_EARLY_KEYS=mode))
            self.assertEqual(env,dict(OS_GENERATED_HISTORY=mode,OS_REQUIRE_POWER="1"))
        for env in ({},dict(OS_EARLY_KEYS="invalid"),dict(OS_EARLY_KEYS="reference",OS_GENERATED_HISTORY="bf16")):
            with self.assertRaises(ValueError):
                check([],env=env)
        with self.assertRaises(ValueError):
            V["authorize"]("sham",b"[]")

    def test_optional_stage(self):
        if PARENT is None:
            self.skipTest("optional pinned --parent source")
        original,prior = s["O"]["stage"]["render"]("k32",PARENT)
        new,receipt = S["render"](PARENT)
        self.assertEqual(digest(prior),S["base"]["ORDER"])
        self.assertEqual(digest(receipt),s["STAGE"])
        self.assertEqual(s["parse"](receipt)["prompts"],{"32704/"+k:v for k,v in V["PROMPTS"].items()})
        reader = S["KIT"]+"PromptReader.swift"
        hdr = S["BASE"]+"Metal/LongContext.hpp"
        mm = S["BASE"]+"Metal/MetalBackend.mm"
        self.assertTrue(new[hdr].startswith(original[hdr].split(b')metal";')[0]))
        self.assertEqual(new[reader].split(b"// Cache arrays own")[0].split(b"final class PromptReader {")[-1]
                         .split(b"private(set) var historyProof: [String: Any]?\n")[-1].split(b"        guard prompt.count == 32704")[0],
                         original[reader].split(b"final class PromptReader {")[-1].split(b"        // Cache arrays own")[0])
        self.assertIn(b"t >= 32704u && t + 1u < length",new[hdr])
        self.assertIn(b"dispatch(captureHistory, {keys,values,input,PARAM(position)",new[mm])
        self.assertEqual(new[mm].count(b"dispatch(append4,"),1)
        self.assertLess(new[mm].index(b"dispatch(append4,"),new[mm].index(b"dispatch(captureHistory,"))
        self.assertIn(b"Ref(historyRows, i * 258048u), Ref(historyVisits, i * 262144u)",new[mm])
        self.assertEqual(new[mm].count(b"dispatch(argmax,"),1)
        self.assertEqual(new[mm].count(b"dispatch(pass2,"),1)
        self.assertEqual(new[mm].count(b"dispatch(share ? attention4GQA5 : attention4,"),1)


if __name__=="__main__":
    p = ArgumentParser(add_help=False)
    p.add_argument("--parent",type=Path)
    a,rest = p.parse_known_args()
    PARENT = a.parent
    unittest.main(argv=[__file__,*rest])
