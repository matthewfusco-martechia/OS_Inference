"""CPU fixtures only. No registration, checkpoint, executable, queue or child process."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
s = runpy.run_path(str(HERE/"study.py"))
helpers = runpy.run_path(str(HERE.parent/"ProjectEarlyRetrieval/test_review.py"))
N, O, V, G = (s[k] for k in ("N","O","V","g"))
encode, digest, write = (s[k] for k in ("encode","digest","write"))
BINARY = {"k32":"f"*64}
TOKENIZER = None


def collector_stub(study,cli,model,job,binary,previous,temp):
    # bind() supplies a local double. This file does not import subprocess.
    return subprocess.Popen([cli],env={"OS_CORE_QUEUE":"1"},stdin=subprocess.DEVNULL)


class Alphabet:
    def decode(self,ids,skip_special_tokens=True):
        return "".join(str(t-15) if 15<=t<=24 else " " if t==220 else
                       "" if t in (151643,151645) and skip_special_tokens else "_" for t in ids)


class FixtureStudy(s["Study"]):
    """Artificial prompt IDs are unrelated to the real hash. Skip only their second check."""
    def __init__(self):
        self.lib,self.tok,self.after = O["lib"],Alphabet(),0
        self.data = {(N,name):(encode([k]*N)[:-1],None,None,None) for k,name in enumerate(s["CASES"])}
        self.codes,original = O["prior"]["records_for_seed"](O["SEED"])
        self.orders = {}
        for name,j in zip(O["CASES"],(1,7,4),strict=True):
            order = list(original)
            order[1],order[j] = order[j],order[1]
            self.orders[name] = order
        self.old = self.order_plan = dict(objects=["1"*64]*20,inputs={},registered_cli={},
                host=self.lib["classic"]["HOST"],checkpoint=V["kv"]["CHECKPOINT"])

    def describe(self,job,row,proc):
        # The real checker tests the raw prompt hash in V.verify. Here we use a
        # redacted row after the original prompt/response reconstruction.
        return super().describe(job,dict(row,prompt_ids=None,text=None),proc)

    def correct(self,name,count=8):
        text = " ".join(self.codes[k] for k in self.orders[name][:count])
        return [220 if c==" " else int(c)+15 for c in text]+[151645]+[198]*(63-len(text))


class Records(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.tmp/"synthetic"
        self.root.mkdir()
        self.study = FixtureStudy()
        self.plan = self.study.plan(BINARY)
        self.pin = self.previous = digest(encode(self.plan))
        write(self.root/"plan.json",encode(self.plan))

    def emit(self,i,ids=None,change=None):
        job = self.plan["jobs"][i]
        name,mode = job["name"],job["mode"]
        if mode=="bf16" and ids is None:
            ids = self.study.correct(name)
        row = helpers["fixture"](name,mode,ids)
        row.update(prompt_ids=s["parse"](self.study.data[N,name][0]),ttft_s=.5,first_text_s=.51,
                   decode_tps=63,resident_bytes=100,phys_footprint_peak_bytes=101)
        meter = dict(dirty_bytes=0,swapped_or_compressed_bytes=0,clean_bytes=100,
                     reclaimable_bytes=0,resident_bytes=100,wired_bytes=0)
        trace = dict(index=i,previous_sha256=self.previous,command=job["command"],binary_sha256=BINARY["k32"],
                     checkpoint_sha256=V["kv"]["CHECKPOINT"],preflight_swapouts=0,
                     spawn_ns=(10*i+1)*10**9,power_start="AC Power",power_end="AC Power",
                     elapsed_s=2,wall_s=2,swapouts=0,attempted=2,sampled_peak_bytes=100,missed=[],exit_poll=False,
                     samples=[dict(rows={"TOTAL":meter,"mapped file":meter},seconds=t) for t in (.75,1.5)])
        if change:
            change(row,trace)
        row["text"] = self.study.tok.decode(row["token_ids"])
        raw = G["swift"](row)
        trace["result_sha256"] = digest(raw)
        write(self.root/f"{i:02}.attempt.json",encode(dict(plan=self.pin,index=i,previous=self.previous)))
        write(self.root/f"{i:02}.result.json",G["substitute"](raw,row,G["EMPTY"]))
        write(self.root/f"{i:02}.trace.json",encode(trace))
        self.previous = digest(encode(trace))

    def through(self,limit):
        for i in range(limit):
            self.emit(i)

    def replay(self):
        return self.study.replay(self.root,self.pin)

    def test_complete_chain(self):
        self.through(9)
        report = self.replay()
        self.assertTrue(report["complete"])
        self.assertFalse(report["release_qualified"] or report["timing_eligible"] or report["eligible_for_unseen"])
        self.assertEqual([r["correct_positions"] for r in report["cases"]],[6,6,8,7,7,8,8,8,8])
        self.assertEqual([t["comparison"]["first_difference"] for t in report["triplets"]],[42,48,57])
        self.assertEqual(report["triplets"][0]["quality"]["changes"]["official"]["gained"],["Birch","Elm"])
        self.assertEqual(report["triplets"][0]["quality"]["changes"]["anywhere"]["gained"],["Birch"])
        with self.assertRaises(ValueError):
            self.study.replay(self.root,self.pin,"0"*64)

    def test_failed_sham_seals_and_halts(self):
        self.through(2)
        self.emit(2,V["anchors"]("sham"))
        out = self.tmp/"copy"
        result = self.study.seal(self.root,self.pin,out)
        self.assertFalse(result["complete"])
        self.assertIn("birch_not_recovered",result["failures"][0]["codes"])
        self.assertIn("no_positional_gain",result["failures"][0]["codes"])
        self.assertFalse(result["triplets"][0]["accepted"])
        self.assertEqual(result["pending"],list(range(3,9)))
        self.assertEqual(result,self.study.replay(out,self.pin,result["evidence_sha256"]))
        for i in range(3):
            row = s["parse"]((out/f"{i:02}.result.json").read_bytes())
            self.assertIsNone(row["text"])
            self.assertIsNone(row["prompt_ids"])
            self.assertEqual(row["token_ids"],V["anchors"]("sham"))
        self.assertNotIn(str(self.tmp),encode(result).decode())
        self.emit(3)
        with self.assertRaisesRegex(ValueError,"continued after failure"):
            self.replay()

    def test_omitted_elm_held_separately(self):
        self.through(2)
        self.emit(2,self.study.correct("sham",7))
        r = self.replay()
        self.assertEqual(r["failures"][0]["codes"],["supplemental_retention_hold"])
        self.assertEqual(r["cases"][2]["correct_positions"],7)
        self.assertEqual(r["triplets"][0]["quality"]["changes"]["anywhere"]["lost"],["Elm"])

    def test_unchanged_original_stops(self):
        self.through(5)
        self.emit(5,V["anchors"]("original"))
        self.assertEqual(self.replay()["failures"],[{"index":5,"codes":["no_positional_gain"]}])

    def test_exact_exchange_loss(self):
        self.through(8)
        self.emit(8,self.study.correct("exchange",7))
        reasons = self.replay()["failures"][0]["codes"]
        self.assertTrue({"strict_loss","format_loss","official_loss","raw_slot_loss"} <= set(reasons))

    def test_exchange_exact_but_not_stopped(self):
        self.through(8)
        ids = self.study.correct("exchange")
        ids[55:] = [220]*9
        self.emit(8,ids)
        report = self.replay()
        self.assertTrue(report["cases"][-1]["exact"])
        self.assertIn("ordinary_stop_changed",report["failures"][0]["codes"])

    def test_shadow_after_stop(self):
        self.through(1)
        self.emit(1,change=lambda r,t:r["token_ids"].__setitem__(63,22))
        result = self.replay()
        self.assertEqual(result["failures"][0]["codes"],["anchor_drift"])
        self.assertEqual(result["cases"][1]["token_ids"][-1],22)

    def test_rehashed_shadow_final_plane(self):
        self.through(1)
        self.emit(1,change=lambda r,t:helpers["change_plane"](r,"final",239))
        self.assertEqual(self.replay()["failures"][0]["codes"],["shadow_kv"])

    def test_rehashed_candidate_prompt(self):
        self.through(2)
        self.emit(2,change=lambda r,t:helpers["change_plane"](r,"prefill",5))
        self.assertEqual(self.replay()["failures"][0]["codes"],["prompt_kv"])

    def test_witness_disagreement(self):
        self.through(2)
        self.emit(2,change=lambda r,t:r["early_keys"].update(sample_sha256="1"*64))
        self.assertEqual(self.replay()["failures"][0]["codes"],["witness"])

    def test_control_first_id_wrong(self):
        self.emit(0,change=lambda r,t:r["token_ids"].__setitem__(0,16))
        self.assertEqual(self.replay()["failures"][0]["codes"],["first_id"])

    def test_memory_gate(self):
        def high(r,t):
            t["sampled_peak_bytes"] = 12 << 30
            t["samples"][0]["rows"]["TOTAL"]["wired_bytes"] = 12 << 30
        self.emit(0,change=high)
        self.assertEqual(self.replay()["failures"][0]["codes"],["memory"])

    def test_process_guard_and_privacy(self):
        self.emit(0)
        raw = (self.root/"00.result.json").read_bytes()
        trace = s["parse"]((self.root/"00.trace.json").read_bytes())
        for edits in (dict(wall_s=3),dict(swapouts=1),dict(previous_sha256="1"*64),dict(power_end="Battery Power"),
                      dict(elapsed_s=4,wall_s=4),dict(private_path="unexpected"),dict(result_sha256="0"*64)):
            with self.subTest(fields=list(edits)),self.assertRaises(ValueError):
                self.study.validate(raw,dict(trace,**edits),self.plan["jobs"][0],BINARY["k32"],self.pin,0)
        tokens = V["anchors"]("sham")
        tokens[-6:] = [15+int(c) for c in self.study.lib["work"]["SECRETS"]["agent_b"]]
        with self.assertRaisesRegex(ValueError,"foreign marker"):
            O["grade"](self.study.tok,tokens,self.study.codes,self.study.orders["sham"])

    def test_unfinished_not_sealable_and_no_retry(self):
        self.emit(0)
        with self.assertRaisesRegex(ValueError,"unfinished"):
            self.study.seal(self.root,self.pin,self.tmp/"out")
        write(self.root/"01.attempt.json",encode(dict(plan=self.pin,index=1,previous=self.previous)))
        self.assertEqual(self.replay()["failures"][0]["codes"],["interrupted"])
        write(self.root/"02.attempt.json",b"{}")
        with self.assertRaises(ValueError):
            self.replay()

    def test_wrong_mode_or_prompt(self):
        self.emit(0,change=lambda r,t:r["early_keys"].update(mode="shadow"))
        with self.assertRaisesRegex(ValueError,"early key fields"):
            self.replay()
        with self.assertRaisesRegex(ValueError,"unauthorized prompt"):
            V["authorize"]("sham",self.study.data[N,"sham"][0])

    def test_reordered_registration(self):
        self.plan["jobs"][0]["mode"] = "bf16"
        changed = encode(self.plan)
        (self.root/"plan.json").write_bytes(changed)
        with self.assertRaisesRegex(ValueError,"plan drift"):
            self.study.collect(self.root,digest(changed))

    def test_private_binding_sets_only_registered_mode(self):
        approved = []
        def authorize(name,raw):
            self.assertEqual(raw,self.study.data[N,name][0])
            approved.append(name)
        def receive(command,env,stdin):
            self.assertEqual((command,stdin),(["dummy"],-1))
            return env
        fake = SimpleNamespace(Popen=receive,DEVNULL=-1,TimeoutExpired=Exception,SubprocessError=Exception)
        self.assertIs(s["run"].__globals__["g"]["capture"],s["capture"])
        self.assertIsNot(G["capture"],s["capture"])
        wrapped = s["bind"](s["capture"],g={"capture":collector_stub},
                            V={"authorize":authorize},subprocess=fake)
        for job in self.plan["jobs"]:
            env = wrapped(self.study,"dummy",None,job,None,None,None)
            self.assertEqual(env,{"OS_CORE_QUEUE":"1","OS_EARLY_KEYS":job["mode"]})
        self.assertEqual(approved,[case for case,mode in s["SCHEDULE"]])
        with self.assertRaisesRegex(ValueError,"wrong invocation"):
            wrapped(self.study,"dummy",None,dict(job,mode="shadow"),None,None,None)

    def test_published_replay(self):
        if TOKENIZER is None:
            self.skipTest("pass --tokenizer for the original six-process order replay")
        real = s["Study"](TOKENIZER)
        self.assertEqual(real.orders,self.study.orders)
        self.assertEqual([digest(real.data[N,key][0]) for key in s["CASES"]],list(V["PROMPTS"].values()))


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--tokenizer",type=Path)
    args,extra = parser.parse_known_args()
    TOKENIZER=args.tokenizer
    unittest.main(argv=[__file__,*extra])
