"""Synthetic, CPU-only negative tests. No model, device, CLI or live counters."""
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from subprocess import TimeoutExpired


study = runpy.run_path(str(Path(__file__).with_name("kv_quality.py")))
encode,digest = study["encode"],study["digest"]
GIB = 1<<30


class Answers:
    def __init__(self,answers):
        self.answers = answers

    def decode(self,ids,skip_special_tokens):
        return self.answers[ids[0]]


def output(bits,prompt,ids):
    return dict(engine="oscilla-cpp-metal",prefill="mlx",kv_bits=bits,kv_allocated_bytes=study["ALLOCATED"][bits],
                dense_prefill=False,split_prefill=False,grouped_prefill=False,prefill_step=2048,
                reused_tokens=0,split_projections=0,overlapped_attention=0,token_ids=ids,
                prompt_ids=prompt,text="",ttft_s=40,first_text_s=40.01,decode_tps=21,
                resident_bytes=GIB,phys_footprint_peak_bytes=2*GIB)


def observation(job,raw,peak,previous):
    def sample(t,n):
        def columns(size):
            return dict(dirty_bytes=size,swapped_or_compressed_bytes=0,clean_bytes=0,
                        reclaimable_bytes=0,wired_bytes=0,resident_bytes=size)
        return dict(seconds=t,rows={"TOTAL":columns(n),"mapped file":columns(GIB)})
    return dict(index=job["index"],binary_sha256=study["CLI"],command=job["command"],
                result_sha256=digest(raw),previous_sha256=previous,
                checkpoint_sha256=study["assets"]["checkpoint_sha256"],
                preflight_swapouts=0,power_start="AC Power",power_end="AC Power",
                samples=[sample(t,peak if t==23 else 2*GIB) for t in range(1,45)],missed=[],attempted=44,
                exit_poll=False,elapsed_s=45,wall_s=45.01,swapouts=0,sampled_peak_bytes=peak,
                spawn_ns=(1+job["index"])*50*10**9)


def project(bits=4,peak=11*GIB):
    case = study["cases"]()["baseline"]
    job = study["plan"]()["jobs"][8 if bits==4 else 9]
    result = output(bits,[12]*32704,[33]*64)
    case["sha256"] = job["prompt_file_sha256"] = digest(encode(result["prompt_ids"]))
    raw = encode(result)
    prev = "e"*64
    return [result,observation(job,raw,peak,prev),job,case,raw,prev,0]


class CacheQuality(unittest.TestCase):
    def test_order_and_pins(self):
        spec = study["plan"]()
        self.assertEqual(len(spec["inputs"]),10)
        jobs = spec["jobs"]
        self.assertEqual([j["bits"] for j in jobs],[4,16,16,4,16,4,4,16]*2)
        self.assertEqual(len({j["prompt_file_sha256"] for j in jobs}),8)
        self.assertEqual([j["name"] for j in jobs[::2]],[
            "archive_dictionary","archive_logbook","held_out_dictionary","held_out_logbook",
            "baseline","agent_a","agent_b","chat"])
        for j,k in zip(jobs[::2],jobs[1::2]):
            self.assertEqual(j["prompt_file_sha256"],k["prompt_file_sha256"])
            self.assertEqual(j["command"][2:],["--kv-bits",str(j["bits"]),"--max-tokens","64"])
        with TemporaryDirectory() as temp:
            path = Path(temp)/"plan.json"
            path.write_bytes(encode(spec))
            self.assertEqual(study["registered"](path.parent,digest(path.read_bytes())),jobs)
            jobs.reverse()
            path.write_bytes(encode(spec))
            with self.assertRaises(ValueError):
                study["registered"](path.parent,digest(path.read_bytes()))

    def test_observed_exit(self):
        child = Mock()
        child.wait.return_value = 0
        with TemporaryDirectory() as temp:
            path = Path(temp)/"answer"
            receipt = encode(dict(token_ids=[100]*64))
            for data in (b"",b"[",encode([]),encode(dict(token_ids=[1]*63))):
                path.write_bytes(data)
                self.assertFalse(study["observed_exit"](child,path))
            child.wait.assert_not_called()
            path.write_bytes(receipt)
            self.assertTrue(study["observed_exit"](child,path))
            child.wait.assert_called_once_with(timeout=.25)
            child.wait.return_value = 1
            self.assertFalse(study["observed_exit"](child,path))
            child.wait.side_effect = TimeoutExpired("probe",.25)
            self.assertFalse(study["observed_exit"](child,path))
            def changed(timeout):
                path.write_bytes(receipt+b" ")
                return 0
            child.wait.side_effect = changed
            self.assertFalse(study["observed_exit"](child,path))

    def test_peaks(self):
        for bits,size in ((4,11),(16,17)):
            proc,_ = study["validate"](*project(bits,size*GIB))
            self.assertEqual(proc["sampled_peak_bytes"],size*GIB)
            self.assertEqual(proc["sampled_below_12_gib"],bits==4)
        with self.assertRaises(ValueError):
            study["validate"](*project(4,12*GIB))

    def test_process_rejections(self):
        args = project()
        for change in (dict(swapouts=1),dict(preflight_swapouts=1),dict(power_end="Battery Power"),
                       dict(spawn_ns=0),dict(wall_s=48),dict(elapsed_s=42,wall_s=42),
                       dict(binary_sha256="9"*64),dict(result_sha256="f"*64),dict(command=[]),
                       dict(checkpoint_sha256="b"*64),dict(sampled_peak_bytes=GIB),dict(index=7),
                       dict(unknown=True),dict(previous_sha256="0"*64),dict(samples=[]),
                       dict(missed=[44.85],attempted=45),dict(missed=[0.1],attempted=45,exit_poll=True)):
            with self.subTest(fields=list(change)), self.assertRaises(ValueError):
                study["validate"](args[0],dict(args[1],**change),*args[2:])
        args[1].update(missed=[44.85],attempted=45,exit_poll=True)
        proc,_ = study["validate"](*args)
        self.assertEqual(proc["possible_exit_polls"],1)
        args[1]["samples"][0]["rows"]["TOTAL"]["clean_bytes"] += 1
        with self.assertRaises(ValueError):
            study["validate"](*args)

    def test_bad_cli_data(self):
        row,_,job,case,*_ = project()
        for bad in (dict(kv_bits=16),dict(kv_allocated_bytes=0),dict(reused_tokens=1),
                    dict(grouped_prefill=True),dict(dense_prefill=True),dict(independent=[]),
                    dict(split_projections=2),dict(overlapped_attention=1),dict(ttft_s=False),
                    dict(prompt_ids=[15]*32704),dict(prompt_ids=[12]*32703),dict(token_ids=[11]*63),
                    dict(token_ids=[True]*64),dict(token_ids=[151936]*64),dict(token_ids=[0]*65)):
            with self.subTest(fields=list(bad)), self.assertRaises(ValueError):
                study["response"](dict(row,**bad),job,case)

    def test_guard_before_launch(self):
        with patch.dict(study["os"].environ,{"OS_LOCAL_M5_QUEUE":"1","OS_CORE_QUEUE":"0"}):
            with self.assertRaisesRegex(ValueError,"exclusive"):
                study["run"](None,None,None,None,None)

    def test_original_extraction(self):
        name = "archive_dictionary"
        job = study["cases"]()[name]
        codes,order = study["quality"]["prior"]["records_for_seed"](job["seed"])
        correct = " ".join(codes[i] for i in order)
        tok = Answers({1:"9"+correct,2:correct})
        values = {}
        for key,bits in ((1,4),(2,16)):
            row = output(bits,[],[key,151645]+[99]*62)
            proc = dict(sampled_peak_bytes=GIB,samples=44,possible_exit_polls=0)
            values[name,bits] = row,proc
        result = study["pair"](tok,name,job,values)
        self.assertEqual(result["cache4"]["correct_positions"],0)
        self.assertEqual(result["cache4"]["diagnostics"]["raw_slot_kind"][job["request_order"][1]],"correct")
        self.assertEqual(result["delta_correct"],8)
        self.assertEqual(set(result["changes"].values()),{"gained"})
        self.assertEqual(result["prediction_change"],"changed_visible_answer")

    def test_full_synthetic_raw_replay(self):
        # The synthetic fixture uses fixture-local prompt identities, never the
        # real manifest. The real registration is exercised independently above.
        items = study["cases"]()
        jobs = study["plan"]()["jobs"]
        tok = Answers({4:"123456",16:"654321"})
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root/"records"
            folder.mkdir()
            (folder/"plan.json").write_bytes(b'{"synthetic":true}\n')
            pin = previous = digest((folder/"plan.json").read_bytes())
            for job in jobs:
                index,bits = job["index"],job["bits"]
                prompt = [index//2]*32704
                case = items[job["name"]]
                if "path" in case:
                    case["sha256"] = digest(encode(prompt))
                else:
                    case["prompt_sha256"] = digest(encode(prompt)[:-1])
                job["prompt_file_sha256"] = study["stimulus"](case)
                row = output(bits,prompt,[bits,151645]+[32]*62)
                if job["name"]=="baseline":
                    row["token_ids"] = [4,151645]+[bits]*62
                raw = encode(row)
                trace = encode(observation(job,raw,(10 if bits==4 else 16)*GIB,previous))
                (folder/f"{index:02}.result.json").write_bytes(raw)
                (folder/f"{index:02}.trace.json").write_bytes(trace)
                previous = digest(trace)
            def fixture_answer(doc):
                return dict(prompt_sha256=items["archive_"+doc]["prompt_sha256"],token_ids=[4,151645]+[32]*62)
            fake = dict(cases=lambda:items,registered=lambda *_:jobs,
                        quality=dict(study["quality"],anchor=fixture_answer))
            with patch.dict(study["replay"].__globals__,fake):
                report = study["replay"](root,pin,tok)
                wrong = output(4,[0]*32704,[4,151645]+[32]*61+[33])
                with self.assertRaisesRegex(ValueError,"archived"):
                    study["response"](wrong,jobs[0],items["archive_dictionary"])
                self.assertEqual(report["trials"],16)
                self.assertEqual(report["by_workload"]["stations"]["fields"],32)
                self.assertEqual(report["by_workload"]["project"]["fields"],16)
                self.assertEqual(report["pairs"][4]["prediction_change"],"only_stop_or_later")
                self.assertFalse(report["release_qualified"])
                self.assertEqual(study["replay"](root,pin,tok,report["evidence_sha256"]),report)
                with self.assertRaises(ValueError):
                    study["replay"](root,pin,tok,"d"*64)
                raw = folder/"09.result.json"
                raw.write_bytes(raw.read_bytes()+b"\n")
                with self.assertRaises(ValueError):
                    study["replay"](root,pin,tok)


if __name__=="__main__":
    unittest.main()
