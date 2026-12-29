"""Synthetic, no subprocess or system probes. Exercise the actual supervised loop."""
import json
from pathlib import Path
import runpy
from subprocess import SubprocessError, TimeoutExpired
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

HERE = Path(__file__).resolve().parent
W = runpy.run_path(str(HERE/"observer.py"))
bind, enc, digest = (W[k] for k in ("bind", "encode", "digest"))
SRC = HERE.parents[1]/"Review/Research"
for name, pin in W["PINS"].items():
    if digest((SRC/name).read_bytes()) != pin:
        raise ValueError("unexpected source")
R = runpy.run_path(str(SRC/"ProjectRecallTrial/study.py"))
PIN, BINARY = "a"*64, "b"*64


class Fixture:
    """Inject in-memory counters, workload and subprocess at the two host boundaries."""
    def __init__(self, home, *faults):
        self.f = set(faults)
        self.home = home
        self.root = home/"attempt"
        self.root.mkdir()
        self.path = home/"sidecar"
        self.now = 90.
        self.calls = []
        self.stage = "pre"
        self.waits = self.swaps = 0
        self.raw = b'[7]'
        self.data = {(32704, "original"): [self.raw]}
        self.old = {}
        self.lib = dict(reg=dict(inspect=self.inspect),
                        assets=dict(inputs_sha256={}, checkpoint_sha256=PIN),
                        driver=dict(system_swaps=self.swap, power=self.power,
                                    observe=self.observe, platform=lambda: "inert"),
                        classic=dict(estimate=lambda x:x["size"]), parse=json.loads,
                        observed_exit=self.exit_poll)
        self.job = dict(index=0, name="original", mode="stock", group="k32", n=32704,
                        prompt_file_sha256=digest(self.raw), command=["probe","synthetic"])

    def swap(self):
        self.calls.append("swap")
        self.swaps += 1
        if self.stage == "poll" and "counter" in self.f:
            raise OSError("secret")
        return 300 + int(self.swaps > 1 and self.stage+"_swap" in self.f)

    def power(self):
        self.calls.append("power")
        if self.stage == "poll" and "ac_error" in self.f:
            raise OSError("secret")
        return "Battery Power" if self.stage+"_ac" in self.f else "AC Power"

    def inspect(self, model, cli):
        self.calls.append("attest")
        return dict(self.lib["assets"], binary_sha256=BINARY)

    def clock(self):
        self.calls.append("clock")
        return self.now

    def observe(self, pid, start):
        self.calls.append("sample")
        if "sampler_timeout" in self.f:
            raise TimeoutExpired("private", 7)
        if "sample" in self.f or "miss" in self.f and self.waits==3:
            raise ValueError("secret")
        return dict(seconds=self.now-start, size=(12<<30 if "resident" in self.f else 1))

    def exit_poll(self, child, path):
        self.calls.append("exit_poll")
        return "miss" in self.f and child.wait(timeout=.25)==0

    def launch(self, cmd, *, env, stdout, **kwargs):
        self.calls.append("launch")
        assert (self.root/"00.attempt.json").is_file()
        assert env["OS_RECALL_KEYS"]=="stock" and "OS_LAYER_HISTORY" not in env
        assert env["OS_REQUIRE_POWER"]==env["OS_LOCAL_M5_QUEUE"]==env["OS_CORE_QUEUE"]=="1"
        assert self.calls.count("launch")==1
        if "launch" in self.f:
            raise OSError("secret")
        self.stage = "poll"
        stdout.write(b'{"prompt_ids":[7],"text":"synthetic"}')
        self.returncode, self.pid = None, 42
        return self

    def __enter__(self):
        return self

    def __exit__(self, *xs):
        self.calls.append("reap")
        self.stage = "post"
        if "reap" in self.f:
            raise OSError("secret")
        if self.returncode is None:
            self.returncode = -9

    def poll(self):
        self.calls.append("poll")
        return self.returncode

    def kill(self):
        self.calls.append("kill")
        if "kill" in self.f:
            raise OSError("secret")

    def wait(self, *, timeout):
        self.calls.append(("wait",timeout))
        self.waits += 1
        if "cancel" in self.f:
            raise InterruptedError
        if timeout==.75 and self.waits <= (3 if "miss" in self.f else 2):
            self.now += 360 if "timeout" in self.f else (1.51 if "gap" in self.f else .75)
            raise TimeoutExpired("private", timeout)
        self.now += .125
        if "deadline" in self.f:
            self.now = 450.
        if "over" in self.f:
            self.now = 450.125
        self.returncode = 3 if "exit" in self.f else 0
        return self.returncode

    def collect(self, root, pin):
        return dict(jobs=[self.job], registered_cli={"k32":BINARY}, host="inert"), [], {}, PIN, 0

    def response(self, *args):
        pass

    def validate(self, kept, trace, *args):
        if trace["swapouts"]:
            raise ValueError("trace swapouts")
        if trace["power_end"] != "AC Power":
            raise ValueError("unexpected power change")
        if trace["elapsed_s"] > 360:
            raise ValueError("power or elapsed guard")
        if "gap" in self.f or "deadline" in self.f:
            raise ValueError("unobserved memory interval")
        return None, None, None

    def describe(self, *args):
        pass

    def replay(self, root, pin, partial):
        failure = root/"00.failure.json"
        return dict(plan_sha256=pin, evidence_sha256=digest(b"".join(self.files().values())),
                    first_failure=(dict(index=0,codes=[json.loads(failure.read_bytes())["code"]])
                                   if failure.exists() else None))

    def files(self):
        return {p.name:p.read_bytes() for p in sorted(self.root.iterdir())}

    def runtime(self):
        fake_os = NS(environ={"OS_REQUIRE_POWER":"1"},getenv=lambda k: "1")
        clock = NS(monotonic=self.clock, time_ns=lambda: round(1e9*self.now))
        proc = NS(Popen=self.launch, DEVNULL=None, TimeoutExpired=TimeoutExpired, SubprocessError=SubprocessError)
        g = dict(R["g"], capture=bind(R["g"]["capture"], time=clock, os=fake_os))
        idle = dict(cpu_idle_pct=[55,55], gpu_busy_pct=16 if "busy" in self.f else 0)
        layer = dict(R["L"], capture=bind(R["L"]["capture"], g=g, os=fake_os,
            O=dict(trusted=lambda *a:dict(pre_run_load=lambda:idle)),
            R=dict(R["R"],PROMPTS={"original":digest(self.raw)})))
        recall = bind(R["capture"], L=layer, subprocess=proc)
        execute = bind(R["execute"], g=dict(g,capture=recall), os=fake_os, lib=self.lib,
                       proof=lambda *a:{"k32":BINARY}, TemporaryDirectory=lambda **kw:TemporaryDirectory(dir=self.home),
                       shutil=NS(disk_usage=lambda x:NS(free=11<<30)))
        return dict(R, g=g, L=layer, capture=recall, execute=execute,
                    run=bind(R["run"], os=fake_os, execute=execute))

    def invoke(self, wrapped=True, post=None):
        r = self.runtime()
        op = W["supervised"](r, self.path, PIN, 0, post) if wrapped else r["run"]
        return op(self, self.root, PIN, 0, {"k32":self.home/"inert-stage/reader"}, self.home/"inert-model")


def replay(raw, evidence=None, post=False):
    return W["replay"](raw, PIN, 0, digest(raw), evidence=evidence, post_reap=post)


class TestObserver(unittest.TestCase):
    def fixture(self, *faults):
        temp = TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        return Fixture(Path(temp.name).resolve(), *faults)

    def run_pair(self, *faults, post=None):
        base, test = self.fixture(*faults), self.fixture(*faults)
        result = test.invoke(post=post)
        self.assertEqual(base.invoke(False),result)
        self.assertEqual(test.files(),base.files())
        self.assertEqual(test.calls, base.calls)
        buf = test.path.read_bytes()
        for private in (b"secret", b"private", b"synthetic", b"prompt", bytes(test.home)):
            self.assertNotIn(private, buf)
        view = replay(buf, result["evidence_sha256"], post is not None)
        self.assertFalse(view["admission"] or view["scoring"])
        return view["observations"]

    def test_unmodified_success_and_confirmed_terminal_poll(self):
        ok = self.run_pair()
        self.assertEqual((ok["polls"],ok["samples"],ok["kill_call"],ok["returncode"]), (2,2,"none",0))
        self.assertEqual(ok["findings"],[])
        missed = self.run_pair("miss")
        self.assertIs(missed["confirmed_exit_poll"],True)
        self.assertEqual(missed["samples"],2)
        self.assertEqual(missed["findings"],["poll_2.failed"])

    def test_active_short_circuit_at_exact_deadline(self):
        out = self.run_pair("timeout","poll_swap","poll_ac")
        self.assertEqual(out["guard_trigger"],"timeout")
        self.assertEqual(out["last_poll"][:3],[360,None,None])
        self.assertIn("poll_0.power",out["unknown"])
        self.assertIn("poll_0.swap",out["unknown"])
        self.assertEqual(out["kill_call"],"returned")
        self.assertTrue(out["reap_observed"])
        self.assertEqual(out["returncode"],-9)

    def test_swap_and_ac_distinguished(self):
        swap = self.run_pair("poll_swap","poll_ac")
        self.assertEqual(swap["guard_trigger"],"swap_changed")
        self.assertEqual(swap["last_poll"][:3],[.75,1,None])
        power = self.run_pair("poll_ac")
        self.assertEqual(power["guard_trigger"],"non_ac")
        self.assertEqual(power["last_poll"][:3],[.75,0,False])

    def test_overlapping_measured_conditions_and_final_deadline(self):
        pre = self.run_pair("pre_swap","pre_ac")
        self.assertEqual(pre["findings"],["pre.swap_increased","pre.non_ac"])
        self.assertEqual(pre["spawn"],"none")
        post = self.run_pair("post_swap","post_ac","over")
        self.assertEqual(post["findings"],["post.timeout","post.swap_increased","post.non_ac","sample_gap"])
        self.assertEqual(self.run_pair("deadline")["findings"],["sample_gap"])
        self.assertEqual(self.run_pair("gap")["findings"],["sample_gap"])

    def test_separate_optional_post_reap_only(self):
        after = (lambda:451.,lambda:302,lambda:"Battery Power")
        out = self.run_pair("timeout",post=after)
        self.assertEqual(out["after_reap_only"],["later.swap_increased","later.non_ac"])
        self.assertEqual(out["findings"],["poll_0.timeout"])
        self.assertEqual(out["after_reap"],[361,2,False,361])
        calls = []
        def fail():
            calls.append(1)
            raise OSError("secret")
        post = (fail,fail,fail)
        for faults in ((),("pre_ac",),("timeout","reap"),("cancel",)):
            self.assertIsNone(self.run_pair(*faults,post=post)["after_reap"])
        self.assertEqual(calls,[])
        self.assertEqual(self.run_pair("poll_swap",post=post)["after_reap_unknown"],
                         ["later.swap","later.power","later.window"])

    def test_counter_and_sampling_errors(self):
        for fault, key in (("counter","poll_swap.unavailable"),("ac_error","poll_power.unavailable"),
                           ("resident","poll_0.resident"),("sample","poll_0.unconfirmed_sample"),
                           ("sampler_timeout","poll_0.sampler_timeout")):
            result = self.run_pair(fault)
            self.assertIn(key,result["findings"])
            self.assertEqual(result["kill_call"],"returned")
            self.assertIsNone(result["guard_trigger"])

    def test_cancellation_and_cleanup_errors(self):
        self.assertEqual(self.run_pair("cancel")["handler"],"interrupted")
        self.assertEqual(self.run_pair("exit")["returncode"],3)
        self.assertEqual(self.run_pair("launch")["spawn"],"requested")
        self.assertEqual(self.run_pair("busy")["spawn"],"none")
        self.assertEqual(self.run_pair("poll_swap","kill")["kill_call"],"attempted")
        lost = self.run_pair("timeout","reap")
        self.assertEqual(lost["cleanup"],"attempted")
        self.assertFalse(lost["reap_observed"])
        self.assertEqual(lost["guard_trigger"],"timeout")

    def test_torn_receipts_do_not_report_reap(self):
        f = self.fixture("timeout")
        f.invoke()
        h, marker, last = f.path.read_bytes().splitlines(True)
        for data in (h,h+marker,h+marker+last[:-1]):
            out = replay(data)
            self.assertEqual(out["status"],"truncated")
            self.assertIsNone(out["observations"])
        interrupted = replay(h+marker+enc(dict(json.loads(last),parent=None)))
        self.assertEqual(interrupted["status"],"unresolved_parent")
        self.assertRaises(ValueError,replay,h[:-1])
        self.assertRaises(FileExistsError,f.invoke)

    def test_no_unapproved_slot_or_writes_to_study(self):
        f = self.fixture()
        for path,i in ((f.path,1),(f.root/"forbidden",0),(f.path,0)):
            op = W["supervised"](f.runtime(),path,PIN,0)
            self.assertRaises(ValueError,op,f,f.root,PIN,i,{},f.home)
        self.assertEqual(f.calls,[])
        self.assertEqual(f.files(),{})
        self.assertFalse(f.path.exists())

    def test_before_capture_refusal(self):
        f = self.fixture()
        f.job["mode"] = "disabled"
        result = f.invoke()
        view = replay(f.path.read_bytes(),result["evidence_sha256"])
        self.assertEqual(view["status"],"before_capture_stop")
        self.assertIsNone(view["observations"])
        self.assertFalse(f.calls)

    def test_joins_and_rehashed_tampering(self):
        f = self.fixture("timeout")
        e = f.invoke()["evidence_sha256"]
        raw = f.path.read_bytes()
        self.assertRaises(ValueError,replay,raw,"0"*64)
        self.assertRaises(ValueError,replay,raw,None)
        self.assertRaises(ValueError,replay,raw,e,True)
        for original, index, sha in ((PIN,0,PIN),(PIN,1,digest(raw)),("c"*64,0,digest(raw))):
            self.assertRaises(ValueError,W["replay"],raw,original,index,sha,evidence=e)
        h, marker, last = raw.splitlines(True)
        for field,value in (("polls",[[360.,0,True,"ok",360.,None]]),
                            ("polls",[[359.,0,True,"none",None,None]]),
                            ("code",True),("later",[361.,5,False,362.]),("unknown",1)):
            changed = json.loads(last)
            changed["data"][field] = value
            self.assertRaises(ValueError,replay,h+marker+enc(changed),e)
        for bad in (raw+last,h+last,raw+b"x"):
            self.assertRaises(ValueError,replay,bad,e)


if __name__ == "__main__":
    unittest.main()
