"""Only AC-02 published rows, invented grants and inert children."""
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parent
F = runpy.run_path(str(HERE/"replay.py"))
L = F["L"]


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = L["setup"]()
        stack = ExitStack()
        cls.policy = staticmethod(stack.enter_context(cls.data["policy"]()))
        cls.addClassCleanup(stack.close)

    def setUp(self):
        self.configure(3)

    def configure(self,i):
        self.i = i
        self.owner = F["FixtureOwner"](self.data,i)
        self.g = self.owner.grant
        self.d = F["Inert"](self.data)
        self.calls = []

    def refresh(self):
        for k in ("original","current"):
            self.g[k]["contract"] = L["digest"](dict(ticket=self.owner.ticket,call=self.g["call"]))

    def attempt(self,**kwargs):
        opts = dict(opt_in=True,owner=self.owner,driver=self.d)
        opts.update(kwargs)
        return L["attempt"](self.data,self.policy,self.i,**opts)

    def none(self,**kwargs):
        r = self.attempt(**kwargs)
        self.assertFalse(r["live_eligible"] or r["accepted_predictions"] or self.owner.active)
        self.assertEqual((r["spawn_attempts"],self.d.invocations),(0,0))
        return r

    def test_authority(self):
        self.assertEqual(self.none(opt_in=False)["reason"],"disabled")
        self.assertEqual(self.none(owner=None)["status"],"handoff")
        self.assertEqual(self.none(opt_in=1)["status"],"handoff")
        self.owner.grant = None
        self.assertEqual(self.none()["reason"],"no_paired_bounds")
        self.configure(3)
        self.g["original"] = None
        self.assertEqual(self.none()["status"],"handoff")
        self.configure(3)
        self.owner.fixture = False
        self.assertEqual(self.none()["status"],"aborted")

    def test_policy_rejections(self):
        for k,v,why in (("authorized",False,"Authority"),("serialized",False,"Authority"),
                        ("fallback",False,"MissingFallback"),("replay",False,"Scope"),
                        ("pressure",False,"Pressure"),("thermal",False,"Pressure"),
                        ("loaded",False,"Request"),("reused",1,"Request"),("forced",False,"Request"),
                        ("execution","K32","Model"),("checkpoint","unknown","Model"),
                        ("ram",16<<30,"UnknownDevice"),("power","Battery Power","UnknownDevice"),
                        ("out",1,"Request"),("page",4096,"Request"),("width",2044,"Request")):
            with self.subTest(k=k):
                self.configure(3)
                self.g["call"][k] = v
                self.refresh()
                self.assertEqual(self.none()["reason"],why)

    def test_scope(self):
        self.g["call"]["ceiling"] -= 1
        self.assertEqual(self.none()["reason"],"authority")
        for field in ("reservedConfig","reservedPrompt","config","binary","build"):
            self.configure(3)
            self.g["current"][field] = "changed"
            self.assertNotEqual(self.none()["action"],"Compare")
        self.configure(3)
        self.g["current"]["allocated"] -= 1024*46080
        self.assertEqual(self.none()["reason"],"Alternative")
        # Recognized logbook receipt in a dictionary slot.
        self.configure(3)
        self.owner.grant = self.g = F["simulated"](self.data,4)
        self.refresh()
        self.assertEqual(self.none()["status"],"aborted")

    def test_invalid_and_disjoint(self):
        for k,v in (("ceiling",12<<30),("ceiling",-1),("out",1<<32),("authorized",1),
                    ("tokenizer","n\0o")):
            self.configure(3)
            self.g["call"][k] = v
            self.refresh()
            self.assertEqual(self.none()["status"],"aborted")
        for k,v in (("ledger",8),("generation",2),("lease",5),("request",7),("zero",0)):
            self.configure(3)
            self.g["current"][k] = v
            self.assertEqual(self.none()["reason"],"Unconfirmed")
        self.configure(3)
        self.g["current"]["costs"][2][0] = 1
        self.assertEqual(self.none()["decision"]["current"]["status"],4)
        self.configure(3)
        self.g["current"]["costs"][2][0] = 99
        self.assertEqual(self.none()["reason"],"Ledger")

    def test_quota(self):
        for i in (3,13):
            n = 8192 if i==3 else 32704
            alloc = self.data["profiles"][n]["allocatedKV"]
            for cap,reason in (("kv","KvLimit"),("ceiling","TotalLimit")):
                self.configure(i)
                total = (8<<30)+(256+64+1536<<20)
                self.g["call"][cap] = alloc + 2560*46080 + (0 if cap=="kv" else total) - 1
                self.refresh()
                r = self.none()
                self.assertEqual(r["reason"],reason)
                self.assertEqual(r["decision"]["current"]["extra_kv"],45<<20)
            self.configure(i)
            peak = self.data["profiles"][n]["peakBytes"]
            self.g["current"]["costs"][-1][1] = peak-alloc-(8<<30)-(256<<20)-1
            self.assertEqual(self.none()["reason"],"InsufficientBound")

    def test_stale_before_and_during_prepare(self):
        self.g["current"]["expires"] = time.monotonic_ns()
        self.assertEqual(self.none()["reason"],"Unconfirmed")
        for k in ("original","current"):
            self.configure(3)
            start = self.g[k]["issued"]
            self.g[k]["expires"] = start+3
            self.d.run = lambda job,spawn:spawn(lambda:self.calls.append("bad"))
            ticks = iter(start+n for n in (0,1,2,3,4))
            self.assertEqual(self.none(now=lambda:next(ticks))["reason"],"commit")
            self.assertFalse(self.calls)
        self.configure(3)
        self.owner.revoked = True
        self.d.run = lambda job,spawn:spawn(lambda:self.calls.append("bad"))
        self.assertEqual(self.none()["reason"],"commit")
        self.assertFalse(self.calls)

    def test_burned_index(self):
        def run(job,spawn):
            spawn(lambda:self.calls.append(1))
            spawn(lambda:self.calls.append(2))
        self.d.run=run
        r=self.attempt()
        self.assertEqual((r["status"],r["spawn_attempts"],self.calls),("aborted",1,[1]))
        self.assertEqual(self.none()["reason"],"authority")
        self.assertEqual(self.calls,[1])

    def test_observation_abort(self):
        for key,val in (("marker",[]),("token_ids",[0]*64),("cache_bits",16),("reused_tokens",1),
                        ("cache_allocated_bytes",0),("swapouts_pages",1),("binary_sha256","0"*64),
                        ("prompt_sha256","0"*64),("active_bytes",1),("completed",False)):
            self.configure(3)
            def bad(job,spawn):
                spawn(lambda:self.calls.append(1))
                entry=deepcopy(self.data["entries"][job["ticket"]["name"]])
                entry["row"][key]=val
                return entry
            self.d.run=bad
            r=self.attempt()
            self.assertEqual((r["status"],r["spawn_attempts"],self.calls),("aborted",1,[1]))
            self.assertNotIn("token_ids",r["observed"])
            self.assertFalse(r["accepted_predictions"])

    def test_child_failure(self):
        def fail():
            self.calls.append(1)
            raise RuntimeError("private error")
        self.d.run = lambda job,spawn:spawn(fail)
        r = self.attempt()
        self.assertEqual((r["status"],r["spawn_attempts"],self.calls),("aborted",1,[1]))
        self.assertNotIn("private error",json.dumps(r))
        self.assertTrue(self.owner.spent)
        self.assertFalse(self.owner.active)

    def test_boundaries_before_spawn(self):
        gate = self.data["driver"]["Boundary"]
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            exe,ids = Path(tmp)/"inert", Path(tmp)/"ids.json"
            exe.write_bytes(b"never execute")
            ids.write_bytes(b"[1,2]")
            cmd = [exe,"probe",ids,"--max-tokens","64","--kv-bits","4"]
            for bad in ("length","argv","ids","binary"):
                pin = sha256(exe.read_bytes()).hexdigest()
                b = gate(exe,"bad" if bad=="binary" else pin,3 if bad=="length" else 2,
                         L["digest"]([1,3] if bad=="ids" else [1,2]),
                         lambda f:self.calls.append(1),lambda:None)
                with self.assertRaises(ValueError):
                    b.Popen(cmd+["--split-prefill"] if bad=="argv" else cmd,stdout=None)
        self.assertFalse(self.calls)

    def test_real_argument_chain_cannot_bypass_boundary(self):
        # The real probe construction must hit this fence. No model, preflight
        # metrics, hardware or even a shell is used here.
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            exe,ids = Path(tmp)/"not_executable", Path(tmp)/"ids.json"
            exe.write_bytes(b"test")
            ids.write_bytes(b"[5,8]")
            def stop(f):
                self.calls.append(1)
                raise PermissionError("expired lease")
            backend = self.data["driver"]["Boundary"](
                exe,sha256(exe.read_bytes()).hexdigest(),2,L["digest"]([5,8]),stop,lambda:None)
            ctx = runpy.run_path(str(L["S"]/"long_context.py"))
            cmp = ctx["compare"]
            cmp["native"].__globals__["CLI"] = exe
            cmp["run"].__globals__["subprocess"] = backend
            from types import SimpleNamespace
            cmp["run"].__globals__["tempfile"] = SimpleNamespace(
                TemporaryFile=lambda:tempfile.TemporaryFile(dir=tmp))
            with self.assertRaises(PermissionError):
                cmp["native"](ids,64,"--kv-bits","4")
            self.assertEqual(self.calls,[1])
            self.assertTrue(backend.used)

    def test_clock_and_terminal_revocation(self):
        for mode in ("clock","lost"):
            self.configure(3)
            def altered(job,spawn):
                spawn(lambda:self.calls.append(1))
                rec = deepcopy(self.data["entries"][job["ticket"]["name"]])
                if mode=="clock":
                    rec["clock"]["end_unix"] += 1
                else:
                    self.owner.revoked=True
                return rec
            self.d.run=altered
            r=self.attempt()
            self.assertEqual((r["status"],self.calls,r["reason"]),("aborted",[1],"observation"))
            self.assertFalse(r["accepted_predictions"])
            self.assertNotIn("token_ids",r["observed"])

    def test_control_and_selection(self):
        for i,build in ((2,"ref"),(3,"m5extended"),(12,"ref"),(13,"m5attnl"),(14,"m5attnl")):
            self.configure(i)
            r = self.attempt()
            self.assertEqual(r["status"],"verified",r)
            self.assertEqual(r["observed_path"],build)
            self.assertEqual(self.d.receipt["build"],build)
            self.assertNotEqual(self.d.receipt["inert_binary"],r["observed"]["binary_sha256"])
            self.assertEqual((r["spawn_attempts"],self.d.invocations),(1,1))
            self.assertGreater(r["pre_spawn_ns"],0)
            self.assertIsNone(r["first_host_ns"])
            self.assertIsNone(r["observed"]["cache_sha256"])
            self.assertEqual(bool(r["archived_dictionary_state"]),i!=14)
            self.assertFalse(r["live_eligible"] or r["release"])

    def test_diagnostic_slots_do_not_borrow_authority(self):
        for i in (0,1,10,11,20,-1,True):
            self.i=i
            self.assertEqual(self.none()["reason"],"slot")


if __name__=="__main__":
    unittest.main()
