"""CPU tests on synthetic measurements and archived control IDs. No device access."""
from argparse import ArgumentParser
from copy import deepcopy
import os
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


api = runpy.run_path(str(Path(__file__).with_name("check.py")))
sha, encode, canonical = (api[k] for k in ("sha","encode","canonical"))
Invalid = api["Invalid"]


def samples(n):
    fresh = api["controls"](args.evidence_root, n)
    files = {k:sha(k.encode()) for k in api["STAGES"]}
    files["decode.metal"] = api["SOURCE"]
    files["manifest.json"] = api["HOST_STAGE"]
    files["stage.json"] = api["CAPTURE_STAGE"]
    plan = api["layout"](n, fresh, files)
    p = plan["public_rows"]
    hashes = {k:sha(k.encode()) for k in api["leaves"](n)}
    hashes["capture.json"] = sha(canonical(api["capture_metadata"](n,hashes)))
    output = dict(schema=1, n=n, device="Apple M5 Pro", ram=48<<30, layers=40, layer=20, position=n,
                  sessions=4,tokens=1,heads=40,kv_heads=8,dim=128,values=20480,methods=["separate","grouped"],
                  mismatch=dict(grouped_native=0,stock_native=0,separate_native=0,grouped_separate=0),
                  nonfinite_count=0, inputs=dict(hashes), source=api["SOURCE"], public_rows=p, tail_rows=n+1-p,
                  blocks=256, denials=7, independent_oracles=6, verified_batches=20, private_changes=1,
                  fallback_dispatches=0, timings=[[i, 900 if i else 1000, 2000] for i in [0,1,1,0]*4])
    rows = []
    for i,c in enumerate(fresh):
        slots = [1,1,2,3][i]
        use = 0 if i == 0 else p
        rows.append(dict(c, sequence=i, run=f"vectors-{i}", size=n, length=n, route="shared", cancelled=False,
                         audit=True, reason="", reused=use, processed=n-use, prefix_used=p, shared_tokens=p,
                         shared_bytes=p*46080, cache_bytes=(n+63)*46080, current_private_bytes=(n+63-p)*46080,
                         private_bytes=slots*(n+63-p)*46080, allocated_bytes=((6144 if n==8192 else 30720)+slots*2560)*46080,
                         initialize_s=.25, prepare_s=.1, clock_ns=(2+3*i)*10**9, entry_ns=10**9,
                         peak_mlx_bytes=10**9, wall_s=2, ttft_s=.8, visible_s=.9, total_s=1.5, since_entry_s=3+3*i))
    stamp = dict(power_start="AC Power",power_end="AC Power",swapouts=0,elapsed_s=14,wall_s=14)
    return plan, dict(rows=rows, inputs=hashes, host=output, capture_clock=stamp, bench_clock=dict(stamp))


def register(directory, plan):
    data = encode(plan)
    (directory/"plan.json").write_bytes(data)
    return sha(data)


def tiny_inputs(folder,n,sizes):
    hashes = {}
    for i,(key,size) in enumerate(sizes.items(),1):
        data = bytes([i])*size
        hashes[key] = sha(data)
        (folder/key).write_bytes(data)
    (folder/"capture.json").write_bytes(canonical(api["capture_metadata"](n,hashes)))
    for path in folder.iterdir():
        path.chmod(0o600)


class Vectors(unittest.TestCase):
    def test_replay(self):
        for n in (8192,32704):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                plan,obs = samples(n)
                pin = register(root,plan)
                (root/"attempt.json").write_bytes(encode(dict(plan_sha256=pin)))
                (root/"observations.json").write_bytes(encode(obs))
                r = api["replay"](root,pin)
                self.assertEqual((r["matched_ids"],r["matching_caches"],r["gpu"]["paired_wins"]), (256,4,8))
                self.assertTrue(r["local_signal"])
                self.assertFalse(r["release_qualified"])
                self.assertEqual(api["replay"](root,pin,r["evidence_sha256"]),r)
                with self.assertRaises(Invalid):
                    api["replay"](root,"a"*64)
                with self.assertRaises(Invalid):
                    api["replay"](root,pin,"b"*64)
                for key in ("capture","bench","stage.json","manifest.json"):
                    bad = deepcopy(plan)
                    bad["files"][key] = "0"*64
                    bad_pin = register(root,bad)
                    with self.assertRaises(Invalid):
                        api["read_plan"](root,bad_pin)
                register(root,plan)
                (root/"unexpected").touch()
                with self.assertRaises(Invalid):
                    api["replay"](root,pin)

    def test_layers(self):
        _,obs = samples(8192)
        for field,val in [("private_changes",0), ("layer",19), ("n",32704), ("position",8193), ("public_rows",8192),
                          ("fallback_dispatches",1), ("nonfinite_count",1), ("source","b"*64), ("device","other"),
                          ("tail_rows",2048), ("values",5120), ("tokens",True), ("timings",[]), ("unknown",1)]:
            with self.subTest(field=field), self.assertRaises(Invalid):
                api["analyze"](8192,dict(obs["host"],**{field:val}),obs["inputs"],14)
        for field in obs["host"]["mismatch"]:
            broken = deepcopy(obs["host"])
            broken["mismatch"][field] = 1
            with self.assertRaises(Invalid):
                api["analyze"](8192,broken,obs["inputs"],14)
        for wrong in ([1,1,2], [0,float("inf"),9], [0,0,1], [0,1,0], [0,1,15*10**9]):
            broken = deepcopy(obs["host"])
            broken["timings"][0] = wrong
            with self.assertRaises(Invalid):
                api["analyze"](8192,broken,obs["inputs"],14)
        obs["host"]["inputs"]["out0.bin"] = "a"*64
        with self.assertRaises(Invalid):
            api["analyze"](8192,obs["host"],obs["inputs"],14)

    def test_retained_state(self):
        plan,obs = samples(32704)
        for key,val in [("ids",[0]*64), ("prefix_used",0), ("cache_sha256","0"*64), ("private_bytes",0),
                        ("case","agent_b"), ("visible_s",float("nan")), ("route","live"), ("reused",32704),
                        ("audit",1), ("allocated_bytes",0), ("extra","unregistered")]:
            rows = deepcopy(obs["rows"])
            rows[1][key] = val
            with self.subTest(key=key), self.assertRaises(Invalid):
                api["requests"](plan,rows,14)
        plan["fresh"][3]["ids"][-1] += 1
        with self.assertRaises(Invalid):
            api["layout"](32704,plan["fresh"],plan["files"])
        for key,val in [("swapouts",1), ("wall_s",20), ("power_start","Battery Power")]:
            with self.assertRaises(Invalid):
                api["clock"](dict(obs["capture_clock"],**{key:val}),640)

    def test_temporary_inputs(self):
        n = 8192
        sizes = {k:1152 if k.startswith(("public","tail")) else 64 for k in api["leaves"](n)}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(api["inventory"].__globals__,leaves=lambda _:sizes):
            root = Path(tmp)
            tiny_inputs(root,n,sizes)
            self.assertEqual(len(api["inventory"](root,n)),14)
            root.chmod(0o755)
            with self.assertRaises(Invalid):
                api["inventory"](root,n)
            root.chmod(0o700)
            leaf = root/"tail0.bin"
            leaf.chmod(0o644)
            with self.assertRaises(Invalid):
                api["inventory"](root,n)
            leaf.chmod(0o600)
            leaf.write_bytes(bytes(1150)+b"\x80\x7f")
            with self.assertRaisesRegex(Invalid,"non-finite"):
                api["inventory"](root,n)
            leaf.write_bytes(bytes(1152))
            with self.assertRaisesRegex(Invalid,"disagreement"):
                api["inventory"](root,n)
            leaf.unlink()
            with self.assertRaises(Invalid):
                api["inventory"](root,n)

    def attempt(self, fault):
        plan,obs = samples(8192)
        sizes = {k:1152 if k.startswith(("public","tail")) else 64 for k in api["leaves"](8192)}
        observed = []
        def child(argv,cwd,env,limit):
            folder = Path(env["VECTOR_DIR"])
            observed.append(folder)
            if len(observed) == 1:
                self.assertFalse(list(folder.iterdir()))
                self.assertEqual(argv[2:],["8192","shared","vectors","baseline","agent_a","agent_b","chat"])
                tiny_inputs(folder,8192,sizes)
                if fault == "capture":
                    raise InterruptedError
                return b"".join(map(encode,obs["rows"])),obs["capture_clock"]
            self.assertEqual(argv[1:],["8192",observed[0]])
            self.assertNotIn("OSCILLA_MODEL_DIR",env)
            obs["host"]["inputs"] = {f.name:sha(f.read_bytes()) for f in folder.iterdir()}
            if fault == "bench":
                (folder/"out0.bin").write_bytes(bytes(64))
            return encode(obs["host"]),obs["bench_clock"]
        mocked = dict(prepare=lambda *_:plan, model_check=lambda *_:None, invoke=child,
                      leaves=lambda _:sizes,stage=lambda *_:plan["files"],
                      system=lambda *s:"Apple M5 Pro" if "machdep.cpu.brand_string" in s else str(48<<30))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(api["run"].__globals__,mocked), \
                patch.dict(os.environ,OS_CORE_QUEUE="1",OS_LOCAL_M5_QUEUE="1",OSCILLA_MODEL_DIR=tmp), \
                patch.object(api["resource"],"setrlimit"), patch.object(api["shutil"],"disk_usage",return_value=SimpleNamespace(free=20<<30)):
            root = Path(tmp)
            opts = SimpleNamespace(directory=root,pin=register(root,plan),capture=root/"dummy",
                                   fixtures=root,bench=root/"bench",evidence_root=root)
            if fault:
                with self.assertRaises(InterruptedError if fault=="capture" else Invalid):
                    api["run"](opts)
                self.assertEqual({f.name for f in root.iterdir()}, {"plan.json","attempt.json"})
            else:
                api["run"](opts)
                self.assertEqual(api["replay"](root,opts.pin)["matched_ids"],256)
                self.assertNotIn(str(observed[0]).encode(),(root/"observations.json").read_bytes())
            self.assertFalse(observed[0].exists())
            with self.assertRaises(Invalid):
                api["run"](opts)

    def test_cleanup(self):
        for fault in ("capture","bench",None):
            with self.subTest(fault=fault):
                self.attempt(fault)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--evidence-root",type=Path,required=True)
    args = p.parse_args()
    unittest.main(argv=[__file__])
