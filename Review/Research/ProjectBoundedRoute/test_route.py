"""Synthetic descriptor fixtures and sealed offline AC checks. Never call device commands."""
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE/"route.py"))
bind, shards = P["_bind"],P["SHARDS"]


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, prepare = P["_setup"]()
        cls.prepare = staticmethod(prepare)

    def setUp(self):
        fixture = TemporaryDirectory(dir=HERE)
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name).resolve()
        self.binary = self.root/"opaque-reference"
        self.binary.write_bytes(b"non-executable fixture")
        self.lease = self.data["c"]["lease"]
        for k in self.lease["ORDER"]:
            (self.root/k).write_bytes(k.encode())
        self.cfg = dict(P["SHAPE"],model_type="qwen3",quantization=dict(group_size=64,bits=4),
                        rope_scaling=dict(rope_type="yarn",factor=4.0))
        (self.root/"config.json").write_text(json.dumps(self.cfg))
        (self.root/"model.safetensors.index.json").write_text(json.dumps(
            dict(weight_map=dict(a=shards[0], b=shards[1], again=shards[0]))))
        (self.root/shards[0]).write_bytes(b"a"*16384)
        (self.root/shards[1]).write_bytes(b"b"*16385)
        self.bytes_hashed = []
        self.during_hash = None
        self.env = dict(OS_LOCAL_M5_QUEUE="1",OS_CORE_QUEUE="1",OSCILLA_MODEL_DIR=str(self.root))
        self.fail_binary = False
        self.page = patch.object(os,"sysconf",return_value=P["PAGE"])
        self.page.start()
        self.addCleanup(self.page.stop)

    def links(self):
        backing = self.root/"store"
        backing.mkdir()
        for name in self.lease["ORDER"]:
            if name!="config.json":
                leaf = self.root/name
                leaf.rename(backing/name)
                leaf.symlink_to(Path("..")/self.root.name/"store"/name)
        os.link(backing/shards[0],self.root/"unregistered-copy")
        return backing

    def fixture(self):
        # Rebind only the test inventory and hardware lookups. Keep the exact
        # AC host and registration bytecode, including the full hash loop.
        c = self.data["c"]
        pins = {k:sha256((self.root/k).read_bytes()).hexdigest() for k in self.lease["ORDER"]}
        register = bind(self.lease["registration"],INPUTS=pins)
        checkpoint = register(sha256(self.binary.read_bytes()).hexdigest())
        plan = dict(self.data["plan"],checkpoint=checkpoint)
        def hasher():
            h = sha256()
            def count(block):
                self.bytes_hashed.append(len(block))
                h.update(block)
                if self.during_hash is not None:
                    f,self.during_hash = self.during_hash,None
                    f()
            return SimpleNamespace(update=count,hexdigest=h.hexdigest)
        inspect = bind(self.lease["inspect"],registration=register,INPUTS=pins,sha256=hasher)
        lease = dict(self.lease,INPUTS=pins,registration=register,inspect=inspect)
        self.original, self.expected = inspect, checkpoint
        files = {Path("fastfreshg2/scripts")/k:v for k,v in c["PARENTS"].items()}
        for cases in plan["variants"].values():
            files.update({Path(s["build"])/"oscilla":s["binary"] for s in cases.values()})
        def path(x):
            return self.binary if x=="ref/oscilla" else Path(x)
        def digest(p):
            return "bad" if self.fail_binary and p.name=="oscilla" else files[p]
        host = bind(c["host"],lease=lease,run=dict(power=lambda: "AC Power"),
                    os=SimpleNamespace(environ=self.env),Path=path,digest=digest)
        d = dict(self.data,plan=plan,c=dict(c,host=host,lease=lease))
        j = self.prepare(self.data,3)
        j["ticket"]["checkpoint"] = checkpoint["checkpoint_sha256"]
        return P["_Observer"](d,j)

    def test_public_inventory(self):
        v = P["offline"]()
        self.assertEqual(len(v["slot_build_and_kv"]),16)
        self.assertEqual(len(v["source_only_metal_request_bytes"]),25)
        self.assertEqual(v["source_only_payload_bytes"],11341592)
        self.assertFalse(v["dispatch_allowed"])
        self.assertIsNone(v["mapped_bytes"])
        self.assertIsNone(v["process_bound_bytes"])
        for i in (0,1,10,11,20,-1,True):
            with self.assertRaises(ValueError):
                self.prepare(self.data,i)

    def test_real_parent_inspection_with_synthetic_files(self):
        with self.fixture() as h:
            self.assertEqual(self.original(self.root,self.binary),self.expected)
            baseline = list(self.bytes_hashed)
            self.assertEqual(len(baseline),11)
            self.bytes_hashed.clear()
            a = h.preflight()
            self.assertEqual(self.bytes_hashed,baseline)
            self.assertEqual(a["shard_bytes"],[16384,16385])
            self.assertEqual(a["mapped_bytes"],[16384,32768])
            self.assertEqual(a["logical_mapping_and_kv_bytes"],49152+448266240)
            self.assertEqual(a["minimum_process_allowance_bytes"],10229449760)
            self.assertEqual(a["minimum_host_allowance_bytes"],10229449760+117964800)
            self.assertEqual(a["required_kv_bytes"],448266240+117964800)
            self.assertEqual(a["status"],"NotBounded")
            self.assertIsNone(a["whole_process_bound_bytes"])
            self.assertFalse(a["dispatch_allowed"])
            self.assertFalse(a["child_mapping_attested"])
            files = [f for _,f,_ in h._lease.held.values()]
            self.assertTrue(all(not f.closed and not os.get_inheritable(f.fileno()) for f in files))
            self.assertEqual(h.postflight(),a)
            self.assertEqual(self.bytes_hashed,baseline*2)
            self.assertNotIn(str(self.root),json.dumps(a))
            with self.assertRaises(ValueError):
                h.postflight()
        self.assertTrue(all(f.closed for f in files))
        with self.assertRaises(ValueError):
            h.preflight()

    def test_driver_never_advances(self):
        with self.fixture() as h:
            with self.assertRaises(ValueError):
                h.host(h._plan,False)
            with self.assertRaises(P["NotBounded"]) as exc:
                h.host(h._plan,True)
            self.assertFalse(exc.exception.args[0]["dispatch_allowed"])
        with self.fixture() as h:
            self.fail_binary = True
            with self.assertRaises(ValueError):
                h.preflight()
            self.assertFalse(self.bytes_hashed[11:])
            self.fail_binary = False
            with self.assertRaises(ValueError):
                h.preflight()

    def test_parent_checks_still_bind(self):
        for key in [None,*self.lease["ORDER"]]:
            path = self.binary if key is None else self.root/key
            saved = path.read_bytes()
            with self.fixture() as h:
                path.write_bytes(saved+b"!")
                with self.assertRaises(ValueError):
                    h.preflight()
                self.assertFalse(h._lease.held)
            path.write_bytes(saved)
        with self.fixture() as h:
            self.env.pop("OS_CORE_QUEUE")
            with self.assertRaises(ValueError):
                h.preflight()

    def test_identical_bytes_replaced_between_scans(self):
        with self.fixture() as h:
            h.preflight()
            f = self.root/shards[1]
            different = self.root/"other"
            different.write_bytes(f.read_bytes())
            different.replace(f)
            self.assertEqual(self.original(self.root,self.binary),self.expected)
            with self.assertRaises(ValueError):
                h.postflight()
            self.assertTrue(all(f.closed for _,f,_ in h._lease.held.values()))

    def test_alias_and_symlink(self):
        b = self.root/shards[1]
        for link in [os.link,os.symlink]:
            b.unlink()
            link(self.root/shards[0],b)
            with self.fixture() as h:
                self.assertEqual(self.original(self.root,self.binary),self.expected)
                with self.assertRaises(ValueError):
                    h.preflight()

    def test_nine_relative_links_and_unregistered_hardlink(self):
        backing = self.links()
        self.assertEqual((backing/shards[0]).stat().st_nlink,2)
        with self.fixture() as h:
            a = h.preflight()
            self.assertEqual(self.original(self.root,self.binary),self.expected)
            self.assertEqual(len(h._lease.held),11)
            self.assertEqual(len(h._lease.links),9)
            self.assertEqual(a["mapped_bytes"],[16384,32768])
            self.assertEqual(h.postflight(),a)
            self.assertNotIn(str(self.root),json.dumps(a))
            links = list(h._lease.links.values())
            self.assertTrue(all(not os.get_inheritable(fd) for fd in links))
        for fd in links:
            with self.assertRaises(OSError):
                os.fstat(fd)

    def test_same_target_link_change_after_first_open(self):
        self.links()
        leaf = self.root/"tokenizer.json"
        def swap():
            other = self.root/"another-link"
            other.symlink_to(os.readlink(leaf))
            other.replace(leaf)
        for when in ("pre","between","post"):
            with self.fixture() as h:
                if when=="pre":
                    self.during_hash = swap
                else:
                    h.preflight()
                    if when=="between":
                        swap()
                    else:
                        self.during_hash = swap
                with self.assertRaises(ValueError):
                    (h.preflight if when=="pre" else h.postflight)()
                self.assertEqual(self.original(self.root,self.binary),self.expected)
                self.assertTrue(all(f.closed for _,f,_ in h._lease.held.values()))

    def test_same_inode_retargeted_and_identical_terminal_replacement(self):
        backing = self.links()
        leaf = self.root/shards[0]
        with self.fixture() as h:
            h.preflight()
            target = self.root/"unregistered-copy"
            self.assertEqual(target.stat().st_ino,leaf.stat().st_ino)
            leaf.unlink()
            leaf.symlink_to(target.name)
            self.assertEqual(self.original(self.root,self.binary),self.expected)
            with self.assertRaises(ValueError):
                h.postflight()
        with self.fixture() as h:
            h.preflight()
            path = backing/"vocab.json"
            replacement = self.root/"new-terminal"
            replacement.write_bytes(path.read_bytes())
            replacement.replace(path)
            self.assertEqual(self.original(self.root,self.binary),self.expected)
            with self.assertRaises(ValueError):
                h.postflight()

    def test_unsupported_link_shapes_and_registered_alias(self):
        backing = self.links()
        (self.root/"also").symlink_to("store")
        (self.root/"relay").symlink_to("store/"+shards[0])
        b = self.root/shards[1]
        for target in ("store/"+shards[0],"relay","also/"+shards[1],
                       "also/../store/"+shards[1],str(backing/shards[1])):
            b.unlink()
            b.symlink_to(target)
            with self.fixture() as h:
                self.assertEqual(self.original(self.root,self.binary),self.expected)
                with self.assertRaises(ValueError):
                    h.preflight()

    def test_binary_config_and_model_directory_must_be_canonical(self):
        alias = self.root/"alias"
        alias.symlink_to(".")
        with self.fixture() as h:
            self.env["OSCILLA_MODEL_DIR"] = str(alias)
            with self.assertRaises(ValueError):
                h.preflight()
        self.env["OSCILLA_MODEL_DIR"] = str(self.root)
        for path in (self.binary,self.root/"config.json"):
            moved = self.root/"other"
            path.rename(moved)
            path.symlink_to(moved.name)
            with self.fixture() as h:
                with self.assertRaises(ValueError):
                    h.preflight()
            path.unlink()
            moved.rename(path)

    def test_linked_shard_change_is_not_accepted(self):
        backing = self.links()
        with self.fixture() as h:
            h.preflight()
            path = backing/shards[0]
            path.write_bytes(b"x"*path.stat().st_size)
            with self.assertRaises(ValueError):
                h.postflight()

    def test_metadata_is_required_even_for_authenticated_test_inputs(self):
        cfg = self.root/"config.json"
        cfg.write_text(json.dumps(dict(self.cfg,vocab_size=8192)))
        with self.fixture() as h:
            with self.assertRaises(ValueError):
                h.preflight()
        cfg.write_text(json.dumps(self.cfg))
        index = self.root/"model.safetensors.index.json"
        index.write_text(json.dumps(dict(weight_map=dict(a=shards[0]))))
        with self.fixture() as h:
            with self.assertRaises(ValueError):
                h.preflight()

    def test_cutoff_geometry_and_source_link(self):
        other = runpy.run_path(str(P["pin"](P["FOOTPRINT"])))
        self.assertEqual(other["T"]["S"]["AC"],P["AC"])
        self.assertEqual(other["T"]["CHECKPOINT"],self.data["plan"]["checkpoint"]["checkpoint_sha256"])
        for pair in ([10,11],[16384,16385],[8589869056,8589869056]):
            self.assertEqual(list(P["mapping"](pair)),other["mapped"](pair))
        for bad in ([9,10],[10,8589869057],[True,10],[10]):
            with self.assertRaises(ValueError):
                P["mapping"](bad)
        for index, floor in [(2,10236822584),(3,10229449760),(12,11488494624),(13,11757569056)]:
            job = self.prepare(self.data,index)
            h = P["_Observer"](self.data,job)
            self.assertEqual(h._veto,floor)
            cost = P["_charge"](job,floor,[8589869056]*2)
            self.assertEqual(cost["status"],"TooSmall")
            self.assertFalse(cost["dispatch_allowed"])
            cost = P["_charge"](job,P["STOP"],[10,10])
            self.assertEqual(cost["status"],"TooSmall")
            job["ticket"]["allocated"] -= 1024*46080
            with self.assertRaises(ValueError):
                P["_charge"](job,floor,[10,10])

    def test_link_two_synthetic_sealed_panels(self):
        path = P["pin"](P["FOOTPRINT"]).with_name("test_footprint.py")
        self.assertEqual(sha256(path.read_bytes()).hexdigest(),
                         "340c52069fab2252ef5f5e080bfcc3203b9bfe9d932ea4b27a52f68d2454f216")
        f = runpy.run_path(str(path))
        new,prior = self.root/"footprint",self.root/"timed"
        f["records"](new)
        f["fixture"]["records"](prior)
        a = f["F"]["review"](new,f["PIN"])[2]
        b = f["T"]["review"](prior,f["fixture"]["PIN"])[2]
        args = [new,f["PIN"],a["evidence"],prior,f["fixture"]["PIN"],b["evidence"]]
        result = P["linked"](*args)
        self.assertEqual(len(result["routes"]),4)
        self.assertFalse(result["dispatch_allowed"])
        for r in result["routes"]:
            self.assertEqual(r["mapped_bytes"],[4000006144,4300013568])
            self.assertEqual(r["status"],"NotBounded")
            self.assertIsNone(r["whole_process_bound_bytes"])
        for i in (1,2,4,5):
            bad = args.copy()
            bad[i] = "e"*64
            with self.assertRaises(ValueError):
                P["linked"](*bad)


if __name__=="__main__":
    unittest.main()
