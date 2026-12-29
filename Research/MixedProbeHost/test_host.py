"""No subprocess, Swift, real build roots, tokenizer or checkpoints."""
from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
H=runpy.run_path(str(HERE/"host.py"))
V=H["V"]
T=V["pinned"](HERE.parent/"MixedWriteProof/test_writes.py",
              "b4da8d44428f456167c270420e6fb656cbe87c4a17ebf0e24fc84827953ee017")
sha,pin,encode=(H[k] for k in ("sha","pin","encode"))


def sample_inventory():
    names=["modules/"+m for m in H["MODULES"]]+["headers/"+Path(h).name for h in H["HEADERS"]]
    names+=["cmlx/module.modulemap","cmlx/array.h",H["BUNDLES"][0]+"/Contents/Resources/default.metallib"]
    names+=[k+"/Contents/Info.plist" for k in H["BUNDLES"]]
    files={k:sha(k.encode()) for k in names}
    files.update({"objects/"+k:v for k,v in H["OBJECTS"].items()})
    return dict(schema=1,role="project-release-k32",package=H["PACKAGE"],files=files)


def write(path,content):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(content)


def synthetic_tree(root):
    dep=root/"SourcePackages/checkouts"
    lib=root/"Build/Products/Release"
    for k in H["OBJECTS"]:
        write(lib/k,k.encode())
    for k in H["MODULES"]:
        write(lib/k,k.encode())
    for k in H["HEADERS"]:
        write(dep/k,k.encode())
    for k in ("module.modulemap","array.h"):
        write(dep/"mlx-swift/Source/Cmlx/include"/k,k.encode())
    for b in H["BUNDLES"]:
        write(lib/b/"Contents/Info.plist",b.encode())
    write(lib/H["BUNDLES"][0]/"Contents/Resources/default.metallib",b"synthetic")


class Command(unittest.TestCase):
    def test_command(self):
        with patch("subprocess.run",side_effect=AssertionError("no compiler")), \
             patch("subprocess.Popen",side_effect=AssertionError("no process")):
            files=H["sources"]()
            self.assertEqual(len(files),13)
            text=files.pop(H["COMMAND"]).decode()
            self.assertEqual(V["audit_sources"](files),V["RECEIPT"])
            self.assertEqual(tuple(H["PROMPTS"]),("baseline","held_out_dictionary","original","sham","exchange"))
            for t in [*H["PROMPTS"].values(),*H["INPUTS"].values(),H["A"]["CHECKPOINT"],
                      "S_IFIFO","O_NOFOLLOW","OS_MIXED_CASE","OS_MIXED_CHECKPOINT","OS_TAIL_OBSERVE",
                      "OS_RESEARCH_VALUE","session.mixedState","session.writeCounts","session.tailCounts",
                      "prompt.count == 32704","onText: { _ in }","limit: 64, fixed: true, independent: false",
                      "callbacks == 64","result.reused == 0","line.count <= 65536"]:
                self.assertIn(t,text)
            self.assertEqual(text.count("session.generate("),1)
            self.assertEqual(text.count("standardOutput"),1)
            self.assertLess(text.index("checkedData(args[2]"),text.index("try await Oscilla("))
            for s in ("print(","readLine(","@MODEL@",r"\(error)",".ask(","session.nextPrompt","decode(tokens:"):
                self.assertNotIn(s,text)
            self.assertIn(b"import Cmlx\n",files[V["S"]["READER"]])
            self.assertIn(b"package func generate(_ prompt: [UInt32]",files[V["S"]["SESSION"]])

    def test_source_flags_and_roles(self):
        m=H["manifest"]()
        self.assertEqual(len(m["commands"]),5)
        self.assertEqual(len(H["MODULES"]),17)
        self.assertEqual(len(H["OBJECTS"]),20)
        self.assertEqual(sum("-fobjc-arc" in cmd for cmd in m["commands"]),2)
        swift=m["commands"][-1]
        self.assertEqual([x for x in swift if x.endswith(".swift")],
                         [V["S"]["SESSION"],V["S"]["READER"],H["COMMAND"]])
        self.assertEqual([Path(x).name for x in swift if x.startswith("work/objects/")],list(H["OBJECTS"]))
        self.assertTrue({"-Iwork/cmlx","Accelerate","Metal","-whole-module-optimization"}<=set(swift))
        self.assertFalse(m["launch_allowed"])
        self.assertNotIn(b"/Users/",encode(m))

    def test_wrong_signature(self):
        with self.assertRaisesRegex(ValueError,"source pin"):
            H["pinned"](HERE/"Command.swift.in",sha(b"wrong"))


class Portable(unittest.TestCase):
    def test_bad_or_missing_dependency(self):
        x=sample_inventory()
        self.assertEqual(H["validate_inventory"](x,pin(x)),x)
        for key in ("objects/Cmlx.o","cmlx/module.modulemap","headers/yyjson.h",
                    "modules/"+H["MODULES"][0],H["BUNDLES"][1]+"/Contents/Info.plist",
                    H["BUNDLES"][0]+"/Contents/Resources/default.metallib"):
            y=deepcopy(x)
            y["files"].pop(key)
            with self.assertRaisesRegex(ValueError,"missing"):
                H["validate_inventory"](y,pin(y))
        for k in ("objects/MLX.o","objects/Cmlx.o"):
            y=deepcopy(x)
            y["files"][k]=sha(b"wrong role")
            with self.assertRaisesRegex(ValueError,"wrong K32 Release object"):
                H["validate_inventory"](y,pin(y))
        with self.assertRaisesRegex(ValueError,"missing inventory pin"):
            H["validate_inventory"](x,None)

    def test_external_pin_and_paths(self):
        x=sample_inventory()
        y=deepcopy(x)
        swap=["modules/"+m for m in H["MODULES"][:2]]
        y["files"][swap[0]],y["files"][swap[1]]=map(x["files"].get,swap[::-1])
        with self.assertRaisesRegex(ValueError,"inventory drift"):
            H["validate_inventory"](y,pin(x))
        for k in ("objects/extra.o","modules/extra","cmlx/../../other","cmlx//unexpected"):
            y=deepcopy(x)
            y["files"][k]=sha(b"a")
            with self.assertRaisesRegex(ValueError,"inventory entry"):
                H["validate_inventory"](y,pin(y))

    def test_signed_build(self):
        x=sample_inventory()
        with self.assertRaisesRegex(ValueError,"unapproved project-release inventory"):
            H["validate_build"]({},pin(x),sha(b"fabricated"))
        with patch.dict(H["validate_build"].__globals__,RELEASE=pin(x)):
            self.check_fixture(x)

    def check_fixture(self,x):
        receipt=dict(schema=1,inventory=x,source=pin(H["manifest"]()),
                     native={k:sha(k.encode()) for k in H["NATIVE_OBJ"]},binary=sha(b"binary"),
                     exe=H["EXE"],rechecked=True,launch_allowed=False)
        self.assertEqual(H["validate_build"](receipt,pin(x),pin(receipt)),receipt)
        for change in (dict(launch_allowed=True),dict(rechecked=False),dict(native={}),
                       dict(source=sha(b"another source")),dict(schema=True),dict(binary=next(iter(H["OBJECTS"].values())))):
            bad={**receipt,**change}
            with self.assertRaises(ValueError):
                H["validate_build"](bad,pin(x),pin(bad))
        with self.assertRaisesRegex(ValueError,"build pin mismatch"):
            H["validate_build"]({**receipt,"binary":sha(b"other binary")},pin(x),pin(receipt))

    def test_snapshot_symlink_and_empty(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            x=Path(tmp)/"relocated"
            synthetic_tree(x)
            paths=H["dependency_paths"](x)
            self.assertEqual(set(paths),set(sample_inventory()["files"]))
            with self.assertRaisesRegex(ValueError,"wrong K32 Release object"):
                H["inventory"](x)
            y=paths["modules/"+H["MODULES"][0]]
            y.unlink()
            y.symlink_to(paths["objects/MLX.o"])
            with self.assertRaisesRegex(ValueError,"symlink"):
                H["inspect_files"](paths)
            y.unlink()
            y.touch()
            with self.assertRaisesRegex(ValueError,"empty"):
                H["inspect_files"](paths)
            y.unlink()
            with self.assertRaisesRegex(ValueError,"missing"):
                H["inspect_files"](paths)

    def test_abi(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            path=Path(tmp)/"stub"
            path.write_bytes(struct.pack("<8I",0xfeedfacf,0x0100000c,0,1,0,0,0,0))
            H["macho"](path,1)
            with self.assertRaisesRegex(ValueError,"Mach-O"):
                H["macho"](path,2)
            path.write_bytes(b"not a binary")
            with self.assertRaisesRegex(ValueError,"Mach-O"):
                H["macho"](path,1)

    def test_after_build_preflight_on_isolated_bytes(self):
        # This fixture has no native instructions. The simulated executable is never launched.
        inventory=sample_inventory()
        with TemporaryDirectory(dir=HERE) as tmp, \
             patch.dict(H["check"].__globals__,RELEASE=pin(inventory),inventory=lambda _:inventory), \
             patch("subprocess.run",side_effect=AssertionError):
            d=Path(tmp)
            stage=H["manifest"]()
            for k,data in H["sources"]().items():
                write(d/k,data)
            write(d/"stage.json",encode(stage))
            for k in inventory["files"]:
                if k.split("/")[0] in H["BUNDLES"]:
                    write(d/k,k.encode())
            def fake(kind,label):
                return struct.pack("<8I",0xfeedfacf,0x0100000c,0,kind,0,0,0,0)+label.encode()
            native={}
            for k in H["NATIVE_OBJ"]:
                buf=fake(1,k)
                write(d/k,buf)
                native[k]=sha(buf)
            binary=fake(2,"non-runnable synthetic fixture")
            write(d/H["EXE"],binary)
            (d/H["EXE"]).chmod(0o700)
            doc=dict(schema=1,inventory=inventory,source=pin(stage),native=native,binary=sha(binary),
                     exe=H["EXE"],rechecked=True,launch_allowed=False)
            write(d/"build.json",encode(doc))
            self.assertEqual(H["check"](None,d,pin(inventory),pin(doc)),doc)
            write(d/H["COMMAND"],b"substitute")
            with self.assertRaisesRegex(ValueError,"assembled file changed"):
                H["check"](None,d,pin(inventory),pin(doc))

    def test_guarded_build_cannot_start(self):
        with patch.dict(os.environ,{},clear=True),patch("subprocess.run",side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError,"supervised"):
                H["build"](HERE,HERE,H["RELEASE"],pin(H["manifest"]()))

    def test_input_lease_synthetic_only(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            home=Path(tmp)
            model=home/H["MODEL"]
            inputs={name:sha(name.encode()) for name in H["FRAME"]}
            for k in inputs:
                write(model/k,k.encode())
            fixture=home/"fixture"
            fixture.write_bytes(b"private synthetic")
            # Exercise file identity without reading a real tokenizer or any real prompt.
            with patch("pwd.getpwuid") as uid,patch.dict(os.environ,{"HOME":str(home)}), \
                 patch.dict(H["INPUTS"],inputs),patch.dict(H["PROMPTS"],{"baseline":sha(fixture.read_bytes())}):
                uid.return_value.pw_dir=str(home)
                self.assertEqual(len(H["verify_inputs"]("baseline",fixture,model)["files"]),11)
                with self.assertRaisesRegex(ValueError,"role"):
                    H["verify_inputs"]("unapproved",fixture,model)
                with self.assertRaisesRegex(ValueError,"drift"):
                    H["verify_inputs"]("original",fixture,model)
                (model/"tokenizer.json").write_bytes(b"substituted")
                with self.assertRaisesRegex(ValueError,"drift"):
                    H["verify_inputs"]("baseline",fixture,model)
                link=home/"redirect"
                link.symlink_to(fixture)
                with self.assertRaisesRegex(ValueError,"symlink"):
                    H["verify_inputs"]("baseline",link,model)


class CheckpointAlias(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        self.box=Path(temp.name)
        self.home=self.box/"home"
        self.model=self.home/H["MODEL"]
        self.fixture=self.home/"fixture"
        self.aliases=self.home/"data"
        for i,role in enumerate(H["FRAME"]):
            if i==0:
                write(self.model/role,role.encode())
            else:
                target=self.aliases/role
                write(target,role.encode())
                (self.model/role).symlink_to(os.path.relpath(target,self.model))
        self.fixture.write_bytes(b"fake prompt")
        (self.model/"README.md").write_bytes(b"unread")
        self.inputs={k:sha(k.encode()) for k in H["FRAME"]}

    def verify(self):
        with patch("pwd.getpwuid") as uid,patch.dict(os.environ,{"HOME":str(self.home)}), \
             patch.dict(H["INPUTS"],self.inputs),patch.dict(H["PROMPTS"],{"baseline":sha(self.fixture.read_bytes())}):
            uid.return_value.pw_dir=str(self.home)
            return H["verify_inputs"]("baseline",self.fixture,self.model)

    def rebind(self,target):
        a=self.model/"tokenizer.json"
        a.unlink()
        a.symlink_to(target)

    def test_alias_lease(self):
        a=self.verify()
        self.assertEqual(a,self.verify())
        self.assertEqual(len(a["inventory"]),64)
        self.assertNotIn(os.fsencode(self.box),encode(a))
        self.assertEqual(len(a["files"]),11)
        self.assertNotIn("README.md",a["files"])

    def test_same_bytes_new_target_changes_receipt(self):
        prior=self.verify()
        target=self.home/"second"
        target.write_bytes(b"tokenizer.json")
        self.rebind(target)
        now=self.verify()
        self.assertEqual(prior["files"],now["files"])
        self.assertNotEqual(prior["inventory"],now["inventory"])

    def test_external_target_refused_even_with_registered_bytes(self):
        outside=self.box/"target"
        outside.write_bytes(b"tokenizer.json")
        self.rebind(outside)
        with self.assertRaisesRegex(ValueError,"external target"):
            self.verify()

    def test_wrong_alias_content(self):
        (self.aliases/"tokenizer.json").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"drift"):
            self.verify()

    def test_duplicate_inode_or_unsafe_target(self):
        target=self.aliases/"tokenizer.json"
        target.chmod(0o666)
        with self.assertRaisesRegex(ValueError,"unsafe"):
            self.verify()
        self.rebind(self.model/H["FRAME"][0])
        with self.assertRaisesRegex(ValueError,"duplicate"):
            self.verify()

    def test_switch_during_hash(self):
        def swapped(paths):
            hashes=original(paths)
            second=self.home/"second"
            second.write_bytes(b"tokenizer.json")
            self.rebind(second)
            return hashes
        original=H["inspect_files"]
        with patch.dict(H["verify_inputs"].__globals__,{"inspect_files":swapped}):
            with self.assertRaisesRegex(ValueError,"alias changed"):
                self.verify()

    def test_reject_new_checkpoint_material(self):
        (self.model/"extra.safetensors").write_bytes(b"not registered")
        with self.assertRaisesRegex(ValueError,"inventory"):
            self.verify()


class Wire(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packet=T["packet"]("original")

    def test_four_arms(self):
        rows=T["packet"]("baseline")
        out=[H["parse_reply"]("baseline",*arm,encode(obj)) for arm,obj in zip(V["ORDER"],rows)]
        self.assertTrue(V["validate"]("baseline",out)["write_verified"])

    def test_preserve_miss_and_reject_continuation(self):
        out=[H["parse_reply"]("original",*arm,encode(obj)) for arm,obj in zip(V["ORDER"],self.packet)]
        veto=V["validate"]("original",out[:3])
        self.assertEqual(veto["first_hold"]["index"],2)
        self.assertFalse(veto["write_verified"])
        self.assertFalse(veto["control"]["through_stop_exact"])
        with self.assertRaisesRegex(ValueError,"continued after failure"):
            V["validate"]("original",out)

    def test_private_framing(self):
        raw=encode(self.packet[0])
        for bad in (raw+raw,raw+b"x",raw[:-1],b'{"a":1,"a":2}\n',b"{}\n",b"x"*65536+b"\n",
                    json.dumps(self.packet[0],indent=2).encode()+b"\n"):
            with self.assertRaises(ValueError):
                H["parse_reply"]("original","k32",0,bad)

    def test_refuse_crossover(self):
        raw=encode(self.packet[0])
        for args in (("sham","k32",0),("original","k32",True),("original","k32",1),
                     ("original","k32-vbf4",0),("other","k32",0)):
            with self.assertRaises(ValueError):
                H["parse_reply"](*args,raw)

    def test_wrong_ids_and_observer(self):
        for field in ("ids","extra","cursor","witness"):
            row=deepcopy(self.packet[-1])
            if field=="ids": row["ids"][-1]^=1
            if field=="extra": row["text"]="synthetic"
            if field=="cursor": row["state"]["cursor"]-=1
            if field=="witness": row["writes"]["decode_words"]-=1
            with self.assertRaisesRegex(ValueError,"invalid private reply"):
                H["parse_reply"]("original","k32-vbf4",1,encode(row))


if __name__=="__main__":
    unittest.main()
