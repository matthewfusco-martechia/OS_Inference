"""In-process guarded init against synthetic files only. No engine or helper process."""
from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
C=runpy.run_path(str(HERE/"classify.py"))
R=HERE.parent
WIRE=R/"ProjectBackendClocks/wire.py"
DOC=R.parent/"scripts/first_read/backend_verify.py"
QUALITY=R/"ProjectBackendQuality/review.py"
WORDS=["orange"]*16384
LAUNCH_FLAGS=("OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER")
HOST={"cpu":"synthetic","ram_bytes":48<<30}
FAKE="Qwen3-14B-4bit-128K"
RUN=runpy.run_path


def sha(raw):
    return sha256(raw).hexdigest()


def encode(item):
    return json.dumps(item,separators=(",",":"),sort_keys=True).encode()+b"\n"


class Unprintable(ValueError):
    def __str__(self):
        raise AssertionError("exception disclosure")


class Tokenizer:
    @staticmethod
    def from_str(raw):
        if raw!="fixture": raise Unprintable()
        return Tokenizer()

    def encode(self,text,*,add_special_tokens):
        if add_special_tokens: raise AssertionError()
        return NS(ids=list(text.encode()))

    def decode(self,ids,*,skip_special_tokens):
        if not skip_special_tokens or ids!=[101]: raise AssertionError()
        return "synthetic"


def slots():
    # Use only public schedule definitions. Never load archived answers or a tokenizer.
    if sha(DOC.read_bytes())!="cddb9b80b200096698c8719f2710032de17416c541a9feace028c576745d048d":
        raise AssertionError("document changed")
    if sha(QUALITY.read_bytes())!="10eb2dc02da10a54888647da566950705c9916a7f607222d77035040b2a1d43d":
        raise AssertionError("schedule changed")
    schedule=RUN(str(QUALITY))["SCHEDULE"]
    document=RUN(str(DOC))["document"]
    result,docs={},{}
    for i,(n,task,seed,arm) in enumerate(schedule):
        if arm=="os": continue
        key=(n,task)
        if key not in docs:
            docs[key]=document(Tokenizer(),WORDS,n,task,seed)
        result[i]=dict(index=i,n=n,arm=arm,task=task,seed=seed,**docs[key],
                       answer="synthetic",token_ids=[101,151645]+[111]*62,
                       resident_samples=[12<<30 if i in (19,21,24,30) else 1])
    return result


class System:
    platform="darwin"
    executable="unused"
    @property
    def argv(self):
        return sys.argv
    @argv.setter
    def argv(self,value):
        sys.argv=value


class OS:
    def __init__(self,env):
        self.environ=env
    def uname(self):
        return NS(machine="arm64")
    def set_inheritable(self,fd,flag):
        if (fd,flag)!=(77,False): raise AssertionError()
    def __getattr__(self,k):
        return getattr(os,k)


class Init(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not C["current"](): raise AssertionError("source drift")
        cls.slots=slots()

    def setUp(self):
        tmp=TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.backend=self.root/".build"
        self.slot=self.backend/"clock"
        self.out=self.backend/"trial"
        self.profile=self.root/"profile"
        self.pb=self.root/"synthetic"
        self.pb.mkdir()
        self.seen=deepcopy(self.slots)
        self.errors=[]
        self.verify_calls=0
        self.fail_at=0
        self.version="0.22.2"
        self.health=True
        self.swap_reads=0
        self.pipeline=RUN(C["GUARD"])
        self.add_inputs()

    def put(self,path,data,exe=False):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(data)
        if exe: path.chmod(0o700)
        return sha(data)

    def add_inputs(self):
        # Three non-executable payloads with execute permission to test access checks.
        bins=[self.put(p,("inert"+str(i)).encode(),True) for i,p in enumerate(
            (self.slot/"oscilla",self.slot/"backend_llama",self.backend/"venv/bin/python"))]
        self.inputs={}
        for k in ("tokenizer.json","config.json","model.safetensors.index.json",
                  "model-00001-of-00002.safetensors","model-00002-of-00002.safetensors"):
            raw=b"fixture" if k=="tokenizer.json" else k.encode()
            self.inputs[FAKE+"/"+k]=self.put(self.profile/k,raw)
        for k in ("requirements.lock","Qwen3-14B-Q4_K_M.gguf"):
            self.inputs["backend/"+k]=self.put(self.backend/k,k.encode())
        self.inputs["bin/libdummy.dylib"]=self.put(self.backend/"build/bin/libdummy.dylib",b"abc")
        self.bundle="6"*64
        h=self.put(self.slot/"dummy",b"source")
        self.stage=self.put(self.slot/"stage.json",encode(dict(archive=self.bundle,output={"dummy":h})))
        self.pin=self.put(self.slot/"manifest.json",encode(
            dict(schema=1,stage=self.stage,original=bins[0],llama=bins[1],python=bins[2],dependencies="f"*64)))
        self.env={k:"1" for k in LAUNCH_FLAGS}
        self.env.update(PB=str(self.pb),CLOCK_SLOT=str(self.slot),
                        OSCILLA_MODEL_DIR=str(self.profile),CLOCK_MANIFEST=self.pin)
        self.os=OS(self.env)

    def verify(self,pb,slot):
        self.assertEqual((pb,slot),(self.pb,self.slot))
        self.verify_calls+=1
        if self.verify_calls==self.fail_at:
            raise Unprintable()
        return self.pin

    def system_read(self,program,*args,**kwargs):
        if program=="/usr/sbin/sysctl":
            return { "machdep.cpu.brand_string":HOST["cpu"],"hw.memsize":str(HOST["ram_bytes"])}[args[-1]]
        if program=="/usr/bin/pmset": return "Now drawing from 'AC Power'"
        if program=="/usr/bin/vm_stat":
            self.swap_reads+=1
            return "Swapouts: "+str(int(self.swap_reads>1 and not self.health))
        raise AssertionError("unexpected subprocess request")

    def load(self,path,*args,**kw):
        # Replace physical build, inventory anchors and wire archive only.
        where=Path(path)
        if where==Path(C["BUILD"]):
            return dict(STEPS=LAUNCH_FLAGS,verify=self.verify)
        if where==WIRE:
            q=dict(BANK=None,read=lambda _:{"backends/plan.json":dict(host=HOST,hashes=self.inputs)})
            return dict(Q=q,inventory=lambda:self.seen,BUNDLE=self.bundle,
                        CLOCKS=("original","mlx","llama"),TIMEOUT=1500*10**9,STOPS=(151643,151645))
        mod=RUN(path,*args,**kw)
        if where==Path(C["OBS"]):
            # runpy returns a copy. Update only the isolated function bindings.
            replay=mod["R"]
            replay["registration"].__globals__["STAGE"]=replay["STAGE"]=self.stage
            scope=mod["live"].__globals__
            extras={k:self.put(self.profile/k,k.encode()) for k in mod["EXTRA"]}
            scope.update(os=self.os,sys=System(),EXTRA=extras,sysread=self.system_read,
                         secrets=NS(token_hex=lambda n:"9"*(n*2)))
        return mod

    def invoke(self):
        main=self.pipeline["main"]
        def relay(command,*,cancel):
            self.assertEqual(command[:5],["unused","-I","-B",C["GUARD"],"worker"])
            self.assertFalse(cancel())
            try:
                return main([*command[4:],"77"])
            except Exception as exc:
                self.errors.append(C["code"](exc))
                return 1
        proxy=NS(socket=lambda *,fileno:nullcontext(NS(fileno=lambda:fileno)))
        signal=NS(SIGTERM=1,SIGINT=2,SIGHUP=3,signal=lambda *_:None)
        rd=Path.read_text
        def words(p,*a,**kw):
            return "\n".join(WORDS) if p==Path("/usr/share/dict/web2") else rd(p,*a,**kw)
        output=StringIO()
        with (patch.object(runpy,"run_path",self.load),patch.object(Path,"read_text",words),
              patch.dict(sys.modules,tokenizers=NS(Tokenizer=Tokenizer,__version__=self.version)),
              patch.object(sys,"argv",["fixture"]),redirect_stdout(output),
              patch("subprocess.Popen",side_effect=AssertionError("forbidden child")) as popen,
              patch.dict(main.__globals__,socket=proxy,os=self.os,sys=System(),signal=signal,supervise=relay)):
            try:
                status=main(["init",str(self.out)])
            except Exception as exc:
                self.errors.append(C["code"](exc))
                status=1
            popen.assert_not_called()
        self.assertEqual(status, int(bool(self.errors)))
        return output.getvalue()

    def rejected(self,code):
        self.assertEqual(self.invoke(),"")
        self.assertEqual(self.errors,[code])
        self.assertFalse((self.out/"plan.json").exists())

    def test_complete(self):
        text=self.invoke()
        self.assertEqual(self.errors,[])
        self.assertEqual((self.verify_calls,self.swap_reads),(2,2))
        raw=(self.out/"plan.json").read_bytes()
        self.assertEqual(text,sha(raw)+"\n")
        plan=json.loads(raw)
        self.assertEqual(len(plan["jobs"]),48)
        self.assertEqual(len({j["prompt"] for j in plan["jobs"]}),8)
        self.assertFalse(plan["release"])
        self.assertEqual([j["index"] for j in plan["jobs"] if j["blocked"]],[19,21,24,30]*2)

    def test_lacks_build_component(self):
        self.out=self.root/"trial"
        self.rejected("WORKER_ROOT")

    def test_relative_root(self):
        self.out=Path(".build/unused")
        self.assertEqual(self.invoke(),"")
        self.assertEqual(self.errors,["WORKER_ROOT"])

    def test_indirect_root(self):
        link=self.backend/"alias"
        link.symlink_to(self.backend,target_is_directory=True)
        self.out=link/"trial"
        self.rejected("WORKER_ROOT")

    def test_destination_exists(self):
        self.out.mkdir()
        self.rejected("WORKER_EXISTS")

    def test_same_content_redirect(self):
        leaf=self.profile/"model-00001-of-00002.safetensors"
        leaf.rename(self.profile/"target")
        leaf.symlink_to("target")
        self.rejected("WORKER_REDIRECT_OR_TYPE")

    def test_redirected_tokenizer(self):
        leaf=self.profile/"tokenizer.json"
        leaf.rename(self.profile/"regular")
        leaf.symlink_to("regular")
        self.rejected("WORKER_REDIRECT_OR_TYPE")

    def test_modified_bytes(self):
        (self.profile/"config.json").write_bytes(b"foreign")
        self.rejected("WORKER_DIGEST_OR_FILE")

    def test_bad_tokenizer(self):
        self.version="other"
        self.rejected("WORKER_TOKENIZER_IDENTITY")

    def test_changed_decode(self):
        self.seen[0]["answer"]="drift"
        self.rejected("WORKER_TOKENIZER_DECODE")

    def test_changed_document(self):
        self.seen[0]["record_positions"]=[1]
        self.rejected("WORKER_DOCUMENT")

    def test_count_or_swaps(self):
        self.health=False
        self.rejected("WORKER_HEALTH_OR_COUNT")

    def test_before(self):
        self.fail_at=1
        self.rejected("PARENT_VERIFY_BEFORE")
        self.assertEqual(self.swap_reads,0)

    def test_missing_flag(self):
        self.env.pop("OS_REQUIRE_POWER")
        self.rejected("PARENT_SETUP")
        self.assertEqual(self.verify_calls,0)

    def test_changed_pin(self):
        self.env["CLOCK_MANIFEST"]="1"*64
        self.rejected("PARENT_VERIFY_BEFORE")
        self.assertEqual(self.verify_calls,1)

    def test_final_failure_with_plan(self):
        self.fail_at=2
        self.assertTrue(self.invoke())
        self.assertEqual(self.errors,["PARENT_VERIFY_AFTER"])
        self.assertTrue((self.out/"plan.json").is_file())

    def test_both_failures(self):
        self.fail_at=2
        self.version="other"
        self.assertEqual(self.invoke(),"")
        self.assertEqual(self.errors,["WORKER_TOKENIZER_IDENTITY","PARENT_VERIFY_AFTER"])

    def test_no_exception_text(self):
        self.assertEqual(C["code"](Unprintable()),"NO_TRACE")
        try:
            raise Unprintable()
        except Unprintable as exc:
            self.assertEqual(C["code"](exc),"UNKNOWN")


if __name__=="__main__":
    unittest.main()
