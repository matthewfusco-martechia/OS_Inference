"""Optional private source check. In-memory Python fakes only. No native compile or model."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
SOURCE=None
S=runpy.run_path(str(HERE/"score.py"))
R=S["R"]


class Cache:
    def __init__(self,bits,group_size):
        self.bits,self.group_size=bits,group_size
        self.offset,self.keys,self.values=0,None,None


class YarnStub:
    mscale=1.138629436111989


class Sender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global G
        if SOURCE is None:
            raise unittest.SkipTest("private pinned source root not supplied")
        stage=HERE.parent/"ProjectBackendClocks/stage.py"
        if sha256(stage.read_bytes()).hexdigest()!="26f27015418c5c390c9c28e25a2654d21b155ce758e64b69f47e3385bd7e9adf":
            raise ValueError("changed source generator")
        G=runpy.run_path(str(stage))
        files,receipt=G["render"](SOURCE)
        if R["sha"](R["encode"](receipt))!=R["STAGE"]:
            raise ValueError("different staged sources")
        cls.files={k:v.decode() for k,v in files.items()}

    def test_commands_and_native_boundaries(self):
        cli,session,cpp=(self.files[G[k]] for k in ("CLI","SESSION","LLAMA"))
        self.assertLess(session.index("clock?(token)"),session.index("if !fixed &&"))
        self.assertLess(session.index("if !fixed &&"),session.index("generated.append(token)"))
        self.assertIn('guard try wire.read(upToCount: 1) == Data([71])',cli)
        self.assertIn('limit: 64, fixed: mode == "forced"',cli)
        self.assertIn("D \\(events) \\(returned) -1",cli)
        self.assertIn("token = done ? step(",cpp)
        self.assertIn("llama_synchronize(ctx);\n        const auto returned = ns()",cpp)
        self.assertIn('if (stop_id && mode == "natural") break;',cpp)
        self.assertIn('n+done-2',cpp)
        self.assertIn("std::to_string(n+done-1)",cpp)
        for slot in R["SLOTS"].values():
            args=R["argument_shape"](slot)
            if slot["arm"]=="llama":
                self.assertEqual(args[1:],["GGUF","IDS","64","2048","q4_0","--no-warmup"])
            if slot["arm"]=="original":
                self.assertEqual(args[1:],["probe","IDS","--kv-bits","4","--max-tokens","64"])

    def exercise(self,i,policy,tokens,ahead):
        slot=R["SLOTS"][i]
        n=slot["n"]
        step=int(R["argument_shape"](slot)[-1])
        self.assertEqual(step,2048 if n==8192 else 512)
        sent=[]
        generation=object()
        sync=[]
        class Shape:
            def __len__(self):
                return n
        def write(fd,data):
            self.assertEqual(fd,42)
            sent.append(data)
            return len(data)
        fake_os=Obj(write=write,read=lambda fd,n:b"G",close=lambda fd:sent.append(fd),
                    environ=dict(OS_CORE_QUEUE="1",OS_LOCAL_M5_QUEUE="1",**R["W"]["options"](policy,42)))
        mx=Obj(metal=Obj(is_available=lambda:True),array=lambda x,dtype:x,int32=object(),
               eval=lambda *x:None,synchronize=lambda stream=None:sync.append(stream),
               reset_peak_memory=lambda:None,get_peak_memory=lambda:0)
        def model(folder,lazy,strict,model_config):
            att=Obj(rope=YarnStub(),q_proj=Obj(bits=4,group_size=64))
            return Obj(model=Obj(layers=[Obj(self_attn=att)]*40),args=Obj(**model_config),parameters=lambda:[]),None
        closed=[]
        def fake_step(prompt,model,*,max_tokens,prompt_cache,prefill_step_size,sampler):
            self.assertEqual((max_tokens,prefill_step_size,len(prompt_cache)),(64,step,40))
            try:
                for k,t in enumerate(tokens):
                    for c in prompt_cache:
                        c.offset=n+k+int(ahead)
                    yield t,None
            finally:
                closed.append(k)
        modules={"mlx":Obj(core=mx),"mlx.core":mx,"mlx_lm":Obj(),
                 "mlx_lm.utils":Obj(load_model=model),"mlx_lm.models":Obj(),
                 "mlx_lm.models.cache":Obj(QuantizedKVCache=Cache),
                 "mlx_lm.generate":Obj(generate_step=fake_step,generation_stream=generation,
                                       wired_limit=lambda *_:nullcontext())}
        with TemporaryDirectory(dir=HERE) as tmp,patch.dict(sys.modules,modules):
            path=Path(tmp)/"adapter.py"
            path.write_text(self.files[G["MLX"]])
            measure=runpy.run_path(str(path))["measure"]
            with patch.dict(measure.__globals__,os=fake_os,fingerprint=lambda x:slot["prompt_sha256"],
                            perf_counter_ns=iter(range(1000)).__next__):
                self.assertEqual(measure(None,Shape(),64,step),{"clock_complete":True})
        last=next((j for j,t in enumerate(tokens) if policy=="natural" and t in R["STOPS"]),63)
        expected=[f'R mlx {policy} {n} {slot["prompt_sha256"]}\n'.encode()]
        expected.extend(f"I {j} {t} {j+1}\n".encode() for j,t in enumerate(tokens[:last+1]))
        expected.extend([f"D {last+1} {last+2} {n+last+int(ahead)}\n".encode(),42])
        self.assertEqual(sent,expected)
        self.assertEqual(sync,[None,generation])
        self.assertEqual(closed,[last])

    def test_python_overlay_iterator(self):
        # 32K is a shape only. Exclusion of every long physical MLX-LM launch remains mandatory.
        for i in (3,19):
            for policy in ("forced","natural"):
                for ahead in (True,False):
                    for stop in (0,1,63,None):
                        tokens=[22]*64
                        if stop is not None:
                            tokens[stop]=151645 if ahead else 151643
                        with self.subTest(i=i,policy=policy,ahead=ahead,stop=stop):
                            self.exercise(i,policy,tokens,ahead)


if __name__=="__main__":
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("--source",type=Path,required=True)
    args,rest=parser.parse_known_args()
    SOURCE=args.source
    unittest.main(argv=[__file__,*rest])
