"""Test the guarded holder in isolation. No dependency lookup or Apple build."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile


HERE=Path(__file__).resolve().parent
OWNER=HERE.parent/"ProjectCreatorOwner"
OWNER_CHECK="2dca2307929f93f71aacdd4e3855b6de11a895d305910e65c827fb5b91cc22d0"
OWNER_INPUT="344a5fc2140b11566b9858a0b27ddd286752ae993c75c3514c6b15349b723fde"
SOURCES={
    "MLX/MLXArray.swift":"2ca6b2d77d9b66d046ced282ff54d69b98be7de785b38fa487701f2a7d5e3a92",
    "MLX/MLXArray+Bytes.swift":"2440b6eb687e36acf819adcb7265eaf59ece13656a1ab44d32b6798a6a47e24e",
    "MLX/MaterializedArray.swift":"a5be6da2ffa69aabdf01089a214a2f25afbd4e932897fb3a1de51a7e6d7e45e6",
    "MLX/Transforms+Eval.swift":"770d2fe66c65062fe36e69e5f5612f927c35d6d1ebc7606b8614a2b6c21ff194",
    "Cmlx/mlx-c/mlx/c/private/array.h":"d3bab0904e1f6ba1477a439ef8268b8156b36b02fc924cf13fc5938246fea7f0",
    "Cmlx/mlx-c/mlx/c/array.h":"d2205ba0ce146ff722f2ca97c170facb19b28784e7ffa47a07cdad69651c9801",
    "Cmlx/mlx-c/mlx/c/array.cpp":"76b5896664763d503ec59f715e6a1048923f93ffa5e36d4966254547554630cc",
    "Cmlx/mlx/mlx/allocator.h":"4b2070a458c8e8417c515fc79f9addb70332b9871bcccdd30e5ae2c86f83901d",
    "Cmlx/mlx/mlx/array.h":"997716aa5c07907092d087f26809a9c4b4dcb21b219c653cc3a11c6e62039b58",
    "Cmlx/mlx/mlx/array.cpp":"1b00e14138d085ae990c2db3f97a8bf28315ea46218d7ee7f9bcade22977a643",
    "Cmlx/mlx/mlx/dtype.h":"a9b6c8719deae53015cfcf0452b570b2620c8c24b409b93e80ffd8ecb4537748",
    "Cmlx/mlx/mlx/backend/common/buffer_cache.h":"a4b4ea74476ad681a9a5db2063ae3939108a60b0df2014b590338bd1cccf0205",
    "Cmlx/mlx/mlx/backend/metal/allocator.cpp":"b317edbeda67afbafe63a4abe685c810b1fb0fd7d94f5f5ee17a7773bf97c65f",
}
NATIVE={
    "Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift":"8af62a95190f8b72649b3b78383141aae9f31e2cdb155abd5452e5c0895fdb46",
    "Sources/OscillaEngine/Engine.cpp":"106055a9bbac488eda425a87a8e6e262257140dafb2ac49cadd45704003fe01a",
    "Sources/OscillaEngine/Metal/MetalBackend.mm":"ab5e01fed3e5d182209bdfb7639af682331743c9273ecf4d0eb34e5b44674a16",
}
entry=OWNER/"check.py"
if entry.resolve()!=entry or sha256(entry.read_bytes()).hexdigest()!=OWNER_CHECK:
    raise ValueError("changed owner harness")
F=runpy.run_path(str(entry))
read,once,need,pin=[F[k] for k in ("read","once","need","inventory")]


def inspect_sources(mlx,combined):
    """Optional read-only check of exact research sources, no SDK or binary."""
    data={}
    for path,names in ((mlx,SOURCES),(combined,NATIVE)):
        for name,digest in names.items():
            data[name]=read(path/name,digest)
    return pin(data)


def holder():
    return {k:read(HERE/k) for k in ("TensorCustody.cpp","TensorCustody.h")}


def render(engine):
    files=F["render"](engine)
    need(pin(files)==OWNER_INPUT,"parent fixture")
    files.update(holder())
    files["mlx/c/private/array.h"]=read(HERE/"FakeArray.h")
    # Bind actual progress/retirement callbacks to fresh presentations. The
    # original declarations, authorization and settlement implementation stay.
    host=files["GateFixture.inc"].decode()
    host=once(host,"    osc::research::custody::Presented offered{};",'''    osc::research::custody::Presented offered{};
    osc::research::tensor::Hold tensors{*this,custody};
    const mlx_array *handles=nullptr;
    bool present() noexcept { return tensors.present(offered,handles,240); }''')
    host=once(host,"        if (!scalarControl) return custody.retained",
              "        if (!present()) return {};\n        if (!scalarControl) return custody.retained")
    host=once(host,"if (inactive || !custody.beforeAck","if (inactive || !present() || !custody.beforeAck")
    host=once(host,"permission && !inactive && custody.permitsDetach",
              "permission && !inactive && present() && custody.permitsDetach")
    files["GateFixture.inc"]=host.encode()
    body=files["test.cpp"].split(b"namespace custody=osc::research::custody;")
    need(len(body)==2,"fixture anchor")
    files["test.cpp"]=b'#include "TensorCustody.h"\n'+body[0]+read(HERE/"test.cpp.in")
    return files


def run(files):
    with tempfile.TemporaryDirectory(prefix=".cpu-",dir=HERE) as tmp:
        d=Path(tmp)
        for name,content in files.items():
            f=d/name
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes(content)
        def compile_unit(*args,**kw):
            return subprocess.run(["c++","-std=c++17","-I.","-Wall","-Wextra","-Werror","-pedantic",
                                   "-pthread",*args],cwd=d,timeout=45,env=dict(os.environ,TMPDIR=tmp,
                                   CLANG_MODULE_CACHE_PATH=tmp+"/cache"),**kw)
        flags=["-DOS_PROJECT_CREATOR_ROLLBACK=1","-DOS_PROJECT_CREATOR_OWNER=1"]
        r=compile_unit(*flags,"-x","c++","-fsyntax-only","-",input=b'#include "TensorCustody.h"\n',
                       capture_output=True)
        need(r.returncode and b"isolated tensor custody" in r.stderr,"unprotected helper")
        compile_unit("-Dosc_project_budget=osc_project_budget_k32","-c","K32.cpp",check=True)
        compile_unit("-include","SmallUnmap.h","-c","PrefixDrain.cpp",check=True)
        compile_unit(*flags,"-DOS_PROJECT_TENSOR_CUSTODY=1","K32.o","PrefixDrain.o","ProjectBudget.cpp",
                     "MemoryEnvelope.cpp","AdmissionMetrics.cpp","WidthAdmission.cpp","LiveAdmission.cpp",
                     "PrefixRegistry.cpp","PrefixBridge.cpp","CreatorOwner.cpp","TensorCustody.cpp","test.cpp",
                     "-o","test",check=True)
        proc=subprocess.run([d/"test"],cwd=d,timeout=20,capture_output=True)
        need(not proc.returncode and not proc.stderr,"CPU fixture "+proc.stderr.decode())
        need(all(read(d/name)==content for name,content in files.items()),"fixture drift")
        r=json.loads(proc.stdout)
        need(r["guarded"]==4 and r["quarantined"]==60 and r["surviving_storage"]==4 and
             r["undetected_in_place_writes"]==2 and
             r["delayed_after_owner"]==1 and r["max_planes"]==240,"incomplete cases")
        return r


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--sources",action="store_true",help="render and hash only")
    parser.add_argument("--engine",type=Path,default=HERE.parents[1]/"Sources/OscillaEngine")
    parser.add_argument("--inspect",type=Path,nargs=2,metavar=("MLX_SOURCE","COMBINED"))
    a=parser.parse_args()
    inventory=render(a.engine.resolve(strict=True))
    print(json.dumps(dict(holder=pin(holder()),fixture=pin(inventory),parent=OWNER_INPUT,
                          source_review=inspect_sources(*(p.resolve(strict=True) for p in a.inspect))
                          if a.inspect else None,cpu=None if a.sources else run(inventory),
                          device=False,credit_bytes=0,release_qualified=False),sort_keys=True))
