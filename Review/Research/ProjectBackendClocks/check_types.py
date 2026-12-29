"""Optional macOS syntax and Swift type checks. No engine link, network or inference."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
EXPECTED="aeedc73b8d9edaefc8d2abd2ceec94055aa0b74fdaef04aba64411b95c94da66"


def verify(src,pbench):
    stager=runpy.run_path(str(HERE/"stage.py"))
    reader=src/"Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift"
    header=src/"Sources/OscillaEngine/include/OscillaEngine.h"
    budget=header.with_name("OscillaProjectBudget.h")
    for file,stamp in ((budget,"d3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98"),
                       (reader,"0e0a5cf4e77fcb405eca146089f5b6b51ebab88dd4f8d120d717aa44a3978e0c"),
                       (header,"c75e7cb40e18e1272fbc78d366019d82deb270c99f919fed4dd5f67a3b0aa1b4")):
        if file.resolve()!=file or sha256(file.read_bytes()).hexdigest()!=stamp:
            raise ValueError("changed session helper")
    private=src/".build"
    if private.resolve()!=private:
        raise ValueError("a local private build directory is required")
    private.mkdir(exist_ok=True,mode=0o700)
    with tempfile.TemporaryDirectory(prefix="host-clock-types-",dir=private) as temp:
        b=Path(temp)/"overlay"
        if stager["stage"](src,b)!=EXPECTED:
            raise ValueError("changed observer")
        include=b/"headers"
        include.mkdir()
        for origin in (header,budget,pbench/"headers/c/yyjson.h"):
            (include/origin.name).write_bytes(origin.read_bytes())
        (include/"module.modulemap").write_text(
            'module OscillaEngine {header "OscillaEngine.h" export *}\n'
            'module yyjson {header "yyjson.h" export *}\n')
        llama=pbench/"backend/llama"
        cpp=b/stager["LLAMA"]
        subprocess.run(["clang++","-std=c++17",*["-I"+str(llama/k)
                        for k in ("include","ggml/include","vendor")],"-fsyntax-only",cpp],check=True)
        script=b/stager["MLX"]
        compile(script.read_bytes(),str(script),"exec")
        cmd=["swiftc","-target","arm64-apple-macos14.0","-parse-as-library","-swift-version","5",
             "-package-name","BaselineBench","-module-cache-path",b/"modules","-I",pbench/"lib",
             "-I",pbench/"headers/Cmlx","-I",pbench/"headers/shims","-I",include]
        subprocess.run([*cmd,"-module-name","OscillaSessionKit","-emit-module","-emit-module-path",
                        b/"OscillaSessionKit.swiftmodule",b/stager["SESSION"],reader],check=True)
        subprocess.run([*cmd,"-I",b,"-typecheck","-module-name","oscilla",b/stager["CLI"]],check=True)
        return EXPECTED


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--pbench",type=Path,required=True)
    args=parser.parse_args()
    print(verify(args.source.resolve(strict=True),args.pbench.resolve(strict=True)))
