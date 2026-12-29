"""Compile the public CPU gate, both KV planners and the prefix registry tests."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
R=HERE.parent
W=R/"ProjectWidthAdmission"
P=R/"ProjectPrefixDrain"
G=R/"ProjectLiveAdmission"


def pin(path,digest):
    data=path.read_bytes()
    if path!=path.resolve() or sha256(data).hexdigest()!=digest:
        raise ValueError("changed source "+path.name)
    return data


def test(engine):
    pin(W/"check.py","0aac1f9aa961491ab6c9468853499c603f65547f4af364f024bedf087ec9a8db")
    v=runpy.run_path(str(W/"check.py"))
    base,metrics=v["BASE"],v["METRICS"]
    for path,digest in v["PIN"].items():
        if path.parent in (base,metrics):
            pin(path,digest)
    pin(W/"WidthAdmission.h","d348fda377b072c9b154295fbf2b8aae86480fa3035a06d9a09a40e70cb19a77")
    pin(W/"WidthAdmission.cpp","a32991dbc921234963bc3ae5222248927287a9899743113c06a22dd14f9552ec")
    pin(P/"PrefixDrain.h","9902c6112099504da1428a5c5aee13294e0c33a28ce353dd31bf0eadb19ec534")
    pin(P/"PrefixDrain.cpp","62116bb3d0523f1a3af6cef9d6b1417de1ede3f7cd759f9ecb4254114f7887e7")
    pin(G/"LiveAdmission.h","90eac3917900450a66592ebbf504d75a0e6027f23c952cd7d9427ae140a0ef2b")
    pin(G/"LiveAdmission.cpp","12cbac975799499df666e1e208ddff21f310554f4000a7bf51051fdb53033e8d")
    fixture=pin(G/"test.cpp","33bf106e66ca4a8283d0df17c75b6dc1e1a96b5fbcc8c65bab68f585bc24dcb9")
    # Reuse only the existing fake test owner. Keep its payment code separate
    # from the void observer. The real gate and planners stay intact.
    fixture=fixture.decode().split("void lifecycle(uint64_t row) {")[0]
    fixture=fixture.replace("Owner final : Authority","Owner final : osc::research::prefix::SettlementSource")
    fixture=fixture.replace("    Ack overrideAck{};","""    Ack overrideAck{};
    std::function<void(const Notice&)> inspectClose;""")
    fixture=fixture.replace("Ack settle(const Identity& i,const Settlement& r) noexcept override {",
                            """void onRetirement(const Notice& n) noexcept override {
        if (inspectClose) inspectClose(n);
    }
    Ack onSettlement(const Identity& i,const Settlement& r) noexcept override {""")
    pin(engine/"include/OscillaProjectBudget.h",v["API"])
    raw=pin(engine/"ProjectBudget.cpp",v["STOCK"])
    with TemporaryDirectory(dir=HERE,prefix=".test-") as tmp:
        d=Path(tmp)
        (d/"GateFixture.inc").write_text(fixture+"\n}\n")
        (d/"K32.cpp").write_bytes(v["budget"](raw))
        def compile_or_test(*cmd):
            subprocess.run(cmd,cwd=d,check=True,timeout=40,env=dict(
                os.environ,TMPDIR=tmp,CLANG_MODULE_CACHE_PATH=tmp+"/cache"))
        args=["c++","-std=c++17","-Wall","-Wextra","-Werror","-pedantic","-pthread"]
        for path in (engine/"include",base,metrics,W,G,P,HERE,d):
            args.extend(["-I",path])
        compile_or_test(*args,"-Dosc_project_budget=osc_project_budget_k32","-c","K32.cpp","-o","K32.o")
        compile_or_test(*args,"-include",HERE/"SmallUnmap.h","-c",P/"PrefixDrain.cpp","-o","Drain.o")
        compile_or_test(*args,engine/"ProjectBudget.cpp","K32.o","Drain.o",base/"MemoryEnvelope.cpp",
                        metrics/"AdmissionMetrics.cpp",W/"WidthAdmission.cpp",G/"LiveAdmission.cpp",
                        HERE/"PrefixRegistry.cpp",HERE/"test.cpp","-o","test")
        compile_or_test(d/"test")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,default=R.parent/"Sources/OscillaEngine")
    test(p.parse_args().engine.resolve(strict=True))
