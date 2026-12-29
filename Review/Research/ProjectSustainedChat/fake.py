"""Only inert scheduler state, approved public references and the Swift interpreter."""
from pathlib import Path
import argparse
import json
import os
import runpy
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
STAGE = runpy.run_path(str(HERE / "stage.py"))
S = STAGE["SRC"]
CHECKS = runpy.run_path(str(HERE.parent/"ProjectLiveCheck/check_warm.py"))


def veto_flags(data):
    """Evaluate only the pinned flag assignment and the build's mode switch."""
    STAGE["check"](STAGE["digest"](data)==STAGE["SOURCE"],"changed host")
    build = data[STAGE["BUILD"]].decode()
    start = build.index("swiftflags=(")
    assignment = build[start:build.index("\nesac\n",start)+6]
    script = ("set -eu\nsrc=Research/ProjectSession\ncore=Sources/OscillaEngine\n" +
              assignment + '\nprintf "%s\\n" "${swiftflags[@]}"\n')
    words = subprocess.run(["/bin/bash","-c",script,"build.sh","unused","sustained","veto"],
                           capture_output=True,text=True,check=True,env={"PATH":"/usr/bin:/bin"}).stdout.splitlines()
    defines = []
    sources = []
    STAGE["check"](words[:2]==["-swift-version","5"],"unexpected Swift version")
    it = iter(words[2:])
    for word in it:
        if word == "-Xcc":
            next(it)
        elif word.startswith("-DOS_PROJECT_"):
            defines.append(word)
        elif word.endswith(".swift"):
            sources.append(word)
        else:
            raise ValueError("unknown Swift flag")
    expected = ["PROBE","COMBINED","LIVE","DYNAMIC","INTERACTIVE","WARM","VETO","SUSTAINED"]
    STAGE["check"](defines==["-DOS_PROJECT_"+name for name in expected] and
                   all(S+f+".swift" in sources for f in ("LiveInbox","InteractiveProducer","InteractiveContract")) and
                   S+"ReliableContract.swift" not in sources,"wrong veto flags or source list")
    return words[:2]+defines


def typecheck(base):
    """Use the actual staged types as separate files, with no model imports."""
    data = STAGE["generate"](base)
    flags = veto_flags(data)
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        env = dict(os.environ,TMPDIR=temp,CLANG_MODULE_CACHE_PATH=temp+"/ccache",
                   SWIFT_MODULECACHE_PATH=temp+"/swift")
        files = ["LiveInbox.swift","InteractiveProducer.swift"]
        client = Path(temp)/"Contract.swift"
        client.write_text("""import Foundation
func checkBoundary(_ producer: InteractiveProducer, _ inbox: LiveInbox) -> Bool {
    producer.finished(by: .now() + 5) && inbox.idle
}
""")
        def check(old):
            for name in files:
                source = data[S+name].decode()
                if old:
                    source = source.replace("#if OS_PROJECT_RELIABLE || OS_PROJECT_SUSTAINED",
                                            "#if OS_PROJECT_RELIABLE")
                (Path(temp)/name).write_text(source)
            return subprocess.run(["swiftc","-typecheck","-parse-as-library","-module-cache-path",
                                   temp+"/swift",*flags,*files,client.name],cwd=temp,env=env,
                                  capture_output=True,text=True,timeout=60)
        broken = check(True)
        if broken.returncode==0 or any("no member '"+k+"'" not in broken.stderr for k in ("finished","idle")):
            raise ValueError("expected both earlier interface failures\n"+broken.stderr)
        fixed = check(False)
        if fixed.returncode:
            raise ValueError("staged Swift interface failed\n"+fixed.stderr)
    return flags


def controls():
    return CHECKS["references"](HERE.parents[1]/"docs/prefill/project-cycle/evidence/stop-8192",8192)


def script(base):
    data = STAGE["generate"](base)
    STAGE["check"](STAGE["digest"](data)==STAGE["SOURCE"],"changed host")
    source = lambda name:data[S+name+".swift"].decode()
    contract = source("LiveContract")
    live = contract[contract.index("typealias Evidence"):contract.index("private final class Attempt")]
    live += contract[contract.index("func liveState("):contract.index("func liveContract(")]
    trace = source("DynamicDecode").split("// A single synchronous native call.")[0] + "#endif\n"
    bridge = source("LivePass").split("    func record(")[0].replace("import OscillaEngine","") + "}\n#endif\n"
    fixtures = []
    for i,ctrl in enumerate(controls()):
        prompt = "Array(repeating:UInt32(3),count:128)" if i==2 else (
            f"Array(repeating:UInt32(0),count:6144)+Array(repeating:UInt32({i+1}),count:2048)")
        fixtures.append(f'Fixture(prompt:{prompt},pin:"{ctrl["prompt_sha256"]}",ids:{ctrl["ids"]},hash:"{ctrl["cache_sha256"]}")')
    parts = ["import Foundation", "func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }",
             "let fixtures = [\n"+",\n".join(fixtures)+"\n]",source("LiveInbox"),
             source("InteractiveProducer"),trace,bridge,live]
    parts.extend((HERE/name).read_text() for name in ("Reader.swift.in","Windows.swift.in","Control.swift.in"))
    parts.append((HERE/"Fake.swift.in").read_text())
    result = "\n".join(parts)
    if "import MLX" in result or "import OscillaEngine" in result:
        raise ValueError("invalid CPU-only dependency")
    return result


def events(base):
    flags = veto_flags(STAGE["generate"](base))
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        name = Path(temp)/"fake.swift"
        name.write_text(script(base))
        env = dict(os.environ,TMPDIR=temp,CLANG_MODULE_CACHE_PATH=temp+"/ccache",
                   SWIFT_MODULECACHE_PATH=temp+"/swift")
        raw = subprocess.run(["swift",*flags,"-module-cache-path",temp+"/swift",str(name)],
                             cwd=temp,env=env,stdout=subprocess.PIPE,text=True,check=True,timeout=70).stdout
    lines = raw.splitlines()
    if len(lines)!=3 or not all(r.startswith("CPU_FAKE ") for r in lines):
        raise ValueError("missing simulated reports")
    return [json.loads(r.removeprefix("CPU_FAKE ")) for r in lines]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base",type=Path,default=HERE.parents[2]/"project-before-commit")
    for event in events(p.parse_args().base):
        print("CPU only",event["arm"],len(event["windows"]),event["final"]["generations"])
