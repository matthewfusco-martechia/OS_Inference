"""Authenticated synthetic Swift/C++ differential and inbox tests. No project build."""
from pathlib import Path
import json
import runpy
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"stage.py"))
need=S["need"]
HARNESS="3a079df3bc549e25515aa57f27a8eae2213a77012262244fdec85b26eada9d39"
MATRIX={"early_or_late":5,"withdrawal_windows":3,"retries_deferred":96,
        "reopenings":6,"lifetime_or_close":2,"drain_races":24,"state_stride":8}


def adapt(parent):
    """Preserve original cases. Remove the previous after-claim rejection as a fallback."""
    text=parent.decode()
    def patch(old,new):
        nonlocal text
        need(text.count(old)==1)
        text=text.replace(old,new)
    patch("case .alias,.orphan,.replaceSame,.replaceNew: return .failed",
          "case .alias,.orphan: return .failed")
    patch("must(replacement?.status == .queued)",
          """must(replacement?.status == .deferred)
            let rejected=box.snapshot(box.identify(replacement!)!)!
            must(rejected.begin == nil && rejected.ids.isEmpty)
            must(!box.pendingForDrain(outer) && box.polling(outer))""")
    first=text.index("            // Extra CPU-only policy.")
    last=text.index("            if fault == .orphan",first)
    need("guard box.identify(sent) === t" in text[first:last])
    text=text[:first]+"            must(box.identify(sent) === t)\n"+text[last:]
    patch("must(replacement?.status == .failed && replacement?.delivered.isEmpty == true && children == 0)",
          "must(replacement?.status == .deferred && replacement?.delivered.isEmpty == true && children == 0 && ok)")
    patch("fault == .parentQueued || fault == .withdrew ? 0 : 1",
          "fault == .parentQueued || fault == .withdrew || fault == .replaceNew || fault == .replaceSame ? 0 : 1")
    patch('"substitutions_blocked_by_test"','"deferred_pre_claim"')
    patch('let counts=["ordinal":at','var counts=["ordinal":at')
    patch("        print(String(decoding:","""        if at == 8 { counts.merge(try adversarial()) { _,_ in fatalError() } }
        print(String(decoding:""")
    return text.encode()+b"\n"+(HERE/"Adversarial.swift").read_bytes()


def inputs():
    swift,prev,source=S["dependencies"]()
    original=S["render"]()
    candidate=S["transform"](original,enabled=True)
    files=swift["extract"](prev,original)
    local={n:(S["PREVIOUS"]/n).read_bytes() for n in ("Bridge.h","Bridge.cpp","Trial.swift","Layout.swift")}
    need(prev["digest"](local)==swift["LOCAL"])
    files.update(local)
    files["Trial.swift"]=adapt(files["Trial.swift"])
    # The property is temporary and has no storage. No extra fields enter the native stage.
    files["LiveInbox.swift"]=candidate[S["INBOX"]]+b"""
extension LiveInbox {
    static var cpuHintStride: Int { MemoryLayout<DrainHint>.stride }
}
"""
    need(source["digest"](candidate)==S["OUTPUT"])
    digest=prev["digest"](files)
    need(digest==HARNESS)
    return swift,files,digest


def validate(runs):
    expected=[dict(ordinal=k,cases=54,outer_commits=36,chat_commits=21,deferred_pre_claim=6,
                   **(MATRIX if k==8 else {})) for k in (8,16)]
    need(json.dumps(runs,sort_keys=True)==json.dumps(expected,sort_keys=True))


def main():
    swift,files,digest=inputs()
    with tempfile.TemporaryDirectory(dir=HERE,prefix="cpu-") as scratch:
        for name,data in files.items():
            (Path(scratch)/name).write_bytes(data)
        root=dict(PATH="/usr/bin:/bin",HOME=scratch,TMPDIR=scratch,CLANG_MODULE_CACHE_PATH=scratch+"/modules")
        def call(*args,flags=None):
            return subprocess.run(args,cwd=scratch,check=True,timeout=60,text=True,stdout=subprocess.PIPE,
                                  env={**root,**(flags or {})}).stdout
        macros=["-D"+k for k in swift["FLAGS"]]
        call("/usr/bin/c++","-std=c++17","-I.","-O0","-Wall","-Wextra","-Werror",
             *macros,"-c","Bridge.cpp","-o","Bridge.o")
        call("/usr/bin/swiftc","-swift-version","5","-parse-as-library","-Onone",
             "-module-cache-path",scratch+"/modules","-module-name","LatchedContinuation",
             "-import-objc-header","Bridge.h","-I.",*macros,
             *(arg for macro in macros for arg in ("-Xcc",macro)),
             "Bridge.o","-lc++","Leaf.swift",*swift["HOST"],"Layout.swift","Trial.swift","-o","cpu")
        flags=dict(OS_PROJECT_WARM="1",OS_PROJECT_WARM_RING="one",OS_PROJECT_COMBINED_ACK="1",
                   OS_PROJECT_VETO="retained",OS_PROJECT_RESUME_LAYER="1")
        runs=[json.loads(call("./cpu","synthetic","32704","interactive","cpu","decode",str(k),
                             flags=flags)) for k in (8,16)]
    validate(runs)
    return dict(parent=S["PARENT"],candidate=S["OUTPUT"],harness=digest,runs=runs,device=False,admission=False)


if __name__=="__main__":
    print(json.dumps(main(),sort_keys=True,indent=2))
