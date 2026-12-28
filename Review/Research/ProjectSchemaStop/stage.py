"""Create a fresh opt-in two-call diagnostic. No model, Metal, C++ or tokenizer change."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ORIGIN = HERE.parent/"ProjectSelective/stage.py"
PARENT = "43ea27c8a71e2edf73c74a49b2d10134117f1a8cf31752bfea274c3fcdcf9883"
SWIFT = {"Boundary.swift":"5f52a7ffa6eb4033bf42f0eed9c4e990071e8d87ad69592f6a6cfdf4438d52bc",
         "Split.swift":"3ff24388ba94f6d5945ad8cf3e067eef27ebe389fdb1fdf598ec21fb5fed80c5"}
STAGES = {"g64":"bd5bb63c3c362e87aac5ee1cea3a86215655b795e4c550b6269a169bfe820e4b",
          "k32":"82da699b311446c61e414d65218d9aff48cb74c454df8350c0c539bda2427637"}
PROMPTS = {"32704/archive_logbook":"229f084a4246613c7c7df4507b2611fca60e984d61174e853deb91239f88b1b8",
           "32704/held_out_logbook":"534be9ef0b589e26101507d005bfa077f9903ed201f8fbe57cfaf1839cd6e0e4"}

WRAPPER = """
    var schemaRequest: ListBoundary? {
        get { reader.schemaRequest }
        set { reader.schemaRequest = newValue }
    }
    var schemaReport: [String: Any]? { reader.schemaReport }
"""

ARGS = """args.count == 12, args[1] == "probe",
              Array(args[3...7]) == ["--kv-bits", "4", "--max-tokens", "64", "--list"],
              args[8] == "8", args[9] == "6", args[10] == "--stop",
              let count = Int(args[8]), let width = Int(args[9]),
              let schema = try? ListBoundary(count: count, width: width, mode: args[11]),"""

RUN = """        session.schemaRequest = schema
        var output = try runTurn { ids }
        guard let report = session.schemaReport else { throw EngineError("Missing boundary report") }
        output["schema_stop"] = report"""

CALL = """        guard let schema = schemaRequest, schemaReport == nil,
              limit == 64, !independent, reused == 0, prompt.count == 32704,
              capacity == 33792, tensors.count == 240, buffers.count == 240
        else { throw EngineError("Fresh registered list required") }
        var cursors: [Int] = []
        var report = try withExtendedLifetime((tensors, sink)) {
            try schema.generate(first: first, native: { consumed, initial, count, forward in
                let contextIDs = prompt + consumed
                var seen: [UInt32] = []
                let relay = TokenSink { token in
                    seen.append(token)
                    return forward(token)
                }
                let ok = withExtendedLifetime(relay) {
                    osc_generate(native, contextIDs, contextIDs.count, buffers, buffers.count,
                                 UInt32(capacity), initial, UInt32(count), { context, token in
                        Unmanaged<TokenSink>.fromOpaque(context!).takeUnretainedValue().push(token)
                    }, Unmanaged.passUnretained(relay).toOpaque())
                }
                guard ok else { throw EngineError() }
                let expected = contextIDs + seen
                guard seen.count == count,
                      osc_reusable(native, expected, expected.count) == expected.count - 1
                else { throw EngineError("Wrong consumed prefix") }
                cursors.append(expected.count - 1)
            }, forward: sink.push)
        }
        guard cursors == [prompt.count + schema.cut, prompt.count + 63]
        else { throw EngineError("Unexpected cursor sequence") }
        report["consumed_rows"] = cursors
        schemaReport = report
"""


def check(value,reason):
    if not value:
        raise ValueError(reason)


def sha(data):
    return sha256(data).hexdigest()


def pinned(path,pin):
    check(path.resolve()==path and sha(path.read_bytes())==pin,"diagnostic source drift")
    return path.read_bytes()


def render(profile):
    check(profile in STAGES,"profile")
    pinned(ORIGIN,PARENT)
    selected=runpy.run_path(str(ORIGIN))
    stock,_=selected["source"]()
    files,receipt=stock["render"](64) if profile=="g64" else selected["render"](profile)
    check(sha(receipt)==STAGES[profile],"prior source drift")
    old=json.loads(receipt)
    check(all(old["prompts"].get(k)==v for k,v in PROMPTS.items()),"prompt identities")
    kit,reader,cli=stock["KIT"]+"Oscilla.swift",stock["PROMPT"],stock["COMMAND"]
    once=selected["once"]
    a="    package var kvAllocatedBytes: Int"
    files[kit]=once(files[kit].decode(),a,WRAPPER+a).encode()
    a="final class PromptReader {"
    text=once(files[reader].decode(),a,a+"""
    var schemaRequest: ListBoundary?
    private(set) var schemaReport: [String: Any]?""")
    start=text.index("        let ok = withExtendedLifetime((tensors, sink))")
    finish=text.index("        priorChunks = nil",start)
    check(text[start:finish].count("osc_generate(")==1,"decoder anchor")
    files[reader]=b"\n".join([once(text,text[start:finish],CALL).encode()] +
                    [pinned(HERE/k,v) for k,v in SWIFT.items()])
    def entries(prompts):
        return "\n".join(f'        "{value}": 32704,' if k.startswith("32704/") else
                         f'        "{value}": 8192,' for k,value in sorted(prompts.items()))
    text=once(files[cli].decode(),entries(old["prompts"]),entries(PROMPTS))
    text=once(text,"""args.count == 7, args[1] == "probe",
              Array(args.dropFirst(3)) == ["--kv-bits", "4", "--max-tokens", "64"],""",ARGS)
    files[cli]=once(text,"        let output = try runTurn { ids }",RUN).encode()
    output=stock["hashes"](files)
    check({k for k,v in output.items() if old["output"][k]!=v}=={kit,reader,cli},"unexpected changes")
    manifest=dict(old,output=output,prompts=PROMPTS,stop_parent=sha(receipt),
                  generator={**old["generator"],**{"ProjectSchemaStop/"+k:v for k,v in
                              dict(SWIFT,**{"stage.py":sha(Path(__file__).read_bytes())}).items()}})
    return files,(json.dumps(manifest,sort_keys=True,separators=(",",":"))+"\n").encode()


def stage(profile,out=None):
    files,receipt=render(profile)
    if out is not None:
        out=out.absolute()
        check(".build" in out.parent.parts and ".." not in out.parts and out.resolve()==out,
              "use a new private directory under .build")
        out.mkdir(mode=0o700,parents=True)
        for name,raw in {**files,"stage.json":receipt}.items():
            path=out/name
            path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            with path.open("xb") as f:
                os.fchmod(f.fileno(),0o700 if name=="build.sh" else 0o600)
                f.write(raw)
    return sha(receipt)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("profile",choices=STAGES)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    os.umask(0o077)
    print(stage(args.profile,args.out))
