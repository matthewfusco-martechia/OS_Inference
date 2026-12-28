"""Render an isolated one-shot next-ID experiment. Leave production files untouched."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
SELECT="43ea27c8a71e2edf73c74a49b2d10134117f1a8cf31752bfea274c3fcdcf9883"
SWIFT="ff6ee51a8e6f79b6054333df86a63e3117de51fe3e586af528cb4dc6497e9d98"
OLD={"g64":"bd5bb63c3c362e87aac5ee1cea3a86215655b795e4c550b6269a169bfe820e4b",
     "k32":"82da699b311446c61e414d65218d9aff48cb74c454df8350c0c539bda2427637"}
# SHA-256 of compact input arrays. The supplied prefix ends before the expected stop.
HISTORY={"archive_dictionary":"6905ee25f927efb5bff31a590723c3c3df0be75a3d612bca357c164ea0b29207",
         "archive_logbook":"6d5b75a5f07a15b1881d6194a0d84ff9e18de478ed515ce38f5ee1244d59ebdc",
         "agent_a":"0f20dc7c145761b67e238f9d9866f9c58d09a1a67e8782ee1671c53ee93f3428",
         "chat":"f53658f6614ffbc913553dbcbb76a6df66c4d03263c228074500b8aa834b6d19"}

SESSION="""
    package func measure(_ prompt: [UInt32], _ teacher: [UInt32]) throws
        -> (proposals: [UInt32], echoed: [UInt32], cursors: [Int]) {
        guard !busy, history.isEmpty, reader.teacher == nil else { throw EngineError("One request only") }
        busy = true
        reader.teacher = teacher
        var observed: [UInt32] = []
        let sink = TokenSink { token in
            observed.append(token)
            return true
        }
        let reused = try reader.generate(prompt, limit: 64, independent: false, sink: sink)
        guard reused == 0, let (echoed, cursors) = reader.checkedHistory,
              observed.count == teacher.count + 1, echoed == teacher
        else { throw EngineError("Incomplete matched history") }
        return (observed, echoed, cursors)
    }
}
"""

CALL="""
        guard let supplied = teacher, checkedHistory == nil, !independent,
              matching == 0, reused == 0, limit == 64, extended, prompt.count == 32704,
              capacity == 33792, width == 2044, tensors.count == 240, buffers.count == 240
        else { throw EngineError("Fresh YARN history required") }
        defer { osc_reset(native) }
        checkedHistory = try withExtendedLifetime((tensors, sink)) {
            try MatchedHistory.measure(supplied, first: first, native: { consumed, input in
                try Task.checkCancellation()
                let context = prompt + consumed
                var seen: [UInt32] = []
                let relay = TokenSink { token in
                    seen.append(token)
                    return seen.count <= 2
                }
                let ok = withExtendedLifetime(relay) {
                    osc_generate(native, context, context.count, buffers, buffers.count, UInt32(capacity),
                                 input, 2, { object, token in
                        Unmanaged<TokenSink>.fromOpaque(object!).takeUnretainedValue().push(token)
                    }, Unmanaged.passUnretained(relay).toOpaque())
                }
                guard ok else { throw EngineError() }
                let checked = context + [input, 0]
                return (seen, osc_reusable(native, checked, checked.count))
            }, record: sink.push)
        }
        priorChunks = nil
        success = true
        return reused
"""

ARGS="""args.count == 7, args[1] == "probe",
              Array(args.dropFirst(3)) == ["--kv-bits", "4", "--matched-history", "teacher.json"],"""

LOAD="""
        let teacherURL = input.deletingLastPathComponent().appendingPathComponent(args[6])
        let attrs2 = try teacherURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
        guard attrs2.isRegularFile == true, let count = attrs2.fileSize, (1...512).contains(count)
        else { throw EngineError("Missing teacher input") }
        let teacherData = try Data(contentsOf: teacherURL)
        let teacherSHA = sha256(teacherData)
        guard histories[sha256(data)] == teacherSHA else { throw EngineError("Unregistered history") }
        let teacher = try JSONDecoder().decode([UInt32].self, from: teacherData)
"""

RUN="""
        let start = DispatchTime.now().uptimeNanoseconds
        let result = try session.measure(ids, teacher)
        let duration = DispatchTime.now().uptimeNanoseconds - start
        let memory = try ProcessMemorySnapshot.take()
        let echo = try JSONEncoder().encode(result.echoed)
        var encoded = echo
        encoded.append(10)
        guard sha256(encoded) == teacherSHA, result.cursors.count == teacher.count
        else { throw EngineError("Bad teacher echo") }
        let receipt: [String: Any] = [
            "schema": 1, "mode": "matched", "profile": "@PROFILE@", "prompt_sha256": sha256(data),
            "teacher_sha256": teacherSHA, "echo_sha256": sha256(encoded),
            "prompt_rows": length, "cursors": result.cursors, "limit_per_call": 2,
            "native_calls": teacher.count, "reused": 0
        ]
        var log = Data("MATCHED ".utf8)
        log.append(try JSONSerialization.data(withJSONObject: receipt, options: [.sortedKeys]))
        log.append(10)
        try FileHandle.standardError.write(contentsOf: log)
        let output: [String: Any] = [
            "kind": "conditional_next_id", "proposals": result.proposals, "supplied_count": teacher.count,
            "text": NSNull(), "prompt_ids": NSNull(), "duration_ns": duration,
            "kv_group_size": groupSize, "kv_allocated_bytes": session.kvAllocatedBytes,
            "phys_footprint_peak_bytes": memory.physFootprintPeak, "resident_bytes": memory.residentSize
        ]
"""


def digest(data):
    return sha256(data).hexdigest()


def check(ok,why):
    if not ok:
        raise ValueError(why)


def read(path,pin):
    data=path.read_bytes()
    check(path.resolve()==path and digest(data)==pin,"source drift")
    return data


def render(profile):
    check(profile in OLD,"profile")
    path=HERE.parent/"ProjectSelective/stage.py"
    read(path,SELECT)
    selected=runpy.run_path(str(path))
    once=selected["once"]
    host,_=selected["source"]()
    files,raw=host["render"](64) if profile=="g64" else selected["render"]("k32")
    check(digest(raw)==OLD[profile],"source registration")
    old=json.loads(raw)
    reader,session,cli=host["PROMPT"],host["KIT"]+"Oscilla.swift",host["COMMAND"]
    text=files[session].decode()
    files[session]=(text[:text.index("    private func turn(")]+SESSION).encode()
    text=files[reader].decode()
    a="final class PromptReader {"
    text=once(text,a,a+"""
    var teacher: [UInt32]?
    private(set) var checkedHistory: ([UInt32], [Int])?""")
    start=text.index("        let ok = withExtendedLifetime((tensors, sink))")
    stop=text.index("        return reused",start)+len("        return reused")
    check(text[start:stop].count("osc_generate(")==1,"decode anchor")
    files[reader]=once(text,text[start:stop],CALL).encode()+b"\n"+read(HERE/"Matched.swift",SWIFT)
    prompts={f"32704/{key}":old["prompts"][f"32704/{key}"] for key in HISTORY}
    text=files[cli].decode()
    start=text.index("    static let prompts:")
    stop=text.index("    static let metadata:")
    lookup={prompts[f"32704/{k}"]:v for k,v in HISTORY.items()}
    text=once(text,text[start:stop],
        "    static let prompts: [String: Int] = [\n"+
        "".join(f'        "{p}": 32704,\n' for p in lookup)+"    ]\n"+
        "    static let histories: [String: String] = [\n"+
        "".join(f'        "{p}": "{v}",\n' for p,v in lookup.items())+"    ]\n")
    text=once(text,"""args.count == 7, args[1] == "probe",
              Array(args.dropFirst(3)) == ["--kv-bits", "4", "--max-tokens", "64"],""",ARGS)
    text=once(text,"queued offline synthetic probe with fixed 4-bit KV and 64 predictions",
              "offline matched-history diagnostic")
    a="        // The enclosing runner"
    text=once(text,a,LOAD+a)
    start=text.index("        func runTurn(")
    stop=text.index("        let capacity =",start)
    text=once(text,text[start:stop],RUN.replace("@PROFILE@",profile))
    files[cli]=text.encode()
    output=host["hashes"](files)
    check({k for k,h in output.items() if h!=old["output"][k]}=={reader,session,cli},"unexpected deltas")
    receipt=dict(old,output=output,prompts=prompts,matched_parent=OLD[profile],
                 mode="conditional_next_id",profile=profile,teacher_sha256=HISTORY,
                 generator={**old["generator"],"ProjectMatchedHistory/Matched.swift":SWIFT,
                    "ProjectMatchedHistory/stage.py":digest(Path(__file__).read_bytes())})
    del receipt["forced_predictions"]
    return files,(json.dumps(receipt,sort_keys=True,separators=(",",":"))+"\n").encode()


def stage(profile,out):
    files,receipt=render(profile)
    if out is not None:
        dest=out.absolute()
        check(".build" in dest.parent.parts and dest.resolve()==dest and ".." not in dest.parts,
              "new private folder under .build required")
        dest.mkdir(parents=True,mode=0o700)
        for name,raw in {**files,"stage.json":receipt}.items():
            path=dest/name
            path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            with path.open("xb") as f:
                os.fchmod(f.fileno(),0o700 if name=="build.sh" else 0o600)
                f.write(raw)
    return digest(receipt)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("profile",choices=OLD)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    print(stage(args.profile,args.out))
