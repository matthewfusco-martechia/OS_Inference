"""Render an audit-only reader in memory. No command, staging or launch path."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = HERE.parent/"LongContextRecovery"
REVIEW = ROOT/"Review"
KIT = "Apps/BaselineBench/Sources/OscillaSessionKit/"
SESSION = KIT+"Oscilla.swift"
BASE = "Sources/OscillaEngine/"
COMPONENTS = "700898e27dc67ae58b5781186b51e81c687d7f7ac46ac335d9b3769a71edb2b2"
PINS = {
    HERE/"check.py":"ea6c420afa489ae29a159408ffae0ebade136d264673c3f806c145164dff08a2",
    HERE/"MixedState.swift.in":"e9005cf8f62bfd6269a11877a2ace1089cd23162fd1a5547848514b3fa539fe7",
    PARENT/"components.py":"d7cb0d960495d6dcafb61951f6b8c621f00c4d3574e3dce65849da57f33abfc8",
    REVIEW/SESSION:"2b4ae838c396c11148a3ccd0fad929b8ed07cd40fc7d7ba2199d917d0eb386ce",
    REVIEW/BASE/"Backend.hpp":"e1ad7e0247922c9e592038438853f274e261edb30d210a697981c7dc5b95536c",
    REVIEW/BASE/"include/OscillaEngine.h":"c75e7cb40e18e1272fbc78d366019d82deb270c99f919fed4dd5f67a3b0aa1b4",
    REVIEW/BASE/"Checkpoint.mm":"3280fce6bbbe88e6f92497e2ff22f773d4c86981d94319d6f720aeb16c9c12cc",
    REVIEW/BASE/"Metal/ProjectAttention.hpp":"851df1facb2bb055c9e5e81a77a36446a63e67850c100e2e9288cb600378395f",
    REVIEW/"Sources/OscillaKernels/Metal/QMV.metal.swift":
        "f2a8ba35833bfa6bc78e2fb11cdda0c2902588480dab7671f25619b29841dd87",
    REVIEW/"Sources/OscillaKernels/Metal/Prelude.metal.swift":
        "d5bf1f7d52d478870eaea452708bbe62e7c6edf0a3f0d6fb5afdf5d453095e95",
}


def checked(path):
    if path.resolve()!=path or not path.is_file():
        raise ValueError("missing or redirected dependency")
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=PINS[path]:
        raise ValueError("changed source")
    return raw.decode()


def sources():
    for path in PINS:
        checked(path)
    a = runpy.run_path(str(HERE/"check.py"))
    b = runpy.run_path(str(PARENT/"components.py"))
    stamp = (json.dumps(b["receipt"](),indent=2,sort_keys=True)+"\n").encode()
    if sha256(stamp).hexdigest()!=COMPONENTS:
        raise ValueError("parent drift")
    files = b["render"]()
    once = b["once"]
    prompts = [r["score"]["prompt"] for r in a["anchors"]().values()]
    template = checked(HERE/"MixedState.swift.in")
    template = once(template,"@PROMPTS@",",\n".join('        "'+h+'"' for h in prompts))
    template = once(template,"@MIXED@",a["layout_hash"](a["MIXED"]))
    template = once(template,"@CONTROL@",a["layout_hash"](a["CONTROL"]))

    # Only the package API with fixed callbacks is allowed. Keep original scheduling and cursor writes.
    cpp = files[b["ENGINE"]].decode()
    cpp = once(cpp,"if (!emit(context, first) || limit == 1) return true;",
               'require(emit(context, first), "Incomplete first callback");')
    cpp = once(cpp,"if (!emit(context, token)) break;",
               'require(emit(context, token), "Incomplete callback");')
    cpp = once(cpp,"        gpu.finish();",'''        gpu.finish();
        require(queued==63 && m->prefix.size()==32767, "Wrong consumed length");''')
    files[b["ENGINE"]] = cpp.encode()

    text = files[b["PROMPT"]].decode()
    decl = "final class PromptReader {"
    text = once(text,decl,decl+"\n    private(set) var mixedState: [String:Any]?")
    text = once(text,"        let flags = ProcessInfo.processInfo.environment","""        let audit = try MixedState(mixed: exactValues, prompt: prompt)
        guard mixedState == nil else { throw MixedState.Failure.request }
        let flags = ProcessInfo.processInfo.environment""")
    start = text.index("        // Cache arrays own")
    end = text.index("        priorChunks = nil",start)
    call = text[text.index("        let ok = withExtendedLifetime(",start):end]
    call = once(call,"(tensors, sink)","(tensors, observed)")
    call = once(call,"buffers, buffers.count","mapped, mapped.count")
    call = once(call,"Unmanaged.passUnretained(sink)","Unmanaged.passUnretained(observed)")
    text = once(text,text[start:end],"""        mixedState = try audit.run(tensors: tensors, descriptors: buffers, owners: {
            self.cache.flatMap { $0.innerState() }
        }, native: { mapped in
            var ids = [UInt32]()
            let observed = TokenSink { token in
                ids.append(token)
                return sink.push(token)
            }
"""+ "".join("    "+line for line in call.splitlines(keepends=True)) + """            return ids
        }, cursor: { predictions in
            let stream = prompt + predictions
            return osc_reusable(native, stream, stream.count)
        })
""")
    files[b["PROMPT"]] = ("import CryptoKit\n"+text+"\n"+template).encode()
    session = checked(REVIEW/SESSION)
    key = "    package var kvAllocatedBytes: Int"
    session = once(session,key,"    package var mixedState: [String:Any]? { reader.mixedState }\n"+key)
    key = "        guard !busy else"
    session = once(session,key,"""        guard fixed, !independent, limit == 64 else { throw EngineError("Fixed fresh audit required") }
"""+key)
    files[SESSION] = session.encode()
    return files


def receipt():
    return dict(parent=COMPONENTS,inputs={str(p.relative_to(ROOT)):h for p,h in PINS.items()},
                outputs={name:sha256(raw).hexdigest() for name,raw in sources().items()},
                launch_allowed=False,compiled=False)


if __name__=="__main__":
    print(json.dumps(receipt(),sort_keys=True,indent=2))
