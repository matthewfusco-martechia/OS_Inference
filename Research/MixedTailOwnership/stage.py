"""In-memory source derivation only. The ordinary ABI is refused and no CLI is supplied."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"MixedStateAudit"
REVIEW = HERE.parents[1]/"Review"
PARENT_RECEIPT = "51dfc55a4de272ed5c0c281c28d04346d5cc449b927a377f201e91c0a5941e1b"
PINS = {
    PARENT/"bind.py":"2b27fcdb67514fe6128d696b447eb295a60d7423d6a9cd0f25ceb27e3f4938d1",
    HERE/"Singleton.swift.in":"d67685670093eca3b2c485ba3a1c8bbb150c97431593bbeb5cd690d98eddef5d",
    HERE/"Tail.swift.in":"7873489e880cb28f5a234e4341b87284fe67751ad4dba09dc0e43e9b467151ec",
    HERE/"native.py":"74f540f4cb39fb23fd3beeeee6506c8ff3b8a86ce7f9aa814b0b8fd9f73a0f63",
}


def read(p):
    if not p.is_file() or p.resolve()!=p:
        raise ValueError("missing or redirected source")
    raw=p.read_bytes()
    if sha256(raw).hexdigest()!=PINS[p]:
        raise ValueError("source changed")
    return raw.decode()


def prompt(text,once,between):
    # Preserve the existing SHA domains and active head order. Final hashes concatenate
    # each head's prompt and generated rows, never all prompt heads then all tail heads.
    text = text[:text.index("    // Only inspect future locations")]+"}\n"
    text = once(text,"    private(set) var mixedState:","    private(set) var tailCounts: [String:Int]?\n    private(set) var mixedState:")
    text = once(text,'        let flags = ProcessInfo.processInfo.environment','''        let flags = ProcessInfo.processInfo.environment
        guard let mode = flags["OS_TAIL_OBSERVE"], ["0","1"].contains(mode)
        else { throw MixedState.Failure.request }
        let observing = mode == "1"''')
    text = once(text,"var buffers = [OscBuffer]()","var buffers = [OscProjectView]()")
    text = between(text,"                buffers.append(view.data.withUnsafeBytes {",
                   "            }\n            if typed != nil",'''                guard let ptr = mlx_array_data_uint8(array.ctx) else { throw MixedState.Failure.owner }
                buffers.append(OscProjectView(data:UnsafeRawPointer(ptr), bytes:array.nbytes))
''')
    text = once(text,"[OscBuffer(),OscBuffer()]","[OscProjectView(),OscProjectView()]")
    text = once(text,"mixedState = try audit.run(tensors: tensors, descriptors: buffers, owners:",
                "let (snapshot,taps) = try audit.runSplit(tensors:tensors, descriptors:buffers, observe:observing, owners:")
    text = once(text,"}, native: { mapped in","}, native: { tail in")
    text = once(text,"osc_generate(native, prompt, prompt.count, mapped, mapped.count, UInt32(capacity),",
                """osc_generate_tail(native, prompt, prompt.count, buffers, buffers.count,
                                  tail.planes, tail.planes.count, tail.taps,""")
    text = once(text,"        priorChunks = nil\n        if (independent",'''        var replayed = 0, sensitive = 0
        let dense = cache.compactMap { $0 as? DenseValueLayer }
        guard dense.count == (exactValues ? 4 : 0) else { throw MixedState.Failure.mapping }
        for layer in dense {
            guard layer.attended == Array(repeating:2044,count:15)+[2043,1] else {
                throw MixedState.Failure.write
            }
            if observing {
                guard let sample = layer.sample else { throw MixedState.Failure.write }
                sensitive += try autoreleasepool { try sample.verify(layer.innerState()) }
                replayed += 1
                layer.sample = nil
            }
        }
        tailCounts = ["observe":observing ? 1 : 0, "pitch":512, "consumed":63,
                      "tail_bytes":512*audit.row, "tap_bytes":262144,
                      "decode_samples":taps, "direct_calls":dense.count, "history_calls":16*dense.count,
                      "replay_count":replayed, "sensitive_count":sensitive, "copy_bytes":22528*replayed]
        mixedState = snapshot
        priorChunks = nil
        if (independent''')
    text = once(text,"    private(set) var writes = 0","""    private(set) var writes = 0
    private(set) var attended = [Int]()
    var sample: Singleton?""")
    text = once(text,"""        return MLXFast.scaledDotProductAttention(queries: queries, keys: k, values: v,
                                                 scale: scale, mask: mask)""",
                """        let result = MLXFast.scaledDotProductAttention(queries: queries, keys: k, values: v,
                                                 scale: scale, mask: mask)
        attended.append(keys.dim(2))
        if offset == 32704 && ProcessInfo.processInfo.environment["OS_TAIL_OBSERVE"] == "1" {
            sample = Singleton(queries,keys,result,scale,mask)
        }
        return result""")
    text = once(text,"_ descriptors: [OscBuffer]","_ descriptors: [OscProjectView]")
    text = once(text,"raw.baseAddress == UnsafeRawPointer(base)",
                "raw.baseAddress == base && mlx_array_data_uint8(a.ctx).map { UnsafeRawPointer($0) } == base")
    text = once(text,"checkValues: Bool) throws -> Mark {","""checkValues: Bool, tail: NativeTail? = nil) throws -> Mark {
        guard (rows == Self.n && tail == nil) || (rows == Self.last && tail != nil && !checkValues)
        else { throw Failure.cursor }""")
    text = once(text,"let range = first ..< first + rows*slot.width","let range = first ..< first + Self.n*slot.width")
    text = once(text,"                    if checkValues && slot.dtype",'''                    if let tail {
                        let suffix = tail.head(slot,h)
                        hash.update(bufferPointer:UnsafeRawBufferPointer(rebasing:suffix[..<(63*slot.width)]))
                    }
                    if checkValues && slot.dtype''')
    return "import Darwin\nimport Cmlx\n"+text+read(HERE/"Tail.swift.in")+"\n"+read(HERE/"Singleton.swift.in")


def sources():
    for p in PINS:
        read(p)
    b = runpy.run_path(str(PARENT/"bind.py"))
    if sha256((json.dumps(b["receipt"](),sort_keys=True,indent=2)+"\n").encode()).hexdigest()!=PARENT_RECEIPT:
        raise ValueError("parent drift")
    n = runpy.run_path(str(HERE/"native.py"))
    files = b["sources"]()
    for name in ("Backend.hpp","include/OscillaEngine.h"):
        p = b["BASE"]+name
        files[p]=b["checked"](REVIEW/p).encode()
    n["adapt"](files)
    key = b["KIT"]+"PromptReader.swift"
    files[key] = prompt(files[key].decode(),n["once"],n["between"]).encode()
    key = b["SESSION"]
    files[key] = n["once"](files[key].decode(),"    package var mixedState:",
                          "    package var tailCounts: [String:Int]? { reader.tailCounts }\n    package var mixedState:").encode()
    return files


def receipt():
    return dict(parent=PARENT_RECEIPT,inputs={str(k.relative_to(HERE.parent)):v for k,v in PINS.items()},
                outputs={k:sha256(v).hexdigest() for k,v in sources().items()},
                compiled=False,launch_allowed=False)


if __name__=="__main__":
    print(json.dumps(receipt(),sort_keys=True,indent=2))
