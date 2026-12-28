"""Render an isolated audit-only copy. No engine or Metal code is modified."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"ProjectSelective/stage.py"
SELECT = "43ea27c8a71e2edf73c74a49b2d10134117f1a8cf31752bfea274c3fcdcf9883"
AUDIT = "bb3efb2a30ea031a8942b0f6a7543b95b5ed4a9774dcf4cd67594439c1b0f8d6"
STAGES = {"k32":"82da699b311446c61e414d65218d9aff48cb74c454df8350c0c539bda2427637",
          "v32":"4d064f9b502329bedd1ddeb7804ba97f88177b327a5a9ec07b5240ab7d6e57c5"}
PROMPTS = {"8192/baseline":"05cc02989f4260066170adb39bb6a392f93e4ca114257f19cb8d2f5f3baddb77",
           "32704/baseline":"7cc157613709007b0c0d91db98203bc9ae09d4c9abc50eebe0f3acfd5ec6ad00"}

HEADER = """
    private(set) var freshKVAudit: [String: Any]?
    // Read the native consumed-prefix cursor. This lookup never starts a turn.
    func confirmsCursor(_ ids: [UInt32]) -> Bool {
        osc_reusable(handle.value, ids, ids.count) == ids.count - 1
    }
"""

BEFORE = """
        guard freshKVAudit == nil, limit == 64, reused == 0, !independent,
              buffers.count == 240, tensors.count == 240, c.kv_heads == 8, kvBits == 4,
              (prompt.count == 8192 && capacity == 9728) || (prompt.count == 32704 && capacity == 33792)
        else { throw ActiveKV.Failure.layout }
        var encoded = try JSONEncoder().encode(prompt)
        encoded.append(10)
        let audit = try ActiveKV(profile: "@PROFILE@", promptSHA: ActiveKV.hex(SHA256.hash(data: encoded)),
                                 n: prompt.count, pitch: capacity)
        func plane(_ i: Int) throws -> Data {
            let data = tensors[i].asData(access: .noCopy).data
            guard let base = buffers[i].data, buffers[i].bytes == data.count,
                  data.withUnsafeBytes({ (raw: UnsafeRawBufferPointer) in
                      raw.baseAddress == UnsafeRawPointer(base)
                  }) else { throw ActiveKV.Failure.extent }
            return data
        }
        let before = try audit.snapshot(rows: prompt.count, read: plane)
"""
AFTER = """
        freshKVAudit = try withExtendedLifetime(tensors) {
            try audit.finish(before: before, read: plane)
        }
"""
OUTPUT = """
        var output = try runTurn { ids }
        guard let proof = session.freshKVAudit,
              proof["prompt_sha256"] as? String == sha256(data),
              proof["profile"] as? String == "@PROFILE@"
        else { throw ActiveKV.Failure.history }
        output["active_kv"] = proof
        output["native_active_rows"] = length + 63
"""


def digest(raw):
    return sha256(raw).hexdigest()


def check(ok,why):
    if not ok:
        raise ValueError(why)


def render(profile):
    audit = HERE/"ActiveKV.swift"
    check(profile in STAGES and PARENT.resolve()==PARENT and digest(PARENT.read_bytes())==SELECT and
          audit.resolve()==audit and digest(audit.read_bytes())==AUDIT,"unregistered audit host")
    parent = runpy.run_path(str(PARENT))
    host,_ = parent["source"]()
    files,prior = parent["render"](profile)
    check(digest(prior)==STAGES[profile],"wrong parent profile")
    original = json.loads(prior)
    reader,kit,cli = host["PROMPT"],host["KIT"]+"Oscilla.swift",host["COMMAND"]
    once = parent["once"]
    a = "final class PromptReader {"
    text = once(files[reader].decode(),a,a+HEADER)
    a = "        // Cache arrays own the borrowed pointers. The synchronous C++ call drains all commands."
    text = once(text,a,BEFORE.replace("@PROFILE@",profile)+a)
    a = "        guard ok else { throw EngineError() }\n        priorChunks = nil"
    text = once(text,a,"        guard ok else { throw EngineError() }\n"+AFTER+"        priorChunks = nil")
    files[reader] = text.encode()+b"\n"+audit.read_bytes()
    a = "    package var kvAllocatedBytes: Int"
    text = once(files[kit].decode(),a,"    package var freshKVAudit: [String: Any]? { reader.freshKVAudit }\n"+a)
    a = "        if !pending.isEmpty { onText(tokenizer.decode(tokens: pending, skipSpecialTokens: true)) }"
    text = once(text,a,"""        guard fixed, !independent, generated.count == 64, reader.confirmsCursor(prompt + generated)
        else { throw ActiveKV.Failure.history }
"""+a)
    files[kit] = text.encode()
    def lines(items):
        return "\n".join(f'        "{val}": {name.split("/")[0]},' for name,val in sorted(items.items()))
    check(all(original["prompts"][k]==v for k,v in PROMPTS.items()),"different baseline prompts")
    text = once(files[cli].decode(),lines(original["prompts"]),lines(PROMPTS))
    files[cli] = once(text,"        let output = try runTurn { ids }",
                      OUTPUT.replace("@PROFILE@",profile).rstrip()).encode()
    outputs = host["hashes"](files)
    check({p for p in outputs if outputs[p]!=original["output"][p]}=={kit,reader,cli},"extra changes")
    manifest = dict(original,output=outputs,prompts=PROMPTS,audit_parent=STAGES[profile],
        audit_format="oscilla-kv-v1",generator={**original["generator"],"ProjectActiveKV/ActiveKV.swift":AUDIT,
                                              "ProjectActiveKV/stage.py":digest(Path(__file__).read_bytes())})
    return files,(json.dumps(manifest,sort_keys=True,separators=(",",":"))+"\n").encode()


def stage(profile,out=None):
    files,receipt = render(profile)
    if out is not None:
        out = out.absolute()
        check(".build" in out.parent.parts and ".." not in out.parts and out.resolve()==out,
              "choose a new private folder below .build")
        out.mkdir(mode=0o700,parents=True)
        for name,data in {**files,"stage.json":receipt}.items():
            path = out/name
            path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            with path.open("xb") as stream:
                os.fchmod(stream.fileno(),0o700 if name=="build.sh" else 0o600)
                stream.write(data)
    return digest(receipt)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("profile",choices=STAGES)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    os.umask(0o077)
    print(stage(args.profile,args.out))
