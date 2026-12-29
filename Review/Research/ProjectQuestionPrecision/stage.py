"""Build an in-memory Swift-only overlay from the pinned K32 order source."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
SOURCE = "c9611710a5727bd58ab3ceb00160acb5d26d60572623f33abbb335393f8be250"
old = HERE.parent/"ProjectEarlyRetrieval/stage.py"
if old.resolve() != old or sha256(old.read_bytes()).hexdigest() != SOURCE:
    raise ValueError("changed stage helpers")
base = runpy.run_path(str(old))
digest, once, check_ok, KIT = (base[k] for k in ("digest","once","require","KIT"))
READER, SESSION = KIT+"PromptReader.swift", KIT+"Oscilla.swift"


def reader(s, active):
    a = "final class PromptReader {"
    s = once(s,a,a+active["HEADER"]+"    private(set) var questionProof: [String: Any]?\n")
    s = once(s,"    init(_ packed: QuantizedKVCache) {","""    private let question: QuestionCarry
    private let layer: Int
    init(_ packed: QuantizedKVCache, question: QuestionCarry, layer: Int) {
        self.question = question
        self.layer = layer""")
    a = "            let (k, v) = update(keys: keys, values: values)"
    s = once(s,a,"""            let start = offset
            question.observe(layer, start, keys, values)
"""+a+"""
            if start == 32703 { return question.attend(layer, queries, k, v, scale, mask) }""")
    a = "        let promptCache: [BaseKVCache]"
    s = once(s,a,"""        guard prompt.count == 32704, limit == 64, width == 2044, freshKVAudit == nil
        else { throw EngineError("Fresh 32K prompt required") }
        let carry = try QuestionCarry()
"""+a)
    s = once(s,"packed.map { ChunkKVCache($0) }",
             "packed.enumerated().map { ChunkKVCache($0.element, question: carry, layer: $0.offset) }")
    a = "        let output = withPreparedCache(promptCache, lengths: rem.sequenceLengths) {"
    s = once(s,a,"        try carry.boundary()\n"+a)
    before = once(active["BEFORE"],"        encoded.append(10)\n","").replace("@PROFILE@","k32")
    a = "        // Cache arrays own the borrowed pointers."
    s = once(s,a,once(before,"var encoded","let encoded")+
             "        questionProof = try carry.finish(audit, read: plane)\n"+a)
    a = "        guard ok else { throw EngineError() }\n"
    return once(s,a+"        priorChunks = nil",a+active["AFTER"]+"        priorChunks = nil")


def render(parent):
    for name,pin in base["PINS"].items():
        path = HERE.parent/name
        check_ok(path.resolve() == path and digest(path.read_bytes()) == pin,"pinned helper")
    active = runpy.run_path(str(HERE.parent/"ProjectActiveKV/stage.py"))
    order = runpy.run_path(str(HERE.parent/"ProjectListOrder/stage.py"))
    files, prior = order["render"]("k32", Path(parent))
    check_ok(digest(prior)==base["ORDER"],"order source")
    cli = order["COMMAND"]
    side = HERE/"Carry.swift.in"
    check_ok(side.resolve()==side,"unsafe template")
    template = side.read_bytes()
    files[READER] = (reader(files[READER].decode(),active).encode()+b"\n"+
                     (HERE.parent/"ProjectActiveKV/ActiveKV.swift").read_bytes()+b"\n"+template)
    a = "    package var kvAllocatedBytes: Int"
    s = once(files[SESSION].decode(),a,"""    package var freshKVAudit: [String: Any]? { reader.freshKVAudit }
    package var questionProof: [String: Any]? { reader.questionProof }
"""+a)
    a = "        if !pending.isEmpty { onText(tokenizer.decode(tokens: pending, skipSpecialTokens: true)) }"
    files[SESSION] = once(s,a,"""        guard fixed, !independent, generated.count == 64, reader.confirmsCursor(prompt + generated)
        else { throw ActiveKV.Failure.history }
"""+a).encode()
    a = '        guard env["OS_CORE_QUEUE"]'
    s = once(files[cli].decode(),a,"""        guard env["OS_EARLY_KEYS"] == nil, env["OS_TAIL_VALUES"] == nil,
              let mode = env["OS_QUESTION_PRECISION"], ["reference","shadow","bf16"].contains(mode)
        else { throw EngineError("Explicit singleton mode required") }
"""+a)
    output = active["OUTPUT"].replace("@PROFILE@","k32")
    files[cli] = once(s,"        let output = try runTurn { ids }",output+"""        guard let marker = session.questionProof,
              marker["mode"] as? String == mode, marker["prompt_sha256"] as? String == sha256(data)
        else { throw ActiveKV.Failure.history }
        output["question_precision"] = marker""").encode()
    original = json.loads(prior)
    hashes = {name:digest(data) for name,data in files.items()}
    check_ok({k for k,v in hashes.items() if v!=original["output"][k]}=={cli,READER,SESSION},"overlay extent")
    generator = {**original["generator"],**base["PINS"],"ProjectEarlyRetrieval/stage.py":SOURCE,
                 "ProjectQuestionPrecision/Carry.swift.in":digest(template),
                 "ProjectQuestionPrecision/stage.py":digest(Path(__file__).read_bytes())}
    receipt = dict(original,profile="question-k32",order_stage=base["ORDER"],output=hashes,
                   generator=generator,modes=["reference","shadow","bf16"],audit_format="oscilla-kv-v1",
                   history=[32640,32703],query_row=32703,carry_bytes=10321920)
    return files,(json.dumps(receipt,sort_keys=True,separators=(",",":"))+"\n").encode()


def inherit(name):
    fn = base[name]
    return FunctionType(fn.__code__,dict(fn.__globals__, render=render),name,fn.__defaults__)


stage,check = inherit("stage"),inherit("check")

if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--parent",required=True,type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--check",action="store_true")
    a = p.parse_args()
    os.umask(0o077)
    if a.check:
        check_ok(a.out is not None,"--check needs --out")
        check(a.parent,a.out)
        print(digest((a.out/"stage.json").read_bytes()))
    else:
        print(stage(a.parent,a.out))
