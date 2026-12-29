"""Isolated K32 observer. Without --out, render and check the source receipt in memory."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
EARLY = "c9611710a5727bd58ab3ceb00160acb5d26d60572623f33abbb335393f8be250"
ARGMAX = "33221b25d34c8395ede120f9d2e9576f9c6533f33008407029b967e167320ea2"
path = HERE.parent/"ProjectEarlyRetrieval/stage.py"
if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=EARLY:
    raise ValueError("source helper")
E = runpy.run_path(str(path))
once, require, digest, BASE, KIT = (E[k] for k in ("once","require","digest","BASE","KIT"))
MODES = ["off","on"]
STRIDE = 311296


def metal(s):
    s = once(s,"    bool packedCache = false;", "    bool packedCache = false;\n    Buffer snapshots = nil;")
    s = once(s,"bool packed) override {","bool packed, OscBuffer choices) override {")
    s = once(s,"        packedCache = packed;", """        require(packed && c.vocab == 151936 && capacity == 33792 && cache.empty() &&
                (choices.data ? choices.bytes == 622592 : choices.bytes == 0), "Choice extent");
        if (choices.data) snapshots = wrap(choices.data, choices.bytes);
        packedCache = packed;""")
    s = once(s,"        cache.clear();","        snapshots = nil;\n        cache.clear();")
    s = once(s,"        p->position = position;", """        require(step < 63 && position == 32704 + step && p->forced == -1, "Choice input");
        p->position = position;""")
    # The next command may already be in flight when the CPU waits on this step.
    # Snapshot in the current command, following its unmodified greedy dispatch.
    stop = "        [enc endEncoding];\n        commands[s] = cb;"
    return once(s,stop,"""        [enc endEncoding];
        if (snapshots && (step == 41 || step == 47)) {
            auto b = [cb blitCommandEncoder];
            require(b != nil, "Choice copy");
            const NSUInteger base = (step == 41 ? 0 : 311296);
            const NSUInteger header = base + 2*c.vocab;
            [b copyFromBuffer:logits sourceOffset:0 toBuffer:snapshots destinationOffset:base size:2*c.vocab];
            [b copyFromBuffer:parameters sourceOffset:256*s toBuffer:snapshots destinationOffset:header size:16];
            [b copyFromBuffer:results sourceOffset:4*s toBuffer:snapshots destinationOffset:header+16 size:4];
            [b copyFromBuffer:tokens sourceOffset:4*s toBuffer:snapshots destinationOffset:header+20 size:4];
            [b copyFromBuffer:tokens sourceOffset:4*p->next toBuffer:snapshots destinationOffset:header+24 size:4];
            [b endEncoding];
        }
        commands[s] = cb;""")


def reader(s,active,helper):
    a = "final class PromptReader {"
    s = once(s,a,a+active["HEADER"]+"    private(set) var choiceProof: [String: Any]?\n")
    before = once(active["BEFORE"],"        encoded.append(10)\n","").replace("@PROFILE@","k32")
    a = "        // Cache arrays own the borrowed pointers."
    s = once(s,a,"""        guard prompt.count == 32704, width == 2044 else { throw ActiveKV.Failure.layout }
""" + once(before,"var encoded","let encoded") + "        let choice = try ChoiceMargin()\n"+a)
    s = once(s,"withExtendedLifetime((tensors, sink))","withExtendedLifetime((tensors, sink, choice))")
    s = once(s,"first, UInt32(limit),","choice.pages, first, UInt32(limit),")
    a = "        guard ok else { throw EngineError() }\n"
    s = once(s,a+"        priorChunks = nil",a+active["AFTER"]+"""        choiceProof = try choice.proof(audit.promptSHA)
        priorChunks = nil""")
    return "import CryptoKit\nimport Darwin\n"+s+"\n"+helper


def cli(s,active):
    a = '        guard env["OS_CORE_QUEUE"]'
    s = once(s,a,"""        guard env["OS_REQUIRE_POWER"] == "1",
              let mode = env["OS_CHOICE_MARGIN"], ["off","on"].contains(mode)
        else { throw EngineError("Explicit choice audit required") }
"""+a)
    a = "            var first: Double?"
    s = once(s,a,"            var callbacks = [UInt64]()\n"+a)
    s = once(s,"                last = elapsed()","""                let tick = DispatchTime.now().uptimeNanoseconds - start
                callbacks.append(tick)
                last = Double(tick) / 1e9""")
    a = '                "token_ids": result.ids,'
    s = once(s,a,'                "callback_ns": callbacks,\n'+a)
    return once(s,"        let output = try runTurn { ids }",active["OUTPUT"].replace("@PROFILE@","k32")+"""
        guard let marker = session.choiceProof, marker["mode"] as? String == mode,
              marker["prompt_sha256"] as? String == sha256(data)
        else { throw ActiveKV.Failure.history }
        output["choice"] = marker""")


def session(s):
    a = "    package var kvAllocatedBytes: Int"
    s = once(s,a,"""    package var freshKVAudit: [String: Any]? { reader.freshKVAudit }
    package var choiceProof: [String: Any]? { reader.choiceProof }
"""+a)
    a = "        if !pending.isEmpty { onText(tokenizer.decode(tokens: pending, skipSpecialTokens: true)) }"
    return once(s,a,"""        guard fixed, !independent, generated.count == 64, reader.confirmsCursor(prompt + generated)
        else { throw ActiveKV.Failure.history }
"""+a)


def render(parent):
    for name,h in E["PINS"].items():
        f = HERE.parent/name
        require(f.resolve()==f and digest(f.read_bytes())==h,"dependency")
    order = runpy.run_path(str(HERE.parent/"ProjectListOrder/stage.py"))
    active = runpy.run_path(str(HERE.parent/"ProjectActiveKV/stage.py"))
    files,raw = order["render"]("k32",Path(parent))
    require(digest(raw)==E["ORDER"],"order source")
    base = json.loads(raw)
    src = HERE/"Margin.swift.in"
    require(src.resolve()==src,"linked source")
    swift = src.read_bytes()
    helper = (HERE.parent/"ProjectActiveKV/ActiveKV.swift").read_bytes()+b"\n"+swift
    def edit(k,f):
        files[k] = f(files[k].decode()).encode()
    for k in ("Engine.cpp","include/OscillaEngine.h"):
        a = "uint32_t first, uint32_t limit, OscEmit"
        edit(BASE+k,lambda s:once(s,a,"OscBuffer choices, "+a))
    edit(BASE+"Backend.hpp",lambda s:once(s,"bool packed) = 0;","bool packed, OscBuffer choices) = 0;"))
    edit(BASE+"Engine.cpp",lambda s:once(s,"gpu.begin(kv, capacity, first, packed);",
        """require(count == 32704 && limit == 64 && packed, "Choice scope");
        gpu.begin(kv, capacity, first, packed, choices);"""))
    edit(BASE+"Metal/MetalBackend.mm",metal)
    edit(KIT+"PromptReader.swift",lambda s:reader(s,active,helper.decode()))
    edit(KIT+"Oscilla.swift",session)
    edit(order["COMMAND"],lambda s:cli(s,active))
    hashes = {k:digest(v) for k,v in files.items()}
    names = {BASE+k for k in ("Engine.cpp","include/OscillaEngine.h","Backend.hpp","Metal/MetalBackend.mm")}
    names.update((KIT+"PromptReader.swift",KIT+"Oscilla.swift",order["COMMAND"]))
    require({k for k,h in hashes.items() if h!=base["output"][k]}==names,"stage extent")
    manifest = dict(base,profile="choice-k32",order_stage=E["ORDER"],output=hashes,
        generator={**base["generator"],**E["PINS"],"ProjectEarlyRetrieval/stage.py":EARLY,
                   "ProjectChoiceMargin/Margin.swift.in":digest(swift),
                   "ProjectChoiceMargin/stage.py":digest(Path(__file__).read_bytes())},
        modes=MODES,audit_format="oscilla-kv-v1",prediction_indices=[42,48],vocab=151936,
        rule_source=ARGMAX,scratch_bytes=2*STRIDE)
    return files,(json.dumps(manifest,sort_keys=True,separators=(",",":"))+"\n").encode()


def reuse(fn):
    return FunctionType(fn.__code__,dict(fn.__globals__,render=render),fn.__name__,fn.__defaults__)


stage,check = map(reuse,(E["stage"],E["check"]))
if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--parent",required=True,type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--check",action="store_true")
    a = p.parse_args()
    os.umask(0o077)
    if a.check:
        require(a.out is not None,"missing output")
        check(a.parent,a.out)
        print(digest((a.out/"stage.json").read_bytes()))
    else:
        print(stage(a.parent,a.out))
