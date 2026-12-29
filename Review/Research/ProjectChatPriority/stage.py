"""Stage a disposable paired 8K priority screen against the reviewed quarter implementation."""
import argparse
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"ProjectDecodeYield/stage.py"
PIN = "de429d325c07049db4a68143d2cd24682f96843a9de9afd41590bab0a2648dbb"
OLD = "7bc7fb3e5014fdb384096451e52fdc799346087967248e0ccd38d5c97f1a837d"
SOURCE = "34b7f9e387106593eb268731f9281afdff619109faa7c117e410f055da055586"
if PARENT.resolve()!=PARENT or sha256(PARENT.read_bytes()).hexdigest()!=PIN:
    raise ValueError("changed parent")
Y = runpy.run_path(str(PARENT))
inventory, digest, check, R, C, read = (Y[k] for k in ("inventory","digest","CHECK","SRC","CORE","READ"))
GATE, METAL = C+"BeforeCommit.hpp", C+"Metal/MetalBackend.mm"

SENDER = """#if OS_PROJECT_VETO
        if trigger == "token" {
            guard let signal, value == 8 || value == 16 else { return false }
            let offset: UInt64 = value == 8 ? 8_000_000 : 22_000_000
            let target = signal + offset
            let armed = DispatchTime.now().uptimeNanoseconds
            if armed < target {
                // One cancellable one-shot source. No polling on the sender
                // and no wait on an agent, MLX or decoder thread.
                let wake = interrupted
                let timer = DispatchSource.makeTimerSource(flags: .strict,
                                         queue: DispatchQueue.global(qos: .userInitiated))
                timer.setEventHandler { wake.signal() }
                timer.schedule(deadline: DispatchTime(uptimeNanoseconds: target),
                               leeway: .nanoseconds(0))
                timer.activate()
                defer { timer.cancel() }
                guard wake.wait(timeout: .now() + 1) == .success else { return false }
            }
            let woke = DispatchTime.now().uptimeNanoseconds
            guard woke >= target else { return false }
            priorityTimer = ["due_ns": target, "armed_ns": armed, "wake_ns": woke]
        }
#endif
"""

OPS = """
#ifdef OS_PROJECT_VETO
        // Own the partial until wait completes, including all throwing exits.
        dynamic::PartialFlight<Command> previous(
            [](Command cmd) noexcept {
                return cmd.retainedReferences && cmd.status == MTLCommandBufferStatusNotEnqueued;
            },
            [](Command cmd) noexcept { [cmd commit]; },
            [](Command cmd) noexcept {
                [cmd waitUntilCompleted];
                return cmd.status == MTLCommandBufferStatusCompleted && !cmd.error;
            });
#endif
"""
METAL_CUT = """
#ifdef OS_PROJECT_VETO
            if (check && check->split && (check->pipelined ? ((i+1)%5 == 0)
                                                            : (!last && (i+1)%10 == 0))) {
                [enc endEncoding];
                bool idle = true;
                for (auto& active : commands) if (active) idle = false;
                if (check->boundary(previous, cb, idle, i+1)) return false;
                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
                require(enc != nil, "Missing continuation encoder");
            }
#endif"""


def generate(base):
    files = Y["generate"](base)
    check(digest(files)==OLD,"unrecognized quarter source")
    def edit(path, before, after):
        text = files[path].decode()
        check(text.count(before)==1,"unexpected anchor in "+path)
        files[path] = text.replace(before,after).encode()
    def replace_section(path, start, end, text):
        data = files[path].decode()
        begin = data.index(start)
        stop = data.index(end,begin+len(start))
        edit(path,data[begin:stop],text)

    ring = R+"WarmRing.h"
    edit(ring,"uint64_t ready_ns, commit_ns, completed_ns;",
         "uint64_t ready_ns, checked_ns, commit_ns, completed_ns;\n    uint32_t through_layer;")
    edit(ring,"OscYieldBlock trace[3];","OscYieldBlock trace[8];\n    uint64_t prepared_ns;\n    uint32_t prepared_layer;")
    edit(ring,"uint32_t split, capacity, recheck,", "uint32_t pipeline, split, capacity, recheck,")
    edit(GATE,"// Stack-only gate.",read(HERE,"Flight.hpp.in").decode()+"\n// Stack-only gate.")
    replace_section(GATE,"    bool split = false;","\n};\n\ninline void startAttempts",
                    read(HERE,"Gate.hpp.in").decode().rstrip())
    edit(GATE,"if (trace.split > trace.recheck","if (trace.pipeline > trace.split || trace.split > trace.recheck")
    edit(GATE,"    gate.split = recheck && trace.split;",
         "    gate.split = recheck && trace.split;\n    gate.pipelined = gate.split && trace.pipeline;")
    edit(METAL,"        Command cb = [queue commandBuffer];",OPS+"        Command cb = [queue commandBuffer];")
    edit(METAL,Y["METAL"].rstrip(),METAL_CUT)
    edit(METAL,"if (check->discard(cb.status == MTLCommandBufferStatusNotEnqueued, idle))",
         "if (check->finishEncoded(previous, cb, idle))")

    v = R+"VetoControl.swift"
    edit(v,"case full, quarters","case quarters, pipeline")
    edit(v,'["8192","32704"].contains(args[2])',
         'args[2] == "8192", env["OS_PROJECT_CHAT_PRIORITY"] == "1"')
    edit(v,"ptr.pointee.split = arm == .quarters && ptr.pointee.depth == 1 ? 1 : 0",
         """ptr.pointee.split = ptr.pointee.recheck
        ptr.pointee.pipeline = arm == .pipeline ? ptr.pointee.split : 0""")
    edit(v,"guard s.blocks <= 3 else", "guard s.blocks <= 8, s.prepared_ns > 0 else")
    edit(v,"let blocks = [s.trace.0, s.trace.1, s.trace.2]",
         """entry["prepared_ns"] = s.prepared_ns
            entry["prepared_layer"] = s.prepared_layer
            let blocks = [s.trace.0, s.trace.1, s.trace.2, s.trace.3, s.trace.4, s.trace.5, s.trace.6, s.trace.7]""")
    edit(v,'["ready_ns": block.ready_ns,',
         '["through_layer": UInt64(block.through_layer), "ready_ns": block.ready_ns, "checked_ns": block.checked_ns,')
    producer = R+"InteractiveProducer.swift"
    replace_section(producer,'        if trigger == "token" {','        if let due {',SENDER)
    edit(producer,'    private(set) var trigger = "direct"',
         '    private(set) var trigger = "direct"\n    private(set) var priorityTimer: [String: UInt64]?')
    edit(R+"InteractiveContract.swift",'decoders: decoders)',
         'decoders: decoders, timer: window.priorityTimer)')
    edit(R+"WarmControl.swift",'decoders: [Evidence]) throws -> Data {',
         'decoders: [Evidence], timer: [String: UInt64]?) throws -> Data {')
    edit(R+"WarmControl.swift",'var line = Data("PROJECT_YIELD ".utf8)',
         """measured["timer"] = timer as Any
        var line = Data("PROJECT_PRIORITY ".utf8)""")
    return files


def stage(base, out=None, verify=False):
    data = generate(base)
    check(digest(data)==SOURCE,"overlay changed")
    if out is not None:
        out = Path(out).absolute()
        check(out.resolve()==out,"unsafe stage path")
        if not verify:
            out.mkdir(mode=0o700,exist_ok=False)
            for key,raw in data.items():
                path = out/key
                path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
                with path.open("xb") as f:
                    f.write(raw)
        check(inventory(out)==data,"changed staged files")
    else:
        check(not verify,"missing stage")
    return digest(data)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--check",action="store_true")
    arg=parser.parse_args()
    print(stage(arg.base,arg.out,arg.check))
