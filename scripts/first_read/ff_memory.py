"""Stage the isolated feed-forward memory experiment before build.sh.

Keep attention_memory.py next to this script. From pbench, after any ff_speed
staging, run python3 -I -B -S ff_memory.py sourcedayff on a fresh source copy.
Use the existing attnrectc (8K) and attnclip (32K) plans. Record the switches
with each run, since binary identity alone does not capture the schedule.

OS_FF_SCRATCH_MIB   0..400, defaults to the original per-plan cap.
OS_FF_TAIL_BLOCKS   3..12, defaults to 3. Each extra block adds three real
                    splits per complete layer, or two with a fused pair.
OS_FF_DELAY_DOWN    0 or 1, defaults to 0. Defer the early down operand and
                    rematerialize the wide O operand after down.
OS_FF_RESIDUAL      0 or 1, defaults to 0. Complete all tail residual adds
                    at the attention join, allowing release of the layer input.

Only the scratch cap applies to 8K. The 32K path always uses the earlier
scope experiment and releases its tail inputs at their last consumers.
"""
from pathlib import Path
import re
import runpy
import sys
from textwrap import indent


def once(source, anchor):
    if source.count(anchor) != 1:
        raise ValueError("Unexpected source revision at " + anchor[:72])
    return source.index(anchor)


def change(source, old, new):
    once(source, old)
    return source.replace(old, new, 1)


settings = """
enum FFMemory {
    private static func setting(_ key:String, _ fallback:Int, _ limits:ClosedRange<Int>) -> Int {
        guard let value=ProcessInfo.processInfo.environment[key] else { return fallback }
        guard let n=Int(value), limits.contains(n) else { preconditionFailure("Bad " + key) }
        return n
    }
    static let scratchMiB=setting("OS_FF_SCRATCH_MIB",DayPlan.reduceStorage ? 112 : 400,0...400)
    static let blocks=DayPlan.name=="attnclip" ? setting("OS_FF_TAIL_BLOCKS",3,3...12) : 3
    static let delayDown=DayPlan.name=="attnclip" && setting("OS_FF_DELAY_DOWN",0,0...1)==1
    static let residual=DayPlan.name=="attnclip" && setting("OS_FF_RESIDUAL",0,0...1)==1
}

"""


def stage(src):
    plan = src["M4Plan.swift"]
    layer = src["LayerSchedule.swift"]
    plan = change(plan, "        let cap = DayPlan.reduceStorage ? 112 : 400",
                  "        let cap = FFMemory.scratchMiB")
    plan += settings

    # Apply the already measured lifetime boundaries. Do this before modifying
    # their bodies so the same anchors work for either feed-forward partition.
    scopes = runpy.run_path(str(Path(__file__).with_name("attention_memory.py")))
    layer = scopes["stage"](layer)
    layer = change(layer, "eval(front,wf)", """let frontWeight=FFMemory.delayDown ? w.asType(.float32) : wf
                eval(front,frontWeight)""")
    layer = change(layer, "scratch.product(front,wf)", "scratch.product(front,frontWeight)")
    layer = change(layer, "asyncEval([g,mid3,df])",
                   "if FFMemory.delayDown { asyncEval([g,mid3]) } else { asyncEval([g,mid3,df]) }")
    # The delayed df still participates in eval(active,df). Prepare wf along
    # with the middle views, before the final attention dispatch on this stream.
    begin = once(layer, "} else if DayPlan.prepareViews {")
    end = once(layer, 'mark("wait4")')
    views = change(layer[begin:end], "eval(views)",
                   "if FFMemory.delayDown { eval(views+[wf]) } else { eval(views) }")
    layer = layer[:begin] + views + layer[end:]

    # Only the pointwise residual changes location. eval(firstResult,rest)
    # completes it before the input can be replaced, still inside the timer.
    layer = change(layer, "let rest=concatenated(projectedMiddle+[last],axis:1)",
                   """let projectedTail=concatenated(projectedMiddle+[last],axis:1)
            let rest=FFMemory.residual ? h[0...,early...,0...] + projectedTail : projectedTail""")
    layer = change(layer, "                let result = finish(h,parts,post,gate,up,down)",
                   """                if FFMemory.residual { h=parts.rest }
                let result = finish(h,parts,post,gate,up,down)""")
    pos = once(layer, "    private func finishPacked(")
    tail = layer[pos:]
    tail = change(tail, "        for i in 0..<3 {",
                  """        let blocks=FFMemory.blocks
        for i in 0..<blocks {""")
    tail = change(tail, "let lo=i*count/3, hi=(i+1)*count/3",
                  "let lo=i*count/blocks, hi=(i+1)*count/blocks")
    tail = change(tail, "let part=h[0...,(early+lo)..<(early+hi),0...] + parts.rest[0...,lo..<hi,0...]",
                  """let rows=parts.rest[0...,lo..<hi,0...]
                let part=FFMemory.residual ? rows : h[0...,(early+lo)..<(early+hi),0...] + rows""")

    # A returned lazy graph still owns its CPU and GPU inputs through the
    # activation dispatch. Avoid keeping them alive in the enclosing scope
    # throughout down. Release the wide activation after the CPU down read.
    start = once(tail, "                let x=post(part), a=x.asType(.float32)")
    middle = once(tail, '                mark("tailPair")')
    end = once(tail, '                mark("tailDown")')
    if not start < middle < end:
        raise ValueError("Unexpected feed-forward stage order")
    tail = (
        tail[:start]
        + """                @inline(never)
                func packActivation() -> [MLXArray] {
"""
        + indent(tail[start:middle], "    ")
        + """                    return act
                }
                @inline(never)
                func downProjection() -> (MLXArray,MLXArray,MLXArray?) {
                    let act=packActivation()
"""
        + indent(tail[middle:end], "    ")
        + """                    return (cpu,gpu,edge)
                }
                let (cpu,gpu,edge)=downProjection()
"""
        + tail[end:]
    )
    src["LayerSchedule.swift"] = layer[:pos] + tail
    src["M4Plan.swift"] = plan


def main(root):
    if not re.fullmatch("sourceday[a-z0-9]+", root.name):
        raise ValueError("Expected a disposable sourceday<build> directory")
    files = ("LayerSchedule.swift", "M4Plan.swift")
    if any((root / name).is_symlink() or (root / name).stat().st_nlink != 1 for name in files):
        raise ValueError("Scratch files must be independent copies")
    src = {name: (root / name).read_text() for name in files}
    stage(src)
    for name, contents in src.items():
        (root / name).write_text(contents)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
