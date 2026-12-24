"""Stage one-block lookahead in the 32K daymmttb paired tail.

Use an independent sourcedaysyncl copy of sourcedayp staged with ff_speed,
ff_memory, ff_views, ff_trim and mm_tt --pair, in that order. From pbench

    python3 -I -B -S sync/sync_long.py sourcedaysyncl
    bash sourcedaysyncl/build.sh daysyncl

For a second build use a fresh sourcedaysynclb and add --late-gpu. This
delays allocation and submission of the following GPU pair until after the
current CPU down product. Both builds retain the daymmttb run settings.
Only LayerSchedule.swift changes. Existing direct checks cover the kernels,
so use the paired predictions and separate KV audit to check the schedule.
"""
import argparse
from pathlib import Path
import re


def once(text, token):
    if text.count(token) != 1:
        raise ValueError("Unexpected LayerSchedule revision at " + token[:72])
    return text.index(token)


PIPELINE = """
    // Submit the next CPU operand separately from the long GPU products.
    // MLX attaches one event to each asyncEval batch. Reading a scheduled
    // operand waits for its own event, even with later work in the stream.
    // All scheduling and Accelerate calls stay on the original host thread.
    private func finishLookahead(_ h:MLXArray,_ parts:Parts,_ post:RMSNorm,
                                 _ gate:QuantizedLinear,_ up:QuantizedLinear,
                                 _ down:QuantizedLinear) -> MLXArray {
        let (gf,gw)=FFPair.weights(gate,up,FFPlan.gate)
        let (df,dw)=SplitWeights.weights(down,FFPlan.down)
        let count=Self.length-early, blocks=FFMemory.blocks
        typealias Prepared = (part:MLXArray, wide:MLXArray, right:MLXArray)

        @inline(never)
        func prepare(_ i:Int) -> Prepared {
            let lo=i*count/blocks, hi=(i+1)*count/blocks
            let rows=parts.rest[0...,lo..<hi,0...]
            let part=FFMemory.residual ? rows : h[0...,(early+lo)..<(early+hi),0...] + rows
            let x=post(part), a=MMTT.widen(x,true)
            let right=DayPlan.gpu(x,gw)
            asyncEval([a,gf])
            return (part,a,right)
        }

        var chunks=[parts.front]
        var next:Prepared?=prepare(0)
        asyncEval(next!.right)
        for i in 0..<blocks {
            autoreleasepool {
                @inline(never)
                func activatePair() -> (MLXArray,[MLXArray]) {
                    let (part,a,right)=next!
                    next=nil
                    eval(a,gf)
                    mark("setupTail")
                    let left=scratch.productTT(a,gf,true)
                    let act=FFPair.hidden(left,right,part.dim(1))
                    return (part,act)
                }
                @inline(never)
                func projectTail() -> (MLXArray,MLXArray,MLXArray) {
                    let (part,act)=activatePair()
                    mark("tailPair")
                    let gpu=DayPlan.gpu(act[0],dw)
                    // Retire both paired products before admitting another
                    // block. The two hidden arrays share a Metal dispatch.
                    eval(act[1],df)
                    mark("tailActivation")
                    // Prepare the next post-norm and TT input during this
                    // CPU down. Their event precedes the GPU down, so the
                    // next CPU pair does not need the intervening residual.
                    if i+1<blocks { next=prepare(i+1) }
                    asyncEval(gpu)
@EARLY@
                    let cpu=scratch.product(act[1],df)
                    return (part,cpu,gpu)
                }
                let (part,cpu,gpu)=projectTail()
                mark("tailDown")
                let projected=concatenated([cpu.asType(.bfloat16),gpu],axis:2)
                let out=part+projected
                if i+1<blocks {
                    // The pending add retains its own inputs. DayScratch
                    // can reclaim the FP32 buffer only through its finalizer.
                    asyncEval(out)
@LATE@
                } else {
                    eval(out)
                }
                mark("tailWait")
                chunks.append(out)
                stats.value += 2
            }
        }
        // run() evaluates the merged result before starting the next layer.
        return concatenated(chunks,axis:1)
    }

"""


def stage(src, late_gpu=False):
    text = src["LayerSchedule.swift"]
    start = once(text, "    private func finishPacked(")
    tail = text[start:]
    for token in (
            'let ttPair = DayPlan.name == "attnclip" && FFPlan.pair',
            "let blocks=FFMemory.blocks",
            "let part=FFMemory.residual ? rows : h[0...,(early+lo)..<(early+hi),0...] + rows",
            "let x=post(part), a=MMTT.widen(x,ttPair)",
            "let left=scratch.productTT(a,gf,ttPair)",
            "act=FFPair.hidden(left,rg,x.dim(1))",
            "let (df,dw)=SplitWeights.weights(down,downColumns)",
            "gpu=DayPlan.gpu(act[0],dw);edge=nil",
            "stats.value += FFPlan.pair ? 2 : 3"):
        once(tail, token)
    if "finishLookahead(" in text:
        raise ValueError("Expected a fresh daymmttb source copy")
    # Leave the original paired/split code as the fallback. The added path
    # runs only for the plan that enables both transposed products.
    insert = once(tail, "        let cut=FFPlan.gate")
    select = """        if ttPair {
            return finishLookahead(h,parts,post,gate,up,down)
        }
"""
    submit = "                    if let next { asyncEval(next.right) }"
    body = PIPELINE.replace("@EARLY@", "" if late_gpu else submit)
    body = body.replace("@LATE@", submit if late_gpu else "")
    src["LayerSchedule.swift"] = text[:start] + body + tail[:insert] + select + tail[insert:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--late-gpu", action="store_true",
                        help="Queue the next GPU pair after this block's residual")
    args = parser.parse_args()
    root = args.directory.resolve()
    if not re.fullmatch("sourcedaysyncl[a-z0-9]*", root.name):
        parser.error("Expected a fresh sourcedaysyncl scratch build")
    path = root / "LayerSchedule.swift"
    if path.is_symlink() or path.stat().st_nlink != 1:
        parser.error("Expected an independent LayerSchedule.swift copy")
    src = {path.name: path.read_text()}
    stage(src, late_gpu=args.late_gpu)
    path.write_text(src[path.name])
    print("Staged 32K lookahead", "late GPU" if args.late_gpu else "early GPU", "in", root)


if __name__ == "__main__":
    main()
