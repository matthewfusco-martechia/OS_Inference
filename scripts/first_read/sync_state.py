"""Pipeline the four query projections in the 32K daymmttb schedule.

Apply after any sync_long.py changes. Only LayerSchedule.swift changes.
This experiment preserves the projection split, K/V path, row order, cache
boundaries and reduction order. It bounds lookahead to one FP32 input.
"""
import argparse
from pathlib import Path
import re


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Expected exactly one site near " + old[:60])
    return text.replace(old, new, 1)


def stage(src, front=False):
    name = "LayerSchedule.swift"
    text = src[name]
    if "MMTT.widen(compiledSiluProduct(g,u),ttFront)" not in text:
        raise ValueError("Expected daymmttb source")
    text = change(text, """        let qWeight=AttentionWork.dense(query)
        for start in stride(from:0,to:m,by:width*4) {""",
                  """        let qWeight=AttentionWork.dense(query)
        let cut=2304
        // Reuse one immutable FP32 prefix for the four identical query
        // weight operands. The last layer never computes a query.
        let cpuQuery:MLXArray?=last ? nil : qWeight[..<cut].asType(.float32)
        var next:MLXArray?
        for start in stride(from:0,to:m,by:width*4) {""")
    text = change(text, """                let cut=2304
                let a=features.asType(.float32)
                let b=qWeight[..<cut].asType(.float32)
                let tail=DayPlan.gpu(features,qWeight[cut...])
                eval(a,b)
                asyncEval([tail,k,v])
                let head=scratch.product(a,b).asType(.bfloat16)
                let joined=concatenated([head,tail],axis:2)
                eval(joined)
                qs.append(joined)""",
                  """                let a=next ?? features.asType(.float32)
                let b=cpuQuery!
                let tail=DayPlan.gpu(features,qWeight[cut...])
                let first=start+width*4
                next = first < m ? x[0...,first..<min(m,first+width*4),0...].asType(.float32) : nil
                // Prepare the next CPU input before queuing the GPU work.
                // Reading its event on the next iteration need not wait for
                // the current GPU projection, narrowing operation or join.
                asyncEval([a,b])
                if let next { asyncEval(next) }
                asyncEval([tail,k,v])
                eval(a,b)
                precondition(a.shape == features.shape)
                mark("queryInputs")
                let head=scratch.product(a,b).asType(.bfloat16)
                let joined=concatenated([head,tail],axis:2)
                mark("queryCPU")
                asyncEval(joined)
                qs.append(joined)""")
    if front:
        # Submit independent GPU inputs first. Wait on the scheduling event
        # that actually produces each host operand. Do not alter the tails.
        text = change(text, """                eval(front,frontWeight)
                mark("attend0")
                let mid1=stripe(1)
                let gf=cpuWeight(gate)
                asyncEval([mid1,gf])""",
                      """                asyncEval([front,frontWeight])
                let mid1=stripe(1)
                let gf=cpuWeight(gate)
                asyncEval([gf,mid1])
                eval(front,frontWeight)
                mark("attend0")""")
        text = change(text, """                asyncEval([mid2,uf])""",
                      """                asyncEval(uf)
                asyncEval(mid2)""")
        text = change(text, """                if FFMemory.delayDown { asyncEval([g,mid3]) } else { asyncEval([g,mid3,df]) }""",
                      """                asyncEval([g,mid3,df])""")
        text = change(text, """                eval(active,df)
                return (first,mid1,mid2,mid3,active,df)""",
                      """                asyncEval(active)
                return (first,mid1,mid2,mid3,active,df)""")
        text = change(text, """                mark("wait3")
                let mid4=stripe(4)
                asyncEval(mid4)""",
                      """                let mid4=stripe(4)
                asyncEval(mid4)
                eval(active,df)
                mark("wait3")""")
    src[name] = text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--front", action="store_true", help="Also move CPU waits in the early stripes")
    args = parser.parse_args()
    source = args.directory.resolve()
    path = source / "LayerSchedule.swift"
    if not re.fullmatch("sourcedaysync[a-z0-9]+", source.name) or path.is_symlink() or path.stat().st_nlink != 1:
        parser.error("Use an independent copy named sourcedaysync<suffix>")
    src = {path.name:path.read_text()}
    stage(src, args.front)
    path.write_text(src[path.name])
