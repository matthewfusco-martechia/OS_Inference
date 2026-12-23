"""Optional staging for a disposable M4 first-read build, before build.sh.

From pbench with a fresh copy of scripts/first_read in sourcedayspeed

    python3 -I -B -S sourcedayspeed/attention_speed.py --weights
    bash sourcedayspeed/build.sh dayspeed

Probe dayspeed:attnspeed:768:6 first. The optional --weights also enables
dayspeed:attnspeedw:768:6, with 666.375 MiB of split weights present earlier
in overlap(). If combining with attention_memory.py, stage this script first.
"""
import argparse
from pathlib import Path
import re


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected source revision at " + old[:72])
    return text.replace(old, new, 1)


def schedule(src, weights):
    plan = src["M4Plan.swift"]
    layer = src["LayerSchedule.swift"]
    modes = '"attnspeed","attnspeedw"' if weights else '"attnspeed"'
    plan = change(plan, 'static let reduceStorage = ["attnclip","attnclipb"].contains(name)',
                  f'''static let speed = [{modes}].contains(name)
    static let reduceStorage = speed || ["attnclip","attnclipb"].contains(name)''')
    plan = change(plan, 'static let cast = name==', 'static let cast = speed || name==')
    layer = change(layer, '"attnslim","attnclip": stops', f'"attnslim","attnclip",{modes}: stops')

    # The four Q products use the same 2304 CPU columns. Keep just the two
    # packed operands across blocks, including the shorter fourth block.
    layer = change(layer, '        let qWeight=AttentionWork.dense(query)', '''
        let sharedQuery = (DayPlan.speed && !last) ? SplitWeights.weights(query,2304) : nil
        let qWeight = (DayPlan.speed || last) ? nil : AttentionWork.dense(query)''')
    layer = change(layer, '''                let b=qWeight[..<cut].asType(.float32)
                let tail=DayPlan.gpu(features,qWeight[cut...])''', '''                let b = sharedQuery?.0 ?? qWeight![..<cut].asType(.float32)
                let right = sharedQuery?.1 ?? qWeight![cut...]
                let tail=DayPlan.gpu(features,right)''')
    layer = change(layer, '''                let head=scratch.product(a,b).asType(.bfloat16)
                let joined=concatenated([head,tail],axis:2)''', '''                let head=scratch.product(a,b)
                let joined = DayPlan.speed ? Join.output(head,tail,byRow:false)
                    : concatenated([head.asType(.bfloat16),tail],axis:2)''')
    check = src["check_hidden.swift"]
    check = change(check, '[(5120,5120,2368),', '[(5120,5120,2304),(5120,5120,2368),')

    # Move the next residual and RMSNorm into the current CPU down window.
    # The casts, shapes, dot products, CPU/GPU partitions and sums are fixed.
    layer = change(layer, '''        let count=Self.length-early
        for i in 0..<3 {
            autoreleasepool {
                let lo=i*count/3, hi=(i+1)*count/3
                let part=h[0...,(early+lo)..<(early+hi),0...] + parts.rest[0...,lo..<hi,0...]
                let x=post(part), a=x.asType(.float32)''', '''        let count=Self.length-early
        typealias Prepared = (part:MLXArray, x:MLXArray, wide:MLXArray)
        func prepare(_ i:Int) -> Prepared {
            let lo=i*count/3, hi=(i+1)*count/3
            let part=h[0...,(early+lo)..<(early+hi),0...] + parts.rest[0...,lo..<hi,0...]
            let x=post(part)
            return (part,x,x.asType(.float32))
        }
        var ready:Prepared?
        for i in 0..<3 {
            autoreleasepool {
                let (part,x,a) = ready ?? prepare(i)
                ready=nil''')
    layer = change(layer, '''                if let edge { asyncEval([gpu,edge]) } else { asyncEval(gpu) }''',
                   '''                if DayPlan.speed && i < 2 {
                    let next=prepare(i+1)
                    ready=next
                    asyncEval(next.wide)
                }
                if let edge { asyncEval([gpu,edge]) } else { asyncEval(gpu) }''')
    layer = change(layer, '''                let projected=edge.map { Join.stitch(cpu,$0,gpu) }
                    ?? concatenated([cpu.asType(.bfloat16),gpu],axis:2)
                let out=part+projected
                eval(out)''', '''                let projected:MLXArray
                if DayPlan.speed {
                    projected=Join.output(cpu,gpu,byRow:false)
                } else {
                    projected=edge.map { Join.stitch(cpu,$0,gpu) }
                        ?? concatenated([cpu.asType(.bfloat16),gpu],axis:2)
                }
                let out=part+projected
                // Each subsequent block depends on its own prepared inputs.
                // The existing synchronous eval(result) joins all outputs.
                if DayPlan.speed && i < 2 { asyncEval(out) } else { eval(out) }''')
    src["LayerSchedule.swift"] = layer
    src["M4Plan.swift"] = plan
    src["check_hidden.swift"] = check


def share_weights(src):
    # Clone the exact affine4 unpacker. Write the transient full-width CPU
    # operand and two independently owned tail operands in one dispatch.
    split = src["SplitWeights.swift"]
    start = split.index("    static let kernel=MLXFast.metalKernel(")
    end = split.index("    static func weights(", start)
    kernel = split[start:end]
    kernel = change(kernel, "let kernel=", "let combined=")
    kernel = change(kernel, "oscilla_separate_weights", "oscilla_combined_weights")
    kernel = change(kernel, 'outputNames:["left","right"]', 'outputNames:["whole","left","right"]')
    kernel = change(kernel, "if(i<cut)", "whole[i*8+j]=float(result);\n                if(i<cut)")
    start = split.index("    static func run(")
    impl = split[start:split.rindex("\n}")]
    impl = change(impl, "static func run(", "static func both(")
    impl = change(impl, "->(MLXArray,MLXArray)", "->(MLXArray,MLXArray,MLXArray)")
    impl = change(impl, "let values=kernel(", "let values=combined(")
    impl = change(impl, "outputShapes:[[cut,k]", "outputShapes:[[n,k],[cut,k]")
    impl = change(impl, "outputDTypes:[.float32,", "outputDTypes:[.float32,.float32,")
    impl = change(impl, "return (values[0],values[1])", "return (values[0],values[1],values[2])")
    src["SplitWeights.swift"] = split[:start] + kernel + impl + "\n" + split[start:]

    layer = src["LayerSchedule.swift"]
    layer = change(layer, 'typealias Parts = (front:MLXArray, rest:MLXArray)',
                   'typealias Parts = (front:MLXArray, rest:MLXArray, packed:[(MLXArray,MLXArray)])')
    layer = change(layer, '''        func cpuWeight(_ layer:QuantizedLinear)->MLXArray {''',
                   '''        var packed=[(MLXArray,MLXArray)]()
        func cpuWeight(_ layer:QuantizedLinear)->MLXArray {
            if DayPlan.name == "attnspeedw" {
                let cut = layer === down ? 1472 : 5504
                let (whole,left,right)=SplitWeights.both(layer.weight,layer.scales,layer.biases!,cut)
                packed.append((left,right))
                return whole
            }''')
    layer = change(layer, 'return (firstResult,rest)', 'return (firstResult,rest,packed)')
    layer = change(layer, '''        let (gf,gw)=SplitWeights.weights(gate,5504)
        let (uf,uw)=SplitWeights.weights(up,5504)''', '''        func split(_ i:Int,_ p:QuantizedLinear,_ cut:Int) -> (MLXArray,MLXArray) {
            guard DayPlan.name == "attnspeedw" else { return SplitWeights.weights(p,cut) }
            precondition(parts.packed.count == 3 && parts.packed[i].0.dim(0) == cut)
            return parts.packed[i]
        }
        let (gf,gw)=split(0,gate,5504)
        let (uf,uw)=split(1,up,5504)''')
    layer = change(layer, 'let (df,dw)=SplitWeights.weights(down,downColumns)',
                   'let (df,dw)=split(2,down,downColumns)')
    src["LayerSchedule.swift"] = layer
    src["check_hidden.swift"] = change(src["check_hidden.swift"], '            precondition(l==0 && r==0)\n        }',
        '''            precondition(l==0 && r==0)
            let (whole,left,right)=SplitWeights.both(w,s,b,cut)
            eval([whole,left,right])
            let allDiff=sum((whole.view(dtype:.uint32) .!= full.view(dtype:.uint32)).asType(.int32)).item(Int.self)
            let leftDiff=sum((left.view(dtype:.uint32) .!= lhs.view(dtype:.uint32)).asType(.int32)).item(Int.self)
            let rightDiff=sum((right.view(dtype:.uint16) .!= rhs.view(dtype:.uint16)).asType(.int32)).item(Int.self)
            print("Shared weights",n,k,cut,"unequal",allDiff,leftDiff,rightDiff)
            precondition(allDiff==0 && leftDiff==0 && rightDiff==0)
        }''')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path(__file__).parent)
    parser.add_argument("--weights", action="store_true")
    args = parser.parse_args()
    root = args.directory.resolve()
    if not re.fullmatch(r"sourceday[a-z0-9]+", root.name):
        parser.error("Expected a scratch copy named sourceday<build suffix>")
    files = ["M4Plan.swift", "LayerSchedule.swift", "check_hidden.swift"]
    if args.weights:
        files.append("SplitWeights.swift")
    if any((root / file).is_symlink() or (root / file).stat().st_nlink != 1 for file in files):
        parser.error("Scratch files must be independent copies")
    src = {file: (root / file).read_text() for file in files}
    schedule(src, args.weights)
    if args.weights:
        share_weights(src)
    for file, contents in src.items():
        (root / file).write_text(contents)
    print("Staged attnspeed" + (" and attnspeedw" if args.weights else "") + " in " + str(root))


if __name__ == "__main__":
    main()
