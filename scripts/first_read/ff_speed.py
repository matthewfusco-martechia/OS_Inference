"""Stage optional paired gate/up GEMMs in an isolated M4 first-read build.

From pbench with a fresh copy of the original build sources in sourcedayff

    python3 -I -B -S ff_speed.py sourcedayff
    bash sourcedayff/build.sh dayff

Set OS_FF_SPEED=pair in the runner environment for both attnrectc (8K)
and attnclip (32K). OS_FF_SPEED=split keeps separate GEMMs for tuning.
Unset OS_FF_SPEED to use the original partitions and kernels. OS_FF_GATE
and OS_FF_DOWN override the CPU widths in either experiment, in multiples
of 64. The build's direct tests also read OS_FF_GATE. Staging must precede
any lifetime or tail-block changes. Run the original paired checks and the
separate cache audit with the same environment and unique result names.
"""
import argparse
from pathlib import Path
import re


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected first-read source revision at " + old[:72])
    return text.replace(old, new, 1)


PLAN = '''
// The runner still selects attnrectc or attnclip. Only the FFN uses these
// knobs. Keep 64-column tiles and place the entire K reduction on one device.
enum FFPlan {
    private static let mode:String = {
        let mode=ProcessInfo.processInfo.environment["OS_FF_SPEED"] ?? "off"
        precondition(["off","split","pair"].contains(mode))
        precondition(mode == "off" || ["attnrectc","attnclip"].contains(DayPlan.name))
        return mode
    }()
    static let pair = mode == "pair"
    private static func width(_ key:String,_ baseline:Int,_ limits:ClosedRange<Int>) -> Int {
        guard mode != "off", let raw=ProcessInfo.processInfo.environment[key] else { return baseline }
        guard let n=Int(raw), limits.contains(n), n%64==0 else {
            preconditionFailure("Invalid FFN width " + key)
        }
        return n
    }
    static let gate = width("OS_FF_GATE",5504,4864...6144)
    static let rectangle = width("OS_FF_DOWN",2560,2240...2944)
    static let down = width("OS_FF_DOWN",1472,1280...1664)
}
'''


KERNELS = '''
// Gate and up weights have the same [17408,5120] logical shape. Unpack
// into [gate prefix, up prefix] and [gate suffix, up suffix] in one pass.
// Both products read the same normalized rows. Neither splits a dot product.
enum FFPair {
    private static let unpack=MLXFast.metalKernel(
        name:"osc_ff_two_weights",inputNames:["gCodes","gScale","gBias","uCodes","uScale","uBias","widths"],
        outputNames:["cpuW","gpuW"],source:"""
            const uint i=thread_position_in_grid.x;
            const uint g=gCodes[i], u=uCodes[i], cut=widths[0], tail=widths[1];
            const bfloat16_t gs=gScale[i/8], gb=gBias[i/8];
            const bfloat16_t us=uScale[i/8], ub=uBias[i/8];
            #pragma clang loop unroll(full)
            for(uint j=0;j<8;++j) {
                const uint8_t dg=(g>>(4*j))&15, du=(u>>(4*j))&15;
                const bfloat16_t gate=gs*dg+gb, up=us*du+ub;
                if(i<cut) {
                    cpuW[i*8+j]=float(gate);
                    cpuW[(i+cut)*8+j]=float(up);
                } else {
                    gpuW[(i-cut)*8+j]=gate;
                    gpuW[(i-cut+tail)*8+j]=up;
                }
            }
            """,ensureRowContiguous:true)

    static func weights(_ g:QuantizedLinear,_ u:QuantizedLinear,_ cut:Int) -> (MLXArray,MLXArray) {
        for p in [g,u] {
            precondition(p.bits==4 && p.groupSize==64 && p.mode == .affine && p.bias == nil)
        }
        return pack(g.weight,g.scales,g.biases!,u.weight,u.scales,u.biases!,cut)
    }
    static func pack(_ g:MLXArray,_ gs:MLXArray,_ gb:MLXArray,
                     _ u:MLXArray,_ us:MLXArray,_ ub:MLXArray,_ cut:Int) -> (MLXArray,MLXArray) {
        let n=17408, k=5120
        precondition((4864...6144).contains(cut) && cut%64==0)
        precondition([g,u].allSatisfy { $0.shape==[n,k/8] && $0.dtype == .uint32 })
        precondition([gs,gb,us,ub].allSatisfy { $0.shape==[n,k/64] && $0.dtype == .bfloat16 })
        let widths=MLXArray([UInt32(cut*k/8),UInt32((n-cut)*k/8)])
        let out=unpack([g,gs,gb,u,us,ub,widths],grid:(n*k/8,1,1),threadGroup:(256,1,1),
                       outputShapes:[[2*cut,k],[2*(n-cut),k]],outputDTypes:[.float32,.bfloat16])
        return (out[0],out[1])
    }

    // Read both halves directly using their physical row pitch. Keep the
    // original BF16 rounding before sigmoid and again before Float widening.
    private static let activate=MLXFast.metalKernel(
        name:"osc_ff_paired_swiglu",inputNames:["cpuPair","gpuPair","sizes"],
        outputNames:["output16","output32"],source:"""
            const uint row=thread_position_in_grid.y, col=thread_position_in_grid.x;
            const uint cut=sizes[0], top=sizes[1], width=4352;
            const bool left=col<cut;
            const uint span=left ? cut : width-cut;
            const uint src=2*row*span+(left ? col : col-cut);
            for(uint j=0;j<4;++j) {
                const uint g=4*src+j, uIndex=g+4*span;
                bfloat16_t x=left ? bfloat16_t(cpuPair[g]) : gpuPair[g];
                bfloat16_t u=left ? bfloat16_t(cpuPair[uIndex]) : gpuPair[uIndex];
                auto y=1/(1+metal::precise::exp(metal::abs(x)));
                bfloat16_t sigmoid_value=(x<0) ? y : 1-y;
                bfloat16_t product=(x*sigmoid_value)*u;
                const uint dst=4*(row*width+col)+j;
                output16[dst]=product;
                if(row<top) output32[dst]=float(product);
            }
            """,ensureRowContiguous:true)

    static func hidden(_ left:MLXArray,_ right:MLXArray,_ top:Int) -> [MLXArray] {
        let m=left.dim(1), cut=left.dim(2)/2, n=17408
        precondition(left.dtype == .float32 && right.dtype == .bfloat16)
        precondition(left.shape==[1,m,2*cut] && right.shape==[1,m,2*(n-cut)])
        precondition(m>0 && m<=9216 && (1...m).contains(top) && cut%64==0 && cut>0 && cut<n)
        let sizes=MLXArray([UInt32(cut/4),UInt32(top)])
        return activate([left,right,sizes],grid:(n/4,m,1),threadGroup:(256,1,1),
                        outputShapes:[[1,m,n],[1,top,n]],outputDTypes:[.bfloat16,.float32])
    }
}
'''


def short_plan(source):
    source = change(source, '        case "attnrectc","attnmerge"',
                    '''        case "attnrectc": return (4608,FFPlan.rectangle)
        case "attnmerge"''')
    source = change(source, 'if region != nil { return n==17408 ? 5504 :',
                    'if region != nil { return n==17408 ? FFPlan.gate :')
    source = change(source, '''        let a = x.asType(.float32)
        if DayPlan.single {''', '''        let a = x.asType(.float32)
        if FFPlan.pair {
            precondition(DayPlan.name == "attnrectc" && x.dim(1)==8191)
            precondition(firstGate == nil && firstUp == nil)
            let (left,right)=FFPair.weights(gate!,up,columns)
            let gpu=DayPlan.gpu(x,right)
            eval(a,left)
            asyncEval(gpu)
            let cpu=pool.product(a,left)
            let act=FFPair.hidden(cpu,gpu,DayPlan.region!.rows)
            combinedHidden=act[0]
            wideHidden=act[1]
            // Preserve the gate and up projection interface. The grouped
            // down projection consumes combinedHidden directly, so MLX can
            // leave these compatibility views and their joins unevaluated.
            let tail=17408-columns
            let gl=cpu[0...,0...,..<columns].asType(.bfloat16)
            let ul=cpu[0...,0...,columns...].asType(.bfloat16)
            pairedUp=concatenated([ul,gpu[0...,0...,tail...]],axis:2)
            return concatenated([gl,gpu[0...,0...,..<tail]],axis:2)
        }
        if DayPlan.single {''')
    return source + PLAN


def long_plan(source):
    source = change(source, '''        let (gf,gw)=SplitWeights.weights(gate,5504)
        let (uf,uw)=SplitWeights.weights(up,5504)''', '''        let cut=FFPlan.gate
        let (gf,gw) = FFPlan.pair ? FFPair.weights(gate,up,cut) : SplitWeights.weights(gate,cut)
        let separate:(MLXArray,MLXArray)? = FFPlan.pair ? nil : SplitWeights.weights(up,cut)''')
    source = change(source, 'DayPlan.name=="attnclipb" ? 1408 : 1472)',
                    'DayPlan.name=="attnclipb" ? 1408 : FFPlan.down)')
    source = change(source, '''                let rg=DayPlan.gpu(x,gw), ru=DayPlan.gpu(x,uw)
                eval([a,gf,uf])
                mark("setupTail")
                asyncEval([rg,ru])
                let lg=scratch.product(a,gf), lu=scratch.product(a,uf)
                let act=HiddenPack.call(lg,lu,rg,ru,wide:true,rows:!DayPlan.narrowLayer,
                                        top:DayPlan.narrowLayer ? 4608 : 0)''', '''                let rg=DayPlan.gpu(x,gw)
                let ru=separate.map { DayPlan.gpu(x,$0.1) }
                if let other=separate { eval([a,gf,other.0]) } else { eval(a,gf) }
                mark("setupTail")
                let act:[MLXArray]
                if let other=separate, let ru {
                    let uf=other.0
                    asyncEval([rg,ru])
                    let lg=scratch.product(a,gf), lu=scratch.product(a,uf)
                    act=HiddenPack.call(lg,lu,rg,ru,wide:true,rows:!DayPlan.narrowLayer,
                                        top:DayPlan.narrowLayer ? 4608 : 0)
                } else {
                    asyncEval(rg)
                    let left=scratch.product(a,gf)
                    act=FFPair.hidden(left,rg,a.dim(1))
                }''')
    return change(source, '''                mark("tailWait")
                chunks.append(out)
                stats.value += 3''', '''                mark("tailWait")
                chunks.append(out)
                stats.value += FFPlan.pair ? 2 : 3''')


CHECK = '''
// Compare real production-shaped Accelerate and Steel products bit for bit,
// before narrowing the CPU output, then compare the complete activation.
private enum FFCheck {
    static func same(_ a:MLXArray,_ b:MLXArray,_ label:String) {
        precondition(a.shape==b.shape && a.dtype==b.dtype)
        func bits(_ x:MLXArray) -> MLXArray {
            x.dtype == .float32 ? x.view(dtype:.uint32) : x.view(dtype:.uint16)
        }
        let diff=sum((bits(a) .!= bits(b)).asType(.int32)).item(Int.self)
        print("FFN",label,a.shape,"unequal",diff)
        fflush(stdout)
        precondition(diff==0)
    }
    static func run(_ m:Int,_ cut:Int) {
        let n=17408, k=5120, tail=n-cut
        let top = m==8191 ? 4608 : m
        func codes() -> MLXArray { MLXRandom.normal([n,k/8]).view(dtype:.uint32) }
        func factor() -> MLXArray {
            (MLXRandom.normal([n,k/64]) * Float(0.00390625)).asType(.bfloat16)
        }
        let g=codes(), gs=factor(), gb=factor(), u=codes(), us=factor(), ub=factor()
        let (lw,rw)=FFPair.pack(g,gs,gb,u,us,ub,cut)
        let (gf,gw)=SplitWeights.run(g,gs,gb,cut)
        let (uf,uw)=SplitWeights.run(u,us,ub,cut)
        eval([lw,rw,gf,gw,uf,uw])
        same(lw[..<cut],gf,"gate CPU weight")
        same(lw[cut...],uf,"up CPU weight")
        same(rw[..<tail],gw,"gate GPU weight")
        same(rw[tail...],uw,"up GPU weight")
        let x=MLXRandom.normal([1,m,k]).asType(.bfloat16), a=x.asType(.float32)
        eval(x,a)
        let pool=DayScratch()
        let right=Tiles.projection(x,rw)
        asyncEval(right)
        let left=pool.product(a,lw)
        let rg=Tiles.projection(x,gw), ru=Tiles.projection(x,uw)
        asyncEval([rg,ru])
        let lg=pool.product(a,gf), lu=pool.product(a,uf)
        same(left[0...,0...,..<cut],lg,"gate FP32")
        same(left[0...,0...,cut...],lu,"up FP32")
        same(right[0...,0...,..<tail],rg,"gate BF16")
        same(right[0...,0...,tail...],ru,"up BF16")
        let gate=concatenated([lg.asType(.bfloat16),rg],axis:2)
        let up=concatenated([lu.asType(.bfloat16),ru],axis:2)
        let reference=compiledSiluProduct(gate,up)
        let act=FFPair.hidden(left,right,top)
        same(act[0],reference,"activation BF16")
        same(act[1],reference[0...,..<top,0...].asType(.float32),"activation FP32")
    }
}
'''


def stage(src):
    # Reuse the same SGEMM helper in the standalone checks. Its pool is
    # disabled there so both reference and candidate allocate fresh buffers.
    plan = src["M4Plan.swift"]
    begin = plan.index("final class DayScratch:")
    end = plan.index("// Capture the input to the residual", begin)
    scratch = plan[begin:end]
    src["M4Plan.swift"] = short_plan(plan)
    src["LayerSchedule.swift"] = long_plan(src["LayerSchedule.swift"])
    src["SplitWeights.swift"] += KERNELS
    # Count physical partitions. The paired up accessor does not do a GEMM.
    src["stage.py"] = change(src["stage.py"], '''            work.pairedUp = nil
            precondition(joined.dim(1) == x.dim(1))
            split.value += 1''', '''            work.pairedUp = nil
            precondition(joined.dim(1) == x.dim(1))
            if !FFPlan.pair { split.value += 1 }''')
    check = change(src["check_hidden.swift"], "        MLXRandom.seed(371)", '''
        MLXRandom.seed(1771)
        let ffCut=Int(ProcessInfo.processInfo.environment["OS_FF_GATE"] ?? "5504")!
        // 8K prompt and the 32K body with three or six tail blocks.
        for rows in [8191,8576,4288] {
            autoreleasepool { FFCheck.run(rows,ffCut) }
            Memory.clearCache()
        }
        MLXRandom.seed(371)''')
    src["check_hidden.swift"] = "import Accelerate\n" + check + '''
private enum DayPlan {
    static let reuse=false, reduceStorage=true, narrowLayer=false
}
''' + scratch + CHECK
    build = change(src["build.sh"], "swiftc -swift-version 5 -parse-as-library",
                   "swiftc -swift-version 5 -Xcc -DACCELERATE_NEW_LAPACK -parse-as-library")
    build = change(build, '"source$v/check_hidden.swift"', '"source$v/Tiles.swift" "source$v/check_hidden.swift"')
    src["build.sh"] = change(build, '"meter/check$v" >', 'OS_TILES_DIR="$PWD/$p" "meter/check$v" >')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory.resolve()
    if not re.fullmatch(r"sourceday[a-z0-9]+", root.name):
        parser.error("Expected a disposable sourceday<suffix> folder")
    files = ("M4Plan.swift", "LayerSchedule.swift", "SplitWeights.swift",
             "check_hidden.swift", "stage.py", "build.sh")
    if any((root / f).is_symlink() or (root / f).stat().st_nlink != 1 for f in files):
        parser.error("Expected independent copies of the original build sources")
    src = {f: (root / f).read_text() for f in files}
    stage(src)
    for f, contents in src.items():
        (root / f).write_text(contents)
    print("Staged opt-in FFN pair and split modes in", root)


if __name__ == "__main__":
    main()
