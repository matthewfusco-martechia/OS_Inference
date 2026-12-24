"""Stage packed GPU feed-forward weights in an isolated daytrim successor.

From pbench, copy sourcedayp to sourcedaymm. Stage ff_speed.py, ff_memory.py,
ff_views.py and ff_trim.py in that order before this overlay. Then run

    python3 -I -B -S mm/mm_gpu.py sourcedaymm
    bash sourcedaymm/build.sh daymm

Use the measured daytrim settings for each length. No new runtime flags.
To isolate workloads or change the threadgroup ordering, stage a fresh
copy with --target gate or --target down, or --shift 1 or --shift 2.

The direct checks print one MMGPU JSON record per workload in hidden.log.
Each old_ms or packed_ms sample covers all shapes listed in mnk, including
one fresh packing pass per distinct candidate operand. These are warm GPU
measurements on dense synthetic BF16 inputs. Model trials also include CPU
products, affine4 unpacking, concurrent execution and all other prompt work.
"""
import argparse
from pathlib import Path
import re


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected source revision near " + old[:80])
    return text.replace(old, new, 1)


PACK = '''
// Each group transposes a 32 x 32 square. A packed 64-column panel
// contains K consecutive rows of 64 BF16 elements. No input is rounded.
enum MMGPU {
    static let shift = @SHIFT@
    static let gate = @GATE@
    static let down = @DOWN@
    private static let transpose = MLXFast.metalKernel(
        name:"oscilla_mm_panels64",inputNames:["weightRows"],outputNames:["blockedWeights"],
        source:"""
            const uint col=thread_position_in_grid.x & 31;
            const uint slot=thread_position_in_grid.y & 7;
            const uint k0=threadgroup_position_in_grid.x*32;
            const uint n0=threadgroup_position_in_grid.y*32;
            const uint k=weightRows_shape[1];
            threadgroup bfloat16_t tile[32*34];
            #pragma clang loop unroll(full)
            for(uint j=0;j<32;j+=8) {
                tile[(slot+j)*34+col]=weightRows[(n0+slot+j)*k+k0+col];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for(uint j=0;j<32;j+=8) {
                const uint target=((n0/64)*k+k0+slot+j)*64+(n0%64)+col;
                blockedWeights[target]=tile[col*34+slot+j];
            }
            """,ensureRowContiguous:true)

    static func pack(_ w:MLXArray) -> MLXArray {
        let n=w.dim(0), k=w.dim(1)
        precondition(w.shape==[n,k] && w.dtype == .bfloat16 && n>0 && n%64==0)
        precondition((k==5120 || k==17408) && n*k<=150_000_000)
        return transpose([w],grid:(k,n/4,1),threadGroup:(32,8,1),
                         outputShapes:[[n/64,k,64]],outputDTypes:[.bfloat16])[0]
    }
    static func weights(_ pair:(MLXArray,MLXArray),_ enabled:Bool) -> (MLXArray,MLXArray) {
        (pair.0,enabled ? pack(pair.1) : pair.1)
    }

    // Keep the original Steel loop, tile sizes, accumulator and safe edge
    // stores. The B loader reads a non-transposed K x 64 matrix per panel.
@KERNEL@
    static func product(_ x:MLXArray,_ rhs:MLXArray) -> MLXArray {
        let m=x.dim(1), k=x.dim(2), panels=rhs.dim(0), n=panels*64
        precondition(x.shape==[1,m,k] && rhs.shape==[panels,k,64])
        precondition(x.dtype == .bfloat16 && rhs.dtype == .bfloat16)
        precondition(m>0 && m<=9216 && panels>0 && (k==5120 || k==17408))
        let r=1<<shift, h=(m+64*r-1)/(64*r)
        return kernel([x,rhs],
            template:[("BM",64),("BN",64),("BK",16),("WM",2),("WN",2),("SHIFT",shift)],
            grid:(32*panels*r,h*2,2),threadGroup:(32,2,2),
            outputShapes:[[1,m,n]],outputDTypes:[.bfloat16])[0]
    }
    static func project(_ x:MLXArray,_ w:MLXArray) -> MLXArray {
        w.ndim==3 ? product(x,w) : Tiles.projection(x,w)
    }
    static func edge(_ w:MLXArray,_ cut:Int) -> MLXArray {
        precondition(cut>0 && cut%64==0)
        return w.ndim==3 ? w[(cut/64)...] : w[cut...]
    }
}
'''


def tiles_code(text, shift, target):
    # Extract the tested Steel wrapper from this very build. The old kernel
    # remains present and provides the independent direct-check reference.
    start = text.index("    static let kernel: MLXFast.MLXFastKernel")
    end = text.index("    static func projection(", start)
    kernel = text[start:end]
    kernel = change(kernel, "static let kernel:", "private static let kernel:")
    kernel = change(kernel, 'name:"oscilla_prefill_nt"', 'name:"oscilla_prefill_nn_panel64"')
    kernel = change(kernel, "WM,WN,false,true,true,true,float>",
                    "WM,WN,false,false,true,true,float>")
    kernel = change(kernel, "n=inputB_shape[0],", "n=inputB_shape[0]*BN,")
    kernel = change(kernel, "rhs(inputB+x*BN*k,k,b,sg,lane)",
                    "rhs(inputB+x*BN*k,BN,b,sg,lane)")
    return (text + PACK.replace("@KERNEL@", kernel.rstrip())
            .replace("@SHIFT@", str(shift))
            .replace("@GATE@", str(target != "down").lower())
            .replace("@DOWN@", str(target != "gate").lower()))


def short_plan(text):
    # For the 8K rectangle the suffix reads every column, and the upper
    # right edge reads a contiguous slice of those very same packed panels.
    text = change(text, '''        let suffix=DayPlan.gpu(full ? gpuInput : gpuInput[0...,r...,0...],w)
        let edge=full ? nil : DayPlan.gpu(gpuInput[0...,..<r,0...],w[c...])''',
        '''        let rhs = MMGPU.down && DayPlan.name=="attnrectc" ? MMGPU.pack(w) : w
        let suffix=MMGPU.project(full ? gpuInput : gpuInput[0...,r...,0...],rhs)
        let edge=full ? nil : MMGPU.project(gpuInput[0...,..<r,0...],MMGPU.edge(rhs,c))''')
    text = change(text, '''            let gpu=DayPlan.gpu(x,right)
            eval(a,left)''',
        '''            let gpu = MMGPU.gate ? MMGPU.product(x,MMGPU.pack(right)) : DayPlan.gpu(x,right)
            eval(a,left)''')
    return change(text, '''        let gr = DayPlan.gpu(x,gw)
        let ur = DayPlan.gpu(x,uw)''',
        '''        let blocked = MMGPU.gate && DayPlan.name=="attnrectc"
        let gr = blocked ? MMGPU.product(x,MMGPU.pack(gw)) : DayPlan.gpu(x,gw)
        let ur = blocked ? MMGPU.product(x,MMGPU.pack(uw)) : DayPlan.gpu(x,uw)''')


def long_plan(text):
    # Build each weight graph once, outside packActivation and the tail loop.
    # The first GPU consumer materializes the pack, and the remaining blocks
    # retain the evaluated array without repeating the transpose.
    text = change(text, '''        let (gf,gw) = FFPlan.pair ? FFPair.weights(gate,up,cut) : SplitWeights.weights(gate,cut)
        let separate:(MLXArray,MLXArray)? = FFPlan.pair ? nil : SplitWeights.weights(up,cut)''',
        '''        let blocked = MMGPU.gate && DayPlan.name=="attnclip"
        let (gf,gw)=MMGPU.weights(FFPlan.pair ? FFPair.weights(gate,up,cut)
                                 : SplitWeights.weights(gate,cut),blocked)
        let separate:(MLXArray,MLXArray)? = FFPlan.pair ? nil
            : MMGPU.weights(SplitWeights.weights(up,cut),blocked)''')
    text = change(text, "let (df,dw)=SplitWeights.weights(down,downColumns)",
                  '''let (df,dw)=MMGPU.weights(SplitWeights.weights(down,downColumns),
                                  MMGPU.down && DayPlan.name=="attnclip")''')
    text = change(text, "let rg=DayPlan.gpu(x,gw)", "let rg=MMGPU.project(x,gw)")
    text = change(text, "let ru=separate.map { DayPlan.gpu(x,$0.1) }",
                  "let ru=separate.map { MMGPU.project(x,$0.1) }")
    return change(text, "gpu=DayPlan.gpu(act[0],dw);edge=nil",
                  "gpu=MMGPU.project(act[0],dw);edge=nil")


CHECK = '''
// Isolated dense GPU checks, compiled only into the standalone test.
// Use the selected daytrim shapes. Time an entire workload per observation.
private enum MMGPUCheck {
    static func all() {
        MLXRandom.seed(4716)
        for name in ["gate8","down8","pair32","down32"] {
            autoreleasepool { run(name) }
            Memory.clearCache()
        }
    }
    static func run(_ name:String) {
        let m:Int, n:Int, k:Int, copies:Int, uses:Int, enabled:Bool
        switch name {
        case "gate8":
            (m,n,k,copies,uses,enabled)=(8191,12032,5120,2,1,MMGPU.gate)
        case "down8":
            (m,n,k,copies,uses,enabled)=(8191,5120,17408,1,1,MMGPU.down)
        case "pair32":
            (m,n,k,copies,uses,enabled)=(8576,23808,5120,1,3,MMGPU.gate)
        case "down32":
            (m,n,k,copies,uses,enabled)=(8576,3648,17408,1,3,MMGPU.down)
        default: preconditionFailure("Unexpected MM workload")
        }
        // Distinct inputs for each tail block. The gate and up projections
        // at 8K share the input but use two independent weight matrices.
        let inputs=(0..<uses).map { _ in MLXRandom.normal([1,m,k]).asType(.bfloat16) }
        let weights=(0..<copies).map { _ -> MLXArray in
            let codes=MLXRandom.normal([n,k/8]).view(dtype:.uint32)
            let scales=(MLXRandom.normal([n,k/64])*Float(0.00390625)).asType(.bfloat16)
            let biases=(MLXRandom.normal([n,k/64])*Float(0.00390625)).asType(.bfloat16)
            return dequantized(codes,scales:scales,biases:biases,groupSize:64,bits:4,dtype:.bfloat16)
        }
        eval(inputs+weights)
        let mnk = name=="down8" ? [[3583,5120,17408],[4608,2624,17408]]
                                 : Array(repeating:[m,n,k],count:copies*uses)

        func evaluate(_ packed:Bool) -> [MLXArray] {
            // This function is re-entered for each sample. No packed array
            // or output is reused across samples, including warmup.
            let operands = packed ? weights.map { MMGPU.pack($0) } : weights
            func multiply(_ x:MLXArray,_ w:MLXArray) -> MLXArray {
                packed ? MMGPU.product(x,w) : Tiles.projection(x,w)
            }
            var outputs=[MLXArray]()
            if name=="down8" {
                let x=inputs[0], w=operands[0]
                let edge = packed ? MMGPU.edge(w,2496) : w[2496...]
                outputs=[multiply(x[0...,4608...,0...],w),
                         multiply(x[0...,..<4608,0...],edge)]
                eval(outputs)
            } else {
                for x in inputs {
                    // Model the three separate submissions at 32K. The
                    // shared operand is packed only in the first submission.
                    let batch=operands.map { multiply(x,$0) }
                    eval(batch)
                    outputs.append(contentsOf:batch)
                }
            }
            return outputs
        }

        let unequal:Int = autoreleasepool {
            let baseline=evaluate(false), candidate=evaluate(true)
            precondition(baseline.count==mnk.count && candidate.count==mnk.count)
            var diff=0
            for i in mnk.indices {
                let a=baseline[i], b=candidate[i]
                precondition(a.shape==[1,mnk[i][0],mnk[i][1]] && a.shape==b.shape)
                precondition(a.dtype == .bfloat16 && b.dtype == .bfloat16)
                diff += sum((a.view(dtype:.uint16) .!= b.view(dtype:.uint16)).asType(.int32)).item(Int.self)
            }
            return diff
        }
        if unequal != 0 {
            print("MMGPU mismatch",name,unequal)
            fflush(stdout)
            preconditionFailure("Packed GPU matrix product differs from Steel")
        }

        func elapsed(_ packed:Bool) -> Double {
            autoreleasepool {
                let start=DispatchTime.now().uptimeNanoseconds
                let results=evaluate(packed)
                let duration=DispatchTime.now().uptimeNanoseconds-start
                withExtendedLifetime(results) {}
                return Double(duration)/1e6
            }
        }
        var old=[Double](), packed=[Double]()
        for reverse in [false,true] {
            if reverse {
                packed.append(elapsed(true))
                old.append(elapsed(false))
            } else {
                old.append(elapsed(false))
                packed.append(elapsed(true))
            }
        }
        let record:[String:Any]=[
            "workload":name, "enabled":enabled, "shift":MMGPU.shift,
            "mnk":mnk, "packs":copies, "unequal":unequal,
            "packing_included":true, "order":["old","packed","packed","old"],
            "old_ms":old, "packed_ms":packed
        ]
        let json=try! JSONSerialization.data(withJSONObject:record,options:[.sortedKeys])
        print("MMGPU " + String(decoding:json,as:UTF8.self))
        fflush(stdout)
    }
}
'''


def stage(src, shift=0, target="both"):
    if shift not in (0, 1, 2) or target not in ("both", "gate", "down"):
        raise ValueError("Unknown packed matrix variant")
    if ("func lastPrediction()" not in src["stage.py"] or
            "enum FFMemory {" not in src["M4Plan.swift"] or
            "enum MMGPU {" in src["Tiles.swift"]):
        raise ValueError("Expected fresh daytrim sources before mm_gpu.py")
    src["Tiles.swift"] = tiles_code(src["Tiles.swift"], shift, target)
    src["M4Plan.swift"] = short_plan(src["M4Plan.swift"])
    src["LayerSchedule.swift"] = long_plan(src["LayerSchedule.swift"])
    src["check_hidden.swift"] = change(src["check_hidden.swift"], "        MLXRandom.seed(1771)",
                                       "        MMGPUCheck.all()\n        MLXRandom.seed(1771)") + CHECK


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--shift", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--target", choices=("both", "gate", "down"), default="both")
    args = parser.parse_args()
    root = args.directory.resolve()
    if not re.fullmatch(r"sourcedaymm[a-z0-9]*", root.name):
        parser.error("Expected a disposable sourcedaymm build folder")
    files = ("Tiles.swift", "M4Plan.swift", "LayerSchedule.swift", "check_hidden.swift")
    if any((root / name).is_symlink() or (root / name).stat().st_nlink != 1 for name in files):
        parser.error("Expected independent copies of the daytrim sources")
    src = {name: (root / name).read_text() for name in (*files, "stage.py")}
    stage(src, args.shift, args.target)
    for name in files:
        (root / name).write_text(src[name])
    print("Staged MMGPU", args.target, "shift", args.shift, "in", root)


if __name__ == "__main__":
    main()
