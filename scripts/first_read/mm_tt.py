"""Stage transposed left operands for selected 32K Accelerate products.

Start from a disposable daytrim source copy, after ff_speed.py, ff_memory.py,
ff_views.py and ff_trim.py. If also using mm_gpu.py, stage that first.

    python3 -I -B -S mm/mm_tt.py sourcedaymmtt
    bash sourcedaymmtt/build.sh daymmtt

The default changes front_down only. Add --gate for front_gate_up and --pair
for tail_pair. Use the selected daytrim runtime settings. No new flags are
needed at runtime. Direct checks emit MMTT JSON lines in hidden.log.
"""
import argparse
from pathlib import Path
import re


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected source revision near " + old[:80])
    return text.replace(old, new, 1)


CAST = '''
// Write the CPU operand directly as contiguous [1,k,m] FP32. Each
// threadgroup stages a 32 x 32 BF16 tile, transposes it in shared memory
// and widens only at the final store. The GPU still sees the original X.
enum MMTT {
    private static let cast = MLXFast.metalKernel(
        name:"oscilla_mm_widen_transposed",inputNames:["source16"],outputNames:["wideT"],
        source:"""
            const uint lane=thread_position_in_grid.x & 31;
            const uint slot=thread_position_in_grid.y & 7;
            const uint k0=threadgroup_position_in_grid.x*32;
            const uint m0=threadgroup_position_in_grid.y*32;
            const uint m=source16_shape[1], k=source16_shape[2];
            threadgroup bfloat16_t tile[32*34];
            #pragma clang loop unroll(full)
            for(uint j=0;j<32;j+=8) {
                const uint row=m0+slot+j;
                if(row<m) tile[(slot+j)*34+lane]=source16[row*k+k0+lane];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // In the final tile, never read a row skipped by the load.
            if(m0+lane<m) {
                #pragma clang loop unroll(full)
                for(uint j=0;j<32;j+=8) {
                    wideT[(k0+slot+j)*m+m0+lane]=float(tile[lane*34+slot+j]);
                }
            }
            """,ensureRowContiguous:true)

    static func widen(_ x:MLXArray,_ enabled:Bool) -> MLXArray {
        guard enabled else { return x.asType(.float32) }
        let m=x.dim(1), k=x.dim(2)
        precondition(x.dtype == .bfloat16 && x.shape==[1,m,k])
        precondition(m>0 && m<=9216 && (k==5120 || k==17408))
        return cast([x],grid:(k,((m+31)/32)*8,1),threadGroup:(32,8,1),
                    outputShapes:[[1,k,m]],outputDTypes:[.float32])[0]
    }
}
'''


def cpu_method(plan):
    # Use the existing scratch ownership, SGEMM sizes and validation in
    # both executables. Leave product() untouched for the NT control.
    signature = "    func product(_ a: MLXArray, _ b: MLXArray) -> MLXArray {"
    if plan.count(signature) != 1:
        raise ValueError("Expected daytrim DayScratch.product")
    start = plan.index(signature)
    end = plan.index("\n    }\n", start) + len("\n    }\n")
    method = change(plan[start:end], signature,
                    """    func productTT(_ a: MLXArray, _ b: MLXArray, _ enabled: Bool) -> MLXArray {
        guard enabled else { return product(a,b) }""")
    method = change(method, "let m = a.dim(1), n = b.dim(0), k = a.dim(2)",
                    "let m = a.dim(2), n = b.dim(0), k = a.dim(1)")
    method = change(method, "a.shape == [1,m,k]", "a.shape == [1,k,m]")
    method = change(method, "CblasRowMajor,CblasNoTrans,CblasTrans,",
                    "CblasRowMajor,CblasTrans,CblasTrans,")
    method = change(method, "1,x.baseAddress!.assumingMemoryBound(to:Float.self),Int32(k),",
                    "1,x.baseAddress!.assumingMemoryBound(to:Float.self),Int32(m),")
    return "\nextension DayScratch {\n" + method + "}\n"


def schedule(text, gate, pair):
    text = change(text, "        func stripe(_ i:Int) -> MLXArray {",
                  '''        let ttFront = DayPlan.name == "attnclip"
        func stripe(_ i:Int) -> MLXArray {''')
    text = change(text, "let active=compiledSiluProduct(g,u).asType(.float32)",
                  "let active=MMTT.widen(compiledSiluProduct(g,u),ttFront)")
    text = change(text, "scratch.product(active,df)", "scratch.productTT(active,df,ttFront)")
    if gate:
        # Share the one widened and transposed post-norm operand across the
        # same two independent products, retaining the original submissions.
        text = change(text, "let a=post(first).asType(.float32)",
                      "let a=MMTT.widen(post(first),ttFront)")
        for result, weight in (("g", "gf"), ("u", "uf")):
            text = change(text, f"let {result}=scratch.product(a,{weight}).asType(.bfloat16)",
                          f"let {result}=scratch.productTT(a,{weight},ttFront).asType(.bfloat16)")
    if pair:
        pos = text.index("    private func finishPacked(")
        tail = change(text[pos:], "        let cut=FFPlan.gate",
                      '''        let ttPair = DayPlan.name == "attnclip" && FFPlan.pair
        let cut=FFPlan.gate''')
        tail = change(tail, "let x=post(part), a=x.asType(.float32)",
                      "let x=post(part), a=MMTT.widen(x,ttPair)")
        tail = change(tail, "let left=scratch.product(a,gf)",
                      "let left=scratch.productTT(a,gf,ttPair)")
        # x is always token-major, even when the CPU operand a is not.
        tail = change(tail, "act=FFPair.hidden(left,rg,a.dim(1))",
                      "act=FFPair.hidden(left,rg,x.dim(1))")
        text = text[:pos] + tail
    return text


CHECK = '''
private enum MMTTCheck {
    static func all(_ cut:Int) {
        MLXRandom.seed(4877)
        let cases:[(String,Int,Int,Int)] = [@CASES@]
        for (name,m,n,k) in cases {
            autoreleasepool { run(name,m,n,k) }
            Memory.clearCache()
        }
    }
    static func run(_ name:String,_ m:Int,_ n:Int,_ k:Int) {
        let x=MLXRandom.normal([1,m,k]).asType(.bfloat16)
        let codes=MLXRandom.normal([n,k/8]).view(dtype:.uint32)
        func factor() -> MLXArray {
            (MLXRandom.normal([n,k/64])*Float(0.00390625)).asType(.bfloat16)
        }
        let w=SplitWeights.expanded(codes,factor(),factor())
        eval(x,w)
        let pool=DayScratch()
        func product(_ tt:Bool) -> (MLXArray,MLXArray) {
            let a = tt ? MMTT.widen(x,true) : x.asType(.float32)
            eval(a)
            let y = tt ? pool.productTT(a,w,true) : pool.product(a,w)
            return (a,y)
        }
        func diff(_ a:MLXArray,_ b:MLXArray) -> Int {
            precondition(a.shape==b.shape && a.dtype==b.dtype)
            return sum((a .!= b).asType(.int32)).item(Int.self)
        }
        let (castDiff,fpDiff,bfDiff) = autoreleasepool {
            let (a,y)=product(false), (at,yt)=product(true)
            let cast=diff(a.view(dtype:.uint32),at.view(dtype:.uint32).transposed(0,2,1))
            let fp=diff(y.view(dtype:.uint32),yt.view(dtype:.uint32))
            let bf=diff(y.asType(.bfloat16).view(dtype:.uint16),
                        yt.asType(.bfloat16).view(dtype:.uint16))
            return (cast,fp,bf)
        }
        guard castDiff==0 && fpDiff==0 && bfDiff==0 else {
            print("MMTT mismatch",name,castDiff,fpDiff,bfDiff)
            fflush(stdout)
            preconditionFailure("Transposed CPU product changed bits")
        }
        // Include the actual BF16 cast, GPU fence, output allocation and
        // complete CPU product. Each sample starts with the same X and W.
        func elapsed(_ tt:Bool) -> Double {
            autoreleasepool {
                let t=DispatchTime.now().uptimeNanoseconds
                let output=product(tt)
                let duration=DispatchTime.now().uptimeNanoseconds-t
                withExtendedLifetime(output) {}
                return Double(duration)/1e6
            }
        }
        var nt=[Double](), tt=[Double]()
        nt.append(elapsed(false))
        tt.append(elapsed(true))
        tt.append(elapsed(true))
        nt.append(elapsed(false))
        let record:[String:Any]=[
            "workload":name,"mnk":[m,n,k],"cast_diff":castDiff,
            "fp32_diff":fpDiff,"bf16_diff":bfDiff,"cast_included":true,
            "order":["nt","tt","tt","nt"],"nt_ms":nt,"tt_ms":tt
        ]
        let json=try! JSONSerialization.data(withJSONObject:record,options:[.sortedKeys])
        print("MMTT " + String(decoding:json,as:UTF8.self))
        fflush(stdout)
    }
}
'''


def stage(src, gate=False, pair=False):
    plan = src["M4Plan.swift"]
    if ("func lastPrediction()" not in src["stage.py"] or "enum FFMemory {" not in plan
            or "enum MMTT {" in plan or "func packActivation()" not in src["LayerSchedule.swift"]):
        raise ValueError("Expected a fresh daytrim build, optionally with mm_gpu.py")
    additions = CAST + cpu_method(plan)
    cases = ['("front_down",6975,5120,17408)']
    if gate:
        cases.append('("front_gate_up",6975,17408,5120)')
    if pair:
        cases.append('("tail_pair",8576,2*cut,5120)')
    check = change(src["check_hidden.swift"], "        for rows in [8191,8576,4288] {",
                   """        MMTTCheck.all(ffCut)
        MLXRandom.seed(1771)
        for rows in [8191,8576,4288] {""")
    src["M4Plan.swift"] = plan + additions
    src["LayerSchedule.swift"] = schedule(src["LayerSchedule.swift"], gate, pair)
    src["check_hidden.swift"] = check + additions + CHECK.replace("@CASES@", ",".join(cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--gate", action="store_true", help="Also transpose the early gate/up input")
    parser.add_argument("--pair", action="store_true", help="Also transpose the paired tail input")
    args = parser.parse_args()
    root = args.directory.resolve()
    if not re.fullmatch(r"sourceday[a-z0-9]+", root.name):
        parser.error("Expected a disposable sourceday build folder")
    files = ("M4Plan.swift", "LayerSchedule.swift", "check_hidden.swift")
    if any((root / f).is_symlink() or (root / f).stat().st_nlink != 1 for f in files):
        parser.error("Expected independent scratch files")
    src = {f: (root / f).read_text() for f in (*files, "stage.py")}
    stage(src, args.gate, args.pair)
    for name in files:
        (root / name).write_text(src[name])


if __name__ == "__main__":
    main()
