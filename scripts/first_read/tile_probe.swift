import MLX
import Foundation

let folder = URL(fileURLWithPath: CommandLine.arguments[1])
let tile = MLXFast.metalKernel(name: "oslo_m4_prompt_probe", inputNames: ["qq", "kk", "vv", "scaleValue"],
    outputNames: ["oo"], source: try String(contentsOf: folder.appendingPathComponent("probe.metal")),
    header: try String(contentsOf: folder.appendingPathComponent("probe.h")), ensureRowContiguous: false)
MLXRandom.seed(881)
func test(_ m: Int, _ n: Int) {
    let q = MLXRandom.normal([1,40,m+8,128]).asType(.bfloat16)[0...,0...,4..<(m+4),0...]
    let k = MLXRandom.normal([1,8,n,128]).asType(.bfloat16)
    let v = MLXRandom.normal([1,8,n,128]).asType(.bfloat16)
    let s = pow(Float(128),-0.5)
    eval(q,k,v)
    func run(_ groups: Int, _ registers: Bool, _ fence: Bool) -> MLXArray {
        if groups == 0 {
            return MLXFast.scaledDotProductAttention(queries: q, keys:k, values:v, scale:s, mask:.causal)
        }
        return tile([q,k,v,MLXArray([s])],
                    template:[("WM",groups),("QREG",registers),("FENCE",fence)],
                    grid:((m+groups*8-1)/(groups*8)*32,40*groups,1),
                    threadGroup:(32,groups,1),outputShapes:[[1,40,m,128]],outputDTypes:[.bfloat16])[0]
    }
    let ref = run(0,false,true)
    eval(ref)
    for (groups, registers, fence) in [(0,false,true),(4,false,true),(4,true,true),(4,true,false),(8,true,false),(8,true,true),(4,false,false),(2,true,false)] {
        let first = run(groups, registers, fence)
        eval(first)
        let diff = sum((ref .!= first).asType(.int32)).item(Int.self)
        var times = [Double]()
        for _ in 0..<3 {
            let t = DispatchTime.now().uptimeNanoseconds
            let a = run(groups, registers, fence)
            eval(a)
            times.append(Double(DispatchTime.now().uptimeNanoseconds-t)/1e6)
        }
        print(m,n,groups,registers,fence,"diff",diff,"ms",times.sorted()[1])
        fflush(stdout)
    }
}
test(2048,8192)
test(2044,32704)
test(2043,32703)
