// Run as a standalone MLX executable with the same Release library as the prompt reader.
// Each row reports M, N, K, route, BF16 mismatches vs packed and milliseconds.
// 0 = affine4, 1 = unpack to BF16, 2 = additionally convert both inputs to FP16.
import MLX
import Foundation
MLXRandom.seed(17)
func test(_ m:Int,_ n:Int,_ k:Int) {
    let x=MLXRandom.uniform(low: -1, high: 1,[m,k]).asType(.bfloat16)
    let (w,s,b)=quantized(MLXRandom.uniform(low: -0.1, high: 0.1,[n,k]).asType(.bfloat16),groupSize:64,bits:4)
    eval(x,w,s,b!)
    func run(_ tag:Int) -> MLXArray {
        if tag==0 {return quantizedMM(x,w,scales:s,biases:b,transpose:true,groupSize:64,bits:4)}
        let y = dequantized(w,scales:s,biases:b,groupSize:64,bits:4,dtype:.bfloat16)
        if tag==1 {return matmul(x,y.T)}
        return matmul(x.asType(.float16),y.asType(.float16).T).asType(.bfloat16)
    }
    let ref=run(0);eval(ref)
    for t in 0..<3 {
        let tmp = run(t); eval(tmp)
        let diff = sum((ref .!= tmp).asType(.int32)).item(Int.self)
        var ls = [Double]()
        for _ in 0..<4 {
            let start=DispatchTime.now().uptimeNanoseconds
            let y = run(t); eval(y)
            let end=DispatchTime.now().uptimeNanoseconds
            ls.append(Double(end-start)/1e6)
        }
        print(m,n,k,t,diff,ls.sorted()[1])
    }
}
test(2048,17408,5120)
test(2048,5120,17408)
test(4096,17408,5120)
test(2048,5120,5120)
