import MLX
import Foundation
MLXRandom.seed(17)
func measure(_ m:Int, _ s:Int){
    let q=MLXRandom.normal([1,40,m,128]).asType(.bfloat16)
    let k=MLXRandom.normal([1,8,s,128]).asType(.bfloat16)
    let v=MLXRandom.normal([1,8,s,128]).asType(.bfloat16)
    eval(q,k,v)
    func att(_ start:Int,_ length:Int)->MLXArray {
        let end = start + length
        let cap = s-m+end
        return MLXFast.scaledDotProductAttention(queries:q[0...,0...,start..<end,0...],keys:k[0...,0...,..<cap,0...],values:v[0...,0...,..<cap,0...],scale:1/sqrt(128.0),mask:.causal)
    }
    let ref=att(0,m)
    eval(ref)
    for part in [0,512,1024]{
        func run()->MLXArray {
            if part==0 {return att(0,m)}
            return concatenated([att(0,part),att(part,m-part)],axis:2)
        }
        let tmp=run();eval(tmp)
        let diff = sum((ref .!= tmp).asType(.int32)).item(Int.self)
        var times=[Double]()
        for _ in 0..<3 {
            let tic=DispatchTime.now().uptimeNanoseconds
            let res=run(); eval(res)
            times.append(Double(DispatchTime.now().uptimeNanoseconds-tic)/1e6)
        }
        print("query",m,"keys",s,"cut",part,"diff",diff,"ms",Int(times.sorted()[1]*10)/10)
        fflush(stdout)
    }
}
for i in [1,2,4] {measure(2048,2048*i)}
for i in [1,8,16] {measure(2044,2044*i)}
