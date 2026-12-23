import Foundation
import MLX

@main struct SweepAttention {
    static func test(_ m:Int,_ n:Int) {
        let q=MLXRandom.normal([1,40,m,128]).asType(.bfloat16)
        let k=MLXRandom.normal([1,8,n,128]).asType(.bfloat16)
        let v=MLXRandom.normal([1,8,n,128]).asType(.bfloat16)
        eval(q,k,v)
        let scale=pow(Float(128),-0.5)
        func standard() -> MLXArray {
            MLXFast.scaledDotProductAttention(queries:q,keys:k,values:v,scale:scale,mask:.causal)
        }
        let orig=standard()
        eval(orig)
        let paths=[[0],[4,1,2,0],[8,1,2,0],[4,2,0,1],[4,2,0,0],[4,2,1,0],[4,2,2,0],
                   [2,2,1,0],[8,2,0,1],[8,2,0,0],[8,2,1,0],[8,2,2,0],[0]]
        for path in paths {
            func f() -> MLXArray {
                path[0] == 0 ? standard() : AttentionTiles.run(q,k,v,scale,path)
            }
            let x=f()
            eval(x)
            let diff=sum((x.view(dtype:.uint16) .!= orig.view(dtype:.uint16)).asType(.int32)).item(Int.self)
            var times=[Double]()
            for _ in 0..<3 {
                let t=DispatchTime.now().uptimeNanoseconds
                let o=f()
                eval(o)
                times.append(Double(DispatchTime.now().uptimeNanoseconds-t)/1e6)
            }
            print(m,n,path,"different",diff,"ms",Int(times.sorted()[1]*100)/100)
            fflush(stdout)
        }
    }
    static func main() {
        MLXRandom.seed(7349)
        test(2044,6132)
        test(2043,32703)
        test(2048,6144)
    }
}
