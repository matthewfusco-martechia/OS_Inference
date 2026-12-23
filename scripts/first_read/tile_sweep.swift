import Foundation
import MLX

@main
struct Sweep {
    static func test(_ m: Int, _ n: Int, _ k: Int) {
        let a=MLXRandom.normal([1,m,k]).asType(.bfloat16)
        let b=MLXRandom.normal([n,k]).asType(.bfloat16)
        eval(a,b)
        let reference = matmul(a,b.T)
        eval(reference)
        let modes = [[0], [64,64,16,2,2,0], [64,64,16,2,2,2], [64,64,16,2,2,4],
                     [64,64,16,1,2,0], [64,64,16,1,2,3], [64,64,16,2,1,3],
                     [64,64,32,2,2,0], [64,64,32,2,2,3], [64,32,32,2,2,2],
                     [32,64,32,2,2,2],[64,128,16,2,2,2],[128,64,16,2,2,2],[0]]
        for p in modes {
            func op() -> MLXArray { p[0]==0 ? matmul(a,b.T) : Tiles.run(a,b,p) }
            let first=op()
            eval(first)
            let diff=sum((reference .!= first).asType(.int32)).item(Int.self)
            var times=[Double]()
            for _ in 0..<3 {
                let tic=DispatchTime.now().uptimeNanoseconds
                let r=op()
                eval(r)
                times.append(Double(DispatchTime.now().uptimeNanoseconds-tic)/1e6)
            }
            print(m,n,k,p,"different",diff,"ms",Int(times.sorted()[1]*10)/10)
            fflush(stdout)
        }
    }
    static func main() {
        MLXRandom.seed(47)
        test(8191,11776,5120)
        test(8191,3584,17408)
        test(8175,2816,5120)
    }
}
