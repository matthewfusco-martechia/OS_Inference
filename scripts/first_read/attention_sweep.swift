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
        let paths=[[0],[4,2,1,0],[4,2,1,0,4,8,1,0]] + [4,8].flatMap { w in
            (1...3).map { [w,2,1,0,4,8,1,0,$0] }
        } + [[0]]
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
            print(m,n,path,"different",diff,"ms",times.sorted()[1])
            fflush(stdout)
        }
    }
    static func merged(_ width:Int,_ m:Int,_ base:Int,_ cut:Int) {
        func draw(_ heads:Int,_ count:Int)->MLXArray {
            MLXRandom.normal([1,heads,count,128]).asType(.bfloat16)
        }
        let q=draw(40,m),k=draw(8,m),v=draw(8,m)
        // Independent data makes a history/current misselection observable.
        let pk=draw(8,base+m),pv=draw(8,base+m)
        eval([q,k,v,pk,pv])
        let scale=pow(Float(128),-0.5)
        for rows in [0..<cut,cut..<m] {
            func apply(_ fused:Bool)->MLXArray {
                if fused { return AttentionTiles.merge(q,pk,pv,k,v,scale,width,rows) }
                var parts=[MLXArray]()
                var lo=rows.lowerBound
                while lo<rows.upperBound {
                    let start=lo/width*width, hi=min(start+width,rows.upperBound)
                    func join(_ past:MLXArray,_ now:MLXArray)->MLXArray {
                        let curr=now[0...,0...,start..<hi,0...]
                        if base+start==0 {return curr}
                        return concatenated([past[0...,0...,..<(base+start),0...],curr],axis:2)
                    }
                    let a=AttentionTiles.run(q[0...,0...,lo..<hi,0...],join(pk,k),join(pv,v),scale,[4,2,1,0])
                    parts.append(a.transposed(0,2,1,3))
                    lo=hi
                }
                return parts.count == 1 ? parts[0] : concatenated(parts,axis:1)
            }
            let ref=apply(false),new=apply(true)
            eval(ref,new)
            let diff=sum((new.view(dtype:.uint16) .!= ref.view(dtype:.uint16)).asType(.int32)).item(Int.self)
            var times=[Double]()
            for fused in [true,false,false,true] {
                let t=DispatchTime.now().uptimeNanoseconds
                let out=apply(fused)
                eval(out)
                times.append(Double(DispatchTime.now().uptimeNanoseconds-t)/1e6)
            }
            print("merge",width,m,base,rows,"different",diff,"before ms",(times[1]+times[2])/2,"after ms",(times[0]+times[3])/2)
            fflush(stdout)
            precondition(diff==0)
        }
    }
    static func main() {
        MLXRandom.seed(7349)
        if ProcessInfo.processInfo.environment["OS_PREFETCH_SWEEP"] != "1" {
            merged(2048,8191,0,5248)
            merged(2044,8176,0,5240)
            merged(2044,8176,8176,6132)
            merged(2044,8175,24528,6132)
            return
        }
        test(2044,6132)
        test(891,8175)
        test(2043,32703)
        test(2048,8192)
    }
}
