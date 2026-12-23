import Foundation
import MLX
import MLXLMCommon
@main struct Check {
    static func main() {
        MLXRandom.seed(371)
        for (n,k,cut) in [(5120,5120,2368),(17408,5120,5504),(5120,17408,1472)] {
            let w=MLXRandom.normal([n,k/8]).view(dtype:.uint32)
            let s=MLXRandom.normal([n,k/64]).asType(.bfloat16)
            let b=MLXRandom.normal([n,k/64]).asType(.bfloat16)
            let ref=dequantized(w,scales:s,biases:b,groupSize:64,bits:4,dtype:.bfloat16)
            let (lhs,rhs)=SplitWeights.run(w,s,b,cut)
            eval([lhs,rhs,ref])
            let full=SplitWeights.expanded(w,s,b)
            let diff=sum((ref.asType(.float32).view(dtype:.uint32) .!= full.view(dtype:.uint32)).asType(.int32)).item(Int.self)
            print("Full CPU weights",n,k,"unequal",diff)
            precondition(diff==0)
            let l=sum((ref[..<cut].asType(.float32).view(dtype:.uint32) .!= lhs.view(dtype:.uint32)).asType(.int32)).item(Int.self)
            let r=sum((ref[cut...].view(dtype:.uint16) .!= rhs.view(dtype:.uint16)).asType(.int32)).item(Int.self)
            print("Weights",n,k,cut,"unequal",l,r)
            fflush(stdout)
            precondition(l==0 && r==0)
        }
        for (m,cut) in [(125,5504),(417,5632),(2044,5760),(8191,5632)] {
            let fg = MLXRandom.normal([1,m,cut])
            let fu = MLXRandom.normal([1,m,cut])
            let bg = MLXRandom.normal([1,m,17408-cut]).asType(.bfloat16)
            let bu = MLXRandom.normal([1,m,17408-cut]).asType(.bfloat16)
            eval([fg,fu,bg,bu])
            let g = concatenated([fg.asType(.bfloat16),bg],axis:2)
            let u = concatenated([fu.asType(.bfloat16),bu],axis:2)
            let ref = compiledSiluProduct(g,u)
            eval(ref)
            for skip in [0,m/2] {
                let top=m/2
                let out=HiddenPack.call(fg,fu,bg,bu,wide:true,top:top,skip:skip)
                let gpu=ref[0...,skip...,0...]
                let cpu=ref[0...,..<top,0...].asType(.float32)
                let l=sum((out[0].view(dtype:.uint16) .!= gpu.view(dtype:.uint16)).asType(.int32)).item(Int.self)
                let r=sum((out[1].view(dtype:.uint32) .!= cpu.view(dtype:.uint32)).asType(.int32)).item(Int.self)
                print("Partition",m,cut,top,skip,"unequal",l,r)
                fflush(stdout)
                precondition(l==0 && r==0)
            }
            for (wide,rows) in [(false,false),(true,false),(false,true),(true,true)] {
                let out = HiddenPack.call(fg,fu,bg,bu,wide:wide,rows:rows)
                eval(out)
                for o in out {
                    let mismatch = sum((o .!= ref.asType(o.dtype)).asType(.int32)).item(Int.self)
                    print(m,cut,wide,rows,o.dtype,"unequal",mismatch)
                    fflush(stdout)
                    precondition(mismatch == 0)
                }
            }
        }
    }
}
