import Foundation
import MLX
import MLXLMCommon
@main struct Check {
    static func main() {
        MLXRandom.seed(371)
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
            for wide in [false,true] {
                let out = HiddenPack.call(fg,fu,bg,bu,wide:wide)
                eval(out)
                for o in out {
                    let mismatch = sum((o .!= ref.asType(o.dtype)).asType(.int32)).item(Int.self)
                    print(m,cut,wide,o.dtype,"unequal",mismatch)
                    fflush(stdout)
                    precondition(mismatch == 0)
                }
            }
        }
    }
}
