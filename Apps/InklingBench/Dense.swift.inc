enum OscDense {
    static let env = ProcessInfo.processInfo.environment
    static let enabled = env["OSC_INKLING_NATIVE"] == "1" ? Set((env["OSC_DENSE"] ?? "").split(separator:",").map(String.init)) : []
    static let audit = env["OSC_AUDIT"] == "1"
    static let kernel = MLXFast.metalKernel(name:"osc_dense4_g64",
        inputNames:["x","weights","sc","bi"], outputNames:["out"],
        source:"""
@MSL@
""", ensureRowContiguous:true)
    static func project(_ key:String,_ x:MLXArray,_ w:MLXArray,_ s:MLXArray,_ b:MLXArray) -> MLXArray? {
        let k=x.dim(-1),n=w.dim(0)
        let r=Int(env["OSC_ROWS_"+key] ?? "4") ?? 4
        let g=Int(env["OSC_SG_"+key] ?? "2") ?? 2
        guard [2,4,8].contains(r), [1,2,4,8].contains(g), n%(r*g)==0,
            x.size==k, k==2304 || k==3072, x.dtype == .bfloat16,
            w.shape==[n,k/8], w.dtype == .uint32, s.shape==[n,k/64], s.dtype == .bfloat16,
            b.shape==s.shape, b.dtype == .bfloat16 else {return nil}
        let out=kernel([x,w,s,b],template:[("K",k),("R",r),("S",g)],
            grid:(n/r*32,1,1),threadGroup:(32*g,1,1),
            outputShapes:[Array(x.shape.dropLast())+[n]],outputDTypes:[.bfloat16])[0]
        if audit {
            let ref=MLX.quantizedMM(x,w,scales:s,biases:b,transpose:true,groupSize:64,bits:4,mode:.affine)
            let same=MLX.all(out .== ref).item(Bool.self)
            FileHandle.standardError.write(Data("dense \(key) \(n) \(same)\n".utf8))
            precondition(same,"Dense projection changed")
        }
        return out
    }
}
