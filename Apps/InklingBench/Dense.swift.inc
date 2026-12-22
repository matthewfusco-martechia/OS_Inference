enum OscDense {
    static let env = ProcessInfo.processInfo.environment
    static let enabled = env["OSC_INKLING_NATIVE"] == "1" ? Set((env["OSC_DENSE"] ?? "").split(separator:",").map(String.init)) : []
    static let audit = env["OSC_AUDIT"] == "1"
    static let features = env["OSC_INKLING_NATIVE"] == "1" ? Set((env["OSC_STEP"] ?? "").split(separator:",").map(String.init)) : []
    static func compact(_ x: MLXArray) -> MLXArray {
        guard features.contains("compact"), x.dtype == .float32 else { return x }
        let small=x.asType(.bfloat16)
        let same=MLX.all(small.asType(.float32).view(dtype:.uint32) .== x.view(dtype:.uint32)).item(Bool.self)
        if audit { FileHandle.standardError.write(Data("compact \(x.size) \(same)\n".utf8)) }
        return same ? small : x
    }
    static let input = MLXFast.metalKernel(name:"osc_msg_input",inputNames:["x","msgs","eps","meta"],
        outputNames:["normed"],source:"""
@GateInput@
""")
    static let dot = MLXFast.metalKernel(name:"osc_msg_dot",inputNames:["normed","w"],
        outputNames:["d"],source:"""
@GateDot@
""")
    static let mix = MLXFast.metalKernel(name:"osc_msg_mix",inputNames:["d","fgw","x","msgs","meta"],
        outputNames:["y"],source:"""
@GateMix@
""")
    static func verify(_ tag:String,_ x:MLXArray,_ ref:MLXArray) {
        let same=MLX.all(x .== ref).item(Bool.self)
        FileHandle.standardError.write(Data("\(tag) \(same)\n".utf8))
        precondition(same,"Inkling kernel mismatch")
    }
    static let kernel = MLXFast.metalKernel(name:"osc_dense4_g64",
        inputNames:["x","weights","sc","bi"], outputNames:["out"],
        source:"""
@MSL@
""", ensureRowContiguous:true)
    static let triple = MLXFast.metalKernel(name:"osc_qkv4_g64",
        inputNames:["x","weights","sc","bi"],outputNames:["out"],source:"""
@Triple@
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
