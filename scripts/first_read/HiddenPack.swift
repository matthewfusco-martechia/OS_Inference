import MLX

/// One thread handles four neighboring outputs. Each CPU value is narrowed
/// before the activation. Widen only after the final product rounds to BF16.
enum HiddenPack {
    private static func make(_ wide: Bool,_ rows:Bool = false,_ region:Bool = false) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(name:(wide ? "osc_hidden_wide4" : "osc_hidden4")+(rows ? "_row" : "")+(region ? "_partial" : ""),
            inputNames:["fg","fu","bg","bu","dim"],
            outputNames:wide ? ["output16","output32"] : ["output16"],
            source:"""
                const uint cut=dim[0], width=dim[1];
                \(rows ? "const uint row=thread_position_in_grid.y, col=thread_position_in_grid.x, i=row*4352+col;" : "const uint i=thread_position_in_grid.x, row=i/width, col=i-row*width;")
                const bool left=col<cut;
                const uint src=left ? row*cut+col : row*(width-cut)+col-cut;
                for (uint j=0; j<4; ++j) {
                    const uint k=4*src+j;
                    bfloat16_t x=left ? bfloat16_t(fg[k]) : bg[k];
                    bfloat16_t u=left ? bfloat16_t(fu[k]) : bu[k];
                    auto y=1/(1+metal::precise::exp(metal::abs(x)));
                    bfloat16_t sigmoid_value=(x<0) ? y : 1-y;
                    bfloat16_t product=(x*sigmoid_value)*u;
                    \(region ? "if (row>=dim[3]) output16[4*(i-dim[3]*width)+j]=product; if (row<dim[2]) output32[4*i+j]=float(product);" : (wide ? "output16[4*i+j]=product; output32[4*i+j]=float(product);" : "output16[4*i+j]=product;"))
                }
                """,ensureRowContiguous:true)
    }
    private static let single = make(false)
    private static let dual = make(true)
    private static let singleRow = make(false,true)
    private static let dualRow = make(true,true)
    private static let partial = make(true,false,true)
    static func call(_ fg:MLXArray,_ fu:MLXArray,_ bg:MLXArray,_ bu:MLXArray,wide:Bool,rows:Bool=false,top:Int=0,skip:Int=0) -> [MLXArray] {
        let m = fg.dim(1), cut = fg.dim(2), n = cut + bg.dim(2)
        precondition(fg.shape == [1,m,cut] && fg.shape == fu.shape && bg.shape == [1,m,n-cut] && bg.shape == bu.shape)
        precondition(fg.dtype == .float32 && fu.dtype == .float32 && bg.dtype == .bfloat16 && bu.dtype == .bfloat16)
        precondition(n==17408 && cut>0 && cut<n && cut%4==0 && m>0 && m<=9216)
        precondition(top>=0 && top<m && skip>=0 && skip<=top && (top==0 || (wide && !rows)))
        let dimensions = MLXArray([UInt32(cut/4),UInt32(n/4),UInt32(top),UInt32(skip)])
        let kernel=top>0 ? partial : rows ? (wide ? dualRow : singleRow) : (wide ? dual : single)
        return kernel([fg,fu,bg,bu,dimensions],grid:rows ? (n/4,m,1) : (m*n/4,1,1),threadGroup:(256,1,1),
             outputShapes:wide ? [[1,m-skip,n],[1,top==0 ? m : top,n]] : [[1,m,n]],outputDTypes:wide ? [.bfloat16,.float32] : [.bfloat16])
    }
}
