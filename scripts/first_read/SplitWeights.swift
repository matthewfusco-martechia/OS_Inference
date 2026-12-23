import MLX
import MLXNN

/// Unpack each affine group only once. Return just the columns needed by
/// Accelerate as widened, already rounded weights. GPU columns stay BF16.
enum SplitWeights {
    static let kernel=MLXFast.metalKernel(
        name:"oscilla_separate_weights",inputNames:["packedRows","factors","offsets","edge"],
        outputNames:["left","right"],
        source:"""
            uint i=thread_position_in_grid.x;
            uint v=packedRows[i];
            uint cut=edge[0];
            bfloat16_t s=factors[i/8], b=offsets[i/8];
            #pragma clang loop unroll(full)
            for(uint j=0;j<8;++j) {
                uint8_t d=(v>>(4*j))&15;
                bfloat16_t result=s*d+b;
                if(i<cut) left[i*8+j]=float(result);
                else right[(i-cut)*8+j]=result;
            }
            """,ensureRowContiguous:true)
    static func weights(_ layer:QuantizedLinear,_ cut:Int)->(MLXArray,MLXArray) {
        precondition(layer.bits==4 && layer.groupSize==64 && layer.mode == .affine)
        return run(layer.weight,layer.scales,layer.biases!,cut)
    }
    static func run(_ w:MLXArray,_ s:MLXArray,_ b:MLXArray,_ cut:Int)->(MLXArray,MLXArray) {
        let n=w.dim(0), k=w.dim(1)*8
        precondition(w.shape == [n,k/8] && w.dtype == .uint32 && k%64==0)
        precondition(s.shape == [n,k/64] && s.dtype == .bfloat16 && s.shape==b.shape && s.dtype==b.dtype)
        precondition(cut>0 && cut<n && n*k<=100_000_000)
        let values=kernel([w,s,b,MLXArray([UInt32(cut*k/8)])],
            grid:(n*k/8,1,1),threadGroup:(256,1,1),
            outputShapes:[[cut,k],[n-cut,k]],outputDTypes:[.float32,.bfloat16])
        return (values[0],values[1])
    }
}
