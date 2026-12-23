import Foundation
import MLX

// Single-batch nontransposed times transposed. Only complete output-column
// tiles and dot lengths are allowed. The final input stripe may be short.
enum Tiles {
    static let kernel: MLXFast.MLXFastKernel = {
        let root = ProcessInfo.processInfo.environment["OS_TILES_DIR"].map { URL(fileURLWithPath:$0) }
            ?? URL(fileURLWithPath:CommandLine.arguments[0]).deletingLastPathComponent()
        let header = try! String(contentsOf: root.appendingPathComponent("gemm.h"))
        return MLXFast.metalKernel(name:"oscilla_prefill_nt",
            inputNames:["inputA","inputB"],outputNames:["result"],
            source:"""
            using namespace mlx::steel;
            using T=bfloat16_t;
            using Layer = GEMMKernel<T,T,BM,BN,BK,WM,WN,false,true,true,true,float>;
            const int m=inputA_shape[1], n=inputB_shape[0], k=inputA_shape[2];
            const uint3 tile=threadgroup_position_in_grid;
            const int y=(tile.y<<SHIFT)+(tile.x&((1<<SHIFT)-1)), x=tile.x>>SHIFT;
            if (y*BM>=m || x*BN>=n) return;
            const short rows=short(min(BM,m-y*BM));
            const uint sg=simdgroup_index_in_threadgroup, lane=thread_index_in_simdgroup;
            threadgroup T a[Layer::tgp_mem_size_a];
            threadgroup T b[Layer::tgp_mem_size_b];
            thread typename Layer::mma_t mm(sg,lane);
            thread typename Layer::loader_a_t lhs(inputA+y*BM*k,k,a,sg,lane);
            thread typename Layer::loader_b_t rhs(inputB+x*BN*k,k,b,sg,lane);
            device T *out=result+y*BM*n+x*BN;
            if (rows == BM) {
                Layer::gemm_loop(a,b,k/BK,lhs,rhs,mm,rows,BN,0,LoopAlignment<true,true,true>{});
                mm.store_result(out,n);
            } else {
                Layer::gemm_loop(a,b,k/BK,lhs,rhs,mm,rows,BN,0,LoopAlignment<false,true,true>{});
                mm.store_result_safe(out,n,short2(BN,rows));
            }
            """,header:header,ensureRowContiguous:true)
    }()
    static func projection(_ x:MLXArray, _ w:MLXArray) -> MLXArray {
        guard x.ndim==3, w.ndim==2, x.dim(0)==1, w.dim(0)%64==0, w.dim(1)%16==0,
              x.dim(2)==w.dim(1), x.dtype == .bfloat16, w.dtype == .bfloat16 else {
            return matmul(x,w.T)
        }
        return run(x,w,[64,64,16,2,2,0])
    }
    static func run(_ x: MLXArray, _ w: MLXArray, _ p: [Int]) -> MLXArray {
        let m=x.dim(1), n=w.dim(0), k=x.dim(2)
        let bm=p[0], bn=p[1], bk=p[2], wm=p[3], wn=p[4], shift=p[5]
        precondition(x.shape == [1,m,k] && w.shape == [n,k] && x.dtype == .bfloat16 && w.dtype == .bfloat16)
        precondition(n%bn==0 && k%bk==0 && m>0 && n>0 && k>0)
        let r=1<<shift
        let h=(m+bm*r-1)/(bm*r)
        return kernel([x,w],
            template:[("BM",bm),("BN",bn),("BK",bk),("WM",wm),("WN",wn),("SHIFT",shift)],
            grid:(32*(n/bn)*r,h*wn,wm),threadGroup:(32,wn,wm),
            outputShapes:[[1,m,n]],outputDTypes:[.bfloat16])[0]
    }
}
