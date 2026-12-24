"""Fuse the GPU gate and up products with SwiGLU for the 8K split schedule.

In pbench, start with a copy of daysyncsb prepared using --joins-only.

    cp -cR sourcedaysyncsb sourcedayarchs
    python3 -I -B -S arch/arch_short.py sourcedayarchs
    OS_FF_GATE=5376 OS_FF_DOWN=2496 bash sourcedayarchs/build.sh dayarchs

Keep attnrectc-1472 and the existing split widths. The optional --narrow
build uses 32 columns per GPU product tile to reduce register pressure.
Both CPU SGEMMs and both full GPU dot products retain their own accumulators.
"""
import argparse
from pathlib import Path
import re


def change(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Unexpected daysyncsb source near " + old[:80])
    return source.replace(old, new, 1)


KERNELS = '''
enum ArchShort {
    static let tileN=@TILE@
    private static let products:MLXFast.MLXFastKernel = {
        let root = ProcessInfo.processInfo.environment["OS_TILES_DIR"].map { URL(fileURLWithPath:$0) }
            ?? URL(fileURLWithPath:CommandLine.arguments[0]).deletingLastPathComponent()
        let header = try! String(contentsOf:root.appendingPathComponent("gemm.h"))
        return MLXFast.metalKernel(name:"osc_arch_swiglu",
            inputNames:["inputA","gateRows","upRows"],outputNames:["result"],
            source:"""
            using namespace mlx::steel;
            using T=bfloat16_t;
            using Layer=GEMMKernel<T,T,BM,BN,BK,WM,WN,false,true,true,true,float>;
            const int m=inputA_shape[1], n=gateRows_shape[0], k=inputA_shape[2];
            const uint3 pos=threadgroup_position_in_grid;
            const int row=pos.y*BM, col=pos.x*BN;
            const short rows=short(min(BM,m-row));
            const uint sg=simdgroup_index_in_threadgroup, lane=thread_index_in_simdgroup;
            threadgroup T a[Layer::tgp_mem_size_a];
            threadgroup T g[Layer::tgp_mem_size_b];
            threadgroup T u[Layer::tgp_mem_size_b];
            thread typename Layer::mma_t gm(sg,lane);
            thread typename Layer::mma_t um(sg,lane);
            thread typename Layer::loader_a_t lhs(inputA+row*k,k,a,sg,lane);
            thread typename Layer::loader_b_t gate(gateRows+col*k,k,g,sg,lane);
            thread typename Layer::loader_b_t up(upRows+col*k,k,u,sg,lane);
            if (rows==BM) {
                // One shared activation tile and two independent B tiles.
                // Each accumulator still visits every K fragment in order.
                for (int p=0;p<k;p+=BK) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    lhs.load_unsafe();
                    gate.load_unsafe();
                    up.load_unsafe();
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    gm.mma(a,g);
                    um.mma(a,u);
                    if (p+BK<k) { lhs.next(); gate.next(); up.next(); }
                }
            } else {
                // The 63-row final group retains Steel's masked load path.
                Layer::gemm_loop(a,g,k/BK,lhs,gate,gm,rows,BN,0,LoopAlignment<false,true,true>{});
                threadgroup_barrier(mem_flags::mem_threadgroup);
                thread typename Layer::loader_a_t last(inputA+row*k,k,a,sg,lane);
                Layer::gemm_loop(a,u,k/BK,last,up,um,rows,BN,0,LoopAlignment<false,true,true>{});
            }
            device T *out=result+row*n+col;
            if constexpr (ARCH_CAPTURE!=0) {
                // The standalone checker can inspect both rounded products.
                if (rows==BM) {
                    gm.store_result(out+m*n,n);
                    um.store_result(out+2*m*n,n);
                } else {
                    gm.store_result_safe(out+m*n,n,short2(BN,rows));
                    um.store_result_safe(out+2*m*n,n,short2(BN,rows));
                }
            }
            // Use the same BF16 boundaries and precise sigmoid as HiddenPack.
            // Store through Steel so fragment coordinates stay private to it.
            STEEL_PRAGMA_UNROLL
            for (short i=0;i<BM/(8*WM);++i) {
                STEEL_PRAGMA_UNROLL
                for (short j=0;j<BN/(8*WN);++j) {
                    float2 fg=gm.Ctile.frag_at(i,j), fu=um.Ctile.frag_at(i,j);
                    STEEL_PRAGMA_UNROLL
                    for (short t=0;t<2;++t) {
                        bfloat16_t x=bfloat16_t(fg[t]), v=bfloat16_t(fu[t]);
                        auto y=1/(1+metal::precise::exp(metal::abs(x)));
                        bfloat16_t sigmoid_value=(x<0) ? y : 1-y;
                        bfloat16_t product=(x*sigmoid_value)*v;
                        fg[t]=float(product);
                    }
                    gm.Ctile.frag_at(i,j)=fg;
                }
            }
            if (rows==BM) gm.store_result(out,n);
            else gm.store_result_safe(out,n,short2(BN,rows));
            """,header:header,ensureRowContiguous:true)
    }()

    static func gpu(_ x:MLXArray,_ g:MLXArray,_ u:MLXArray,capture:Bool=false) -> MLXArray {
        let m=8191, k=5120, n=g.dim(0)
        precondition(x.shape==[1,m,k] && g.shape==[n,k] && u.shape==g.shape)
        precondition(x.dtype == .bfloat16 && g.dtype==x.dtype && u.dtype==x.dtype)
        precondition(n>0 && n<17408 && n%64==0)
        return products([x,g,u],
            template:[("BM",64),("BN",tileN),("BK",16),("WM",2),("WN",2),("ARCH_CAPTURE",capture ? 1 : 0)],
            grid:(32*(n/tileN),((m+63)/64)*2,2),threadGroup:(32,2,2),
            outputShapes:[[capture ? 3 : 1,m,n]],outputDTypes:[.bfloat16])[0]
    }

    // Only the CPU columns still need activation. Write the complete BF16
    // operand and widen just the top rows used by the CPU down rectangle.
    private static let finish=MLXFast.metalKernel(name:"osc_arch_cpu_swiglu",
        inputNames:["fg","fu","activated","dim"],outputNames:["output16","output32"],
        source:"""
            const uint cut=dim[0], width=dim[1];
            const uint i=thread_position_in_grid.x, row=i/width, col=i-row*width;
            const bool left=col<cut;
            const uint src=left ? row*cut+col : row*(width-cut)+col-cut;
            for (uint j=0;j<4;++j) {
                const uint k=4*src+j;
                bfloat16_t product;
                if (left) {
                    bfloat16_t x=bfloat16_t(fg[k]), v=bfloat16_t(fu[k]);
                    auto y=1/(1+metal::precise::exp(metal::abs(x)));
                    bfloat16_t sigmoid_value=(x<0) ? y : 1-y;
                    product=(x*sigmoid_value)*v;
                } else { product=activated[k]; }
                output16[4*i+j]=product;
                if (row<dim[2]) output32[4*i+j]=float(product);
            }
            """,ensureRowContiguous:true)
    static func hidden(_ g:MLXArray,_ u:MLXArray,_ right:MLXArray,_ top:Int) -> [MLXArray] {
        let m=8191, n=17408, cut=g.dim(2)
        precondition(g.shape==[1,m,cut] && u.shape==g.shape && right.shape==[1,m,n-cut])
        precondition(g.dtype == .float32 && u.dtype==g.dtype && right.dtype == .bfloat16)
        precondition(cut>0 && cut<n && cut%64==0 && top==4608)
        return finish([g,u,right,MLXArray([UInt32(cut/4),UInt32(n/4),UInt32(top)])],
            grid:(m*n/4,1,1),threadGroup:(256,1,1),
            outputShapes:[[1,m,n],[1,top,n]],outputDTypes:[.bfloat16,.float32])
    }
}
'''


def plan(text):
    # Retain the ordinary lazy projections for the model's gate/up accessors.
    # As in daytrim the grouped down path consumes combinedHidden directly.
    text = change(text, '''        ShortSync.prepare(short,a,b,c)
        asyncEval([gr,ur])''',
                  '''        let right=short ? ArchShort.gpu(x,gw,uw) : nil
        ShortSync.prepare(short,a,b,c)
        if let right { asyncEval(right) } else { asyncEval([gr,ur]) }''')
    return change(text,
                  "                let buffers = HiddenPack.call(gl32,ul32,gr,ur,wide:wide,rows:DayPlan.rowKernel,top:top,skip:skip)",
                  '''                let buffers:[MLXArray]
                if let right {
                    precondition(wide && !DayPlan.rowKernel && skip==0)
                    buffers=ArchShort.hidden(gl32,ul32,right,top)
                } else {
                    buffers=HiddenPack.call(gl32,ul32,gr,ur,wide:wide,rows:DayPlan.rowKernel,top:top,skip:skip)
                }''')


CHECK = '''
private enum ArchShortCheck {
    static func run(_ x:MLXArray,_ gw:MLXArray,_ uw:MLXArray,_ lg:MLXArray,_ lu:MLXArray,
                    _ rg:MLXArray,_ ru:MLXArray,_ reference:MLXArray) {
        let top=4608, cut=lg.dim(2)
        let (dg,du,dr)=autoreleasepool {
            let capture=ArchShort.gpu(x,gw,uw,capture:true)
            eval(capture)
            return (ShortSyncCheck.diff(capture[1..<2,0...,0...],rg),
                    ShortSyncCheck.diff(capture[2..<3,0...,0...],ru),
                    ShortSyncCheck.diff(capture[0..<1,0...,0...],reference[0...,0...,cut...]))
        }
        let (bf,fp)=autoreleasepool {
            let right=ArchShort.gpu(x,gw,uw)
            asyncEval(right)
            let output=ArchShort.hidden(lg,lu,right,top)
            eval(output)
            return (ShortSyncCheck.diff(output[0],reference),
                    ShortSyncCheck.diff(output[1],reference[0...,..<top,0...].asType(.float32)))
        }
        var row:[String:Any]=["workload":"gate_up_swiglu","rows":x.dim(1),"cpu_columns":cut,
            "gpu_columns":gw.dim(0),"tile_n":ArchShort.tileN,"gate_diff":dg,"up_diff":du,
            "gpu_activation_diff":dr,"bf16_diff":bf,"fp32_diff":fp]
        func report() {
            let data=try! JSONSerialization.data(withJSONObject:row,options:[.sortedKeys])
            print("ARCHSHORT " + String(decoding:data,as:UTF8.self))
            fflush(stdout)
        }
        guard dg==0 && du==0 && dr==0 && bf==0 && fp==0 else {
            report()
            preconditionFailure("8K fused products or activation changed bits")
        }
        // Time the GPU projections and both final buffers. Dense operands
        // and the reference CPU products are ready before these samples.
        func elapsed(_ fused:Bool) -> Double {
            autoreleasepool {
                let t=DispatchTime.now().uptimeNanoseconds
                let output:[MLXArray]
                if fused {
                    let right=ArchShort.gpu(x,gw,uw)
                    asyncEval(right)
                    output=ArchShort.hidden(lg,lu,right,top)
                } else {
                    let g=Tiles.projection(x,gw), u=Tiles.projection(x,uw)
                    asyncEval([g,u])
                    output=HiddenPack.call(lg,lu,g,u,wide:true,top:top)
                }
                eval(output)
                return Double(DispatchTime.now().uptimeNanoseconds-t)/1e6
            }
        }
        _=elapsed(false)
        _=elapsed(true)
        let order=[false,true,true,false]
        row["order"]=order.map { $0 ? "fused" : "prior" }
        row["ms"]=order.map { elapsed($0) }
        report()
    }
}
'''


def stage(src, narrow=False):
    if ("static let queueFirst = false" not in src["M4Plan.swift"]
            or "enum ArchShort" in src["Tiles.swift"]
            or "private enum ShortSyncCheck" not in src["check_hidden.swift"]):
        raise ValueError("Expected an independent daysyncsb copy with --joins-only")
    src["Tiles.swift"] += KERNELS.replace("@TILE@", "32" if narrow else "64")
    src["M4Plan.swift"] = plan(src["M4Plan.swift"])
    point = '        same(act[1],reference[0...,..<top,0...].asType(.float32),"activation FP32")'
    src["check_hidden.swift"] = change(src["check_hidden.swift"], point, point + '''
        if m==8191 { ArchShortCheck.run(x,gw,uw,lg,lu,rg,ru,reference) }''') + CHECK
    # Fail inside the checker before any model build or document run.
    build = change(src["build.sh"], 'if [ "${CHECK_DIRECT_KERNEL:-1}" = 1 ]; then',
                   '''(
export OS_FF_GATE="${OS_FF_GATE:-5376}"
export OS_FF_DOWN="${OS_FF_DOWN:-2496}"''')
    src["build.sh"] = change(build, 'cat "source$v/hidden.log"\nfi',
                             'cat "source$v/hidden.log"\n)')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--narrow", action="store_true", help="use 64 by 32 product tiles")
    args = parser.parse_args()
    root = args.directory.resolve()
    files = ("Tiles.swift", "M4Plan.swift", "check_hidden.swift", "build.sh")
    if not re.fullmatch("sourcedayarchs[a-z0-9]*", root.name) or any(
            (root / f).is_symlink() or (root / f).stat().st_nlink != 1 for f in files):
        parser.error("Expected an independent sourcedayarchs copy")
    src = {f: (root / f).read_text() for f in files}
    stage(src, narrow=args.narrow)
    for f in files:
        (root / f).write_text(src[f])
