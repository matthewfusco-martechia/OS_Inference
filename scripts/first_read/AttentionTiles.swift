import Foundation
import MLX

/// Only single-document, dense causal attention with head dimension 128.
/// Fixed 16-key reduction order, 5 query heads per K/V head.
enum AttentionTiles {
    static let kernel: MLXFast.MLXFastKernel = {
        let dir=URL(fileURLWithPath:CommandLine.arguments[0]).deletingLastPathComponent()
        return MLXFast.metalKernel(name:"oscilla_attn128",
              inputNames:["queryData","keyData","valueData","scaleIn"],outputNames:["outData"],
              source:try! String(contentsOf:dir.appendingPathComponent("attention.inc")),
              header:try! String(contentsOf:dir.appendingPathComponent("attention.h")),
              ensureRowContiguous:true)
    }()
    static func run(_ q:MLXArray,_ k:MLXArray,_ v:MLXArray,_ scale:Float,_ cfg:[Int]) -> MLXArray {
        let m=q.dim(2), n=k.dim(2), wm=cfg[0]
        precondition(q.dtype == .bfloat16 && k.dtype == .bfloat16 && v.dtype == .bfloat16)
        precondition(m>=16 && n>=m && n<=32704 && q.shape == [1,40,m,128])
        precondition(k.shape == [1,8,n,128] && v.shape==k.shape && [2,4,8].contains(wm))
        let rows=([3,5].contains(cfg[1]) ? 16 : 8)*wm
        precondition(rows <= 64)
        let groups=(m+rows-1)/rows
        let extra=cfg.count>=7 ? Array(cfg[4...6]) : [8,8,0]
        let grouping=cfg.count>=8 ? cfg[7] : 0
        precondition((0...4).contains(grouping) && (grouping==0 || cfg[1]==2))
        precondition([0,4,8,16].contains(extra[0]) && [0,4,8,16].contains(extra[1]))
        return kernel([q,k,v,MLXArray([scale])],template:[
            ("GROUPING",grouping),
            ("KPAD",extra[0]),("VPAD",extra[1]),("STRIPE",extra[2]),
            ("WM",wm),("REGQ",cfg[1]),("SEPARATE",cfg[2]),("FENCE",cfg[3])],
            grid:grouping==0 ? (groups*32,40*wm,1) : (groups*160,8*wm,1),threadGroup:(32,wm,1),
            outputShapes:[q.shape],outputDTypes:[.bfloat16])[0]
    }
}
