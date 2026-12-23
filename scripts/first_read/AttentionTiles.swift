import Foundation
import MLX

/// Only single-document, dense causal attention with head dimension 128.
/// Fixed 16-key reduction order, 5 query heads per K/V head.
enum AttentionTiles {
    static let kernel: MLXFast.MLXFastKernel = {
        let dir=URL(fileURLWithPath:CommandLine.arguments[0]).deletingLastPathComponent()
        return MLXFast.metalKernel(name:"oscilla_attn128",
              inputNames:["queryData","keyData","valueData","scaleIn","currentK","currentV","panels"],
              outputNames:["outData"],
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
        let ahead=cfg.count>=9 ? cfg[8] : 0
        precondition((0...3).contains(ahead) && (ahead==0 || (cfg[1]==2 && cfg[2]==1)))
        precondition((0...4).contains(grouping) && (grouping==0 || cfg[1]==2))
        precondition([0,4,8,16].contains(extra[0]) && [0,4,8,16].contains(extra[1]))
        let stub=MLXArray([Float(0)]).asType(.bfloat16)
        return kernel([q,k,v,MLXArray([scale]),stub,stub,MLXArray([UInt32(0)])],template:[
            ("MERGED",0),
            ("AHEAD",ahead),
            ("GROUPING",grouping),
            ("KPAD",extra[0]),("VPAD",extra[1]),("STRIPE",extra[2]),
            ("WM",wm),("REGQ",cfg[1]),("SEPARATE",cfg[2]),("FENCE",cfg[3])],
            grid:grouping==0 ? (groups*32,40*wm,1) : (groups*160,8*wm,1),threadGroup:(32,wm,1),
            outputShapes:[q.shape],outputDTypes:[.bfloat16])[0]
    }

    /// Supply contiguous rounded history and the original BF16 chunk separately.
    /// Each query tile carries its own causal diagonal, even when a dispatch
    /// starts or stops inside a chunk. Store token-major for the O projection.
    static func merge(_ q:MLXArray,_ historyK:MLXArray,_ historyV:MLXArray,
                      _ k:MLXArray,_ v:MLXArray,_ scale:Float,_ width:Int,_ rows:Range<Int>) -> MLXArray {
        let m=q.dim(2), n=historyK.dim(2), base=n-m
        precondition([q,k,v,historyK,historyV].allSatisfy { $0.dtype == .bfloat16 })
        precondition([2044,2048].contains(width) && (0...32704).contains(n) && base>=0 && base%width==0)
        precondition(q.shape == [1,40,m,128] && k.shape == [1,8,m,128] && v.shape == k.shape)
        precondition(historyK.shape == [1,8,n,128] && historyV.shape == historyK.shape)
        precondition(!rows.isEmpty && rows.lowerBound>=0 && rows.upperBound<=m)
        var panels=[UInt32]()
        var lo=rows.lowerBound
        while lo<rows.upperBound {
            let start=lo/width*width
            let hi=min(start+width,rows.upperBound)
            precondition(hi-lo>=16)
            for tile in 0..<((hi-lo+31)/32) {
                panels.append(contentsOf:[lo,hi-lo,base+hi,base+start,tile].map { UInt32($0) })
            }
            lo=hi
        }
        return kernel([q,historyK,historyV,MLXArray([scale]),k,v,MLXArray(panels)],template:[
            ("MERGED",1),("AHEAD",0),("GROUPING",0),("KPAD",4),("VPAD",8),("STRIPE",1),
            ("WM",4),("REGQ",2),("SEPARATE",1),("FENCE",0)],
            grid:(panels.count/5*32,160,1),threadGroup:(32,4,1),
            outputShapes:[[1,rows.count,40,128]],outputDTypes:[.bfloat16])[0]
    }
}
