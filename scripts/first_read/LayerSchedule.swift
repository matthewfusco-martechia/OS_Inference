// Research-only, single-request Qwen3-14B scheduling for 32,704 prepared IDs.
// Compute one layer across the document before moving to the next layer.
// Every head retains the original 2,044-token BF16/rounded history boundary.
import Foundation
import MLX
import MLXNN
import MLXLMCommon
import OscillaEngine

final class LayerSchedule {
    // Disabled in every paired benchmark. The diagnostic process stops
    // after the requested number of complete layers and returns no logits.
    private let countLimit=Int(ProcessInfo.processInfo.environment["OS_LAYER_PROBE"] ?? "") ?? 0
    private func mark(_ label:String) {
        if countLimit>0 {
            let t=DispatchTime.now().uptimeNanoseconds
            let line="CLOCK \(label) \(t) \(Memory.activeMemory) \(Memory.cacheMemory)\n"
            FileHandle.standardError.write(Data(line.utf8))
        }
    }
    static var enabled: Bool { DayPlan.prepareViews || ["layer","layerlow","layerlate","layerfast","attnlayer","attnlayerlow","attnlayerlate"].contains(DayPlan.name) }
    static let width = 2044
    static let length = 16 * width - 1
    let leaves: [String:Module]
    let rope: YarnRoPE
    let scratch: DayScratch
    let stats: SplitCount
    let early: Int
    let stops: [Int]

    init(_ leaves: [String:Module], config:OscConfig, stats:SplitCount) {
        self.leaves = leaves
        self.stats = stats
        self.scratch = stats.scratch
        self.rope = YarnRoPE(dimensions:128, maxPositionEmbeddings:Int(config.context),
            base:config.theta, scalingFactor:config.yarn_factor, originalMaxPositionEmbeddings:32768)
        // Boundaries roughly equalize CPU work and the quadratic cost of
        // attending the next stripe. None creates a tiny residual query.
        switch DayPlan.name {
        case "attnfit": stops = [6783, 11008, 18944, 24528, 28992, Self.length]
        case "attnfitb","attnfitc","attnslim","attnclip": stops = [6975, 11008, 19136, 24832, 29184, Self.length]
        case "attnclipb": stops = [6911, 11136, 18944, 24528, 28992, Self.length]
        case "attnslimb": stops = [6911, 10944, 18688, 24528, 28928, Self.length]
        case "layerlow","attnlayerlow": stops = [6144-12, 10220, 17300, 22484, 26572, Self.length]
        case "layerlate","attnlayerlate","attnprelate": stops = [7104, 11008, 18560, 24320, 28616, Self.length]
        default: stops = [6656, 10624, 18048, 23552, 28032, Self.length]
        }
        early = stops[0]
    }
    func run(_ ids:MLXArray, cache:[ChunkKVCache]) throws {
        precondition(ids.shape == [1,Self.length] && cache.count == 40)
        precondition(cache.allSatisfy { $0.offset == 0 && $0.packed.offset == 0 })
        guard let embedding=leaves["model.embed_tokens"] as? Embedding else {
            throw EngineError("Missing Qwen embedding")
        }
        var h=embedding(ids)
        for index in 0..<40 {
            if countLimit>0 && countLimit==index {
                throw EngineError("LAYER_PROBE_DONE")
            }
            mark("start")
            try Task.checkCancellation()
            h = try autoreleasepool {
                let name="model.layers.\(index)."
                guard let pre=leaves[name+"input_layernorm"] as? RMSNorm,
                      let post=leaves[name+"post_attention_layernorm"] as? RMSNorm,
                      let queryNorm=leaves[name+"self_attn.q_norm"] as? RMSNorm,
                      let keyNorm=leaves[name+"self_attn.k_norm"] as? RMSNorm else {
                    throw EngineError("Missing Qwen layer norms")
                }
                func projection(_ suffix:String) throws -> QuantizedLinear {
                    guard let p=leaves[name+suffix] as? QuantizedLinear, p.bits==4,
                          p.groupSize==64, p.bias == nil, p.mode == .affine else {
                        throw EngineError("Expected Qwen3 affine 4-bit projection shapes")
                    }
                    return p
                }
                let q=try projection("self_attn.q_proj"), k=try projection("self_attn.k_proj")
                let v=try projection("self_attn.v_proj"), o=try projection("self_attn.o_proj")
                let gate=try projection("mlp.gate_proj"), up=try projection("mlp.up_proj")
                let down=try projection("mlp.down_proj")
                let state=createState(pre(h),cache[index],q,k,v,queryNorm,keyNorm,index == 39)
                mark("state")
                if index == 39 {
                    // Only the final K/V rows survive the discarded prompt logits.
                    eval(cache[index].packed.innerState())
                    return h
                }
                let parts = overlap(h,state,post,o,gate,up,down)
                let result = finish(h,parts,post,gate,up,down)
                eval(result)
                mark("merge")
                return result
            }
        }
    }

    typealias State = (q:MLXArray?, k:MLXArray, v:MLXArray, pastK:MLXArray, pastV:MLXArray)
    private func createState(_ x:MLXArray,_ cache:ChunkKVCache,_ query:QuantizedLinear,
                             _ key:QuantizedLinear,_ value:QuantizedLinear,
                             _ qNorm:RMSNorm,_ kNorm:RMSNorm,_ last:Bool) -> State {
        let width=Self.width, m=Self.length
        var qs=[MLXArray](),ks=[MLXArray](),vs=[MLXArray]()
        let qWeight=AttentionWork.dense(query)
        for start in stride(from:0,to:m,by:width*4) {
            let features=x[0...,start..<min(m,start+width*4),0...]
            let k=last ? matmul(features,AttentionWork.dense(key).T) : key(features)
            let v=last ? matmul(features,AttentionWork.dense(value).T) : value(features)
            ks.append(k)
            vs.append(v)
            if !last {
                let cut=2304
                let a=features.asType(.float32)
                let b=qWeight[..<cut].asType(.float32)
                let tail=DayPlan.gpu(features,qWeight[cut...])
                eval(a,b)
                asyncEval([tail,k,v])
                let head=scratch.product(a,b).asType(.bfloat16)
                let joined=concatenated([head,tail],axis:2)
                eval(joined)
                qs.append(joined)
                stats.value += 1
            }
        }
        let k=rope(kNorm(concatenated(ks,axis:1).reshaped(1,m,8,128)).transposed(0,2,1,3),offset:0)
        let v=concatenated(vs,axis:1).reshaped(1,m,8,128).transposed(0,2,1,3)
        let (packedKeys,packedValues)=cache.packed.updateQuantized(keys:k,values:v)
        cache.offset=cache.packed.offset
        precondition(cache.offset == m)
        if last { return (nil,k,v,k,v) }
        let q=rope(qNorm(concatenated(qs,axis:1).reshaped(1,m,40,128)).transposed(0,2,1,3),offset:0)
        func history(_ p:(MLXArray,MLXArray,MLXArray?)) -> MLXArray {
            dequantized(p.0,scales:p.1,biases:p.2,groupSize:64,bits:4,dtype:.bfloat16)
        }
        let pastK=history(packedKeys), pastV=history(packedValues)
        eval([q,k,v,pastK,pastV])
        return (q,k,v,pastK,pastV)
    }

    private func attend(_ s:State,_ range:Range<Int>) -> MLXArray {
        if DayPlan.merged {
            return AttentionTiles.merge(s.q!,s.pastK,s.pastV,s.k,s.v,
                pow(Float(128),-0.5),Self.width,range).reshaped(1,-1,5120)
        }
        var results=[MLXArray]()
        var start=range.lowerBound
        while start < range.upperBound {
            let origin=start/Self.width*Self.width
            let end=min(origin+Self.width,range.upperBound)
            precondition(end-start >= 64)
            func rows(_ past:MLXArray, _ current:MLXArray) -> MLXArray {
                let now=current[0...,0...,origin..<end,0...]
                if origin == 0 { return now }
                return concatenated([past[0...,0...,..<origin,0...],now],axis:2)
            }
            let q=s.q![0...,0...,start..<end,0...]
            let k=rows(s.pastK,s.k), v=rows(s.pastV,s.v)
            let scale=pow(Float(128),-0.5)
            let a=DayPlan.attention.map { AttentionTiles.run(q,k,v,scale,$0) } ??
                MLXFast.scaledDotProductAttention(queries:q,keys:k,values:v,scale:scale,mask:.causal)
            results.append(a.transposed(0,2,1,3).reshaped(1,-1,5120))
            start=end
        }
        return results.count==1 ? results[0] : concatenated(results,axis:1)
    }

    typealias Parts = (front:MLXArray, rest:MLXArray)
    private func overlap(_ h:MLXArray,_ s:State,_ post:RMSNorm,_ o:QuantizedLinear,
                         _ gate:QuantizedLinear,_ up:QuantizedLinear,_ down:QuantizedLinear) -> Parts {
        func stripe(_ i:Int) -> MLXArray {
            attend(s,(i==0 ? 0 : stops[i-1])..<stops[i])
        }
        func cpuWeight(_ layer:QuantizedLinear)->MLXArray {
            if DayPlan.reduceStorage {
                return SplitWeights.expanded(layer.weight,layer.scales,layer.biases!)
            }
            return AttentionWork.dense(layer).asType(.float32)
        }
        let w=AttentionWork.dense(o), wf=w.asType(.float32)
        let front=stripe(0).asType(.float32)
        eval(front,wf)
        mark("attend0")
        let mid1=stripe(1)
        let gf=cpuWeight(gate)
        asyncEval([mid1,gf])
        let projected=scratch.product(front,wf).asType(.bfloat16)
        mark("cpuO")
        stats.value += 1
        stats.overlaps += 1
        let first=h[0...,..<early,0...] + projected
        let a=post(first).asType(.float32)
        eval(a,gf)
        mark("wait1")
        let mid2=stripe(2)
        let uf=cpuWeight(up)
        asyncEval([mid2,uf])
        let g=scratch.product(a,gf).asType(.bfloat16)
        mark("cpuGate")
        let mid3=stripe(3)
        let df=cpuWeight(down)
        eval(uf)
        mark("wait2")
        if DayPlan.reduceStorage {
            // Submit the narrowing operation on the gate result before the
            // next product, shortening the lifetime of its 32-bit buffer.
            asyncEval([g,mid3,df])
        } else { asyncEval([mid3,df]) }
        let u=scratch.product(a,uf).asType(.bfloat16)
        mark("cpuUp")
        let active=compiledSiluProduct(g,u).asType(.float32)
        eval(active,df)
        mark("wait3")
        let mid4=stripe(4)
        asyncEval(mid4)
        let firstResult=first+scratch.product(active,df).asType(.bfloat16)
        mark("cpuDown")
        stats.value += 3

        var views=[MLXArray]()
        if DayPlan.narrowLayer {
            // Preserve the three independent CPU products, but only assemble
            // the last two attention panels. The largest input is 10,240 rows.
            views=[mid1.asType(.float32),mid2.asType(.float32),
                   concatenated([mid3,mid4],axis:1).asType(.float32)]
            eval(views)
        } else if DayPlan.prepareViews {
            let middle=concatenated([mid1,mid2,mid3,mid4],axis:1).asType(.float32)
            // Even a contiguous slice is lazy. Materialize the slice views
            // before the last GPU dispatch so CPU data access cannot wait
            // behind that dispatch on the same stream.
            for i in 0..<3 {
                let lo=i*middle.dim(1)/3, hi=(i+1)*middle.dim(1)/3
                views.append(middle[0...,lo..<hi,0...])
            }
            eval(views)
        } else {
            let middle=concatenated([mid1,mid2,mid3,mid4],axis:1).asType(.float32)
            eval(middle)
            views=[middle]
        }
        mark("wait4")
        let last=DayPlan.gpu(stripe(5),w)
        asyncEval(last)
        var projectedMiddle=[MLXArray]()
        for i in 0..<3 {
            let left:MLXArray
            if DayPlan.prepareViews {
                left=views[i]
            } else {
                let middle=views[0]
                let lo=i*middle.dim(1)/3, hi=(i+1)*middle.dim(1)/3
                left=middle[0...,lo..<hi,0...]
            }
            projectedMiddle.append(scratch.product(left,wf).asType(.bfloat16))
            stats.value += 1
            stats.overlaps += 1
        }
        let rest=concatenated(projectedMiddle+[last],axis:1)
        mark("cpuMid")
        eval(firstResult,rest)
        mark("wait5")
        return (firstResult,rest)
    }

    private func finish(_ h:MLXArray,_ parts:Parts,_ post:RMSNorm,_ gate:QuantizedLinear,
                        _ up:QuantizedLinear,_ down:QuantizedLinear) -> MLXArray {
        if DayPlan.attention != nil {
            return finishPacked(h,parts,post,gate,up,down)
        }
        let tail=h[0...,early...,0...] + parts.rest
        let g=AttentionWork.dense(gate), u=AttentionWork.dense(up), d=AttentionWork.dense(down)
        let split=5632, finalCut=1536
        let gf=g[..<split].asType(.float32), uf=u[..<split].asType(.float32)
        let df=d[..<finalCut].asType(.float32)
        var chunks=[parts.front]
        for i in 0..<3 {
            autoreleasepool {
                let lo=i*tail.dim(1)/3, hi=(i+1)*tail.dim(1)/3
                let part=tail[0...,lo..<hi,0...]
                let x=post(part), a=x.asType(.float32)
                let rg=matmul(x,g[split...].T), ru=matmul(x,u[split...].T)
                eval([a,gf,uf])
                asyncEval([rg,ru])
                let lg=scratch.product(a,gf), lu=scratch.product(a,uf)
                let left=compiledSiluProduct(lg.asType(.bfloat16),lu.asType(.bfloat16))
                let right=compiledSiluProduct(rg,ru)
                let joined=concatenated([left,right],axis:2)
                let activation=joined.asType(.float32)
                let gpu=matmul(joined,d[finalCut...].T)
                eval(activation,df)
                asyncEval(gpu)
                let cpu=scratch.product(activation,df).asType(.bfloat16)
                let out=part+concatenated([cpu,gpu],axis:2)
                eval(out)
                chunks.append(out)
                stats.value += 3
            }
        }
        return concatenated(chunks,axis:1)
    }

    private func finishPacked(_ h:MLXArray,_ parts:Parts,_ post:RMSNorm,_ gate:QuantizedLinear,
                              _ up:QuantizedLinear,_ down:QuantizedLinear) -> MLXArray {
        let (gf,gw)=SplitWeights.weights(gate,5504)
        let (uf,uw)=SplitWeights.weights(up,5504)
        let downColumns=DayPlan.narrowLayer ? 2752 : (DayPlan.name=="attnfitc" || DayPlan.name=="attnclipb" ? 1408 : 1472)
        let (df,dw)=SplitWeights.weights(down,downColumns)
        let fullWeight=DayPlan.narrowLayer ? AttentionWork.dense(down) : nil
        var chunks=[parts.front]
        let count=Self.length-early
        for i in 0..<3 {
            autoreleasepool {
                let lo=i*count/3, hi=(i+1)*count/3
                let part=h[0...,(early+lo)..<(early+hi),0...] + parts.rest[0...,lo..<hi,0...]
                let x=post(part), a=x.asType(.float32)
                let rg=DayPlan.gpu(x,gw), ru=DayPlan.gpu(x,uw)
                eval([a,gf,uf])
                mark("setupTail")
                asyncEval([rg,ru])
                let lg=scratch.product(a,gf), lu=scratch.product(a,uf)
                let act=HiddenPack.call(lg,lu,rg,ru,wide:true,rows:!DayPlan.narrowLayer,
                                        top:DayPlan.narrowLayer ? 4608 : 0)
                mark("tailPair")
                let gpu:MLXArray,edge:MLXArray?
                if let fullWeight {
                    gpu=DayPlan.gpu(act[0][0...,4608...,0...],fullWeight)
                    edge=DayPlan.gpu(act[0][0...,..<4608,0...],dw)
                } else { gpu=DayPlan.gpu(act[0],dw);edge=nil }
                if let fullWeight { eval([act[1],df,fullWeight]) } else { eval(act[1],df) }
                mark("tailActivation")
                if let edge { asyncEval([gpu,edge]) } else { asyncEval(gpu) }
                let cpu=scratch.product(act[1],df)
                mark("tailDown")
                let projected=edge.map { Join.stitch(cpu,$0,gpu) }
                    ?? concatenated([cpu.asType(.bfloat16),gpu],axis:2)
                let out=part+projected
                eval(out)
                mark("tailWait")
                chunks.append(out)
                stats.value += 3
            }
        }
        return concatenated(chunks,axis:1)
    }
}
