"""Apply the isolated prompt experiments to a scratch copy of 3369cc7 on the M4."""
import sys
from pathlib import Path

path = Path(sys.argv[1]) / "Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift"
source = path.read_text()

def replace(old,new):
    global source
    if source.count(old)!=1:
        raise ValueError("Source revision mismatch at "+old[:80])
    source = source.replace(old,new,1)

replace("    let layers: [AttentionWork]", """    let scratch = DayScratch()
    var dayLeaves = [String:Module]()
    let layers: [AttentionWork]""")
replace("private final class ChunkKVCache:", "final class ChunkKVCache:")
replace("    private let packed: QuantizedKVCache", "    let packed: QuantizedKVCache")
replace("    func clear() { pending = nil; rows = nil }", """    var residual: MLXArray?
    var post: RMSNorm?
    var gate: QuantizedLinear?
    var up: QuantizedLinear?
    var segments: (first: MLXArray, middle: MLXArray, last: MLXArray)?
    var firstGate: MLXArray?
    var firstUp: MLXArray?
    var pairedUp: MLXArray?
    var combinedHidden: MLXArray?
    var wideHidden: MLXArray?
    func clear() {
        pending = nil; rows = nil; segments = nil; residual = nil
        firstGate = nil; firstUp = nil; pairedUp = nil; combinedHidden = nil
        wideHidden = nil
    }""")
replace("        let dense = dequantized(weight", """        if role == "up_proj", let split, let work, let joined = work.pairedUp {
            work.pairedUp = nil
            precondition(joined.dim(1) == x.dim(1))
            split.value += 1
            return joined
        }
        let dense = dequantized(weight""")
replace('        if role == "o_proj", let split, let work, let pair = work.rows {', '''        if role == "o_proj", let split, let work {
            defer { work.residual = nil }
            if let out = work.earlyProjection(dense, pool:split.scratch) {
                precondition(out.dim(1) == x.dim(1))
                split.value += 1
                split.overlaps += 1
                return out
            }
        }
        if role == "o_proj", let split, let work, let pair = work.rows {''')
replace("        if let split, let routed = projectColumns(x, dense) {",'''        if let split, let work, role == "down_proj", x.dim(1) >= 6144, DayPlan.rowDown || DayPlan.fused {
            let hidden = work.combinedHidden ?? x
            precondition(!DayPlan.fused || work.combinedHidden != nil)
            if DayPlan.region != nil {
                work.combinedHidden = nil
                split.value += 1
                return work.downRegion(hidden,dense,x.dim(1),pool:split.scratch)
            }
            precondition(hidden.shape == x.shape)
            work.combinedHidden = nil
            split.value += 1
            if DayPlan.rowDown { return work.downRows(hidden, dense, pool:split.scratch) }
            guard let result = projectColumns(hidden,dense) else { preconditionFailure("Missing down projection") }
            return result
        }
        if let split, let work, role == "gate_proj" || role == "up_proj", x.dim(1) >= 6144 {
            let head = role == "gate_proj" ? work.firstGate : work.firstUp
            defer { if role == "gate_proj" { work.firstGate = nil } else { work.firstUp = nil } }
            let rest = head.map { x[0..., $0.dim(1)..., 0...] } ?? x
            let projected: MLXArray?
            if DayPlan.joint && role == "gate_proj" {
                projected = work.paired(rest,dense,pool:split.scratch)
            } else {
                projected = projectColumns(rest,dense)
            }
            guard let projected else { preconditionFailure("Missing split for scheduled rows") }
            split.value += 1
            return head.map { concatenated([$0,projected],axis:1) } ?? projected
        }
        if let split, let routed = projectColumns(x, dense) {''')
replace("        let cpu = osc_projection_columns(m, n, k)", '''        let cpu = DayPlan.schedule(m:m,n:n,k:k,suggested:osc_projection_columns(m,n,k))''')
replace("            work.pending = (x, key(x), value(x))",'''            if DayPlan.name == "attnkv" {
                work.pending = (x,DayPlan.gpu(x,AttentionWork.dense(key)),DayPlan.gpu(x,AttentionWork.dense(value)))
            } else {
                work.pending = (x, key(x), value(x))
            }''')
replace("""        let b = dense[..<cpu].asType(.float32)
        let gpu = later.map { matmul($0, dense.T) } ?? matmul(x, dense[cpu...].T)""",
        """        let b: MLXArray, gpu: MLXArray
        if DayPlan.packedInputs && later == nil {
            let (left,right) = SplitWeights.weights(self,cpu)
            b=left
            gpu=DayPlan.gpu(x,right)
        } else {
            b=dense[..<cpu].asType(.float32)
            gpu=later.map { DayPlan.gpu($0,dense) } ?? DayPlan.gpu(x,dense[cpu...])
        }""")
replace("        let a = x.asType(.float32)",'''        let a: MLXArray
        if role == "down_proj", let wide = work?.wideHidden {
            precondition(wide.dtype == .float32 && wide.shape == x.shape)
            a = wide
            work?.wideHidden = nil
        } else {
            a = x.asType(.float32)
        }''')
replace("        eval(a, b)", """        let start = DayTrace.now()
        eval(a, b)
        let ready = DayTrace.now()""")
replace("        let bytes = m * cpu * MemoryLayout<Float>.stride",'''        if DayPlan.reuse, let split {
            let left = split.scratch.product(a,b)
            if DayPlan.name == "synchronized" || DayPlan.name == "tilesync" { eval(gpu) }
            DayTrace.note(role,m,start,ready,DayTrace.now(),gpu)
            return Join.output(left,gpu,byRow:later != nil)
        }
        let bytes = m * cpu * MemoryLayout<Float>.stride''')
replace("        let changes = model.leafModules().flattened().compactMap",'''        let leaves = model.leafModules().flattened()
        if LayerSchedule.enabled, let split {
            for (name, layer) in leaves { split.dayLeaves[name] = layer }
        }
        var changes = leaves.compactMap''')
replace('parts[3] == "self_attn", let index', '(parts[3] == "self_attn" || parts[3] == "mlp"), let index')
replace('                if parts[4] == "k_proj"', '''                if parts[4] == "gate_proj" { work.gate = linear }
                if parts[4] == "up_proj" { work.up = linear }
                if parts[4] == "k_proj"''')
replace("        try model.update(modules:",'''        if DayPlan.pipeline, let split {
            for (name, leaf) in leaves {
                let parts = name.split(separator: ".")
                guard parts.count == 4, let i = Int(parts[2]), split.layers.indices.contains(i),
                      let norm = leaf as? RMSNorm else { continue }
                let work = split.layers[i]
                if parts[3] == "input_layernorm" { changes.append((name, try DayTap(norm,work))) }
                if parts[3] == "post_attention_layernorm" { work.post = norm }
            }
            guard changes.count == 280 + split.layers.count,
                split.layers.allSatisfy({ $0.post != nil && $0.gate != nil && $0.up != nil })
                else { throw EngineError("Missing grouped Qwen3 layers") }
        }
        try model.update(modules:''')
replace("        let cut = offset == 0 ? 2 * width + 1152 : 3 * width",'''        let plan = work == nil || width != 2044 || length < 8100 ? nil : DayPlan.leading(offset / (4 * width))
        let cut = plan?.0 ?? DayPlan.attentionCut(offset,width)
        var middle = [MLXArray]()''')
replace("        var early = [MLXArray](), late = [MLXArray]()",'''        let base = offset
        var prior: (MLXArray,MLXArray)?
        let mergeRows=DayPlan.merged && work != nil && length>=8100 && plan == nil
        if DayPlan.name == "attnhistory" || mergeRows {
            let (k,v)=packed.updateQuantized(keys:keys,values:values)
            offset=packed.offset
            precondition(offset==base+length)
            func unpack(_ p:(MLXArray,MLXArray,MLXArray?))->MLXArray {
                dequantized(p.0,scales:p.1,biases:p.2,groupSize:64,bits:4,dtype:.bfloat16)
            }
            prior=(unpack(k),unpack(v))
        }
        if mergeRows, let prior {
            guard case .causal = mask, let work else {
                preconditionFailure("Expected grouped causal prompt")
            }
            let a=AttentionTiles.merge(queries,prior.0,prior.1,keys,values,scale,width,0..<cut)
            let b=AttentionTiles.merge(queries,prior.0,prior.1,keys,values,scale,width,cut..<length)
            work.rows=(a.reshaped(1,-1,5120),b.reshaped(1,-1,5120))
            return concatenated([a,b],axis:1).transposed(0,2,1,3)
        }
        var early = [MLXArray](), late = [MLXArray]()''')
replace("""            let (k, v) = update(keys: keys[0..., 0..., lo..<hi, 0...],
                                values: values[0..., 0..., lo..<hi, 0...])""",'''            let key=keys[0...,0...,lo..<hi,0...], value=values[0...,0...,lo..<hi,0...]
            let k:MLXArray, v:MLXArray
            if let prior {
                let count=base+lo
                k=count==0 ? key : concatenated([prior.0[0...,0...,..<count,0...],key],axis:2)
                v=count==0 ? value : concatenated([prior.1[0...,0...,..<count,0...],value],axis:2)
            } else {
                (k,v)=update(keys:key,values:value)
            }''')
replace("            if hi > cut { late.append(attend(max(lo, cut)..<hi)) }",'''            if let plan, hi > cut && lo < plan.1 {
                middle.append(attend(max(lo,cut)..<min(hi,plan.1)))
            }
            let last = plan?.1 ?? cut
            if hi > last { late.append(attend(max(lo,last)..<hi)) }''')
replace("                let end = k.dim(2) - (hi - range.upperBound)",'''                let end = k.dim(2) - (hi - range.upperBound)
                if let geometry = DayPlan.attention {
                    guard case .causal = mask, range.count >= 16 else {
                        preconditionFailure("Causal attention requires a full query stripe")
                    }
                    return AttentionTiles.run(queries[0...,0...,range,0...],
                        k[0...,0...,..<end,0...],v[0...,0...,..<end,0...],scale,geometry)
                }''')
replace("        if !late.isEmpty { work?.rows = (heads(early), heads(late)) }",'''        if plan != nil {
            precondition(!middle.isEmpty && !late.isEmpty)
            work?.segments = (heads(early),heads(middle),heads(late))
            return concatenated(early + middle + late, axis: 2)
        }
        if !late.isEmpty { work?.rows = (heads(early), heads(late)) }''')
replace("            for (index, layer) in grouped.enumerated() {",'''            let originalLimit = Memory.cacheLimit
            if DayPlan.limit > 0 { Memory.cacheLimit = DayPlan.limit * 1024 * 1024 }
            defer {
                splitCount.scratch.empty()
                if DayPlan.limit > 0 { Memory.cacheLimit = originalLimit }
            }
            for (index, layer) in grouped.enumerated() {''')
replace("                for start in stride(from: 0, to: total, by: 4 * width) {",'''                if LayerSchedule.enabled {
                    guard total == LayerSchedule.length, width == LayerSchedule.width,
                          prompt.count == total+1, input.text.tokens.size == total+1 else {
                        throw EngineError("Layer schedule requires one fresh 32,704-token prompt")
                    }
                    let schedule = LayerSchedule(splitCount.dayLeaves,config:c,stats:splitCount)
                    try schedule.run(input.text.tokens[.newAxis,0..<total],cache:grouped)
                    eval(promptCache)
                    Memory.clearCache()
                    return
                }
                for start in stride(from: 0, to: total, by: 4 * width) {''')
path.write_text(source)
