"""Prepare the next 8K projection's weights on the current GPU submission.

In pbench, stage ff_speed.py, ff_memory.py, ff_views.py and ff_trim.py on
a fresh sourcedayp copy named sourcedaymmready. Then use

    python3 -I -B -S mm/mm_ready.py sourcedaymmready
    bash sourcedaymmready/build.sh daymmready

Use daymmready-attnrectc-1472 with OS_FF_SPEED=split, OS_FF_GATE=5376
and OS_FF_DOWN=2496. No new runtime switches. The direct checks in
hidden.log measure isolated operand preparation, excluding matrix products.
"""
from pathlib import Path
import re
import sys


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected daytrim source near " + old[:80])
    return text.replace(old, new, 1)


DOWN = '''
// The down suffix needs all BF16 columns. The 4608-row CPU rectangle uses
// only the first 2496 columns, rounded exactly as in SplitWeights.run.
enum MMReady {
    static let gateCut=5376, downCut=2496
    private static let kernel=MLXFast.metalKernel(
        name:"oscilla_mm_ready_down",inputNames:["codes","scales","biases","edge"],
        outputNames:["wide","whole"],source:"""
            const uint i=thread_position_in_grid.x;
            const uint chunk=codes[i];
            const bfloat16_t s=scales[i/8], b=biases[i/8];
            #pragma clang loop unroll(full)
            for(uint j=0;j<8;++j) {
                const uint8_t d=(chunk>>(4*j))&15;
                const bfloat16_t rounded=s*d+b;
                whole[i*8+j]=rounded;
                if(i<edge[0]) wide[i*8+j]=float(rounded);
            }
            """,ensureRowContiguous:true)

    static func down(_ p:QuantizedLinear) -> (MLXArray,MLXArray) {
        precondition(p.bits==4 && p.groupSize==64 && p.mode == .affine && p.bias==nil)
        return unpack(p.weight,p.scales,p.biases!)
    }
    static func unpack(_ w:MLXArray,_ s:MLXArray,_ b:MLXArray) -> (MLXArray,MLXArray) {
        let n=5120, k=17408
        precondition(w.shape==[n,k/8] && w.dtype == .uint32)
        precondition(s.shape==[n,k/64] && b.shape==s.shape && s.dtype == .bfloat16 && b.dtype==s.dtype)
        let edge=MLXArray([UInt32(downCut*k/8)])
        let values=kernel([w,s,b,edge],grid:(n*k/8,1,1),threadGroup:(256,1,1),
                          outputShapes:[[downCut,k],[n,k]],outputDTypes:[.float32,.bfloat16])
        return (values[0],values[1])
    }
}
'''


def reader(script):
    # Apply to the already staged PromptReader.swift in the disposable build.
    # Work objects are per layer. Each producer hands its arrays to precisely
    # one consumer, with the regular request cleanup covering cancellation.
    edits = [
        ("    var wideHidden: MLXArray?", """    var wideHidden: MLXArray?
    var readyGateUp: (gate:(MLXArray,MLXArray), up:(MLXArray,MLXArray))?
    var readyDown: (MLXArray,MLXArray)?
    var downLayer: QuantizedLinear?"""),
        ("        wideHidden = nil\n    }", """        wideHidden = nil
        readyGateUp = nil
        readyDown = nil
    }"""),
        ('                if parts[4] == "up_proj" { work.up = linear }',
         '''                if parts[4] == "up_proj" { work.up = linear }
                if parts[4] == "down_proj" { work.downLayer = linear }'''),
        ("            asyncEval([gpu, pending.key, pending.value])",
         '''            asyncEval([gpu, pending.key, pending.value])
        } else if role == "o_proj", DayPlan.name == "attnrectc",
                  let work, let later, m + later.dim(1) == 8191 {
            precondition(m == 5248 && cpu == 5120)
            work.submitOutputAndWeights(gpu)'''),
    ]
    anchor = "path.write_text(source)"
    extra = "".join(f"replace({old!r}, {new!r})\n" for old, new in edits)
    return change(script, anchor, extra + anchor)


def plan(text):
    text = change(text, "    func downRegion(_ gpuInput:MLXArray,_ w:MLXArray,_ m:Int,pool:DayScratch) -> MLXArray {",
                  '''    func submitOutputAndWeights(_ gpu:MLXArray) {
        guard let gate, let up, downLayer != nil else { preconditionFailure("Missing MLP weights") }
        precondition(readyGateUp == nil && readyDown == nil)
        precondition(!FFPlan.pair && FFPlan.gate == MMReady.gateCut && FFPlan.rectangle == MMReady.downCut)
        let g=SplitWeights.weights(gate,MMReady.gateCut)
        let u=SplitWeights.weights(up,MMReady.gateCut)
        readyGateUp=(g,u)
        asyncEval([gpu,g.0,g.1,u.0,u.1])
    }

    func downRegion(_ gpuInput:MLXArray,_ dense:MLXArray,_ m:Int,pool:DayScratch) -> MLXArray {
        let prepared=readyDown
        readyDown=nil
        if DayPlan.name == "attnrectc" && m==8191 { precondition(prepared != nil) }
        let w=prepared?.1 ?? dense''')
    text = change(text, "        let b=w[..<c].asType(.float32)",
                  "        let b=prepared?.0 ?? w[..<c].asType(.float32)")
    text = change(text, '''        let (b,gw) = DayPlan.packedInputs ? SplitWeights.weights(gate!,columns)
            : (g[..<columns].asType(.float32),g[columns...])
        let (c,uw) = DayPlan.packedInputs ? SplitWeights.weights(up,columns)
            : (u[..<columns].asType(.float32),u[columns...])''',
                  '''        let earlyWeights = DayPlan.name == "attnrectc" && x.dim(1)==8191
        let b:MLXArray, gw:MLXArray, c:MLXArray, uw:MLXArray
        if earlyWeights {
            guard let ready=readyGateUp else { preconditionFailure("Missing prepared gate/up") }
            readyGateUp=nil
            precondition(columns==MMReady.gateCut)
            (b,gw)=ready.gate
            (c,uw)=ready.up
        } else {
            (b,gw) = DayPlan.packedInputs ? SplitWeights.weights(gate!,columns)
                : (g[..<columns].asType(.float32),g[columns...])
            (c,uw) = DayPlan.packedInputs ? SplitWeights.weights(up,columns)
                : (u[..<columns].asType(.float32),u[columns...])
        }''')
    # Retain the same CPU input fences, GPU projections and two SGEMMs.
    return change(text, '''        eval([a,b,c])
        asyncEval([gr,ur])''',
                  '''        eval([a,b,c])
        if earlyWeights {
            guard let downLayer else { preconditionFailure("Missing down weight") }
            let next=MMReady.down(downLayer)
            readyDown=next
            asyncEval([gr,ur,next.0,next.1])
        } else { asyncEval([gr,ur]) }''')


CHECK = '''
private enum MMReadyCheck {
    static func all() {
        MLXRandom.seed(5317)
        for down in [false,true] {
            autoreleasepool { run(down) }
            Memory.clearCache()
        }
    }
    static func run(_ down:Bool) {
        let name=down ? "down" : "gate_up"
        let n=down ? 5120 : 17408, k=down ? 17408 : 5120
        let cut=down ? MMReady.downCut : MMReady.gateCut
        let codes=MLXRandom.normal([n,k/8]).view(dtype:.uint32)
        func factor() -> MLXArray {
            (MLXRandom.normal([n,k/64])*Float(0.00390625)).asType(.bfloat16)
        }
        let s=factor(), b=factor()
        eval([codes,s,b])
        func weights(_ ready:Bool) -> (MLXArray,MLXArray) {
            let cpu:MLXArray, gpu:MLXArray
            if ready {
                (cpu,gpu) = down ? MMReady.unpack(codes,s,b) : SplitWeights.run(codes,s,b,cut)
            } else {
                let full=dequantized(codes,scales:s,biases:b,groupSize:64,bits:4,dtype:.bfloat16)
                cpu=full[..<cut].asType(.float32)
                gpu=down ? full : full[cut...]
            }
            eval(cpu,gpu)
            return (cpu,gpu)
        }
        let (fp,bf)=autoreleasepool {
            let (a,x)=weights(false), (b,y)=weights(true)
            precondition(a.shape==[cut,k] && b.shape==a.shape && a.dtype == .float32 && b.dtype==a.dtype)
            precondition(x.shape==[down ? n : n-cut,k] && y.shape==x.shape && x.dtype == .bfloat16 && y.dtype==x.dtype)
            let fp=sum((a.view(dtype:.uint32) .!= b.view(dtype:.uint32)).asType(.int32)).item(Int.self)
            let bf=sum((x.view(dtype:.uint16) .!= y.view(dtype:.uint16)).asType(.int32)).item(Int.self)
            return (fp,bf)
        }
        guard fp==0 && bf==0 else {
            print("MMREADY mismatch",name,fp,bf)
            fflush(stdout)
            preconditionFailure("Ready weights changed bits")
        }
        func elapsed(_ ready:Bool) -> Double {
            autoreleasepool {
                let start=DispatchTime.now().uptimeNanoseconds
                let result=weights(ready)
                let ns=DispatchTime.now().uptimeNanoseconds-start
                withExtendedLifetime(result) {}
                return Double(ns)/1e6
            }
        }
        var old=[Double](), ready=[Double]()
        old.append(elapsed(false))
        ready.append(elapsed(true))
        ready.append(elapsed(true))
        old.append(elapsed(false))
        let row:[String:Any]=[
            "workload":name,"shape":[n,k],"cpu_columns":cut,"gpu_columns":down ? n : n-cut,
            "fp32_diff":fp,"bf16_diff":bf,"order":["old","ready","ready","old"],
            "old_ms":old,"ready_ms":ready
        ]
        let data=try! JSONSerialization.data(withJSONObject:row,options:[.sortedKeys])
        print("MMREADY " + String(decoding:data,as:UTF8.self))
        fflush(stdout)
    }
}
'''


def stage(src):
    if ("func lastPrediction()" not in src["stage.py"] or "enum FFMemory {" not in src["M4Plan.swift"]
            or any(mark in src["M4Plan.swift"] for mark in ("MMGPU.", "MMBank.", "enum MMTT {"))
            or "enum MMReady {" in src["SplitWeights.swift"]):
        raise ValueError("Expected an independent daytrim source copy")
    src["stage.py"] = reader(src["stage.py"])
    src["M4Plan.swift"] = plan(src["M4Plan.swift"])
    src["SplitWeights.swift"] += DOWN
    src["check_hidden.swift"] = change(src["check_hidden.swift"], "        MLXRandom.seed(1771)",
                                       "        MMReadyCheck.all()\n        MLXRandom.seed(1771)") + CHECK


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    files = ("stage.py", "M4Plan.swift", "SplitWeights.swift", "check_hidden.swift")
    if not re.fullmatch("sourcedaymmready[a-z0-9]*", root.name) or any(
            (root / f).is_symlink() or (root / f).stat().st_nlink != 1 for f in files):
        raise ValueError("Expected a disposable sourcedaymmready copy")
    src = {f: (root / f).read_text() for f in files}
    stage(src)
    for f in files:
        (root / f).write_text(src[f])
