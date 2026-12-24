"""Issue the 8K GPU products before waiting for their CPU siblings.

From pbench, use independent copies of the already staged daytrim sources.

    cp -cR sourcedaytrim sourcedaysyncs
    python3 -I -B -S sync/sync_short.py sourcedaysyncs
    OS_FF_GATE=5376 bash sourcedaysyncs/build.sh daysyncs

For the control with the same early, single-pass joins and original operand
fences, use a fresh sourcedaysyncsb copy and pass --joins-only to this script.
Run either build with attnrectc-1472, OS_FF_SPEED=split, OS_FF_GATE=5376
and OS_FF_DOWN=2496. No additional settings are read by the model.
"""
import argparse
from pathlib import Path
import re


def change(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Unexpected daytrim source near " + old[:80])
    return source.replace(old, new, 1)


HELPERS = '''
enum ShortSync {
    static let queueFirst = @QUEUE@

    // Submit complete operand views on the normal MLX stream. A request for
    // the first pair can now finish before the up operand and GPU products.
    // Keep an explicit readiness check before every native read.
    static func prepare(_ active:Bool, _ a:MLXArray, _ b:MLXArray, _ up:MLXArray?=nil) {
        if active && queueFirst {
            asyncEval([a,b])
            if let up { asyncEval(up) }
        } else if let up {
            eval([a,b,up])
        } else {
            eval(a,b)
        }
    }
    static func ready(_ active:Bool, _ a:MLXArray, _ b:MLXArray) {
        if active && queueFirst { eval(a,b) }
    }
    static func readyUp(_ active:Bool, _ up:MLXArray) {
        if active && queueFirst { eval(up) }
    }
    static func joined(_ value:MLXArray) -> MLXArray {
        asyncEval(value)
        return value
    }
}
'''


def reader(script):
    # Apply after the daytrim substitutions in the disposable PromptReader.
    # Preserve the exact Q+K+V or late-O submission between prepare and ready.
    edits = [
        ('''        let start = DayTrace.now()
        eval(a, b)
        let ready = DayTrace.now()''',
         '''        let short = (role == "q_proj" || role == "o_proj") &&
            DayPlan.syncShort(m + (later?.dim(1) ?? 0))
        let start = DayTrace.now()
        ShortSync.prepare(short,a,b)
        let ready = DayTrace.now()'''),
        ("            let left = split.scratch.product(a,b)",
         """            ShortSync.ready(short,a,b)
            let left = split.scratch.product(a,b)"""),
        ("            return Join.output(left,gpu,byRow:later != nil)",
         """            let result=Join.output(left,gpu,byRow:later != nil,direct:short)
            return short ? ShortSync.joined(result) : result"""),
    ]
    anchor = "path.write_text(source)"
    return change(script, anchor, "".join(f"replace({a!r}, {b!r})\n" for a, b in edits) + anchor)


def plan(source):
    source = change(source, "enum DayPlan {", '''enum DayPlan {
    static func syncShort(_ length:Int) -> Bool {
        name=="attnrectc" && length==8191 && !FFPlan.pair
    }''')
    source = change(source, "byRow: Bool) -> MLXArray {\n        guard DayPlan.cast else",
                    "byRow: Bool, direct: Bool=false) -> MLXArray {\n        guard direct || DayPlan.cast else")
    source = change(source, '''        eval([a,b,c])
        asyncEval([gr,ur])
        let gl32 = pool.product(a,b)
        let ul32 = pool.product(a,c)''',
                    '''        let short=DayPlan.syncShort(x.dim(1))
        ShortSync.prepare(short,a,b,c)
        asyncEval([gr,ur])
        ShortSync.ready(short,a,b)
        let gl32 = pool.product(a,b)
        ShortSync.readyUp(short,c)
        let ul32 = pool.product(a,c)''')
    source = change(source, "                hidden = buffers[0]",
                    """                if short { asyncEval(buffers) }
                hidden = buffers[0]""")
    return change(source, '''        eval(a,b)
        if let edge { asyncEval([suffix,edge]) } else { asyncEval(suffix) }
        let product=pool.product(a,b)''',
                  '''        let short=DayPlan.syncShort(m)
        ShortSync.prepare(short,a,b)
        if let edge { asyncEval([suffix,edge]) } else { asyncEval(suffix) }
        ShortSync.ready(short,a,b)
        let product=pool.product(a,b)
        if short {
            guard let edge else { preconditionFailure("Missing 8K down rectangle") }
            return ShortSync.joined(Join.stitch(product,edge,suffix))
        }''')


CHECK = '''
private enum ShortSyncCheck {
    static func diff(_ a:MLXArray,_ b:MLXArray) -> Int {
        precondition(a.shape==b.shape && a.dtype==b.dtype)
        func bits(_ x:MLXArray) -> MLXArray {
            x.dtype == .float32 ? x.view(dtype:.uint32) : x.view(dtype:.uint16)
        }
        return sum((bits(a) .!= bits(b)).asType(.int32)).item(Int.self)
    }
    static func record(_ label:String,_ f:Int,_ b:Int,_ values:[String:Any]) {
        var row=values
        row["workload"]=label
        row["queue_first"]=ShortSync.queueFirst
        row["fp32_diff"]=f
        row["bf16_diff"]=b
        let data=try! JSONSerialization.data(withJSONObject:row,options:[.sortedKeys])
        print("SYNCSHORT " + String(decoding:data,as:UTF8.self))
        fflush(stdout)
        precondition(f==0 && b==0)
    }

    // Repeat the real split products with fresh, lazy widening operations.
    // The FFCheck references passed here were computed with all inputs ready.
    static func pair(_ x:MLXArray,_ gf:MLXArray,_ uf:MLXArray,_ gw:MLXArray,_ uw:MLXArray,
                     _ lg:MLXArray,_ lu:MLXArray,_ rg:MLXArray,_ ru:MLXArray) {
        let pool=DayScratch()
        let a=x.asType(.float32)
        let b=gf.asType(.bfloat16).asType(.float32)
        let c=uf.asType(.bfloat16).asType(.float32)
        let g=Tiles.projection(x,gw), u=Tiles.projection(x,uw)
        func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
        let start=now()
        ShortSync.prepare(true,a,b,c)
        asyncEval([g,u])
        ShortSync.ready(true,a,b)
        let first=now()
        let leftGate=pool.product(a,b)
        let gate=now()
        ShortSync.readyUp(true,c)
        let up=now()
        let leftUp=pool.product(a,c)
        let cpu=now()
        eval(g,u)
        let end=now()
        let f=diff(leftGate,lg)+diff(leftUp,lu)
        let bf=diff(g,rg)+diff(u,ru)
        record("gate_up",f,bf,["rows":x.dim(1),"cpu_columns":gf.dim(0),
            "first_ready_ns":first-start,"gate_ns":gate-first,"up_wait_ns":up-gate,
            "up_ns":cpu-up,"gpu_tail_ns":end-cpu,"elapsed_ns":end-start])
    }

    static func joins() {
        MLXRandom.seed(6001)
        let c=Int(ProcessInfo.processInfo.environment["OS_FF_DOWN"] ?? "2496")!
        for (name,m,n) in [("q",8191,2304),("o",5248,5120),("down",4608,c)] {
            autoreleasepool {
                let cpu=MLXRandom.normal([1,m,n])
                let right=MLXRandom.normal(name=="o" ? [1,8191-m,5120] : [1,m,5120-n]).asType(.bfloat16)
                let ref:MLXArray, joined:MLXArray
                if name=="down" {
                    let tail=MLXRandom.normal([1,8191-m,5120]).asType(.bfloat16)
                    let head=concatenated([cpu.asType(.bfloat16),right],axis:2)
                    ref=concatenated([head,tail],axis:1)
                    joined=ShortSync.joined(Join.stitch(cpu,right,tail))
                } else {
                    ref=concatenated([cpu.asType(.bfloat16),right],axis:name=="o" ? 1 : 2)
                    joined=ShortSync.joined(Join.output(cpu,right,byRow:name=="o",direct:true))
                }
                record(name,0,diff(ref,joined),["cpu_shape":cpu.shape,"output_shape":joined.shape])
            }
            Memory.clearCache()
        }
    }
}
'''


def stage(src, joins_only=False):
    source = src["M4Plan.swift"]
    if ("func lastPrediction()" not in src["stage.py"] or "enum FFMemory {" not in source
            or any(mark in source for mark in ("MMGPU.", "MMBank.", "MMReady.", "enum MMTT {", "ShortSync."))):
        raise ValueError("Expected a fresh isolated daytrim source copy")
    helpers = HELPERS.replace("@QUEUE@", "false" if joins_only else "true")
    source = plan(source)
    src["M4Plan.swift"] = source + helpers
    src["stage.py"] = reader(src["stage.py"])
    # Compile the same joins and scheduling helpers in the standalone checker.
    joins = source[source.index("enum Join {"):source.index("// Keep timing diagnostics")]
    check = change(src["check_hidden.swift"], "    static let reuse=false, reduceStorage=true, narrowLayer=false",
                   "    static let reuse=false, reduceStorage=true, narrowLayer=false, cast=false")
    check = change(check, "        MLXRandom.seed(1771)",
                   "        ShortSyncCheck.joins()\n        MLXRandom.seed(1771)")
    point = '        same(right[0...,0...,tail...],ru,"up BF16")'
    check = change(check, point, point + '''
        if m==8191 { ShortSyncCheck.pair(x,gf,uf,gw,uw,lg,lu,rg,ru) }''')
    src["check_hidden.swift"] = check + helpers + joins + CHECK


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--joins-only", action="store_true", help="keep the original operand fences")
    args = parser.parse_args()
    root = args.directory.resolve()
    files = ("M4Plan.swift", "stage.py", "check_hidden.swift")
    if not re.fullmatch("sourcedaysyncs[a-z0-9]*", root.name) or any(
            (root / f).is_symlink() or (root / f).stat().st_nlink != 1 for f in files):
        parser.error("Expected a disposable sourcedaysyncs copy")
    src = {f: (root / f).read_text() for f in files}
    stage(src, joins_only=args.joins_only)
    for f in files:
        (root / f).write_text(src[f])
