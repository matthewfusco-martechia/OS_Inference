"""Compose and check a model-free standalone screen. No launch or grant API."""
import json
from hashlib import sha256
from pathlib import Path
import runpy


HERE=Path(__file__).resolve().parent
WORK="5557093376d117d27d6dcd2cf20a2878f206138f2a5b54e29c763e6b6fcb4e6c"
if sha256((HERE/"work.py").read_bytes()).hexdigest()!=WORK:
    raise ValueError("unreviewed operator contract")
W=runpy.run_path(str(HERE/"work.py"))
M=W["M"]
require,one,span=(M[k] for k in ("require","one","span"))
BASE="scripts/first_read/M5AttentionNextBench.swift"
ROUNDS=((0,1),(1,0),(1,0),(0,1),(1,0),(0,1),(0,1),(1,0))
NAMES=("resident","relay")
RAM=48<<30
CAP=12<<30
ROOT=W["ROOT"]
SHA=lambda data:sha256(data).hexdigest()
OPERATOR=SHA("".join([M["HEADER"],M["BRIDGE"],*(pin for _,pin in W["PRODUCTS"].values())]).encode())
DRIVER="fdac629061c892de6325036f93ba919b3522ae05865190b0d8152fa1a7adc2db"


def bench(root=ROOT):
    """Borrow the exact public generator, MLX oracle and synchronized interval."""
    text=M["unpack"]((root/BASE).read_bytes(),W["PINS"][BASE])
    pair_loop=span(text,"        for order in rounds {","                    beforeBytes.append")
    ref=span(text,'        let ref = try output("mlx")',"        var warmDiff")
    text=text[:text.index("        // Validate all dense elements before timing.")]
    text=one(text,"import Darwin","import Darwin\nimport CryptoKit")
    old=span(text,"    static let methods","        let m = min(")
    text=one(text,old,'''    static let methods = ["resident","relay"]
    static let scale = pow(Float(128), -0.5)
    static let rounds = @ORDERS@

    static func emit(_ event: [String:Any]) throws {
        var raw = try JSONSerialization.data(withJSONObject:event,options:[.sortedKeys])
        raw.append(10)
        FileHandle.standardOutput.write(raw)
    }

    static func checksum(_ arrays: [MLXArray]) throws -> String {
        var hash = CryptoKit.SHA256()
        try withExtendedLifetime(arrays) {
            for a in arrays {
                let view = a.asData(access:.noCopy)
                guard (a.dtype == .uint32 || a.dtype == .bfloat16),
                      view.data.count == a.size * (a.dtype == .uint32 ? 4 : 2)
                else { throw AttentionFailure("Unexpected checksum extent") }
                hash.update(data:view.data)
            }
        }
        return hash.finalize().map { String(format:"%02x",$0) }.joined()
    }

    static func measure(_ n: Int, _ start: Int, _ match: [String]?) throws -> [String] {
'''.replace("@ORDERS@",json.dumps(ROUNDS)))
    text=one(text,"        let seed = 27 + start + n",'''        let seed = 27 + start + n
        try emit(["event":"shape","n":n,"start":start,"m":m,"capacity":capacity,
                  "seed":seed,"phase":match == nil ? "audit" : "pairs"])
''')
    text=one(text,"            guard let y = M5AttentionNext.run(method,",'''            if method == "relay" {
                guard let y = M5Relay.run(n,q,state,k,v,start,scale,enabled:true)
                else { throw AttentionFailure("Unexpected relay fallback") }
                return y
            }
            guard method == "resident", let y = M5AttentionNext.run(method,''')
    data=text+'''
        guard Array(q.asData(access:.noCopy).strides.suffix(3)) == [128,5120,1],
              [k,v].allSatisfy({ Array($0.asData(access:.noCopy).strides.suffix(3)) == [128,1024,1] })
        else { throw AttentionFailure("Synthetic producer strides") }
        for a in state {
            let width = a.dim(3)
            guard Array(a.asData(access:.noCopy).strides.suffix(3)) == [capacity*width,width,1]
            else { throw AttentionFailure("Cache pitch") }
        }
        guard M5Relay.run(n,q,state,k,v,start,scale) == nil,
              M5Relay.run(8192,q,state,k,v,start,scale,enabled:true) == nil,
              M5Relay.run(16384,q,state,k,v,start,scale,enabled:true) == nil,
              M5Relay.run(n,q,state,k,v,start+1,scale,enabled:true) == nil,
              M5Relay.run(n,q,state,k,v,0,scale,enabled:true) == nil,
              M5Relay.run(n,q,state,k,v,capacity,scale,enabled:true) == nil,
              M5Relay.run(n,q,Array(state.dropLast()),k,v,start,scale,enabled:true) == nil,
              M5Relay.run(n,q,state,k,v,start,0,enabled:true) == nil,
              M5Relay.run(n,q,state,k,v,start,.nan,enabled:true) == nil,
              M5Relay.run(n,q.asType(.float32),state,k,v,start,scale,enabled:true) == nil,
              M5Relay.run(n,q,state,k.asType(.float32),v,start,scale,enabled:true) == nil,
              M5Relay.run(n,q,state,k,v.asType(.float32),start,scale,enabled:true) == nil
        else { throw AttentionFailure("Unsupported route") }
        let ih = try checksum(state+[q,k,v])
        try autoreleasepool {
            guard let d = M5AttentionNext.convert("resident", state, k, v, start)
            else { throw AttentionFailure("Unavailable converter") }
            let gold = [dense(0,k),dense(3,v)]
            eval(d)
            eval(gold)
            var diff = 0, bad = 0
            for i in 0..<2 {
                diff += try differences(d[i].transposed(0,2,1,3),gold[i])
                bad += d[i].size - isFinite(d[i]).asType(.int32).sum().item(Int.self)
            }
            try emit(["event":"dense","words":2048*end,"diff":diff,"bad":bad,"guards":12])
            guard diff == 0, bad == 0 else { throw AttentionFailure("Dense mismatch") }
        }
'''+ref+'''
        let fingerprints = [ih,try checksum([ref])]
        try emit(["event":"oracle","words":ref.size,"input_sha256":ih,
                  "ref_sha256":fingerprints[1],"peak":Memory.peakMemory])
        guard Memory.peakMemory < (12 << 30), match == nil || match == fingerprints
        else { throw AttentionFailure("Changed fixture or memory") }
        if n == 8192 {
            guard match == nil, M5Relay.run(n,q,state,k,v,start,scale,enabled:true) == nil
            else { throw AttentionFailure("Short changed") }
            let fallback = try check(output("mlx"))
            try emit(["event":"fallback","words":ref.size,"diff":fallback.diff,"bad":fallback.bad])
            guard fallback.diff == 0, fallback.bad == 0 else { throw AttentionFailure("Short mismatch") }
        } else {
            if match == nil {
                try autoreleasepool {
                    let witness = try RelayAudit.observe(q,state,k,v,start,scale,ref,differences)
                    try emit(witness)
                    guard Memory.peakMemory < (12 << 30) else { throw AttentionFailure("Trace memory") }
                }
            }
            for name in methods {
                let counts = try autoreleasepool { try check(output(name)) }
                try emit(["event":"warm","method":name,"words":ref.size,"diff":counts.diff,
                          "bad":counts.bad,"peak":Memory.peakMemory])
                guard counts.diff == 0, counts.bad == 0, Memory.peakMemory < (12 << 30)
                else { throw AttentionFailure("Warm mismatch") }
            }
        }
        if match != nil {
            var trial = 0
'''+pair_loop+'''
                    try emit(["event":"sample","index":trial,"method":method,
                              "words":ref.size,"ns":ns,"before":before,"peak":peak,
                              "diff":counts.diff,"bad":counts.bad])
                    guard ns > 0, counts.diff == 0, counts.bad == 0,
                          before > 0, peak >= before, peak < (12 << 30)
                    else { throw AttentionFailure("Measured mismatch or pressure") }
                    trial += 1
                }
            }
        }
        }
        MLX.Stream.gpu.synchronize()
        let after = [try checksum(state+[q,k,v]), try checksum([ref])]
        try emit(["event":"drained","input_sha256":after[0],"ref_sha256":after[1],
                  "peak":Memory.peakMemory])
        guard after == fingerprints, Memory.peakMemory < (12 << 30)
        else { throw AttentionFailure("Input mutation or memory") }
        return after
    }

    static func run() throws {
        let args = Array(CommandLine.arguments.dropFirst())
        let paired = args == ["--synthetic-audit-then-pairs"]
        let env = ProcessInfo.processInfo.environment
        guard paired || args == ["--synthetic-audit"],
              ["OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER","OS_RELAY_ATTENTION"].allSatisfy({ env[$0] == "1" }),
              M5Relay.supported, MLX.Device.defaultDevice().deviceType == .gpu,
              let device = M5AttentionNext.device, device == "Apple M5 Pro",
              ProcessInfo.processInfo.physicalMemory == UInt64(48) << 30
        else { throw AttentionFailure("Disabled or unsupported") }
        try emit(["event":"hello","operator":"@OP@","device":device,
                  "ram":ProcessInfo.processInfo.physicalMemory,"pairs":paired])
        var fixtures = [Int:[String]]()
        var shapes = 0
        for n in [8192,32704] {
            let width = n == 8192 ? 2048 : 2044
            for start in stride(from:width,to:n-1,by:width) {
                let ids = try autoreleasepool { try measure(n,start,nil) }
                shapes += 1
                if n == 32704 { fixtures[start] = ids }
                Memory.clearCache()
            }
        }
        guard shapes == 18, fixtures.count == 15 else { throw AttentionFailure("Coverage") }
        try emit(["event":"audit_end","shapes":shapes,"traces":fixtures.count])
        if paired {
            for start in stride(from:2044,to:32703,by:2044) {
                guard let ids = fixtures[start] else { throw AttentionFailure("Missing proof") }
                _ = try autoreleasepool { try measure(32704,start,ids) }
                Memory.clearCache()
            }
        }
        try emit(["event":"done","samples":paired ? 240 : 0])
    }

    static func main() {
        do { try run() } catch {
            FileHandle.standardError.write(Data("relay guard stopped\\n".utf8))
            exit(EXIT_FAILURE)
        }
    }
}
'''
    data=data.replace("@OP@",OPERATOR)
    require(data.count("{")==data.count("}") and data.count("RelayAudit.observe(")==1 and
            data.count("let ns = DispatchTime.now().uptimeNanoseconds - begin")==1,"driver")
    require(SHA(data.encode())==DRIVER,"driver digest")
    return data.encode()


def compose(header_bytes,bridge_bytes,root=ROOT):
    files=W["compose"](header_bytes,bridge_bytes,root)
    return {**files,"RelayBench.swift":bench(root)}


def reject(_):
    raise ValueError("non-integer JSON number")


def unique(pairs):
    d=dict(pairs)
    require(len(d)==len(pairs),"duplicate key")
    return d


def checksum(x):
    return (type(x) is str and len(x)==64 and set(x)<=set("0123456789abcdef")
            and len(set(x))>1)


def loads(raw,pin):
    require(type(raw) is bytes and 0<len(raw)<=1<<20 and SHA(raw)==pin,"stream digest")
    require(raw.endswith(b"\n") and b"\r" not in raw,"incomplete lines")
    rows=[]
    for line in raw[:-1].split(b"\n"):
        require(0<len(line)<2048,"line extent")
        row=json.loads(line.decode("ascii"),parse_float=reject,parse_constant=reject,
                       object_pairs_hook=unique)
        require(type(row) is dict,"object")
        rows.append(row)
    return rows


def totals(blocks,indices):
    def price(observations):
        t=sorted(observations[i] for i in indices)
        return t[len(t)//2-1]+t[len(t)//2]
    a,b=[sum(price(block[j]) for block in blocks) for j in range(2)]
    return dict(resident_x2_ns=a,relay_x2_ns=b,saved_pct=round(100*(a-b)/a,6),
                faster=b<a,minimum=10*b<=9*a)


def replay(raw,pin,*,paired=False):
    """Check an intact child stream. Any missing or malformed event raises.

    Never infer supervisor success, AC, admission, elapsed window, process
    pressure or absence of swap from this API.
    """
    require(type(paired) is bool,"mode")
    bench()  # Authenticate the public input and reproduce the driver first.
    rows=loads(raw,pin)
    cursor=0

    def take(kind,extra=(),**fixed):
        nonlocal cursor
        require(cursor<len(rows),"censored "+kind)
        row=rows[cursor]
        cursor+=1
        fixed["event"]=kind
        require(set(row)==set(fixed)|set(extra) and
                all(type(row[k]) is type(x) and row[k]==x for k,x in fixed.items()),"event "+str(cursor))
        for k in extra:
            x=row[k]
            if k.endswith("_sha256"):
                require(checksum(x),"checksum")
            else:
                require(type(x) is int and 0<x<(CAP if k!="ns" else 360*10**9),"cost")
        return row

    take("hello",operator=OPERATOR,device="Apple M5 Pro",ram=RAM,pairs=paired)
    seen={}
    traces=[]
    blocks=[]
    growth=[]
    audit_shapes=fallbacks=conversions=outputs=0

    def shape(n,s,m,timing):
        nonlocal audit_shapes,fallbacks,conversions,outputs
        words=m*40*128
        key=n,s
        take("shape",n=n,start=s,m=m,capacity=9728 if n==8192 else 33792,
             seed=27+s+n,phase="pairs" if timing else "audit")
        take("dense",words=2048*(s+m),diff=0,bad=0,guards=12)
        row=take("oracle",("input_sha256","ref_sha256","peak"),words=words)
        pair=row["input_sha256"],row["ref_sha256"]
        require(pair[0]!=pair[1],"checksum collision")
        if timing:
            require(seen.get(key)==pair,"fixture changed")
        else:
            require(not any(set(pair)&set(x) for x in seen.values()),"repeated fixture")
            seen[key]=pair
            conversions+=2048*(s+m)
            audit_shapes+=1
        if n==8192:
            require(not timing,"short sample")
            take("fallback",words=words,diff=0,bad=0)
            fallbacks+=1
        else:
            if not timing:
                require(cursor<len(rows),"missing trace")
                expected=W["trace_fields"](s,m)
                expected.pop("event")
                traces.append(take("trace",("peak",),**expected))
            for name in NAMES:
                take("warm",("peak",),method=name,words=words,bad=0,diff=0)
        if timing:
            times=[[],[]]
            peaks=[0,0]
            for j,order in enumerate(ROUNDS):
                for k,method in enumerate(order):
                    row=take("sample",("ns","peak","before"),method=NAMES[method],
                             index=2*j+k,words=words,bad=0,diff=0)
                    require(row["peak"]>=row["before"],"negative growth")
                    times[method].append(row["ns"])
                    peaks[method]=max(peaks[method],row["peak"]-row["before"])
                    outputs+=words
            if peaks[1]>peaks[0]:
                growth.append(s)
            blocks.append(times)
        take("drained",("peak",),input_sha256=pair[0],ref_sha256=pair[1])

    for n in (8192,32704):
        for s,m in W["shapes"](n):
            shape(n,s,m,False)
    trace=W["validate_traces"](traces)
    require((audit_shapes,fallbacks,len(traces),conversions,trace["sampled_words"],trace["tags"])==
            (18,3,15,602869760,417680640,2209280),"audit scope")
    take("audit_end",shapes=audit_shapes,traces=len(traces))
    totals_by_order=None
    ok=False
    if paired:
        for s,m in W["shapes"](32704):
            shape(32704,s,m,True)
        require(len(blocks)==15 and outputs==16*5120*(32703-2044),"sample count")
        totals_by_order={"all":totals(blocks,range(8))}
        for i,name in enumerate(NAMES):
            totals_by_order[name+"_first"]=totals(blocks,[j for j,v in enumerate(ROUNDS) if v[0]==i])
        ok=not growth and totals_by_order["all"]["minimum"] and all(
            t["faster"] for t in totals_by_order.values())
    take("done",samples=240 if paired else 0)
    require(len(rows)==cursor,"trailing events")
    return dict(schema=1,raw_sha256=pin,operator=OPERATOR,driver_sha256=DRIVER,
                audit_shapes=audit_shapes,short_fallbacks=fallbacks,trace=trace,
                audit_dense_words=conversions,checked_timed_words=outputs,
                operator_math_pass_only=ok,extra_growth_starts=growth,totals=totals_by_order,
                outer_guard_verified=False,dispatch=False,reader_authorized=False)
