"""Stage two overlapped O products in an isolated 8K attnrectc build.

From pbench with untouched first_read build sources in sourcedaypanel

    python3 -I -B -S ff_speed.py sourcedaypanel
    python3 -I -B -S ff_memory.py sourcedaypanel
    python3 -I -B -S ff_panels.py sourcedaypanel
    bash sourcedaypanel/build.sh daypanel

No extra environment variables are needed. At 8192 prepared tokens expect
78 overlaps and 234 physical splits, or 195 splits with OS_FF_SPEED=pair.
The normal and diagnostic builds consume the same staged sources.
"""
from pathlib import Path
import re
import sys


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected first_read revision near " + old[:80])
    return text.replace(old, new, 1)


PROJECT = '''
// The original 2048-token cache updates still own the causal boundaries.
// These cuts only determine which completed attention rows enter each
// full-width output projection. The shortest query fragment is 256 rows.
enum FFPanels {
    static let firstEnd=3072, middleEnd=6400, end=8191

    static func project(_ first:MLXArray,_ middle:MLXArray,_ last:MLXArray,
                        _ w:MLXArray,_ pool:DayScratch) -> MLXArray {
        precondition(first.shape==[1,firstEnd,5120] && middle.shape==[1,middleEnd-firstEnd,5120])
        precondition(last.shape==[1,end-middleEnd,5120] && w.shape==[5120,5120])
        precondition([first,middle,last,w].allSatisfy { $0.dtype == .bfloat16 })
        let a=first.asType(.float32), b=w.asType(.float32)
        let next=middle.asType(.float32)
        let tail=Tiles.projection(last,w)
        eval(a,b)

        // Complete the next CPU operand before submitting the final GPU
        // work, so reading its contiguous view cannot serialize that work.
        asyncEval(next)
        let front=pool.product(a,b).asType(.bfloat16)
        eval(next)
        // Narrow the first product during the second SGEMM. Only the
        // middle product still needs narrowing at the feed-forward join.
        asyncEval([front,tail])
        let center=pool.product(next,b).asType(.bfloat16)
        return concatenated([front,center,tail],axis:1)
    }
}
'''


CHECK = '''
// Compare the previous 5248-row CPU prefix plus GPU suffix with the
// new two-product schedule, including the 1152 rows that change device.
private func checkPanelProjection() {
    let m=8191, k=5120, old=5248
    let x=MLXRandom.normal([1,m,k]).asType(.bfloat16)
    let codes=MLXRandom.normal([k,k/8]).view(dtype:.uint32)
    let scales=(MLXRandom.normal([k,k/64]) * Float(0.00390625)).asType(.bfloat16)
    let biases=(MLXRandom.normal([k,k/64]) * Float(0.00390625)).asType(.bfloat16)
    let w=dequantized(codes,scales:scales,biases:biases,groupSize:64,bits:4,dtype:.bfloat16)
    let pool=DayScratch()
    let a=x[0...,..<old,0...].asType(.float32), b=w.asType(.float32)
    let gpu=Tiles.projection(x[0...,old...,0...],w)
    eval(a,b)
    asyncEval(gpu)
    let cpu=pool.product(a,b).asType(.bfloat16)
    let baseline=concatenated([cpu,gpu],axis:1)
    eval(baseline)
    let i=FFPanels.firstEnd, j=FFPanels.middleEnd
    let candidate=FFPanels.project(x[0...,..<i,0...],x[0...,i..<j,0...],x[0...,j...,0...],w,pool)
    FFCheck.same(candidate,baseline,"three-panel O BF16")
}
'''


def stage(src):
    plan = src["M4Plan.swift"]
    if "enum FFPlan {" not in plan or "enum FFMemory {" not in plan or "enum FFPanels {" in plan:
        raise ValueError("Stage ff_speed.py and ff_memory.py first on a fresh copy")
    script = src["stage.py"]
    script = change(script,
        "        let plan = work == nil || width != 2044 || length < 8100 ? nil : DayPlan.leading(offset / (4 * width))",
        '''        let plan:(Int,Int)?
        if DayPlan.name == "attnrectc", work != nil, offset == 0, width == 2048, length == FFPanels.end {
            plan=(FFPanels.firstEnd,FFPanels.middleEnd)
        } else {
            plan = work == nil || width != 2044 || length < 8100 ? nil : DayPlan.leading(offset / (4 * width))
        }''')
    script = change(script, '''            if let out = work.earlyProjection(dense, pool:split.scratch) {''',
        '''            if DayPlan.name == "attnrectc", let p=work.segments {
                precondition(x.shape==[1,FFPanels.end,5120])
                work.segments=nil
                let out=FFPanels.project(p.first,p.middle,p.last,dense,split.scratch)
                split.value += 2
                split.overlaps += 2
                return out
            }
            if let out = work.earlyProjection(dense, pool:split.scratch) {''')
    check = change(src["check_hidden.swift"], "        MLXRandom.seed(371)",
        '''        MLXRandom.seed(9083)
        autoreleasepool { checkPanelProjection() }
        Memory.clearCache()
        MLXRandom.seed(371)''')
    src["M4Plan.swift"] = plan + PROJECT
    src["check_hidden.swift"] = check + PROJECT + CHECK
    src["stage.py"] = script


def main(root):
    if not re.fullmatch(r"sourcedaypanel[a-z0-9]*", root.name):
        raise ValueError("Expected a disposable sourcedaypanel build directory")
    files = ("M4Plan.swift", "stage.py", "check_hidden.swift")
    if any((root / file).is_symlink() or (root / file).stat().st_nlink != 1 for file in files):
        raise ValueError("Expected independent scratch copies")
    src = {file: (root / file).read_text() for file in files}
    stage(src)
    for file, text in src.items():
        (root / file).write_text(text)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
