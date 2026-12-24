"""Stage direct attention panels and single-pass residuals over daymmttb.

Start from an independent sourcedayp copy staged through ff_speed, ff_memory,
ff_views, ff_trim and mm_tt --pair. Run from the isolated pbench directory.

    python3 -I -B -S arch/arch_long.py sourcedayarchl
    bash sourcedayarchl/build.sh dayarchl

Keep the existing attnclip-768 paired run settings including OS_FF_RESIDUAL=1.
The standalone check emits ARCHLONG records for every new data path.
"""
import argparse
from pathlib import Path
import re


def once(text, anchor):
    if text.count(anchor) != 1:
        raise ValueError("Unexpected daymmttb source near " + anchor[:72])
    return text.index(anchor)


def change(text, old, new):
    once(text, old)
    return text.replace(old, new, 1)


KERNELS = '''
// Preserve each causal attention result in [1,40,rows,128] until its
// consumer. Every CPU panel and the final GPU suffix are assembled once.
// At the attnclip boundaries an input panel intersects at most six pieces.
enum ArchLong {
    private static let gather=MLXFast.metalKernel(
        name:"oscilla_arch_heads",inputNames:["p0","p1","p2","p3","p4","p5","layout"],
        outputNames:["tokens"],source:"""
            const uint row=thread_position_in_grid.y, c=4*thread_position_in_grid.x;
            // A whole threadgroup reads one piece and one row. Each entry
            // gives exclusive output end, initial source row and head pitch.
            const uint i=row<layout[0] ? 0 : row<layout[3] ? 1 :
                         row<layout[6] ? 2 : row<layout[9] ? 3 : row<layout[12] ? 4 : 5;
            const device bfloat16_t* data=i==0 ? p0 : i==1 ? p1 : i==2 ? p2 :
                                          i==3 ? p3 : i==4 ? p4 : p5;
            const uint start=i==0 ? 0 : layout[3*i-3];
            const uint r=row-start+layout[3*i+1], pitch=layout[3*i+2];
            const uint index=((c/128)*pitch+r)*128+(c%128);
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++) {
                tokens[row*5120+c+j]=data[index+j];
            }
            """,ensureRowContiguous:true)

    static func panel(_ pieces:[MLXArray],_ wanted:Range<Int>,_ wide:Bool) -> MLXArray {
        precondition(!wanted.isEmpty && wanted.lowerBound>=0 && wanted.count<=9216)
        var inputs=[MLXArray](), layout=[UInt32]()
        var pos=0, covered=0
        for piece in pieces {
            let m=piece.dim(2)
            precondition(piece.dtype == .bfloat16 && piece.shape==[1,40,m,128])
            let lo=max(wanted.lowerBound,pos), hi=min(wanted.upperBound,pos+m)
            if lo<hi {
                inputs.append(piece)
                covered += hi-lo
                layout += [UInt32(covered),UInt32(lo-pos),UInt32(m)]
            }
            pos += m
        }
        precondition(covered==wanted.count && (1...6).contains(inputs.count))
        while inputs.count<6 {
            inputs.append(inputs[0])
            layout += [UInt32(covered),0,0]
        }
        inputs.append(MLXArray(layout))
        return gather(inputs,template:[("WIDE",wide ? 1 : 0)],
                      grid:(1280,covered,1),threadGroup:(256,1,1),
                      outputShapes:[[1,covered,5120]],outputDTypes:[wide ? .float32 : .bfloat16])[0]
    }

    // Q and down divide a row by columns. The middle O products divide
    // rows among three CPU panels and one GPU suffix. Round each CPU product
    // before the BF16 residual addition, including the two early products.
    private static let combine=MLXFast.metalKernel(
        name:"oscilla_arch_join",inputNames:["left0","left1","left2","suffix","residual"],
        outputNames:["result"],source:"""
            const uint row=thread_position_in_grid.y, c=4*thread_position_in_grid.x;
            const uint pitch=left0_shape[2], rows=left0_shape[1];
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++) {
                const uint col=c+j, dst=row*5120+col;
                bfloat16_t narrow;
                if constexpr (FORM==2) {
                    if(row<rows) narrow=bfloat16_t(left0[dst]);
                    else if(row<2*rows) narrow=bfloat16_t(left1[dst-rows*5120]);
                    else if(row<3*rows) narrow=bfloat16_t(left2[dst-2*rows*5120]);
                    else narrow=suffix[dst-3*rows*5120];
                } else if constexpr (FORM==3) {
                    narrow=bfloat16_t(left0[dst]);
                } else {
                    if(col<pitch) narrow=bfloat16_t(left0[row*pitch+col]);
                    else narrow=suffix[row*(5120-pitch)+col-pitch];
                }
                if constexpr (FORM==0) result[dst]=narrow;
                else result[dst]=residual[dst]+narrow;
            }
            """,ensureRowContiguous:true)

    private static func joined(_ form:Int,_ cpu:[MLXArray],_ gpu:MLXArray,
                               _ skip:MLXArray?,_ m:Int) -> MLXArray {
        precondition(m>0 && m<=32703 && cpu.count==3 && gpu.dtype == .bfloat16)
        precondition(cpu.allSatisfy { $0.shape==cpu[0].shape && $0.dtype == .float32 })
        if let skip { precondition(skip.shape==[1,m,5120] && skip.dtype == .bfloat16) }
        return combine(cpu+[gpu,skip ?? gpu],template:[("FORM",form)],
                       grid:(1280,m,1),threadGroup:(256,1,1),
                       outputShapes:[[1,m,5120]],outputDTypes:[.bfloat16])[0]
    }
    static func columns(_ left:MLXArray,_ right:MLXArray,_ skip:MLXArray?=nil) -> MLXArray {
        let m=left.dim(1), cut=left.dim(2)
        precondition(left.shape==[1,m,cut] && right.shape==[1,m,5120-cut] && cut%64==0)
        return joined(skip==nil ? 0 : 1,[left,left,left],right,skip,m)
    }
    static func rows(_ cpu:[MLXArray],_ gpu:MLXArray,_ skip:MLXArray) -> MLXArray {
        let rows=cpu[0].dim(1), m=3*rows+gpu.dim(1)
        precondition(cpu[0].shape==[1,rows,5120] && gpu.shape==[1,m-3*rows,5120])
        return joined(2,cpu,gpu,skip,m)
    }
    static func add(_ cpu:MLXArray,_ skip:MLXArray) -> MLXArray {
        precondition(cpu.shape==skip.shape)
        return joined(3,[cpu,cpu,cpu],skip,skip,cpu.dim(1))
    }
}
'''


CHECK = '''
private enum ArchLongCheck {
    static func same(_ name:String,_ old:MLXArray,_ new:MLXArray) {
        precondition(old.shape==new.shape && old.dtype==new.dtype)
        func bits(_ x:MLXArray) -> MLXArray {
            x.dtype == .float32 ? x.view(dtype:.uint32) : x.view(dtype:.uint16)
        }
        let count=sum((bits(old) .!= bits(new)).asType(.int32)).item(Int.self)
        let row:[String:Any]=["workload":name,"shape":old.shape,"unequal":count]
        let data=try! JSONSerialization.data(withJSONObject:row,options:[.sortedKeys])
        print("ARCHLONG " + String(decoding:data,as:UTF8.self))
        fflush(stdout)
        precondition(count==0)
    }
    static func run() {
        MLXRandom.seed(17341)
        let stops=[0,6975,11008,19136,24832,29184,32703]
        for (name,lo,hi,panels) in [("front",0,1,1),("middle",1,5,3),("suffix",5,6,1)] {
            autoreleasepool {
                var pieces=[MLXArray]()
                for i in lo..<hi {
                    var a=stops[i]
                    while a<stops[i+1] {
                        let b=min(stops[i+1],(a/2044+1)*2044)
                        pieces.append(MLXRandom.normal([1,40,b-a,128]).asType(.bfloat16))
                        a=b
                    }
                }
                let tokens=concatenated(pieces.map {
                    $0.transposed(0,2,1,3).reshaped(1,-1,5120)
                },axis:1)
                let m=stops[hi]-stops[lo]
                for i in 0..<panels {
                    let span=(i*m/panels)..<((i+1)*m/panels)
                    let ref=tokens[0...,span,0...]
                    same(name+String(i),name=="suffix" ? ref : ref.asType(.float32),
                         ArchLong.panel(pieces,span,name != "suffix"))
                }
            }
            Memory.clearCache()
        }
        for (name,m,n) in [("query",8176,2304),("lastQuery",8175,2304),("down",8576,1472)] {
            autoreleasepool {
                let left=MLXRandom.normal([1,m,n])
                let right=MLXRandom.normal([1,m,5120-n]).asType(.bfloat16)
                let ref=concatenated([left.asType(.bfloat16),right],axis:2)
                if name=="down" {
                    let skip=MLXRandom.normal([1,m,5120]).asType(.bfloat16)
                    same(name,skip+ref,ArchLong.columns(left,right,skip))
                } else { same(name,ref,ArchLong.columns(left,right)) }
            }
            Memory.clearCache()
        }
        autoreleasepool {
            let cpu=MLXRandom.normal([1,6975,5120])
            let skip=MLXRandom.normal(cpu.shape).asType(.bfloat16)
            same("frontResidual",skip+cpu.asType(.bfloat16),ArchLong.add(cpu,skip))
        }
        Memory.clearCache()
        autoreleasepool {
            let cpu=(0..<3).map { _ in MLXRandom.normal([1,7403,5120]) }
            let gpu=MLXRandom.normal([1,3519,5120]).asType(.bfloat16)
            let h=MLXRandom.normal([1,32703,5120]).asType(.bfloat16)
            let skip=h[0...,6975...,0...]
            let ref=concatenated(cpu.map { $0.asType(.bfloat16) }+[gpu],axis:1)
            same("middleResidual",skip+ref,ArchLong.rows(cpu,gpu,skip))
        }
        Memory.clearCache()
    }
}
'''


def pieces(text):
    # Extract the exact causal loop so the old adapter and the new assembly
    # path use identical Q/K/V tensors and attention kernel configurations.
    start = once(text, "    private func attend(_ s:State,")
    cut = once(text, "        var results=[MLXArray]()")
    stop = once(text, "        return results.count==1 ? results[0]")
    if not start < cut < stop:
        raise ValueError("Unexpected attention loop")
    body = change(text[cut:stop], "results.append(a.transposed(0,2,1,3).reshaped(1,-1,5120))",
                  "results.append(a)")
    return (text[:start] +
            "    private func headPieces(_ s:State,_ range:Range<Int>) -> [MLXArray] {\n" +
            body + "        return results\n    }\n\n" + text[start:cut] +
            "        let results=headPieces(s,range).map { $0.transposed(0,2,1,3).reshaped(1,-1,5120) }\n" +
            text[stop:])


def overlap(body):
    # Keep the measured CPU/GPU boundaries, lifetime scopes, submissions,
    # marker names and split counters of the staged daymmttb schedule.
    body = change(body, "private func overlap(", "private func overlapPanels(")
    body = change(body, "func stripe(_ i:Int) -> MLXArray {", "func stripe(_ i:Int) -> [MLXArray] {")
    body = change(body, "attend(s,(i==0", "headPieces(s,(i==0")
    # The lifetime helpers now pass through small arrays of head-major results.
    for name, fields in (
            ("projectFront", "first mid1 a gf"),
            ("projectGate", "first mid1 mid2 a uf g"),
            ("projectUp", "first mid1 mid2 mid3 g u df"),
            ("makeActivation", "first mid1 mid2 mid3 active df"),
            ("projectDown", "firstResult mid1 mid2 mid3 mid4")):
        names = fields.split()
        signature = "func " + name + "() -> ("
        types = ["[MLXArray]" if n.startswith("mid") else "MLXArray" for n in names]
        body = change(body, signature + ",".join(["MLXArray"]*len(names)) + ")",
                      signature + ",".join(types) + ")")
    for old, new in (
            ("let front=stripe(0).asType(.float32)", "let front=ArchLong.panel(stripe(0),0..<early,true)"),
            ("asyncEval([mid1,gf])", "asyncEval(mid1+[gf])"),
            ("asyncEval([mid2,uf])", "asyncEval(mid2+[uf])"),
            ("asyncEval([g,mid3])", "asyncEval([g]+mid3)"),
            ("asyncEval([g,mid3,df])", "asyncEval([g]+mid3+[df])"),
            ("asyncEval([mid3,df])", "asyncEval(mid3+[df])"),
            ("let projected=scratch.product(front,frontWeight).asType(.bfloat16)",
             "let projected=scratch.product(front,frontWeight)"),
            ("let first=h[0...,..<early,0...] + projected",
             "let first=ArchLong.add(projected,h[0...,..<early,0...])"),
            ("let firstResult=first+scratch.productTT(active,df,ttFront).asType(.bfloat16)",
             "let firstResult=ArchLong.add(scratch.productTT(active,df,ttFront),first)")):
        body = change(body, old, new)
    start = once(body, "var views=[MLXArray]()")
    end = once(body, "return (firstResult,views)")
    body = body[:start] + """let pieces=mid1+mid2+mid3+mid4
                let count=stops[4]-early
                precondition(count==3*7403)
                let views=(0..<3).map { i in
                    ArchLong.panel(pieces,(i*count/3)..<((i+1)*count/3),true)
                }
                if FFMemory.delayDown { eval(views+[wf]) } else { eval(views) }
                """ + body[end:]
    body = change(body, "let last=DayPlan.gpu(stripe(5),w)",
                  "let last=DayPlan.gpu(ArchLong.panel(stripe(5),0..<(Self.length-stops[4]),false),w)")
    start = once(body, "let left:MLXArray")
    old = "projectedMiddle.append(scratch.product(left,wf).asType(.bfloat16))"
    end = once(body, old)
    if start >= end:
        raise ValueError("Unexpected O projection order")
    body = body[:start] + "projectedMiddle.append(scratch.product(views[i],wf))" + body[end+len(old):]
    start = once(body, "let projectedTail=concatenated(projectedMiddle+[last],axis:1)")
    end = once(body, "return (firstResult,rest)\n        }\n        let (firstResult,rest) = projectMiddle()")
    return body[:start] + """let rest=ArchLong.rows(projectedMiddle,last,h[0...,early...,0...])
            """ + body[end:]


def stage(src):
    text = src["LayerSchedule.swift"]
    if ("let left=scratch.productTT(a,gf,ttPair)" not in text or "ArchLong" in text
            or "func lastPrediction()" not in src["stage.py"]):
        raise ValueError("Expected a fresh daymmttb source copy")
    text = pieces(text)
    start = once(text, "    private func overlap(")
    end = once(text, "    private func finish(")
    panels = overlap(text[start:end])
    text = text[:start] + panels + text[start:]
    text = change(text, "                    return overlap(h,state,post,o,gate,up,down)",
                  """                    if DayPlan.name=="attnclip" && FFMemory.residual {
                        return overlapPanels(h,state,post,o,gate,up,down)
                    }
                    return overlap(h,state,post,o,gate,up,down)""")
    text = change(text, """                let head=scratch.product(a,b).asType(.bfloat16)
                let joined=concatenated([head,tail],axis:2)""",
                  """                let head=scratch.product(a,b)
                let joined=DayPlan.name=="attnclip" ? ArchLong.columns(head,tail)
                    : concatenated([head.asType(.bfloat16),tail],axis:2)""")
    text = change(text, """                let projected=edge.map { Join.stitch(cpu,$0,gpu) }
                    ?? concatenated([cpu.asType(.bfloat16),gpu],axis:2)
                let out=part+projected""",
                  """                let out:MLXArray
                if DayPlan.name=="attnclip" {
                    out=ArchLong.columns(cpu,gpu,part)
                } else {
                    let projected=edge.map { Join.stitch(cpu,$0,gpu) }
                        ?? concatenated([cpu.asType(.bfloat16),gpu],axis:2)
                    out=part+projected
                }""")
    check = change(src["check_hidden.swift"], "        MMTTCheck.all(ffCut)",
                   "        ArchLongCheck.run()\n        MMTTCheck.all(ffCut)")
    src["LayerSchedule.swift"] = text + KERNELS
    src["check_hidden.swift"] = check + KERNELS + CHECK


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory.resolve()
    files = ("LayerSchedule.swift", "check_hidden.swift")
    if not re.fullmatch("sourcedayarchl[a-z0-9]*", root.name) or any(
            (root / f).is_symlink() or (root / f).stat().st_nlink != 1 for f in files):
        parser.error("Expected a disposable sourcedayarchl source copy")
    src = {f: (root/f).read_text() for f in (*files, "stage.py")}
    stage(src)
    for f in files:
        (root/f).write_text(src[f])
    print("Staged direct 32K attention panels and joins in", root)


if __name__ == "__main__":
    main()
