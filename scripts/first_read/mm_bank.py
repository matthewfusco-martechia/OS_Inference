"""Double-buffer the two inputs to Metal Steel for full, aligned BF16 tiles.

Stage with python3 -I -B -S mm/mm_bank.py sourcedaymmbank after ff_trim.
Use the original Steel implementation on partial row tiles. Loads for each
next 16-element interval go into the alternate bank, never into a live bank.
"""
from pathlib import Path
import re
import runpy
import sys

gpu = runpy.run_path(str(Path(__file__).with_name("mm_gpu.py")))
change = gpu["change"]
PAIR = """                // The two barriers per pair of K tiles delimit both
                // publication of the next tile and retirement of old reads.
                thread typename Layer::loader_a_t la(inputA+y*BM*k+BK,k,a2,sg,lane);
                thread typename Layer::loader_b_t lb(inputB+x*BN*k+BK,k,b2,sg,lane);
                lhs.load_unsafe();
                rhs.load_unsafe();
                for(int p=0; p<k; p+=2*BK) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    la.load_unsafe();
                    lb.load_unsafe();
                    mm.mma(a,b);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if(p+2*BK<k) {
                        lhs.next(); lhs.next(); rhs.next(); rhs.next();
                        la.next(); la.next(); lb.next(); lb.next();
                        lhs.load_unsafe();
                        rhs.load_unsafe();
                    }
                    mm.mma(a2,b2);
                }"""


def stage(src):
    text = src["Tiles.swift"]
    if "func lastPrediction()" not in src["stage.py"] or "enum MMBank" in text:
        raise ValueError("Expected daytrim baseline")
    alternate = text[text.index("enum Tiles {"):]
    alternate = change(alternate, "enum Tiles {", "enum MMBank {")
    alternate = change(alternate, 'name:"oscilla_prefill_nt"', 'name:"oscilla_banked_nt"')
    alternate = change(alternate, "            thread typename Layer::mma_t mm(sg,lane);",
                       """            threadgroup T a2[Layer::tgp_mem_size_a];
            threadgroup T b2[Layer::tgp_mem_size_b];
            thread typename Layer::mma_t mm(sg,lane);""")
    alternate = change(alternate,
        "                Layer::gemm_loop(a,b,k/BK,lhs,rhs,mm,rows,BN,0,LoopAlignment<true,true,true>{});",
        PAIR)
    alternate = change(alternate, "w.dim(1)%16==0", "w.dim(1)%32==0")
    alternate = change(alternate, "n%bn==0 && k%bk==0", "n%bn==0 && k%(2*bk)==0")
    src["Tiles.swift"] = text + "\n" + alternate

    # Only feed-forward products. Retain the Q and O kernels and leave the
    # tail edge cases on the original implementation. No change to dispatches.
    for file, bounds in (("M4Plan.swift", (("func downRegion(", "func downRows("),
                                           ("func paired(", "enum FFPlan {"))),
                         ("LayerSchedule.swift", (("private func finishPacked(", None),))):
        text = src[file]
        for first, last in bounds:
            a = text.index(first)
            b = text.index(last, a) if last else len(text)
            if text[a:b].count("DayPlan.gpu(") < 2:
                raise ValueError("Unexpected source at " + first)
            text = text[:a] + text[a:b].replace("DayPlan.gpu(", "MMBank.projection(") + text[b:]
        src[file] = text

    # Reuse the same inputs, warmup and ABBA order for all the GPU screens.
    check = gpu["CHECK"].replace("MMGPUCheck", "MMBankCheck")
    check = check.replace("MMGPU.gate", "true").replace("MMGPU.down", "true")
    check = change(check, "let operands = packed ? weights.map { MMGPU.pack($0) } : weights",
                   "let operands = weights")
    check = change(check, "MMGPU.product(x,w)", "MMBank.projection(x,w)")
    check = change(check, "let edge = packed ? MMGPU.edge(w,2496) : w[2496...]", "let edge = w[2496...]")
    check = change(check, '"shift":MMGPU.shift', '"shift":0')
    check = check.replace('"packs":copies', '"packs":0').replace('"packing_included":true', '"packing_included":false')
    check = check.replace("packed_ms", "bank_ms").replace("MMGPU", "MMBANK")
    src["check_hidden.swift"] = change(src["check_hidden.swift"], "        MLXRandom.seed(1771)",
                                      "        MMBankCheck.all()\n        MLXRandom.seed(1771)") + check


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    files = ("Tiles.swift", "M4Plan.swift", "LayerSchedule.swift", "check_hidden.swift")
    if not re.fullmatch("sourcedaymmbank[a-z0-9]*", root.name) or any(
            (root / f).is_symlink() or (root / f).stat().st_nlink != 1 for f in files):
        raise ValueError("Expected fresh independent source copies")
    src = {f:(root/f).read_text() for f in (*files, "stage.py")}
    stage(src)
    for f in files:
        (root/f).write_text(src[f])
