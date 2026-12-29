"""Generate review-only Swift fragments in memory. No kit, registration or execution."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from textwrap import dedent

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGES = {
    8192: ("MixedBands","44634caa9d0e065dfe76b79fc905a36b5b35f2357819d0c4dbb7f5b23dd38d28",
           "8fe81663fdcbe118800d0c83ed5810706bbc1ec9ce76efb29ea1eabf68b418a0"),
    32704: ("MixedLongBands","b7d6adbbcd36dc153994f42eaad38d81054d7ec6caa0612ed1c6b9db73f4efbf",
            "710c8d8a114c44c58dd6ae54c91f14cd760eae33af42cc2ebfdd8da2d6237202"),
}
PINS = {
    "scripts/first_read/M5Unified.swift":"db61d7237935a8e00a9d7c1d24553ec88ea94ebda7e5186f9d71410d897fc0e0",
    "scripts/first_read/m5_extended.py":"20943f91763d74136af960d4353b4395ba88c20fbf9966e62b05ea7cfd433926",
    "scripts/first_read/m5_unified_fused.py":"fb636036212f91db7e1a7718e512636fc4f86bef4061844b5490aaeef57709cd",
    "scripts/first_read/m5_unified_fusion_source.py":"113f546aac742acd5fad7705e7412cc144dff7d9124a24c7ee62f6c042de173f",
    "Research/ProjectTimedState/stage.py":"7f72be7e93be1342cca19ce8b46b56bd56ff4d138fed9a1cf7e7443ce6f8cc4d",
    "Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift":
        "0e0a5cf4e77fcb405eca146089f5b6b51ebab88dd4f8d120d717aa44a3978e0c",
}


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def sha(b):
    return sha256(b).hexdigest()


def read(path,pin):
    need(path.is_file() and path.resolve()==path,"missing or redirected source")
    b = path.read_bytes()
    need(sha(b)==pin,"source drift")
    return b.decode()


def once(text,before,after):
    need(text.count(before)==1,"anchor "+before[:30])
    return text.replace(before,after)


def replace(text,edits):
    for a,b in edits:
        text = once(text,a,b)
    return text


def section(text,a,b):
    i = text.index(a)
    return text[i:text.index(b,i)]


def literal(code,key):
    return code.split('    static let '+key+' = ###"""\n')[1].split('\n"""###')[0]


def parents(root,n):
    need(type(n) is int and n in STAGES,"route")
    for name,pin in PINS.items():
        read(root/"Review"/name,pin)
    name,pin,manifest = STAGES[n]
    path = root/"Research"/name/"stage.py"
    read(path,pin)
    files = runpy.run_path(str(path))["render"](root)
    need(sha(files["manifest.json"])==manifest,"mixed source identity")
    return files


# Same original helper, one additional output. Keep the BF16 epilogue intact.
# Only positive-row threads may form the new destination pointer. No K split.
FN = "METAL_FUNC void qmm_t_nax_staged_impl("
TAP = "METAL_FUNC void osc_wave_tap("
STORE = """  if (rows == SM) {
    Dtile.store(y, N);
  } else {
    Dtile.store_safe(y, N, short2(BN, rows));
  }"""
EXTRA = """  device float* fp = livePlane + (y_row + sm) * N + y_col;
""" + STORE.replace("(y, N","(fp, N") + "\n"
EDITS = [(FN,TAP),("    device U* y,","    device U* y,\n    device float* livePlane,"),
         (STORE,EXTRA+STORE)]


def verify_helper(helper):
    """Optional exact-anchor check on just the isolated template, supplied in memory."""
    need(helper.startswith("template <") and TAP not in helper and
         helper.count("BaseNAXFrag::mma(")==helper.count("if (rows <= 0)")==1 and
         helper.count("threadgroup_barrier(")==2 and helper.index("if (rows <= 0)")<helper.index(STORE),
         "unsafe template")
    tap = replace(helper,EDITS)
    need(replace(tap,[(b,a) for a,b in reversed(EDITS)])==helper and
         tap.index("if (rows <= 0)")<tap.index(EXTRA)<tap.index(STORE),"tap drift")
    return tap


def header(old,long):
    # Clone only the verified helper inside its original namespace. The
    # original declarations and all of their other callers stay present.
    swift = '''import Foundation
enum WaveHeader {
    private static func clone(_ src: String) -> String {
        guard !src.contains("osc_wave_tap("),
              let symbol = src.range(of:"METAL_FUNC void qmm_t_nax_staged_impl("),
              let start = src.range(of:"template <",options:.backwards,range:src.startIndex..<symbol.lowerBound),
              let end = src.range(of:"\\n}\\n",range:symbol.upperBound..<src.endIndex)
        else { return "" }
        var fn = String(src[start.lowerBound..<end.upperBound])
        guard let check = fn.range(of:"if (rows <= 0)"),
              let store = fn.range(of:"Dtile.store(y, N);"), check.lowerBound < store.lowerBound,
              fn.components(separatedBy:"BaseNAXFrag::mma(").count == 2,
              fn.components(separatedBy:"threadgroup_barrier(").count == 3
        else { return "" }
'''
    for a,b in EDITS:
        swift += '        guard fn.components(separatedBy:'+json.dumps(a)+').count == 2 else { return "" }\n'
        swift += '        fn = fn.replacingOccurrences(of:'+json.dumps(a)+',with:'+json.dumps(b)+')\n'
    swift += '''        return String(src[..<end.upperBound]) + fn + String(src[end.upperBound...])
    }
    static let vector = clone(M5PackedSource.vector)
    static let plain = clone(M5PackedSource.header)
'''
    if long:
        cap = section(old,"    private static let capture:","    private static func mixedKernel")
        swift += once(cap,"private static let capture:","static let capture:")
    condition = "!vector.isEmpty"+(" && !plain.isEmpty && !capture.isEmpty" if long else "")
    return swift+"    static let ready = "+condition+"\n}\n"


def projection(text,n):
    prefix = "long" if n==32704 else "band"
    return replace(text,[
        ("enum BandTotals {","enum WaveTap {"),
        ('name: "osc_'+prefix+'_bandtotals_"','name: "osc_wave_tapped_'+str(n)+'_"'),
        ('outputNames: ["resultRows"]','outputNames: ["resultRows","livePlane"]'),
        ("qmm_t_nax_staged_impl<bfloat16_t, 64, 4, float,","osc_wave_tap<bfloat16_t, 64, 4, bfloat16_t,"),
        ("resultRows, rhsTiles,","resultRows, livePlane, rhsTiles,"),
        ("M5PackedSource.vector : M5PackedSource.header","WaveHeader.vector : WaveHeader.plain"),
        (") -> MLXArray {",") -> [MLXArray] {"),
        ("outputShapes: [[1, m, n]], outputDTypes: [.float32])[0]",
         "outputShapes: [[1, m, n],[1, m, n]], outputDTypes: [.bfloat16,.float32])")])


def compact(text):
    # Strip only observer work, retaining the exact original block map.
    a = section(text,"    // Poison","    osc_adj8::")
    b = section(text,"    device bfloat16_t* dst","    qmm_t_nax_staged_impl")
    end = text[text.rindex("threadgroup_barrier("):]
    return replace(text,[(a,""),(b,""),(end,""),
                         ("const float sentinel = as_type<float>(0x7f800000u);\n","")])


def kernels(files,long):
    src = files["AdjacentSource.swift"].decode()
    original = files["Probe.swift"].decode()
    seed = section(original,"            const uint ordinal =","            \"\"\",")
    seed = dedent(once(seed,section(seed,"            if (bandLocal == 7u)","            osc_"),""))
    if long:
        plain = literal(src,"plain")
        taps = [("activeRows, rhsTiles,","activeRows, gateCheck, upCheck, rhsTiles,")]
    else:
        plain = compact(literal(src,"live"))
        taps = [("qmm_t_nax_staged_impl<","osc_wave_tap<"),
                ("second ? rowsB : rowsA, rhsTiles,",
                 "second ? rowsB : rowsA, second ? upCheck : gateCheck, rhsTiles,")]
    tap = replace(plain,taps)
    need(replace(tap,[(b,a) for a,b in reversed(taps)])==plain and
         plain.count("osc_grid_owner(")==plain.count("q_strides")==seed.count("q_strides")==1 and
         "uint3(baseTile + bandLocal, queryHead, 0u)" in seed and
         all(k not in plain+seed for k in ("mem_device","sentinel","tag[","-13.0","return;")),
         "changed ownership")
    out = "enum WaveText {\n"
    for k,v in (("header",literal(src,"header")),("solo",seed),("plain",plain),("tap",tap)):
        need('"""###' not in v and "\\###" not in v,"raw literal")
        out += '    static let '+k+' = ###"""\n'+v+'\n"""###\n'
    return out+"}\n"


FUSED = '''                let g = M5UnifiedPair.Product(weight:w[1].codes,scales:w[1].scales,biases:w[1].biases)
                let u = M5UnifiedPair.Product(weight:w[2].codes,scales:w[2].scales,biases:w[2].biases)
                if tap {
                    guard let a = LongCapture.run(post,g,u), a.count == 3 else { throw Fault.kernel }
                    pair = a
                } else {
                    guard let a = LongFusion.run(post,g,u) else { throw Fault.kernel }
                    pair = [a]
                }'''
SEPARATE = '''                let g = project(1,post), u = project(2,post)
                pair = tap ? [g[0],u[0],g[1],u[1]] : [g[0],u[0]]'''


def graph(n):
    long = n==32704
    settings = dict(N=str(n),WIDTH="2044" if long else "2048",PITCH="33792" if long else "9728",
        SOLO="LongSources.band" if long else "ShortSources.band",
        IN='"gateCodes","gateScales","gateBias","upCodes","upScales","upBias"' if long else
            '"codesA","scaleA","biasA","codesB","scaleB","biasB"',
        OUT='"activeRows"' if long else '"rowsA","rowsB"',
        OBS_HEADER="M5PackedSource.vector + WaveHeader.capture" if long else "WaveHeader.vector",
        BASE_HEADER="M5PackedSource.vector + M5UnifiedFusionSource.helper" if long else "M5PackedSource.vector",
        KV="[1,end,8,128]" if long else "[1,8,end,128]",
        MODE='i == 0 ? "nax64" : "naxlocal64"' if long else '"naxlocal64"',
        COUNT="1" if long else "2",FINAL=FUSED if long else SEPARATE,
        ACTIVE="pair[0]" if long else "compiledSiluProduct(pair[0],pair[1])",
        PAIR="[]" if long else "[pair[0],pair[1]]")
    text = (HERE/"Layer.swift.in").read_text()
    for k,v in settings.items():
        need("@"+k+"@" in text,"unused anchor")
        text = text.replace("@"+k+"@",v)
    need(text.count("try append()")==1 and "return concatenated(parts,axis:1)" in text and
         all(x not in text for x in ("@",".item(","asData(","eval(","asyncEval(","synchronize(")),
         "hidden barrier or placeholder")
    return text


def render(root,n):
    files = parents(root,n)
    long = n==32704
    draft = {"ReaderWave.swift":graph(n),"WaveProjection.swift":projection(files["BandTotals.swift"].decode(),n),
             "WaveHeader.swift":header(files["Probe.swift"].decode(),long),"WaveText.swift":kernels(files,long)}
    return {k:("#if OSC_READER_WAVE_DRAFT\n"+v+"\n#endif\n").encode() for k,v in draft.items()}


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=ROOT)
    root = p.parse_args().repo.resolve(strict=True)
    print(json.dumps({n:{k:sha(v) for k,v in render(root,n).items()} for n in STAGES},
                     sort_keys=True,indent=2))
