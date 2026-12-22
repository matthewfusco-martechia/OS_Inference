from pathlib import Path
import sys
import subprocess

root = Path(__file__).resolve().parent
pkg = Path(sys.argv[1])
if not pkg.resolve().parents[4].name.startswith("osc-inkling-"):
    raise ValueError("expected isolated scratch checkout")
if (
    subprocess.check_output(["git", "-C", pkg, "rev-parse", "HEAD"], text=True).strip()
    != "268f7d14f6fdfd116a48966f38bf7dde6fa7e0f4"
):
    raise ValueError("unexpected vMLX revision")


def put(path, data):
    if not path.exists() or path.read_text() != data:
        path.write_text(data)


c = pkg / "Source/Cmlx"
p = c / "include/mlx.h"
if "OscInkling.h" not in p.read_text():
    p.chmod(0o644)
    with p.open("a") as f:
        f.write('\n#include "OscInkling.h"\n')
put(c / "include/OscInkling.h", (root / "Bridge.h").read_text())
put(c / "OscInkling.cpp", (root / "Native.cpp").read_text())
put(
    c / "OscExpert.h",
    'R"OSMETAL('
    + (root.parent.parent / "Sources/OscillaEngine/Inkling/Experts.metal.inc").read_text()
    + ')OSMETAL"',
)
p = pkg / "Libraries/MLXLLM/Models/Inkling2Decode.swift"


def original(path):
    return subprocess.check_output(
        ["git", "-C", pkg, "show", "HEAD:" + str(path.relative_to(pkg))], text=True
    )


s = original(p)
if "osc_inkling_experts" not in s:
    i = s.index("        } else {\n            let gu = sw.gateUp(x32.")
    s = (
        s[:i]
        + """        } else if oscNative {
            var out = mlx_array_new()
            let stream = StreamOrDevice.default
            let g = sw.gateUp, d = sw.down
            let ok = withExtendedLifetime((x32, inds, sw, stream)) {
                osc_inkling_experts(&out, x32.ctx, inds.ctx, sw.caps.ctx,
                    g.codes.ctx, g.blockScales.ctx, g.affineBiases.ctx,
                    d.codes.ctx, d.blockScales.ctx, d.affineBiases.ctx, stream.ctx)
            }
            precondition(ok, "Unexpected Inkling layout or unavailable Metal pipeline")
            down = MLXArray(out)
"""
        + s[i:]
    )
    p.chmod(0o644)
    s = (
        'import Cmlx\nprivate let oscNative = ProcessInfo.processInfo.environment["OSC_INKLING_NATIVE"] == "1"\n'
        + s
    )
engine = root.parent.parent / "Sources/OscillaEngine"
put(c / "include/OscillaInkling.h", (engine / "include/OscillaInkling.h").read_text())
put(c / "OscDispatch.hpp", (engine / "Inkling/Dispatch.hpp").read_text())
put(c / "OscGenerate.cpp", (engine / "Inkling/Generate.cpp").read_text())
dense = (
    (root / "Dense.swift.inc")
    .read_text()
    .replace("@MSL@", (engine / "Inkling/Dense4.metal.inc").read_text())
)


def replace_once(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError(anchor)
    return text.replace(anchor, replacement)


def patch(text, anchor, addition):
    return replace_once(text, anchor, anchor + addition)


s = patch(
    s,
    "    func callAsFunction(_ x: MLXArray, _ p: Packed) -> MLXArray {",
    """
        if OscDense.enabled.contains("q"), mode == .affine, bits == 4, groupSize == 64,
            let b=p.biases, let y=OscDense.project("q",x,p.weight,p.scales,b) { return y }
""",
)
s = patch(
    s,
    "        let o: MLXArray\n        if ",
    """OscDense.enabled.contains("o"), let q=a.oProj as? QuantizedLinear,
            type(of:q)==QuantizedLinear.self, q.bias==nil, q.mode == .affine, q.bits==4, q.groupSize==64,
            let b=q.biases, let z=OscDense.project("o",gated,q.weight,q.scales,b) {
            o=z
        } else if """,
)
s = patch(
    s,
    "            down = MLXArray(out)",
    """
            if OscDense.audit {
                let gu=sw.gateUp(x32.reshaped([1,1,1,H]),inds,sorted:false)
                let act=Inkling2Kernels.moeActivation([gu.reshaped([k,2*sw.inter]),inds.reshaped([k]),w.ones!,sw.caps],
                    grid:(sw.inter,k,1),threadGroup:(256,1,1),outputShapes:[[k,sw.inter]],outputDTypes:[f32])[0]
                let ref=sw.down(act.reshaped([1,k,1,sw.inter]),inds,sorted:false)
                let same=MLX.all(down .== ref).item(Bool.self)
                FileHandle.standardError.write(Data("expert \\(same)\\n".utf8))
                precondition(same,"Expert projection changed")
            }""",
)
put(p, s + "\n" + dense)
p = p.with_name("Inkling2Loop.swift")
s = replace_once(
    original(p),
    "        if matchDecode, h.ndim",
    """        if OscDense.enabled.contains("head"), let q=lmHead as? QuantizedLinear,
            type(of:q)==QuantizedLinear.self, q.bias==nil, q.mode == .affine, q.bits==4, q.groupSize==64,
            let b=q.biases, let z=OscDense.project("head",h,q.weight,q.scales,b) {
            out=z.asType(.float32)
        } else if matchDecode, h.ndim""",
)
p.chmod(0o644)
put(p, s)
p = p.with_name("Inkling2Kernels.swift")
s = original(p)
route = (engine / "Inkling/Route.metal.inc").read_text()
s = patch(
    s,
    "    // MARK: Fused Inkling-2 MoE Router (E=128, K=2304, T=1..16)",
    '''
    private static let oscRoute = OscDense.env["OSC_INKLING_NATIVE"] == "1" && OscDense.env["OSC_ROUTE"] == "1"
    private static let oscPicker = MLXFast.metalKernel(name:"osc_route8",
        inputNames:["scores","bias"],outputNames:["out_ids","out_w"],source:"""
'''
    + route
    + '''""")
''',
)
s = replace_once(
    s,
    'guard ProcessInfo.processInfo.environment["VMLX_INKLING2_FUSED_ROUTER"]',
    'guard OscDense.env["VMLX_INKLING2_FUSED_ROUTER"]',
)
i = s.index("        let picked = routerTopKKernel(")
j = s.index("        return (picked[0]", i)
s = (
    s[:i]
    + """        let useFast = oscRoute && T==1 && topK==8 && routeScale==8 && bias.size==128
        let picked: [MLXArray]
        if useFast {
            picked=oscPicker([scores,bias],grid:(32,1,1),threadGroup:(32,1,1),
                outputShapes:[[1,8],[1,8]],outputDTypes:[.uint32,.float32])
        } else {
            picked = routerTopKKernel(
                [scores,bias,MLXArray([routeScale])], template:[("TOPK",topK)],
                grid:(128,T,1),threadGroup:(128,1,1),outputShapes:[[T,topK],[T,topK]],
                outputDTypes:[.uint32,.float32])
        }
        if useFast && OscDense.audit {
            let ref=routerTopKKernel([scores,bias,MLXArray([routeScale])],template:[("TOPK",topK)],
                grid:(128,T,1),threadGroup:(128,1,1),outputShapes:[[T,topK],[T,topK]],
                outputDTypes:[.uint32,.float32])
            let ok=MLX.all(picked[0] .== ref[0]).item(Bool.self) && MLX.all(picked[1] .== ref[1]).item(Bool.self)
            FileHandle.standardError.write(Data("route \\(ok)\\n".utf8))
            precondition(ok,"Route mismatch")
        }
"""
    + s[j:]
)
p.chmod(0o644)
put(p, s)
