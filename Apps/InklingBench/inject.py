from pathlib import Path
import sys, subprocess
root=Path(__file__).resolve().parent
pkg=Path(sys.argv[1])
if not pkg.resolve().parents[4].name.startswith('osc-inkling-'):
    raise ValueError('expected isolated scratch checkout')
if subprocess.check_output(['git','-C',pkg,'rev-parse','HEAD'],text=True).strip()!='268f7d14f6fdfd116a48966f38bf7dde6fa7e0f4':
    raise ValueError('unexpected vMLX revision')
def put(path,data):
    if not path.exists() or path.read_text()!=data:
        path.write_text(data)
c=pkg/'Source/Cmlx'
p=c/'include/mlx.h'
if 'OscInkling.h' not in p.read_text():
    p.chmod(0o644)
    with p.open('a') as f: f.write('\n#include "OscInkling.h"\n')
put(c/'include/OscInkling.h',(root/'Bridge.h').read_text())
put(c/'OscInkling.cpp',(root/'Native.cpp').read_text())
put(c/'OscExpert.h','R"OSMETAL('+ (root.parent.parent/'Sources/OscillaEngine/Inkling/Experts.metal.inc').read_text()+')OSMETAL"')
p=pkg/'Libraries/MLXLLM/Models/Inkling2Decode.swift'
s=p.read_text()
if 'osc_inkling_experts' not in s:
    i=s.index('        } else {\n            let gu = sw.gateUp(x32.')
    s=s[:i]+'''        } else if oscNative {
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
'''+s[i:]
    p.chmod(0o644)
    p.write_text('import Cmlx\nprivate let oscNative = ProcessInfo.processInfo.environment["OSC_INKLING_NATIVE"] == "1"\n'+s)
engine=root.parent.parent/'Sources/OscillaEngine'
put(c/'include/OscillaInkling.h',(engine/'include/OscillaInkling.h').read_text())
put(c/'OscDispatch.hpp',(engine/'Inkling/Dispatch.hpp').read_text())
put(c/'OscGenerate.cpp',(engine/'Inkling/Generate.cpp').read_text())
