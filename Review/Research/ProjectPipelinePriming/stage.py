"""Optional source-only overlay, rendered in memory only after complete parent replay."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
G = SimpleNamespace(**runpy.run_path(str(HERE/"gate.py")))
T, S, once = G.P.T, G.P.S, G.P.T.once
QUANTIZED = T.DEVICE.replace("device.cpp", "quantized.cpp")
HEADER = "bf6caffa846b61c0b3707ce6972e0a2e1ba6a7a7dd6f59d3acc5fe6ceb6061aa"

# Same loader helpers, names, dtype, alignment, and specialization parameters
# as the three eligible untied Qwen calls, without tensor evaluation.
PREPARE = r'''
namespace mlx::core {
extern "C" const void* osc_prime_build(unsigned f) {
  try {
    auto& d = metal::device(mlx::core::Device::gpu);
    const auto ty = get_type_string(bfloat16);
    if (ty != "bfloat16_t" || !metal::is_nax_available()) return nullptr;
    if (f == 1) {
      return get_quantized_kernel_wrapped(d, "affine_qmm_t_splitk_"+ty+"_gs_64_b_4_alN_true",
                                           "qmm_t_splitk", "affine", ty, 64, 4, true);
    }
    if (f == 2) {
      array x({1}, float32, nullptr, {}), y({1}, bfloat16, nullptr, {});
      const auto key = "steel_gemm_splitk_accum_"+type_to_name(y)+"_"+type_to_name(x);
      return get_steel_gemm_splitk_accum_kernel(d, key, x, y, false);
    }
    if (f == 3) {
      return get_qmm_nax_kernel_wrapped(d, "affine_qmm_t_nax_"+ty+
          "_gs_64_b_4_bm32_bn64_bk64_wm2_wn2_alN_true_batch_0",
          "qmm_t_nax", "affine", ty, 64, 4, true, false, 32, 64, 64, 2, 2, false);
    }
  } catch (...) {}
  return nullptr;
}
} // namespace mlx::core
'''


def _overlay(swift, files, fields):
    G.check(fields and sorted(set(fields)) == fields and
            all(type(f) is int and f in G.FAMILIES for f in fields), "unknown family")
    mask = sum(1 << (f-1) for f in fields)
    path = HERE/"Prime.h"
    G.check(path.resolve() == path and sha256(path.read_bytes()).hexdigest() == HEADER, "hook drift")
    hooks = once(path.read_text(), "@MASK@", str(mask))
    dev = files[T.DEVICE].decode()
    turn = 'extern "C" void osc_follow_turn(uint64_t start) {'
    dev = once(dev, turn, hooks+"\n"+turn)
    dev = once(dev, "starts[i] = start;", "starts[i] = start;\n  osc_prime::cpu[3+i] = osc_prime::used();")
    hit = "return kernel_it->second.get();"
    dev = once(dev, hit, "osc_prime::hit(kname, kernel_it->second.get());\n        " + hit)
    commit = "buffer_->commit();"
    dev = once(dev, commit, "if (osc_prime::preparing.load()) ++osc_prime::commits;\n  " + commit)
    api = swift["headers/TraceAPI.h"] + b"""
void osc_prime_entry(void);
int osc_prime_prepare(int enabled);
const char* osc_prime_report(void);
"""
    cmd = swift["Command.swift"].decode()
    entry = "static func main() async {"
    cmd = once(cmd, entry, entry + "\n        osc_prime_entry()")
    env = "let env = ProcessInfo.processInfo.environment"
    cmd = once(cmd, env, env + '''
        guard let primeMode = env["OS_FOLLOW_PRIME"], ["0", "1"].contains(primeMode)
        else { throw Usage("Unregistered prime mode") }''')
    first = "var output = try runTurn { ids }"
    cmd = once(cmd, first, '''guard osc_prime_prepare(primeMode == "1" ? 1 : 0) == 1 else {
                throw Usage("Pipeline preparation unavailable")
            }
            ''' + first)
    cmd = once(cmd, "guard let trace = osc_follow_report(),",
               "guard let price = osc_prime_report(), let trace = osc_follow_report(),")
    cmd = once(cmd, 'next["phase"] = fields',
               '''fields["priming"] = try JSONSerialization.jsonObject(with: Data(String(cString: price).utf8))
            next["phase"] = fields''')
    swift = dict(swift, **{"headers/TraceAPI.h": api, "Command.swift": cmd.encode()})
    return swift, dict(files, **{T.DEVICE: dev.encode(), QUANTIZED: files[QUANTIZED]+PREPARE.encode()})


def sources(parent, pin, evidence):
    gate = G.prerequisite(parent, pin, evidence)
    G.check(gate["eligible_for_design"], "preserve stock, parent insufficient")
    original = S.render({k: (S.BENCH/"Sources"/k).read_bytes() for k in S.SOURCE})
    swift, files, before = T.rendered(original)
    swift, files = _overlay(swift, files, gate["selected"])
    manifest = dict(schema=1, parent=gate, base_source=before, overlay=T.tree({**swift, **files}),
                    scripts={p:T.digest(HERE/p) for p in ("gate.py","stage.py","Prime.h")},
                    order=list(G.ORDER), launch=False, promotion=False)
    return swift, files, manifest


if __name__ == "__main__":
    args = G.args()
    print(json.dumps(sources(args.parent, args.pin, args.evidence)[2], sort_keys=True))
