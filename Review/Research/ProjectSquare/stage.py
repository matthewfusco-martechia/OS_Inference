"""Stage only the square projection proxy. No engine or model is built.

    python3 -I -B -S "$SQUARE/stage.py" DEST --source sourcem5attnl
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]/"scripts/first_read"
PINS = {
    "project_collective_stage.py":"c5b4e98fdf943d053ef55e913fc42449eb126fd14c0a9f13e6574fdf65c3a968",
    "project_collective.metal":"a9d27610d048d65d24e2de2d3bcf2f198b36fd0124557599dccd8208aa769401",
    "project_hot_stage.py":"039779d64ce8d746cc48c3591125925ca38a9daa70796907d51b21da8f0d8b92",
    "project_hot.metal":"b03ffee758afb66f8ec96226f54a6a4ff88e1e215ee9546e4e44e965c1a3f443",
    "project_hot.mm":"10c1d41ab727d7875b47de08a75ca91c9252b78711414ebffa64641e0dfb0b16",
}
if any(sha256((SRC/k).read_bytes()).hexdigest()!=v for k,v in PINS.items()):
    raise ValueError("Changed shared-RHS fixture")
shared = runpy.run_path(str(SRC/"project_collective_stage.py"))
edit, check, digest, encode, sdk_check, hot = (shared[k] for k in
    ("edit","check","digest","encode","sdk_check","base"))
METHODS = ["rect","square"]
ORDER = hot["ORDER"]


def settings():
    shapes = []
    for s in hot["settings"]()["shapes"][:2]:
        # The shared host counts physical dispatches in 16x64 equivalents.
        shapes.append(dict(name=s["name"],n=64,k=s["k"],groups=s["tiles"]//4,
                           useful_ops_per_dispatch=s["useful_ops_per_dispatch"]))
    return dict(shapes=shapes,methods=METHODS,oracle="helper",order=ORDER,simd_width=32,threads=128,
                output=[64,64],descriptor=dict(rect=[16,32,16],square=[32,32,16]),
                destinations_per_simdgroup=dict(rect=2,square=1),scope_simdgroups=1,
                input_dtype="bfloat",output_dtype="float",right_transposed=True,shared_bytes=8192,
                fixtures=8,validation_calls_per_shape=6,fixture_k=32,ordered_step=16)


def kernel(method):
    panels = 2 if method=="rect" else 1
    code = (HERE/"square.metal").read_text()
    init,step,store = [],[],[]
    for s in (0,1):
        init.append(f"""  A left{s}(a + ({s}u * 64u + row) * 16u, AX{{}});
  auto x{s} = op.template get_left_input_cooperative_tensor<bfloat,bfloat,float>();
  x{s}.load(left{s});""")
        for j in range(panels):
            init.append(f"""  B right{s}_{j}(b + ({s}u * 64u + col + {j*32}u) * 16u, BX{{}});
  auto w{s}_{j} = op.template get_right_input_cooperative_tensor<bfloat,bfloat,float>();
  w{s}_{j}.load(right{s}_{j});""")
            step.append(f"    op.run(x{s}, w{s}_{j}, sum{j});")
    for j in range(panels):
        init.append(f"""  auto sum{j} = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(x0)>,metal::remove_addrspace_t<decltype(w0_{j})>,float>();
  STEEL_PRAGMA_UNROLL
  for (ushort i = 0; i < sum{j}.get_capacity(); ++i)
    if (sum{j}.is_valid_element(i)) sum{j}[i] = 0.0f;""")
        store.append(f"""  C dest{j}(result + coord.x * 4096u + row * 64u + col + {j*32}u,
          CX{{}}, metal::array<int,2>{{1,64}});
  sum{j}.store(dest{j});""")
    for k,v in {"@METHOD":method, "@ROWS":str(32//panels), "@PANELS":str(panels),
                "  // @INIT":"\n".join(init),"    // @STEP":"\n".join(step),
                "  // @STORE":"\n".join(store)}.items():
        code = edit(code,k,v)
    check("@" not in code and code.count("op.run(")==2*panels and
          code.count("execution_simdgroup>")==1, "Unexpected arithmetic")
    return code


def shader(helper):
    # Preserve the installed helper and its prior eight 64-row fixtures as
    # a third, untimed oracle. Neither timed method uses its lane assumptions.
    oracle = shared["shader"](helper).decode().split("kernel void proj_collective(",1)[0]
    # The earlier generation includes comments just before the omitted kernel.
    oracle = oracle[:oracle.index("// Standalone experiment.")].rstrip()
    check(oracle.count("kernel void ")==1 and "proj_helper(" in oracle and
          oracle.count("HotFrag::mma(")==2, "Changed independent helper")
    return ("\n\n".join([oracle,*map(kernel,METHODS)])+"\n").encode()


def host():
    src = shared["host"]().decode()
    src = edit(src,"Pipeline pipelines[2];","Pipeline pipelines[3];")
    src = edit(src,"for (int m = 0; m < 2; ++m)","for (int m = 0; m < 3; ++m)")
    src = edit(src,"execute(0,false,mixed);","execute(2,false,mixed);\n        execute(0,false,false);")
    src = edit(src,"words*(4+times.count)","words*(6+times.count)")
    return src.encode()


def manifest(files):
    check(set(files)=={"build.sh","hot.metal","host.mm","cases.h"}, "Unexpected stage files")
    return dict(version=1,sdk=shared["HEADERS"],controls=PINS,helper=hot["HELPER"],
                sources=hot["PINS"],settings=settings(),
                generator={k:digest((HERE/k).read_bytes()) for k in ("stage.py","square.metal")},
                staged={k:digest(v) for k,v in files.items()})


def generate(helper):
    cases = hot["case_file"]().decode()
    cases = "\n".join(line for line in cases.splitlines() if
                      not line.startswith('    {"') or '","proj",' in line)+"\n"
    cases = edit(cases,'{"helper","persistent"}','{"rect","square","helper"}')
    check(cases.count('","proj",')==2,"Unexpected test list")
    build = edit(hot["BUILD"],'set -euo pipefail',
                 'set -euo pipefail\ntest "$OS_CORE_QUEUE" = 1 && test "$OS_LOCAL_M5_QUEUE" = 1 || exit 1')
    files = {"cases.h":cases.encode(),"hot.metal":shader(helper),"host.mm":host(),"build.sh":build.encode()}
    return files,encode(manifest(files))


def stage(out,source):
    sdk_check()
    files,receipt = generate(hot["helper"](source))
    out.mkdir(mode=0o700,parents=True)
    for name,raw in {**files,"manifest.json":receipt}.items():
        with (out/name).open("xb") as fp:
            fp.write(raw)
    return digest(receipt),digest(files["hot.metal"])


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--source",type=Path,default=Path("sourcem5attnl"))
    args = p.parse_args()
    print(*stage(args.output,args.source))
