"""Stage one isolated four-group Metal arithmetic comparison. No compilation.

From pbench, python3 -I -B -S "$SRC/project_collective_stage.py" "$TEST"
"""
from argparse import ArgumentParser
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
base = runpy.run_path(str(HERE/"project_hot_stage.py"))
check,digest,encode = (base[k] for k in ("check","digest","encode"))
PINS = {
    "project_hot_stage.py":"039779d64ce8d746cc48c3591125925ca38a9daa70796907d51b21da8f0d8b92",
    "project_hot.mm":"10c1d41ab727d7875b47de08a75ca91c9252b78711414ebffa64641e0dfb0b16",
    "project_hot.metal":"b03ffee758afb66f8ec96226f54a6a4ff88e1e215ee9546e4e44e965c1a3f443",
}
SDK = Path("/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk")
KIT = Path("/var/run/com.apple.security.cryptexd/mnt")
HEADERS = {
    "MPPTensorOpsMatMul2d.h":"2f572492dbdd7328799522fb4dd00094f8d6c59537ed4b7a5734b6725303f1b0",
    "__impl/MPPTensorOpsMatMul2dImpl.h":"7b344600caeca7391f15b113654d77faf99832f445ac23cb764f28d92910bdbb",
    "metal_cooperative_tensor":"6741f8a5e601cd6d2d1ab9e9f25937f924765f9ffdcdbac54d964601e83e46a6",
    "metal_tensor":"f0e1bc0520109700013181f507da9355049c3068ec782f74c235ab508857e3c8",
}
METHODS = ["helper","collective"]


def sdk_check():
    framework = SDK/"System/Library/Frameworks/MetalPerformancePrimitives.framework/Headers"
    kits = list(KIT.glob("com.apple.MobileAsset.MetalToolchain-v27.2.47.0.*/Metal.xctoolchain/"
                         "usr/metal/32023/lib/clang/32023/include/metal"))
    check(len(kits)==1,"expected the reviewed Metal 32023 headers")
    for name,pin in HEADERS.items():
        root = kits[0] if name.startswith("metal_") else framework
        check(digest((root/name).read_bytes())==pin,"different SDK header "+name)


def edit(text,old,new):
    check(text.count(old)==1,"unexpected template "+old)
    return text.replace(old,new)


def shader(helper):
    head,control = (HERE/"project_hot.metal").read_text().split("// @KERNEL_BEGIN\n")
    head = edit(head,"  // @PINNED_HELPER","  // MLX NAX fragment helper, Copyright © 2025 Apple Inc.\n"+helper)
    control = edit(control,"seed = tile & 7u;","seed = coord.x & 7u;")
    control = edit(control,"seed * 16u + r","seed * 64u + subgroupNo * 16u + r")
    candidate = (HERE/"project_collective.metal").read_text()
    pieces = [head]
    for role,n in (("proj",64),("qk",32),("pv",128)):
        trans = role!="pv"
        common = {"@LEFT":"bfloat" if trans else "float","@N;":str(n)+";",
                  "@TRANSPOSE":"true" if trans else "false"}
        decl,step,store = base["sections"](helper,n,False)
        code = control
        for key,value in {**common,"@NAME":role+"_helper","  // @DECLARE":decl,
                          "      // @STEP":step,"  // @FINISH":store}.items():
            code = edit(code,key,value)
        pieces.append(code)
        cols = n if trans else 32
        init,accumulate,finish = [],[],[]
        for panel in range(n//cols):
            offset = 0 if trans else panel*cols
            init.append(f"""  auto c{panel} = op.get_destination_cooperative_tensor<A,B,float>();
  STEEL_PRAGMA_UNROLL
  for (ushort i = 0; i < c{panel}.get_capacity(); ++i)
    if (c{panel}.is_valid_element(i)) c{panel}[i] = 0.0f;""")
            accumulate.append(f"""      B right{panel}(b + s*n*16 + {offset}, BX{{}}, metal::array<int,2>{{1,{16 if trans else n}}});
      op.run(left, right{panel}, c{panel});""")
            finish.append(f"""  C dest{panel}(result + coord.x*64*n + {offset}, CX{{}}, metal::array<int,2>{{1,n}});
  c{panel}.store(dest{panel});""")
        code = candidate
        for key,value in {"@NAME":role+"_collective","@LEFT":common["@LEFT"],"@N,":str(n)+",",
                          "@COLS":str(cols),"@TRANSPOSE":common["@TRANSPOSE"],
                          "@RIGHT_EXTENTS":"16,cols" if trans else "cols,16",
                          "  // @INIT":"\n".join(init),"      // @ACCUMULATE":"\n".join(accumulate),
                          "  // @STORE":"\n".join(finish)}.items():
            code = edit(code,key,value)
        pieces.append(code)
    text = "\n".join(pieces)
    check("@" not in text and text.count("execution_simdgroups<4>")==3 and
          text.count("op.run(left,")==6,"wrong collective scope")
    return text.encode()


def host():
    original = (HERE/"project_hot.mm").read_text()
    # The old benchmark had a distinct RHS for every 16-row group.
    # Here all four groups have different left rows but share one RHS.
    text = edit(original,"s.tiles % 8 == 0","s.tiles % 32 == 0")
    text = edit(text,"i/16*s.n","i/64*s.n")
    check(text.count("8*16")==5,"unexpected fixture sizes")
    text = text.replace("8*16","8*64")
    text = edit(text,"require([device.name", """require([device supportsFamily:MTLGPUFamilyApple10] &&
                    device.maxThreadgroupMemoryLength>=16384, "unsupported device");
            require([device.name""")
    text = edit(text,"pipelines[m].maxTotalThreadsPerThreadgroup>=128,",
                """pipelines[m].maxTotalThreadsPerThreadgroup>=128 &&
                pipelines[m].staticThreadgroupMemoryLength<=device.maxThreadgroupMemoryLength,""")
    return text.encode()


def settings():
    conf = base["settings"]()
    for s in conf["shapes"]:
        s.update(groups=s["tiles"]//4,rows_per_group=64,
                 columns_per_collective=32 if s["prefix"]=="pv" else s["n"])
        check(s["groups"]%8==0 and s["k"]%32==0,"fixture misalignment")
    return dict(conf,methods=METHODS,steps_k=16,scope_simdgroups=4,
                fixture="8 shared RHS matrices, each with 64 distinct LHS rows. Repeat two K16 blocks.")


def manifest(files):
    check(set(files)=={"host.mm","cases.h","hot.metal","build.sh"},"unexpected stage")
    check(all(digest((HERE/name).read_bytes())==v for name,v in PINS.items()),"changed original probe")
    return dict(version=1,headers=HEADERS,original=PINS,parents=base["PINS"],
                helper=base["HELPER"],settings=settings(),
                inputs={name:digest((HERE/name).read_bytes()) for name in (
                    "project_collective_stage.py","project_collective.metal")},
                staged={name:digest(data) for name,data in files.items()})


def generate(helper):
    cases = edit(base["case_file"]().decode(),'"persistent"','"collective"')
    files = {"hot.metal":shader(helper),"cases.h":cases.encode(),
             "host.mm":host(),"build.sh":base["BUILD"].encode()}
    return files,encode(manifest(files))


def stage(output,source):
    sdk_check()
    files,registration = generate(base["helper"](source))
    output.mkdir(mode=0o700,parents=True)
    for name,data in {**files,"manifest.json":registration}.items():
        with (output/name).open("xb") as f:
            f.write(data)
    print(digest(registration),digest(files["hot.metal"]))


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--source",type=Path,default=Path("sourcem5attnl"))
    args = p.parse_args()
    stage(args.output,args.source)
