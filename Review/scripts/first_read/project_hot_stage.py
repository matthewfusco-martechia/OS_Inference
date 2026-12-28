"""Prepare a separate synthetic cooperative tensor experiment from private pbench.

python3 -I -B -S "$SRC/project_hot_stage.py" "$HOT"
No model, app or existing engine source is written. Keep the staged Metal private.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PINS = {
    "M5PackedSource.swift":"af309b2600f33522a3c5b86a11dd6c46f2f1b622192dad2221e9f1fb0d6b8a9b",
    "M5AttentionNextSource.swift":"7f15d58f1b7c5bd3102eec0241b3c75833956e56d8e2787415ee6851f2a2e040",
}
HELPER = "6da6be0cc180cfb1faffa5d31147e73d31485e0c5d5bc6c83e0892bcb4b7d8b2"
METHODS = ["helper","persistent"]
ORDER = [0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0]
SHAPES = [
    # name, entry, columns, K, independent output tiles
    ("proj5120","proj",64,5120,8192),
    ("down17408","proj",64,17408,2048),
    ("qk128","qk",32,128,8192),
    ("pv32","pv",128,32,4096),
    ("qk_chain4096","qk",32,4096,16384),
    ("pv_chain4096","pv",128,4096,4096),
]
BUILD = '''#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -e bench && test ! -L bench || exit 1
xcrun clang++ -std=c++20 -O3 -fobjc-arc -fblocks -mmacosx-version-min=26.0 \\
    host.mm -framework Foundation -framework Metal -o bench
'''


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def settings():
    return dict(methods=METHODS,order=ORDER,simd_width=32,threads=128,distinct_seeds=8,
                shapes=[dict(name=name,k=k,n=n,tiles=tiles,m=16,prefix=prefix,
                             lhs="fp32" if prefix=="pv" else "bf16",rhs="bf16",accumulator="fp32",
                             transpose_rhs=prefix!="pv",useful_ops_per_dispatch=2*16*n*k*tiles)
                        for name,prefix,n,k,tiles in SHAPES])


def helper(directory):
    parts = []
    for name,pin in PINS.items():
        raw = (directory/name).read_bytes()
        check(digest(raw)==pin,"Changed installed header "+name)
        source = raw.decode()
        start = source.index("METAL_FUNC static constexpr void mma(")
        i = source.rindex("  template <",0,start)
        part = source[i:source.index("\n  }",start)+4]
        check(digest(part.encode())==HELPER,"Wrong helper")
        parts.append(part)
    check(parts[0]==parts[1],"Different projection and attention helpers")
    return parts[0]


def sections(h, n, persistent):
    # Both variants execute the same chains in the same order for every
    # 16-channel K step. Only the lifetime of accumulator storage changes.
    pairs = range(0,n//16,2)
    if not persistent:
        return "", "\n".join(
            f"      HotFrag::mma(accum[{p}], accum[{p+1}], aa[s], metal::false_type{{}},\n"
            f"                   bb[s][{p}], bb[s][{p+1}], metal::bool_constant<transpose_b>{{}});"
            for p in pairs), ""
    a = h.index("    constexpr auto desc")
    b = h.index("    auto ct_c =",a)
    c = h.index("    // Load A in",b)
    decl = ["  constexpr bool transpose_a = false;", h[a:b].rstrip()]
    step,finish = [],[]
    for p in pairs:
        dst = "ct_c"+str(p//2)
        decl.append(h[b:c].replace("ct_c =",dst+" =").rstrip())
        decl.append(f"""    STEEL_PRAGMA_UNROLL
    for (short i=0; i<16; ++i) {dst}[i] = 0.0f;""")
        step.append(f"""      STEEL_PRAGMA_UNROLL
      for (short i=0; i<8; ++i) ct_a[i] = aa[s][i];
      STEEL_PRAGMA_UNROLL
      for (short i=0; i<8; ++i) {{
        ct_b[i] = bb[s][{p}][i];
        ct_b[8+i] = bb[s][{p+1}][i];
      }}
      gemm_op.run(ct_a, ct_b, {dst});""")
        finish.append(f"""  STEEL_PRAGMA_UNROLL
  for (short i=0; i<8; ++i) {{
    accum[{p}][i] = {dst}[i];
    accum[{p+1}][i] = {dst}[8+i];
  }}""")
    return tuple("\n".join(section) for section in (decl,step,finish))


def metal(h):
    head,template = (HERE/"project_hot.metal").read_text().split("// @KERNEL_BEGIN\n")
    check(head.count("  // @PINNED_HELPER")==1,"Misplaced helper")
    parts = [head.replace("  // @PINNED_HELPER","  // MLX NAX fragment helper, Copyright © 2025 Apple Inc.\n"+h)]
    for prefix,n in dict.fromkeys((prefix,n) for _,prefix,n,_,_ in SHAPES):
        for method in METHODS:
            decl,step,finish = sections(h,n,method=="persistent")
            body = template
            for key,val in {"@NAME":prefix+"_"+method,"@N":str(n),
                            "@TRANSPOSE":"false" if prefix=="pv" else "true",
                            "@LEFT":"float" if prefix=="pv" else "bfloat",
                            "  // @DECLARE":decl,"      // @STEP":step,"  // @FINISH":finish}.items():
                check(body.count(key)==1,"Unexpected template "+key)
                body = body.replace(key,val)
            check("@" not in body,"Unexpanded marker")
            parts.append(body)
    return "\n".join(parts).encode()


def case_file():
    quote = json.dumps
    rows = [f'    {{"{name}","{prefix}",{n},{k},{tiles},{quote(prefix=="pv")}}},'
            for name,prefix,n,k,tiles in SHAPES]
    return ("static constexpr Shape cases[]={\n"+"\n".join(rows)+"\n};\n"+
            "static constexpr const char *methods[]={"+",".join(map(quote,METHODS))+"};\n"+
            "static constexpr unsigned order[]={"+",".join(map(str,ORDER))+"};\n").encode()


def manifest(files):
    check(set(files)=={"hot.metal","cases.h","host.mm","build.sh"},"Incomplete stage")
    return dict(version=1,parents=PINS,helper_sha256=HELPER,settings=settings(),
                inputs={name:digest((HERE/name).read_bytes()) for name in
                        ("project_hot_stage.py","project_hot.metal","project_hot.mm")},
                staged={name:digest(data) for name,data in files.items()})


def stage(output,source):
    files = {"hot.metal":metal(helper(source)), "cases.h":case_file(),
             "host.mm":(HERE/"project_hot.mm").read_bytes(), "build.sh":BUILD.encode()}
    info = encode(manifest(files))
    output.mkdir(mode=0o700,parents=True)
    for name,data in files.items():
        (output/name).write_bytes(data)
    (output/"manifest.json").write_bytes(info)
    return digest(info)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--source",type=Path,default=Path("sourcem5attnl"))
    args = p.parse_args()
    print(stage(args.output,args.source))
