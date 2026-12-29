"""Source-only assembly of an isolated half/BF16 operator screen."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import runpy
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "scripts/first_read"
MIX = HERE.parent / "ProjectMixedIssue"
DEP = ROOT.parent / "project-interactive-check/Apps/BaselineBench/.build/xcode/SourcePackages/checkouts/mlx-swift/Source/Cmlx/mlx-generated"
VENDOR = {"gemm_nax.cpp":"63de30902ddc645470bf642916eaa06f1b36b36d27c12c1f8722dbe77cd72b1a",
          "steel_attention_nax.cpp":"9e6c244057703162e9ec14cacff27b0066b5a488b76375fca67b11a2394b61f4"}
PINS = {"probe.py":"93904fc448545341dffa5895108a5495659431e89af788b0c32d50bcc0e2b2fd",
        "stage.py":"7a5b13dafb058b2f333d665b10a84924dfef555d63ebc12821bc7e46b35c79e4",
        "host.mm":"56f0d7691908959602b9db6929f3e7effacfdea7fe7f94dd4a34b745931f8854",
        "classic.metal":"469d4188c2cb9460a189a0a53c132ba97194dc3c9dab6540a6fb0a2adf9d70f6"}
AC = "5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246"
PROGRAM = "283441694221a67a05a4d7e0efec4babbf7de5c732f423573fa723d932ddd23d"


def check(cond, message):
    if not cond:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def read(p, pin=None):
    check(p.is_file() and not p.is_symlink(), "missing file "+p.name)
    b = p.read_bytes()
    check(pin is None or sha(b)==pin, "changed "+p.name)
    return b


for k,v in PINS.items():
    read(MIX/k,v)
D = SimpleNamespace(**runpy.run_path(str(MIX/"probe.py")))
F = SimpleNamespace(**runpy.run_path(str(HERE/"proof.py")))
for k,v in D.S["PINS"].items():
    read(SRC/k,v)
H = SimpleNamespace(**runpy.run_path(str(SRC/"project_hot_stage.py")))
enc = D.enc
HEADERS = {k:v for k,v in D.S["HEADERS"].items() if ".framework/" in k}
BUILD = D.S["BUILD"].replace(b"test ! -e bench",b'test "$OS_REQUIRE_POWER" = 1 || exit 1\ntest ! -e bench')
SHAPES, TIMED = H.SHAPES, (0,1,4,5)
ORDER = [(0,0),(0,1),(1,0),(1,1)]
for i in range(8):
    for mode in ((0,1) if i%2==0 else (1,0)):
        ORDER.extend((mode,a) for a in H.ORDER[2*i:2*i+2])


@lru_cache(None)
def archive():
    base = ROOT/"docs/prefill"
    hist = [json.loads(line) for line in read(base/"project-cycle/evidence/hot-01/records/trials.jsonl",
                                                D.S["TRIALS"]).splitlines()]
    check([r["name"] for r in hist] == [s[0] for s in SHAPES] and
          all(r["source"] == D.S["PARENT"] for r in hist),"arithmetic witness")
    ac = json.loads(read(base/"project-cycle2/evidence/ac-02/verified.json",AC))
    return [[r["dyadic"],r["mixed"]] for r in hist], ac["lengths"]


def shader(folder):
    matched = []
    for name,pin in VENDOR.items():
        text = read(folder/name,pin).decode()
        start = text.index("METAL_FUNC static constexpr void mma(")
        p = text[text.rindex("  template <",0,start):text.index("\n  }",start)+4]
        check(sha(p.encode()) == H.HELPER and sha(H.metal(p)) == D.S["PARENT"], "hot helper")
        matched.append(p)
    check(matched[0] == matched[1],"different helpers")
    head = H.metal(matched[0]).decode().split("kernel void proj_helper(")[0]
    limits,body = read(HERE/"panels.metal").decode().split("// @ENTRY\n")
    body,load = body.split("// @READ\n")
    load,guard = load.split("// @GUARD\n")
    guard,dot = guard.split("// @DOT\n")
    dot,store = dot.split("// @WRITE\n")
    pieces = [head,limits,read(MIX/"classic.metal").decode().split("// @CAST\n")[1]]
    plain = dot.replace("@X","a[s]").replace("@W","b[s]")
    alt = dot.replace("@X","x").replace("@W","w")
    for prefix,n in [("proj",64),("qk",32),("pv",128)]:
        pv = prefix=="pv"
        for method in ("audit","hot","stream"):
            for arm in (0,1):
                audit,hot = method=="audit",method=="hot"
                right = "half" if hot and arm else "bfloat"
                once = ("STEEL_PRAGMA_UNROLL\n  for (short s=0; s<2; ++s) {\n"
                        "    const uint base = uint(s)*16u;\n"+load.replace("@PITCH","32u")+"  }\n")
                each = "const uint base = step*16u;\n"+load.replace("@PITCH","k")
                if arm and not hot:
                    pv_guard = """const uint bits = as_type<uint>(a[s][i]) & 0x7fffffffu;
    if (bits != 0u && ((bits >> 23) < 79u || (bits >> 23) > 175u)) lo = 1;"""
                    op = (guard.replace("@MIN","0" if pv else "-8").replace("@MAX","0" if pv else "8")
                          .replace("// @LIMIT_LEFT",pv_guard if pv else "hx_limit(a[s][i], true, lo, hi);")
                          .replace("@EXACTLEFT","float" if pv else "half")
                          .replace("@RECODE_LEFT","a[s][i]" if pv else "hx_recode(a[s][i], shift)")
                          .replace("// @HALF",alt).replace("// @BF",plain))
                else:
                    op = plain
                out = store.replace("@OFFSET","(step*8u+tile)" if audit else "tile")
                route = ("outcome" if audit else "k/16u" if hot else "converted") if arm else "0u"
                out = out.replace("@ROUTE",route)
                kernel = body
                for mark,value in {
                    "@NAME":f"hx_{prefix}_{method}_{arm}", "@LEFT":"float" if pv else right,
                    "@RIGHT":right,"@TRANSPOSE":"false" if pv else "true","@N":str(n),
                    "// @ONCE":once if hot else "", "// @EACH":"" if hot else each,
                    "// @OP":op,"// @TRACE":out if audit else "", "// @OUT":"" if audit else out
                }.items():
                    check(mark in kernel, "missing marker "+mark)
                    kernel = kernel.replace(mark,value)
                pieces.append(kernel)
    program = "\n".join(pieces).encode()
    check(b"@" not in program and program.count(b"kernel void ")==19 and
          program.count(b"simd_max(lo)")==6, "shader assembly")
    return program


@lru_cache(None)
def data():
    prior,_ = archive()
    raw = bytearray()
    header = ["struct Case { const char* prefix; unsigned n,k,tiles,offset[6]; const char* prior[2]; };",
              "constexpr Case shapes[] = {"]
    for j,(_,prefix,n,k,tiles) in enumerate(SHAPES):
        offsets = []
        for z in range(6):
            offsets.append(len(raw))
            raw.extend(F.fixture(n,z)[0] if z < 5 else F.preconverted(n))
        header.append('{"%s",%d,%d,%d,{%s},{"%s","%s"}},'%(prefix,n,k,tiles,
                      ",".join(map(str,offsets)),*prior[j]))
    header.extend(["};", "constexpr unsigned order[][2]="+cpp(ORDER)+";",
                   "constexpr unsigned measured[]="+cpp(TIMED)+";",
                   "constexpr unsigned routes[][5][2]="+cpp([[F.fixture(s[2],j)[1]
                       for j in range(5)] for s in SHAPES])+";",
                   f'constexpr const char *fixtureHash="{sha(raw)}";'])
    return ("\n".join(header)+"\n").encode(),bytes(raw)


def cpp(value):
    return json.dumps(value).replace("[","{").replace("]","}")


def host():
    # Reuse the same padded allocation, pipeline guards, digest and exception handling.
    old = read(MIX/"host.mm",PINS["host.mm"]).decode()
    prefix = old.split("static void fill(")[0]
    finish = old[old.index("static void finish("):old.index("static bool audit(")]
    main = old[old.index("int main()"):].replace("mixed issue check","half operand check")
    main = main.replace('"OS_LOCAL_M5_QUEUE"','"OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER"')
    return prefix.encode()+finish.encode()+read(HERE/"body.mm")+b"\n"+main.encode()


def files():
    header,raw = data()
    return {"host.mm":host(), "plan.h":header, "fixtures.bin":raw, "build.sh":BUILD}


def manifest():
    return enc(dict(schema=1, hot=D.S["PARENT"], archive=D.S["TRIALS"], ac=AC, helper=H.HELPER,
        parents=PINS, templates=D.S["PINS"], vendor=VENDOR, sdk=HEADERS,
        sources={k:sha(read(HERE/k)) for k in ("proof.py","stage.py","probe.py","panels.metal","body.mm")},
        staged={"half.metal":PROGRAM, **{k:sha(v) for k,v in files().items()}}))


def sdk():
    for name,pin in HEADERS.items():
        root = Path("/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks")
        read(root/name,pin)


def stage(dest,source):
    sdk()
    metal = shader(source)
    check(sha(metal)==PROGRAM, "shader drift")
    m = manifest()
    dest.mkdir(mode=0o700)
    for name,raw in {**files(),"half.metal":metal,"manifest.json":m}.items():
        with (dest/name).open("xb") as f:
            f.write(raw)
    return sha(m)
