"""Build the synthetic source bundle in memory. No compiler or model access."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
SQ = HERE.parent / "ProjectSquare"
PARENTS = {
    "stage.py":"e8f86c802866730fd7ac672a538ac9858eef0cecb6da72ed391872448d59d8e7",
    "square.metal":"39dd78b164d3a7594f327b7701ff89a9b1aefe5d2c7981c6c64586d44b4e9afd",
    "run.py":"9b8379d94d1daae78ba34ddbdebe89cf483cd7b9cfa4e3d79aec4f7e1ba326b7",
}
HEADERS = {
    "MetalPerformancePrimitives.h":"cbbb0400a4f96d343135ec87c719ce01ca5fe29b56a6e9b54ba86d308e667350",
    "MPPTensorOpsConvolution2d.h":"2872f797d8c5d4553fd8687ca9e00db214323f5d58bc4620ea3719956c645115",
    "__impl/MPPTensorOpsConvolution2dImpl.h":"6b9fc38f6b758272f876c828b3ce393bcebb18d93a2b61cdd7657f3c166c89cd",
}
if any(sha256((SQ/k).read_bytes()).hexdigest()!=v for k,v in PARENTS.items()):
    raise ValueError("Changed square baseline")
old = runpy.run_path(str(SQ/"run.py"))
base = old["gen"]
edit, check, digest, encode = (base[k] for k in ("edit","check","digest","encode"))
ARMS = ["rect","point","helper"]
MOTIFS = [[0,7,8],[7,8,9],[0,15,8],[0,8,16],[8,15,16],[15,16,24],[16,23,31]]
# Retain the exact parent case sizes, slot IDs and pair orders.
SHAPES = base["settings"]()["shapes"]


def sdk_check():
    base["sdk_check"]()
    framework = base["shared"]["SDK"]/"System/Library/Frameworks/MetalPerformancePrimitives.framework/Headers"
    for name,pin in HEADERS.items():
        check(digest((framework/name).read_bytes())==pin, "Unexpected MPP header "+name)


def settings():
    return dict(shapes=SHAPES, order=base["ORDER"], validation=[2,0,1], methods=ARMS,
                fixtures=["dyadic","cancellation","mixed"], motifs=MOTIFS, seeds=8,
                macro_tile=[64,64], kernel=[1,1], channel_step=16, distinct_k=32,
                threadgroup=128, width=32, shared_bytes=8192, inputs="bf16", carry="fp32",
                op=["matmul2d 16x32x16 pairs","convolution2d 64x64x16 NHWC HWIO"])


def host():
    text = base["host"]().decode()
    text = edit(text, "struct Shape {", """// Emit only a fixed code for the last acquired phase.
static int phase = 20;
struct Shape {""")
    text = edit(text, "auto library =", r"""std::printf("[\"point-v1\",\"%s\"]\n",hash.c_str());
            std::fflush(stdout);
            phase = 21;
            auto library =""")
    text = edit(text, "Pipeline pipelines[3];", "phase = 22;\n    Pipeline pipelines[3];")
    text = edit(text, "auto allocate =", "phase = 23;\n    auto allocate =")
    text = edit(text, "return 1;", "return phase;")
    text = edit(text, "std::array<std::string,2> checksums;\n    NSMutableArray *times = [NSMutableArray array];",
                "int fixture = 0;")
    text = edit(text,"if (capture) {","phase = 24;\n            if (capture) {")
    # The reference digest covers the eight unique seed tiles. The parent
    # memcmp checks *all* repeated tiles before an event can be reported.
    text = edit(text,"if (timed) [times addObject:@[@(method),@(gpu),@(host)]];",r"""phase = 25;
            auto h = digest(reference.data(), reference.size()*sizeof(float));
            require(std::printf("[%u,%d,%u,%u,\"%s\",%lld,%llu]\n",
                        s.k,timed?3:fixture,method,words,h.c_str(),(long long)gpu,
                        (unsigned long long)host)>0 && std::fflush(stdout)==0,"output");
            phase = 23;""")
    i = text.index("    for (int mixed = 0;")
    j = text.index("\n}\n\nstatic bool flag",i)
    motifs = ",".join("{"+",".join(map(str,x))+"}" for x in MOTIFS)
    text = text[:i] + ("""    constexpr unsigned triplet[7][3] = {@MOTIFS};
    for (; fixture < 3; ++fixture) {
        fill(a,8*64*32,true,fixture!=0,false);
        fill(b,8*64*32,false,fixture!=0,false);
        if (fixture==1) {
            // Keep the eighth seed dense. Straddle K8 and K16 in the rest.
            for (unsigned i=0; i<7*64*32; ++i) {
                unsigned row=i/32, k=i%32;
                auto t = triplet[row/64];
                float v = k==t[0] ? 4096.f : k==t[2] ? -4096.f :
                          k==t[1] ? (1+row%4)*0x1p-13f : 0.f;
                a[i] = (row&4) ? -v : v;
                b[i] = ((row&1) ? -1.f : 1.f)*(1+(row%7)*0x1p-7f);
            }
        }
        if (fixture==0) reference=exact(s,a,b);
        execute(2,false,fixture!=0);
        execute(0,false,false);
        execute(1,false,false);
    }
    for (unsigned m : order) execute(m,true,false);""").replace("@MOTIFS",motifs) + text[j:]
    check(text.count("std::memcmp(")==1 and "newLibraryWithSource" in text and
          "std::memset(c, 0xff" in text and "checksums" not in text and
          "reference.assign(c, c + 8*64*s.n)" in text,"Changed validation path")
    return text.encode()


def generate(helper):
    files,_ = base["generate"](helper)
    check(digest(files["hot.metal"])==old["MSL"],"Wrong source helper or square baseline")
    files["hot.metal"] = edit(files["hot.metal"].decode(), base["kernel"]("square"),
                              (HERE/"point.metal").read_text()).encode()
    files["cases.h"] = edit(files["cases.h"].decode(),'"square"','"point"').encode()
    files["host.mm"] = host()
    check(files["hot.metal"].count(b"kernel void ")==3,"Wrong operator list")
    manifest = dict(schema=1,parents=PARENTS,controls=base["PINS"],msl_parent=old["MSL"],
                    headers={**base["shared"]["HEADERS"],**HEADERS},settings=settings(),
                    sources=base["hot"]["PINS"],helper=base["hot"]["HELPER"],
                    generator={k:digest((HERE/k).read_bytes()) for k in ("stage.py","point.metal")},
                    staged={k:digest(v) for k,v in files.items()})
    return files,encode(manifest)


def dry(source):
    sdk_check()
    return generate(base["hot"]["helper"](source))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,type=Path)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry",action="store_true")
    g.add_argument("--stage",type=Path)
    a=p.parse_args()
    files,manifest=dry(a.source)
    if a.stage:
        a.stage.mkdir(mode=0o700)
        for k,data in {**files,"manifest.json":manifest}.items():
            with (a.stage/k).open("xb") as f:
                f.write(data)
    print(digest(manifest),digest(files["hot.metal"]))
