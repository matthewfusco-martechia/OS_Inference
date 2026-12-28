"""Stage a single-layer, four-session replay of a disposable synthetic capture.

    python3 -I -B -S Research/ProjectAttentionReplay/stage.py DEST [--engine ROOT]

No model, input vector or compiled binary is accessed by this script.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = ROOT/"scripts/project"
PINS = {
    "grouped_decode_stage.py":"7c5b69fd791fae2885dcf6f0fec79f94ba0e7d2a9bfa77970bc51ddebb7dbeb8",
    "grouped_decode.mm":"16ab122a40247010a33ccb2b0087df4ebc7ec1057acf46b29a9d38b905cb538f",
    "grouped_decode.metal":"503e99e470cac9a28be1d0d41df7c9293b1783c7bbf5469eb01e034fb6a9a0be",
}
SOURCE = "4539501e7818943afca43ce5df6c6f8480b70422524c8f9aa5448972f31922af"
ORIGINAL = "1641cd920850d8b07093ff538cb4111fb78d6191821c6a01b85ae6556353d70d"
ORDER = [0,1,1,0]*4


def digest(data):
    return sha256(data).hexdigest()


def check(ok,message):
    if not ok:
        raise ValueError(message)


def runtime():
    # Reuse the original route checks, pitch, stock and batched GPU
    # bindings, two-pass merge and timer. No synthetic generator survives.
    text = (PARENT/"grouped_decode.mm").read_text()
    text = text[:text.index("static void experiment(")]
    for start,end in (("static unsigned randomWord(","// Same head-major"),
                      ("    void fill(","    void concatenate(")):
        text = text[:text.index(start)]+text[text.index(end):]
    check(text.count("static Times submit(")==1 and "randomWord" not in text,
          "unexpected runtime")
    return text


def generate(engine):
    check(all(digest((PARENT/k).read_bytes())==v for k,v in PINS.items()),"changed grouped control")
    base = runpy.run_path(str(PARENT/"grouped_decode_stage.py"))
    original = base["read"](Path(engine))
    shader = base["shaders"](original)
    config = base["config"](original["MetalBackend.mm"])
    files = {"build.sh":base["BUILD"].encode(),"cases.h":config,
             "host.mm":(PARENT/"grouped_decode.mm").read_bytes(),"decode.metal":shader}
    check(digest(shader)==SOURCE and digest(base["encode"](base["manifest"](files)))==ORIGINAL,
          "different grouped shader or dispatch")
    # Use the original step-one cases (length N+1), including 512-row
    # pitch rounding. Only timing order changes to four AB BA cycles.
    cases = [x for x in base["fixtures"]() if x["sessions"]==4 and x["scenario"]=="equal"]
    check([x["name"] for x in cases]==["8192-4-equal","32704-4-equal"],"wrong fixtures")
    src,body = config.decode().split("static constexpr Trial trials[] = {\n")
    lines = [line for line in body.splitlines() if any('"'+x["name"]+'"' in line for x in cases)]
    check(len(lines)==2,"wrong case selection")
    files["cases.h"] = (src+"static constexpr Trial trials[] = {\n"+"\n".join(lines)+
                        "\n};\nstatic constexpr unsigned order[] = {"+",".join(map(str,ORDER))+"};\n").encode()
    host = (HERE/"replay.mm").read_text()
    host = base["change"](host,"// @RUNTIME",runtime())
    host = base["change"](host,"@SHADER_SHA",SOURCE)
    files["host.mm"] = host.encode()
    manifest = dict(schema=1,parent=ORIGINAL,source=SOURCE,pins=PINS,engine=base["PINS"],
                    layer=20,cases=cases,methods=["separate","grouped"],order=ORDER,
                    inputs={name:digest((HERE/name).read_bytes()) for name in ("stage.py","replay.mm")},
                    staged={name:digest(raw) for name,raw in files.items()})
    files["manifest.json"] = base["encode"](manifest)
    return files


def stage(output,engine):
    files = generate(engine)
    output.mkdir(mode=0o700,parents=True)
    for name,payload in files.items():
        with (output/name).open("xb") as f:
            f.write(payload)
    return digest(files["manifest.json"])


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--engine",type=Path,default=ROOT)
    args = p.parse_args()
    print(stage(args.output,args.engine))
