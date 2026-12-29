"""Read-only 8K G64 pair render. No build, dispatch, app hook or source writes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "Sources/OscillaEngine/"
METAL = "Metal/MetalBackend.mm"
OPEN = "#if defined(OS_PROJECT_PAIRED_DECODE) && OS_PROJECT_PAIRED_DECODE == 1\n"
CLOSE = "#endif // OS_PROJECT_PAIRED_DECODE\n"
PINS = {
    "Backend.hpp": "e1ad7e0247922c9e592038438853f274e261edb30d210a697981c7dc5b95536c",
    "Engine.cpp": "855a36323653e9f8be6705763ac4dae2a32e29d4886b0b7c92782ce19b2b0d5d",
    "ProjectPrefix.cpp": "df2f6ac0c55969d00c2c281f29db6140c87fac309aa163cfbeb8136a72ea923d",
    METAL: "ab5e01fed3e5d182209bdfb7639af682331743c9273ecf4d0eb34e5b44674a16",
    "Metal/WideNorm.hpp": "c68543bba023b3fe4868ce2acd2e1b65cbc02c5f1b294c3b439b20c8cf05b4c6",
    "Metal/LongContext.hpp": "7a001f5cb98c58af5a7bfb7d172794cf451b231507006e8a9cfe1a4ce196937c",
    "Metal/ProjectAttention.hpp": "851df1facb2bb055c9e5e81a77a36446a63e67850c100e2e9288cb600378395f",
    "ProjectBudget.cpp": "42c726c7640864665ac12709060c558f2cab381c5113d9056406f6ba34ec6012",
    "Checkpoint.mm": "3280fce6bbbe88e6f92497e2ff22f773d4c86981d94319d6f720aeb16c9c12cc",
    "include/OscillaEngine.h": "c75e7cb40e18e1272fbc78d366019d82deb270c99f919fed4dd5f67a3b0aa1b4",
    "include/OscillaProjectBudget.h": "d3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98",
}
KERNELS = "09bfa47c426151336c1acc03dc2a51e21733a9345eaf6f568d91a8ab046b8740"
STEP = "06d0f322977d4d6d3da102d88b8eab9063c4bd8c372e5d566f4582dc6e33e52e"
CHANGED = ("Backend.hpp", "Engine.cpp", "ProjectPrefix.cpp", METAL)
TEMPLATES = ("Pair.hpp.in", "Engine.cpp.in", "Prefix.cpp.in", "Pair.mm.in")


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inventory(files):
    return sha("".join(f"{k} {sha(files[k])}\n" for k in sorted(files)).encode())


def sources(root):
    root = Path(root)
    kernels = root / "Sources/OscillaKernels/Metal"
    need(inventory({p.name: p.read_bytes() for p in kernels.glob("*.metal.swift")}) == KERNELS,
         "unreviewed Metal kernels")
    return {name: (root / BASE / name).read_bytes() for name in PINS}


def chunk(data, first, end):
    need(data.count(first) == 1 and data.count(end) == 1 and
         data.index(first) < data.index(end), "ambiguous stock boundary")
    return data[data.index(first):data.index(end)]


def stock(metal):
    scratch = chunk(metal, "        x = allocate(", "\n    }\n    void compile(")
    submit = chunk(metal, "void MetalBackend::submit(", "\n} // namespace\n")
    encoder = chunk(submit, "        unsigned s = step % ring;", "\n        commands[s] = cb;")
    command = "        Command cb = [queue commandBuffer];\n"
    need(encoder.count(command) == 1 and encoder.endswith("[enc endEncoding];"), "command ownership")
    return scratch, encoder.replace(command, "")


def bill(scratch):
    # Only decimal literals and these named shape factors occur in stock load().
    constants = {"d":5120, "mid":17408, "qd":5120, "kd":1024,
                 "ring":3, "c.heads":40, "c.vocab":151936}
    def value(expr):
        return math.prod(int(x) if x.isdecimal() else constants[x] for x in expr.split("*"))
    fields = re.findall(r"(\w+) = allocate\(([\w.*]+)\);", scratch)
    size = {key:value(expr) for key,expr in fields}
    pages = {k:(n + 16383)//16384 * 16384 for k,n in size.items()}
    need(len(size) == len(fields) == 24 and sum(size.values()) == 11341336 and
         sum(pages.values()) == 11550720, "stock allocation drift")
    control = 2*sum(pages[k] for k in ("parameters", "tokens", "results"))
    path = HERE.parent / "ProjectBatchAdmission/step.py"
    need(sha(path.read_bytes()) == STEP, "unreviewed admission")
    quote = runpy.run_path(str(path))["charge"]("8k-g64")
    need(quote["kv_peak"] == (6144+5*2560)*46080 and quote["control_storage"] == control and
         quote["dispatch_allowed"] is False, "incompatible ledger")
    return dict(fields=size, per_lane=sum(size.values()), pair_rounded=2*sum(pages.values()),
                controls_included=control, kv_floor=quote["kv_peak"],
                kv_after_short_chat_and_renewal=quote["after_chat_with_reserve"],
                process_bound=None, dispatch_allowed=False)


def disabled(text):
    return re.sub(re.escape(OPEN)+r".*?"+re.escape(CLOSE), "", text, flags=re.S)


def transform(raw):
    need({key:sha(data) for key,data in raw.items()} == PINS, "parent digest mismatch")
    src = {name:raw[name].decode() for name in CHANGED}
    template = {n:(HERE/n).read_text(encoding="utf8").rstrip() for n in TEMPLATES}
    scratch, encoder = stock(src[METAL])
    bill(scratch)
    def insert(name, marker, addition):
        block = OPEN+addition+"\n"+CLOSE
        need(src[name].count(marker) == 1, "unexpected injection point")
        src[name] = src[name].replace(marker, block+marker)
    insert("Backend.hpp", "namespace oscilla {", "#include <array>\n#include <mutex>")
    insert("Backend.hpp", "// One backend per session.", template["Pair.hpp.in"])
    insert("Backend.hpp", "    virtual ~Backend()", """private:
    friend PairOutcome pairedReplacement(OscModel*, const PairInput&, std::shared_ptr<PairGuard>) noexcept;
    virtual PairOutcome encodeReplacement(const PairInput&, const ProjectKV&, PairGuard&) = 0;
public:""")
    insert("Engine.cpp", "bool oscilla::projectDecode(", template["Engine.cpp.in"])
    insert("ProjectPrefix.cpp", "bool osc_generate_project(", template["Prefix.cpp.in"])
    insert(METAL, "    void submit(uint32_t position, uint32_t step) override;",
           template["Pair.mm.in"].replace("@ALLOCATIONS@", scratch).replace("@ENCODER@", encoder))
    need(all(disabled(text).encode() == raw[key] for key,text in src.items()), "off-path drift")
    return {BASE+name:src[name].encode() for name in CHANGED}


def render(root=ROOT):
    """Return only the four overlaid translation inputs in memory."""
    return transform(sources(root))


def review(root=ROOT):
    raw = sources(root)
    files = transform(raw)
    scratch, encoder = stock(raw[METAL].decode())
    return dict(schema=1, stage=inventory({p:(HERE/p).read_bytes() for p in (*TEMPLATES,"stage.py")}),
                parent=inventory(raw), kernels=KERNELS, admission=STEP, generated=inventory(files),
                files={k:sha(v) for k,v in files.items()}, encode_body=sha(encoder.encode()),
                allocation=bill(scratch), permission=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    print(json.dumps(review(ap.parse_args().root), sort_keys=True))
