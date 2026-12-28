"""Stage a final-token memory diagnostic from the existing Metal profiler.

    python3 -I -B -S "$SRC/project_tail_stage.py"
    for b in m5tails m5taill; do bash "build$b.sh" "$b"; done

No control, prior source, header, binary, command limit or graph boundary
within the measured multi-row stages is changed. Requires the original
pbench Metal profiler to be present. Staging refuses existing destinations.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
PINS = {
    "project_gpu_run.py": "3e6f2e173e624bc420d7791770e5b9a6643e24e3200369c39321ac7ca4a8b346",
    "project_gpu_stage.py": "215220e575f11c6a09233ccfced87ed862e8b32562bf0483ac04c8e8600a3be0",
    "project_gpu_verify.py": "4364843349dc870604eaf3f22e23c4277db27cfb6eecec74fdbfdc8b5b4433ca",
}
for key, pin in PINS.items():
    if sha256((HERE/key).read_bytes()).hexdigest() != pin:
        raise ValueError("Changed profiler " + key)
parent = runpy.run_path(str(HERE/"project_gpu_run.py"))
check, digest, encode = (parent[k] for k in ("check", "digest", "encode"))
NAMES = {8192: "m5tails", 32704: "m5taill"}
MARK = "project_tail_stage.json"


def change(text, old, new):
    check(text.count(old) == 1, "Unexpected source boundary " + old[:45])
    return text.replace(old, new)


def inputs(root):
    # Includes all benchmark source pins, Cmlx.o, control binaries, original
    # stage receipt, Metal bridge and each Swift file and build script.
    builds = parent["plan"](root)["builds"]
    receipt = json.loads((root/"project_gpu_stage.json").read_bytes())
    module = root/parent["base"]["MODULE"]
    check(module.is_dir() and not module.is_symlink(), "Unexpected profiler headers")
    paths = sorted(module.rglob("*"))
    check(not any(path.is_symlink() for path in paths), "Symbolic link in header set")
    headers = {str(path.relative_to(root)):digest(path) for path in paths
               if path.is_file() and path.parent != module}
    check(sha256(encode(headers)).hexdigest() == receipt["headers"], "Changed MLX headers")
    return builds, receipt


def generate(root):
    _, receipt = inputs(root)
    data = {}
    for n, name in NAMES.items():
        prior = parent["base"]["NAMES"][n]
        src = "source"+prior
        files = {Path(k).name:(root/k).read_text() for k in receipt["staged"] if Path(k).parent == Path(src)}
        check(set(files) == {p.name for p in (root/src).glob("*.swift")}, "Different prior files")
        files["ProjectGPU.swift"] = change(files["ProjectGPU.swift"], "    private var valid = true",
                                            "    private var valid = true\n"+(HERE/"project_tail.swift").read_text())
        text = files["PromptReader.swift"]
        hook = "    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {"
        text = change(text, hook, hook+"\n        BalanceMeter.terminal?.finalInput(self, keys, values)")
        anchor = "        let output = withPreparedCache(promptCache, lengths: rem.sequenceLengths) {"
        text = change(text, anchor, "        try meter.beginFinal(profileStart, rem.tokens.size)\n"+anchor)
        text = change(text, "        eval(tensors)", "        eval(tensors)\n        try meter.endFinal()")
        files["PromptReader.swift"] = change(text, "        try meter.emit(profileEnd)",
                                              "        try meter.emit(profileEnd)\n        try meter.emitFinal()")
        script = (root/("build"+prior+".sh")).read_text()
        script = change(script, 'test "$bin" = "'+prior+'"', 'test "$bin" = "'+name+'"')
        script = change(script, src+"/*.swift", "source"+name+"/*.swift")
        data["build"+name+".sh"] = script.encode()
        data.update({"source"+name+"/"+k:txt.encode() for k,txt in files.items()})
    manifest = dict(parent=parent["RECEIPT"], sources={k:digest(HERE/k)
                    for k in (*PINS, "project_tail_stage.py", "project_tail.swift")},
                    staged={k:sha256(blob).hexdigest() for k,blob in data.items()})
    data[MARK] = encode(manifest)
    return data


def stage(root, dest):
    data = generate(root)
    for k in [*NAMES.values(), *{p.split("/")[0] for p in data}]:
        check(not (dest/k).exists() and not (dest/k).is_symlink(), "Existing output " + k)
    for k, blob in data.items():
        path = dest/k
        path.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
        with path.open("xb") as f:
            f.write(blob)
    return digest(dest/MARK)


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--output", type=Path, help="New scratch directory for offline syntax review")
    args = ap.parse_args()
    print(stage(args.root.resolve(), (args.output or args.root).resolve()))
