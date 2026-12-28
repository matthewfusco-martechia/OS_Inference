"""Stage the isolated M5 Pro Metal command profiler from private pbench.

    python3 -I -B -S "$SRC/project_gpu_stage.py" --checkout "$MLX_SWIFT"
    for b in m5gpus m5gpul; do bash "build$b.sh" "$b"; done

The resolved baseline objects use mlx-swift 0.33.0. The sibling 0.33.1
checkout can supply those older Git objects without a checkout or download.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
import subprocess
import tarfile


HERE = Path(__file__).resolve().parent
PINS = {
    "balance_profile.py": "97aed1cec7a40a2e3473b0d7f33a32ec43ddc07a062141f7bfc527e60eb944e7",
    "schedule_stage.py": "e5214960c3af109a000e9d1613897236b5ca6e253779b705ce17c9a2bf535bf4",
}
for key, pin in PINS.items():
    if sha256((HERE/key).read_bytes()).hexdigest() != pin:
        raise ValueError("Changed input " + key)
base = runpy.run_path(str(HERE/"schedule_stage.py"))
balance = runpy.run_path(str(HERE/"balance_profile.py"))
check, digest, encode = (base[k] for k in ("check", "digest", "encode"))
SWIFT = "7ede4fd6d05f63305c1c0ebf4f8c1909a637c574"
MLX = "36969c094354086e15d2a327a9c50feb20b9cf11"
OBJECT = "9cea858977cc300ed47b576cd83742a50ad0f2ca0ac55ac3a5207d2e3348e0bd"
NAMES = {8192: "m5gpus", 32704: "m5gpul"}
MODULE = "project_gpu_support"


def headers(checkout):
    def git(path, *args):
        return subprocess.check_output(["git", "--no-lazy-fetch", "-C", str(path), *args])

    rev = git(checkout, "ls-tree", SWIFT, "Source/Cmlx/mlx").decode().split()
    check(rev[2] == MLX, "Unexpected MLX submodule pin")
    contents = {}
    for repo, ref, dirs, prefix in (
        (checkout/"Source/Cmlx/mlx", MLX, ["mlx"], ""),
        (checkout, SWIFT, ["Source/Cmlx/metal-cpp", "Source/Cmlx/fmt/include"], "Source/Cmlx/"),
    ):
        names = git(repo, "ls-tree", "-r", "--name-only", ref, *dirs).decode().splitlines()
        names = [k for k in names if k.endswith((".h", ".hpp", ".inc"))]
        raw = git(repo, "archive", "--format=tar", ref, "--", *names)
        with tarfile.open(fileobj=BytesIO(raw)) as tar:
            for entry in tar:
                if entry.isdir():
                    continue
                key = entry.name.removeprefix(prefix)
                check(entry.isfile() and entry.name in names and not Path(key).is_absolute()
                      and ".." not in Path(key).parts and key not in contents, "Unexpected include")
                contents[key] = tar.extractfile(entry).read()
    check(sha256(contents["mlx/backend/metal/device.h"]).hexdigest()
          == "74f52636ec2c3639f88e3261cf70ad76390780aa97b34842b43e8d415dba47ff", "Metal ABI")
    return contents


def instrument(files, n, change):
    text = balance["reader"](files["PromptReader.swift"], n)
    text = change(text, "        let native = try NativeHandle(directory)",
                  """        guard osc_profile_configure() == 1 else { throw EngineError("Inherited MLX limits") }
        let native = try NativeHandle(directory)""")
    # Record the cache write separately from the old-row expansion.
    if n == 8192:
        text = change(text, "        if start == 0 { return (keys, values) }",
                      """        BalanceMeter.current?.mark(.cacheWrite, [keys, values] + packed.innerState())
        if start == 0 { return (keys, values) }""")
        text = change(text, "        return (attentionInput(k, keys), attentionInput(v, values))",
                      """        let pair = (attentionInput(k, keys), attentionInput(v, values))
        BalanceMeter.current?.mark(.expansion, [pair.0, pair.1])
        return pair""")
    else:
        text = change(text, "        if offset == start + m,",
                      """        BalanceMeter.current?.mark(.cacheWrite, [queries, keys, values] + packed.innerState())
        if offset == start + m,""")
        text = change(text, "        return originalInputs(k, v, keys, values, start)",
                      """        BalanceMeter.current?.mark(.cacheWrite, [keys, values] + packed.innerState())
        return originalInputs(k, v, keys, values, start)""")
        files["M5Unified.swift"] = balance["unified"](files["M5Unified.swift"])
        files["M5AttentionNext.swift"] = change(files["M5AttentionNext.swift"],
            '        if mode == "resident" {', """        BalanceMeter.current?.mark(.expansion, dense)
        if mode == "resident" {""")
    files["PromptReader.swift"] = "import ProjectGPU\n" + text
    files["ProjectGPU.swift"] = (HERE/"project_gpu.swift").read_text()


def outputs(root, checkout):
    check(digest(root/"lib/Cmlx.o") == OBJECT, "Changed MLX release object")
    staged = {MODULE + "/" + k: v for k, v in headers(checkout).items()}
    for file in ("project_gpu_metal.h", "project_gpu_metal.cpp"):
        staged[MODULE + "/" + file] = (HERE/file).read_bytes()
    staged[MODULE + "/module.modulemap"] = b'module ProjectGPU { header "project_gpu_metal.h" export * }\n'
    for n, name in NAMES.items():
        parent, script, files, change = base["parents"](root, n, "")
        ref = base["controls"]()[str(n)]["reference"]
        check(digest(root/parent/"oscilla") == ref["binary"], "Control binary changed")
        instrument(files, n, change)
        folder = "source"+name
        script = change(script, 'test "$bin" = "'+parent+'"', 'test "$bin" = "'+name+'"')
        script = change(script, "source"+parent+"/*.swift", folder+"/*.swift")
        script = change(script, 'mkdir -p "$bin"', '''test ! -e "$bin" && test ! -L "$bin"
mkdir "$bin"
hdr=project_gpu_support
clang++ -std=c++20 -DNDEBUG -O2 -fblocks -target arm64-apple-macos14.0 \\
    -I"$hdr" -I"$hdr/metal-cpp" -I"$hdr/fmt/include" \\
    -c "$hdr/project_gpu_metal.cpp" -o "$bin/probe.o"''')
        script = change(script, "-I headers/c)", '-I headers/c -I "$hdr")')
        script = change(script, '"$bin/sess.o" lib/*.o', '"$bin/sess.o" "$bin/probe.o" lib/*.o')
        staged["build"+name+".sh"] = script.encode()
        staged.update({folder+"/"+k: v.encode() for k,v in files.items()})
    return staged


def stage(root, checkout, target=None):
    staged = outputs(root, checkout)
    includes = {k: sha256(data).hexdigest() for k,data in staged.items() if k.count("/") > 1}
    receipt = dict(mlx_swift=SWIFT, mlx=MLX, mlx_object=OBJECT, headers=sha256(encode(includes)).hexdigest(),
                   sources={k: digest(HERE/k) for k in [*PINS, "project_gpu_stage.py", "project_gpu.swift",
                                                        "project_gpu_metal.cpp", "project_gpu_metal.h"]},
                   staged={k: sha256(data).hexdigest() for k,data in staged.items() if k not in includes})
    dest = root if target is None else target
    staged["project_gpu_stage.json"] = encode(receipt)
    for k in [*NAMES.values(), *{p.split("/")[0] for p in staged}]:
        check(not (dest/k).exists() and not (dest/k).is_symlink(), "Existing target " + k)
    for k,v in staged.items():
        path = dest/k
        path.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
        with path.open("xb") as out:
            out.write(v)
    return digest(dest/"project_gpu_stage.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout", required=True, type=Path)
    p.add_argument("--root", default=Path.cwd(), type=Path)
    p.add_argument("--output", type=Path, help="separate new scratch tree for offline syntax checks")
    args = p.parse_args()
    print(stage(args.root.resolve(), args.checkout.resolve(), args.output))
