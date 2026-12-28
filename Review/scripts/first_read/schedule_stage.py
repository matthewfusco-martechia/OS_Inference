"""Stage isolated Qwen3-14B M5 schedules from immutable parent sources.

Run in the private pbench tree. Staging never changes an existing target.
Build and run the programs separately under the single-device queue.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
LOW = HERE.parents[1] / "docs/prefill/low-precision/m5/builds.json"
PINS = {
    "m5_low_stage.py": "68ac8d5b576efcccda81371a884e690409168b9252e4f6847ed6f1ffa749ac1d",
    "low_run.py": "9dc32894755c7e096e70129810e74c72c66b2f7f926ec2db9fe636fa1e6b1921",
}
NAMES = {
    8192: {"current": "m5extended", "matrix": "m5schedms"},
    32704: {"current": "m5attnl", "matrix": "m5schedml",
            "attention": "m5schedal", "combined": "m5schedcl"},
}
AUDIT = {8192: "cac75b5687db8802829927c7c7e76be07939b073d99ecae4277805b7e7acbf01",
         32704: "3cf681d3a98791c5777487c6761ef6bcd5a03f902e105dc8e981d03f2843583c"}


def check(ok, description):
    if not ok:
        raise ValueError(description)


def digest(path):
    check(path.is_file() and not path.is_symlink(), "Expected regular file " + path.name)
    return sha256(path.read_bytes()).hexdigest()


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def controls():
    for source, pin in PINS.items():
        check(digest(HERE/source) == pin, "Changed parent " + source)
    check(digest(LOW) == "4c61be69fd85a213eae81513e83e17d60d673592103e0aad9db304fe8d2a390d",
          "Unexpected control builds")
    return json.loads(LOW.read_bytes())["builds"]


def parents(root, n, suffix):
    controls()
    base = runpy.run_path(str(HERE/"m5_low_stage.py"))
    checked = base["checked"]
    results = root.parent/"results"
    short = json.loads(checked(results/"m5extended/plan.json", base["PARENTS"]["m5extended"]))
    long = json.loads(checked(results/"core/holdout/plan.json", base["PARENTS"]["m5attnl"]))
    name = NAMES[n]["current"] + suffix
    folder = root/("source" + name)
    large = {Path(k).name: v for k, v in long["hashes"].items()
             if Path(k).parent == Path("sourcem5attnl"+suffix)}
    pins = large
    if n == 8192:
        pins = {k: short["hashes"][k] for k in ("M5Packed.swift", "M5PackedSource.swift")}
        pins.update({"Oscilla.swift": large["Oscilla.swift"], "PromptReader.swift": base["SHORT_READER"][suffix]})
    check(len(large) == 15 and set(pins) == {p.name for p in folder.glob("*.swift")},
          "Unexpected source set")
    files = {key: checked(folder/key, pin) for key, pin in pins.items()}
    script = checked(root/("build"+name+".sh"), base["BUILD"][name])
    return name, script, files, base["change"]


def stage(root, n, arm):
    check(arm in NAMES[n] and arm != "current", "Unsupported experiment")
    parts = ["matrix", "attention"] if arm == "combined" else [arm]
    outputs, folders, changed = {}, [], {}
    sources = {"schedule_stage.py": digest(Path(__file__))}
    for suffix in ("", "diag"):
        parent, script, files, change = parents(root, n, suffix)
        name = NAMES[n][arm] + suffix
        for piece in parts:
            path = HERE/("schedule_"+piece+".py")
            sources[path.name] = digest(path)
            before = files.copy()
            runpy.run_path(str(path))["transform"](files, n)
            delta = sorted(k for k in files if files[k] != before[k])
            check(set(files) == set(before) and delta, "Empty or unexpected change")
            allowed = {"M5Packed.swift", "M5UnifiedFusion.swift"} if piece == "matrix" else {
                "M5AttentionNext.swift"}
            check(set(delta) <= allowed, "Change crossed schedule boundary")
            changed[name+"/"+piece] = delta
        dest = "source"+name
        script = change(script, 'test "$bin" = "'+parent+'"', 'test "$bin" = "'+name+'"')
        script = change(script, "source"+parent+"/*.swift", dest+"/*.swift")
        script = change(script, 'mkdir -p "$bin"', 'test ! -e "$bin" && test ! -L "$bin"\nmkdir "$bin"')
        folders.append(dest)
        outputs["build"+name+".sh"] = script
        outputs.update({dest+"/"+k:v for k,v in files.items()})
    manifest = dict(n=n, arm=arm, changed=changed, sources=sources,
                    files={k:sha256(v.encode()).hexdigest() for k,v in outputs.items()})
    marker = root/(NAMES[n][arm]+"-schedule.json")
    for target in [marker, *[root/f for f in folders], *[root/k for k in outputs if "/" not in k],
                   *[root/(NAMES[n][arm]+suffix) for suffix in ("", "diag")]]:
        check(not target.exists() and not target.is_symlink(), "Existing target " + target.name)
    for folder in folders:
        (root/folder).mkdir(mode=0o700)
    for key, contents in outputs.items():
        with (root/key).open("xb") as f:
            f.write(contents.encode())
    marker.write_bytes(encode(manifest))
    return digest(marker)


def plan(root, selection):
    prior = controls()
    builds, schedule = {}, []
    for n, names in NAMES.items():
        if n not in selection:
            continue
        arms = [a for a in names if a == "current" or a in selection[n]]
        check(len(arms) > 1 and set(arms[1:]) == set(selection[n]), "Invalid selection")
        specs = builds[str(n)] = {}
        for arm in arms:
            name = names[arm]
            if arm != "current":
                staged = json.loads((root/(name+"-schedule.json")).read_bytes())
                check((staged["n"], staged["arm"]) == (n, arm), "Unexpected schedule")
                for k,v in staged["files"].items():
                    check(digest(root/k) == v, "Source changed after staging")
                for k,v in staged["sources"].items():
                    check(digest(HERE/k) == v, "Stager changed")
            ref = prior[str(n)]["reference"]
            for prefix,suffix in (("", ""), ("audit-", "diag")):
                binary = digest(root/(name+suffix)/"oscilla")
                if arm == "current":
                    check(binary == (AUDIT[n] if suffix else ref["binary"]), "Wrong control")
                specs[prefix+arm] = dict(ref, binary=binary, build=name+suffix)
        for task in ("audit", "dictionary", "logbook"):
            order = arms[::-1] if task == "logbook" else arms
            schedule.extend(f"{task}-{arm}-{n}" for arm in order)
    check(set(map(int,builds)) == set(selection) and builds, "Wrong lengths")
    return dict(builds=builds, schedule=schedule)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, choices=NAMES)
    parser.add_argument("arm", choices=("matrix","attention","combined"))
    args = parser.parse_args()
    print(stage(Path.cwd(), args.n, args.arm))
