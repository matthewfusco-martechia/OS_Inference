"""Source-only review for an existing fitted-cache design. Never builds or runs it."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import stat
import sys

HERE = Path(__file__).resolve().parent
VERIFY = "de777d36608cf52d1e31786db11f77b4715766da56796e46ef29ebc310c8a21e"
RETRY = "2e0f652177a6f9410e233dfac0923b30bb1f316a24b7dad537df72ef03255459"
KIT_HOST = "41ea04384df23736cdc7bf095398f63fc126f3bd8a8b4dd1d3c8bf0ffa2889ef"
PACKAGE = "fe58af29f082c2ef9a270fe69eb0d7d1574a7b0599007ae62698a7d8b0ac3fe9"
KIT = "f3ca968e2cc2ba4a29bf74b7bbef517c19f3d0f2971be7edc0f065ab4840eaf6"
SOURCE_MAP = "3f0e5f039bd819b0dc7d7f2dab1a62026979e2816bdec0e2a59c48797ecd4464"
PINNED = "f00d709deaa8706401529fdce26e18aec89fdb4e"


def check(value, message):
    if not value:
        raise ValueError(message)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def checked(path, expected):
    check(path.resolve(strict=True) == path and sha256(path.read_bytes()).hexdigest() == expected, path.name)
    return path


def readers():
    retry = HERE.parent / "FitTransferRetry"
    checked(retry / "retry.py", RETRY)
    witness = runpy.run_path(str(checked(retry / "verify.py", VERIFY)))
    host = runpy.run_path(str(checked(HERE.parent / "MixedProbeHost/host.py", KIT_HOST)))
    return witness, host


def sources(witness):
    expected = witness["G"]["inputs"]()
    check(witness["STOCK"] == PINNED and len(expected) == 11, "historical source")
    check(sha256(encoded(expected)).hexdigest() == SOURCE_MAP, "source table")
    return expected


def classes(root, expected):
    """Classify a published snapshot without using it as a fallback provider."""
    result = {"match": [], "missing": [], "different": []}
    for name, digest in sorted(expected.items()):
        p = root / name
        check(p.is_relative_to(root) and p.resolve() == p, "unsafe source")
        if not p.exists():
            result["missing"].append(name)
        else:
            check(p.is_file(), "source type")
            result["match" if sha256(p.read_bytes()).hexdigest() == digest else "different"].append(name)
    return result


def package(folder):
    check(folder.resolve(strict=True) == folder and folder.is_dir() and folder.name == "tokenizers",
          "package root")
    table = {}
    for p in sorted(folder.rglob("*")):
        if "__pycache__" in p.relative_to(folder).parts:
            continue
        check(not p.is_symlink(), "package alias")
        mode = p.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        check(stat.S_ISREG(mode), "package entry")
        table[p.relative_to(folder).as_posix()] = sha256(p.read_bytes()).hexdigest()
    check(len(table) == 26 and sha256(encoded(table) + b"\n").hexdigest() == PACKAGE, "package drift")
    return len(table)


def assembly(witness, files, manifest):
    generator = witness["G"]
    output = {name: sha256(raw).hexdigest() for name, raw in files.items()}
    check(len(output) == 12 and output == manifest["output"], "generated files")
    check(generator["pin"](output) == generator["MAP"], "generated map")
    check(generator["pin"](manifest) == generator["STAGE"], "stage")
    return generator["MAP"], generator["STAGE"]


def release(host, kit):
    paths = host["dependency_paths"](kit)
    check(len(paths) == 77 and len(host["OBJECTS"]) == 20, "dependency counts")
    doc = host["inventory"](kit)
    host["require_release"](host["pin"](doc))
    check(doc["role"] == "project-release-k32" and host["pin"](doc) == KIT, "wrong Release")
    check(paths == host["dependency_paths"](kit), "kit paths")
    return len(paths), len(host["OBJECTS"])


def run(repo, kit, folder):
    witness, host = readers()
    expected = sources(witness)
    mirror = classes(HERE.parents[1] / "Review", expected)
    files, metadata = witness["compose"](repo)
    output, stage = assembly(witness, files, metadata)
    total, objects = release(host, kit)
    count = package(folder)
    return dict(mirror={key: len(val) for key, val in mirror.items()}, revision=PINNED,
                stock=len(expected), generated=len(files), output=output, stage=stage, kit=KIT,
                release_files=total, objects=objects, package=PACKAGE, tokenizer_files=count,
                prompts_read=0, forced_observations=0, natural_observations=0, launch_allowed=False)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("Supply original Git root, project-release xcode directory and tokenizers directory")
    print(json.dumps(run(*(Path(p).absolute() for p in sys.argv[1:])), sort_keys=True, indent=2))
