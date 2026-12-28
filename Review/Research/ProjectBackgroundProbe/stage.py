"""Stage a separate, guarded background-release host from pinned combined sources."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
RELEASE = HERE.parent / "ProjectBackgroundRelease"
NATIVE = "ce2eb9c0aa392b456b92b111fb745ae0ed9c134b878378560a59f1dfe2f29d7c"
BASE = "17f588fd5390862e688b91859d83eeaf2ef7096e"
GENERATOR = "5442eb60290592cb0a76bf02ff3c791b650e000ac9f414fcb72b0c5115e2d52a"
EXTENSION = "55f0f5339bbfd4de88b45f8dbc4809feb5eec2392b2e13d6da98606507708c63"
KIT = "Apps/BaselineBench/Sources/OscillaSessionKit"
HOST = "Research/ProjectSession"
BUILD = "scripts/project/build.sh"
READER = KIT + "/ProjectReader.swift"
ENTRY = HOST + "/Probe.swift"
CONTRACT = HOST + "/CombinedContract.swift"
TYPES = {".h",".hpp",".swift",".mm",".cpp",".metal"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"))+"\n").encode()


def read(path):
    require(path.is_file() and not path.is_symlink(), "expected regular file " + path.name)
    return path.read_bytes()


def inventory(root):
    paths = sorted(p for d in (HOST, "Sources/OscillaEngine", KIT) for p in (root/d).rglob("*")
                   if p.suffix in TYPES)
    return {str(p.relative_to(root)):read(p) for p in paths}


def hashes(files):
    return {name:digest(raw) for name,raw in files.items()}


def once(text, old, new):
    require(text.count(old)==1, "missing or ambiguous combined source")
    return text.replace(old,new)


def replies(mock):
    rows = []
    for ref in mock["refs"]():
        ids = ref["ids"]
        require(ids and len(ids) <= 64 and all(type(k) is int and 0 <= k < 151936 for k in ids)
                and ids[-1] in (151643,151645) and not set(ids[:-1]) & {151643,151645},
                "unexpected original stop")
        rows.append('    ExpectedReply(name: "{case}", prompt: "{prompt_sha256}", '
                    'cache: "{cache_sha256}", ids: {ids}, active: {active_tokens}),'.format(**ref))
    return "\n".join(rows)


def builder(original):
    # Keep the combined flags, object inventory, optimization and linker command.
    script = original.decode()
    entry = '''[[ "$#" == 1 && "${OS_CORE_QUEUE:-}" == 1 && "${OS_LOCAL_M5_QUEUE:-}" == 1 ]] || exit 64
xroot="$(cd "$1" && pwd -P)"
cd "$(dirname "$0")"
set -- "$xroot" background combined
python3 -I -B -S - <<'PY'
from hashlib import sha256
from pathlib import Path
import json
files = json.loads(Path("stage.json").read_bytes())["files"]
for name, expected in files.items():
    path = Path(name)
    if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit("stale staged file: " + name)
for d in ("Sources/OscillaEngine","Research/ProjectSession","Apps/BaselineBench/Sources/OscillaSessionKit"):
    if any(p.is_symlink() or (p.is_file() and str(p) not in files) for p in Path(d).rglob("*")):
        raise SystemExit("unregistered source")
PY'''
    script = once(script,'cd "$(dirname "$0")/../.."',entry)
    script = once(script,'out="$PWD/.build/project/$variant"','out="$PWD"')
    script = once(script,'"$out/../Modules"','"$out/Modules"')
    script = once(script,"swiftflags+=(-DOS_PROJECT_COMBINED ",
                  "swiftflags+=(-DOS_PROJECT_BACKGROUND_RELEASE -DOS_PROJECT_COMBINED ")
    script = once(script,'for b in "$lib"/*.bundle;',
                  'test "$(git -C "$dep/mlx-swift" rev-parse HEAD)" = 7ede4fd6d05f63305c1c0ebf4f8c1909a637c574\n'
                  'for b in "$lib"/*.bundle;')
    return script.encode()


def compose(combined):
    root = Path(combined).resolve(strict=True)
    files = inventory(root)
    original = read(root/BUILD)
    require(digest(encode(hashes({**files,BUILD:original}))[:-1]) == NATIVE,
            "source inventory differs from registered combined")
    require(digest(read(RELEASE/"check.py")) == GENERATOR and
            digest(read(RELEASE/"Release.swift")) == EXTENSION, "release experiment drift")
    render = runpy.run_path(str(RELEASE/"check.py"))["render"]
    kind,_,reader,description = render(root)
    require(kind=="combined" and description["parent"]==digest(files[READER])
            and description["experiment"]==EXTENSION, "wrong reader")
    files[READER] = reader.encode()
    mock = runpy.run_path(str(HERE/"mock.py"))
    host = once(read(HERE/"BackgroundProbe.swift").decode(),
                "    // PINNED STOP CONTROLS", replies(mock))
    files[CONTRACT] += b"\n" + host.encode()
    files[ENTRY] = once(files[ENTRY].decode(), "try await combinedContract(manifest: pin,",
                        "try await backgroundProbe(manifest: pin,").encode()
    files["build.sh"] = builder(original)
    manifest = dict(schema=1, source_sha256=NATIVE, revision=BASE, reader=description,
                    controls=mock["SEAL"], release_generator=GENERATOR,
                    helpers={s:digest(read(HERE/s)) for s in ("BackgroundProbe.swift","mock.py","stage.py")},
                    files=hashes(files))
    return files,manifest


def check(combined, out):
    files,manifest = compose(combined)
    out = Path(out)
    require(not out.is_symlink() and read(out/"stage.json")==encode(manifest), "stage registration")
    require(inventory(out)=={k:v for k,v in files.items() if k!="build.sh"} and
            read(out/"build.sh")==files["build.sh"], "stale stage")
    return manifest


def stage(combined, out):
    files,manifest = compose(combined)
    out = Path(out)
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name,raw in {**files,"stage.json":encode(manifest)}.items():
        dest = out/name
        dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with dest.open("xb") as f:
            f.write(raw)
    return check(combined,out)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--combined",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    record = (check if args.check else stage)(args.combined,args.out)
    print(encode(dict(schema=1,source_sha256=NATIVE,stage_sha256=digest(encode(record)))).decode(),end="")
