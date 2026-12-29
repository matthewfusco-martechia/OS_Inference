"""Stage one pinned, observation-only private copy of the warm host."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = "a311ca24dce1a32eb735c7ffcaabb09661963a8d"
BASE = "24a4b527354420977908f0ac3ae8cda5b6aeb3d23b6709e45e6ce5b193c53c1c"
TEMPLATE = "72e253eb9c04915e26e3689641cd08d9567121fd103e1b06675c47bacf745d60"
SOURCE = "2b16198b4953cb44f818685a1acc854c3991b2653fe6d40224d509629acf8508"
BUILD = "scripts/project/build.sh"
SESSION = "Research/ProjectSession/"
KIT = "Apps/BaselineBench/Sources/OscillaSessionKit/"
READER = KIT+"ProjectReader.swift"
ENTRY = SESSION+"Probe.swift"
WARM = SESSION+"WarmControl.swift"
HOST = SESSION+"InteractiveContract.swift"
NEW = SESSION+"AdmissionProbe.swift"
MODES = (("alone",0), ("deadline",250), ("decode",8))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",",":"), allow_nan=False)+"\n").encode()


def read(path):
    require(path.resolve() == path and path.is_file() and path.stat().st_size < 16 << 20, "unexpected source")
    return path.read_bytes()


def inventory(root):
    root = Path(root).absolute()
    require(root.is_dir() and root.resolve() == root, "unsafe source root")
    files = {BUILD:read(root/BUILD)}
    for folder in (SESSION, KIT, "Sources/OscillaEngine"):
        for path in (root/folder).rglob("*"):
            require(not path.is_symlink(), "linked source")
            if path.is_file() and path.suffix in (".h",".hpp",".swift",".mm",".cpp",".metal"):
                files[str(path.relative_to(root))] = read(path)
    return files


def tree(files):
    return digest(encode({k:digest(v) for k,v in files.items()}))


def commands(n):
    require(n in (8192,32704), "unsupported length")
    return [["interactive", f"admission-{n}-{i:02}", mode, str(value)]
            for i,(mode,value) in enumerate(MODES)]


def compose(files):
    require(tree(files) == BASE, "expected warm a311ca2")
    out = dict(files)
    out[NEW] = read(HERE/"AdmissionProbe.swift.in")
    require(digest(out[NEW]) == TEMPLATE, "probe changed")
    def patch(name, before, after):
        old = out[name].decode()
        require(old.count(before) == 1, "ambiguous patch " + name)
        out[name] = old.replace(before, after).encode()

    patch(BUILD, "umask 077", '''umask 077
[[ "$#" -eq 3 && "$2" == admission && "$3" == warm ]] || exit 64''')
    patch(BUILD, "swiftflags+=(-DOS_PROJECT_WARM ",
          'swiftflags+=(-DOS_PROJECT_ADMISSION_PROBE "$src/AdmissionProbe.swift" -DOS_PROJECT_WARM ')
    allowed = ",\n            ".join(json.dumps([str(n),*cmd])
                                   for n in (8192,32704) for cmd in commands(n))
    patch(ENTRY, "        _ = try WarmMode.selection.get()", '''        _ = try WarmMode.selection.get()
        let allowed: [[String]] = [
            '''+allowed+'''
        ]
        let options = ProcessInfo.processInfo.environment
        guard allowed.contains(Array(CommandLine.arguments.dropFirst(2))),
              options["OS_PROJECT_ADMISSION_PROBE"] == "1", options["OS_REQUIRE_POWER"] == "1",
              options["OS_PROJECT_COMBINED_ACK"] == "1", options["OS_PROJECT_WARM"] == "1",
              options["OS_PROJECT_WARM_RING"] == "two" else { throw LiveError.boundary }''')
    patch(READER, "    private let handle: NativeHandle",
          "    private let handle: NativeHandle\n    let admissionProbe: AdmissionProbe")
    patch(READER, "        handle = native\n        tokenizer =",
          "        handle = native\n        admissionProbe = try AdmissionProbe(native, authorization)\n        tokenizer =")
    patch(READER, "        liveBudget = { pass.record(job.slot, input: $0, budget: $1, accepted: $2) }",
          '''        liveBudget = { [probe = self.admissionProbe] input, budget, accepted in
            probe.take("admit", job.slot, (input, budget, accepted))
            pass.record(job.slot, input: input, budget: budget, accepted: accepted)
        }''')
    patch(READER, "            pass.returns[job.slot] = DispatchTime.now().uptimeNanoseconds",
          '''            admissionProbe.take("return", job.slot)
            pass.returns[job.slot] = DispatchTime.now().uptimeNanoseconds''')
    patch(READER, "                pass.resume = DispatchTime.now().uptimeNanoseconds",
          '''                admissionProbe.take("resume", job.slot)
                pass.resume = DispatchTime.now().uptimeNanoseconds''')
    patch(HOST, "first: passes[window.mode == .alone ? 2 : 0], decoders: decoders)",
          "first: passes[window.mode == .alone ? 2 : 0], decoders: decoders, probe: reader.admissionProbe)")
    patch(WARM, "first: LivePass?, decoders: [Evidence]) throws -> Data",
          "first: LivePass?, decoders: [Evidence], probe: AdmissionProbe) throws -> Data")
    patch(WARM, '"decoders": decoders,', '"decoders": decoders, "metrics": try probe.receipt(),')
    return out


def receipt(files):
    require(tree(files) == SOURCE, "different probe source")
    return dict(schema=1, parent=REV, base=BASE, source=SOURCE, generator=digest(read(HERE/"stage.py")),
                changed={p:digest(files[p]) for p in (BUILD,READER,ENTRY,HOST,WARM,NEW)})


def check(slot):
    slot = Path(slot).absolute()
    info = receipt(inventory(slot))
    require(read(slot/"stage.json") == encode(info), "different receipt")
    return info


def stage(parent, slot):
    files = compose(inventory(Path(parent).resolve(strict=True)))
    info = receipt(files)
    slot = Path(slot).absolute()
    require(slot.resolve() == slot and not slot.exists(), "new unlinked slot required")
    slot.mkdir(mode=0o700, parents=True)
    for name, raw in {**files, "stage.json":encode(info)}.items():
        dest = slot/name
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(raw)
        dest.chmod(0o700 if name == BUILD else 0o600)
    return check(slot)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("slot", type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.parent,args.slot), sort_keys=True))
