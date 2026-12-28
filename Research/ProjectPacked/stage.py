"""Stage a separate interactive probe. This script never builds or runs it."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KIT = "Apps/BaselineBench/Sources/OscillaSessionKit"
SESSION = "Research/ProjectSession"
PARENT = "9f17222ff54424e67bccfbd1bca74d44f76f4cf0"
PILOT = "8b24f9c48b72b2bd76d9e7510bf79468f4196dc21ae8e3c1b614d406b5c161a4"
GENERATED = {
    "M5Packed.swift": "2e55b64c0f896d4508e151156c7d6341d876995b0e3d1bfdcccb9839b12e6f5f",
    "M5PackedSource.swift": "af309b2600f33522a3c5b86a11dd6c46f2f1b622192dad2221e9f1fb0d6b8a9b",
}
LOCAL = ("PackedProjection.swift", "PackedSchedule.swift")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def parents():
    files = ["scripts/project/build.sh", "tests/project/check_interactive.py"]
    for folder in ("Sources/OscillaEngine", SESSION, KIT):
        files.extend(str(f.relative_to(ROOT)) for f in (ROOT / folder).rglob("*")
                     if f.is_file() and f.suffix in (".h", ".hpp", ".mm", ".cpp", ".swift", ".metal"))
    pins = {name: digest((ROOT / name).read_bytes()) for name in files}
    require(digest(encode(pins)) == PILOT, "pilot source differs from 9f17222")
    return pins


def change(text, old, new, count=1):
    require(text.count(old) == count, "unexpected anchor " + old[:60])
    return text.replace(old, new)


def prompt(text):
    text = change(text, "func promptModel(_ directory: URL)",
                  "func promptModel(_ directory: URL, packedTrial: PackedTrial? = nil)")
    return change(text, "        try model.prepare()", """        try packedTrial?.install(in: model, native: self)
        try model.prepare()""")


def reader(text):
    text = change(text, "    private let handle: NativeHandle",
                  "    let packedTrial: PackedTrial?\n    private let handle: NativeHandle")
    text = change(text, "cacheBudget: UInt64 = 2560 << 20) async throws {",
                  """cacheBudget: UInt64 = 2560 << 20, packedTrial: PackedTrial? = nil) async throws {
        self.packedTrial = packedTrial
        try packedTrial?.bind(authorization, scope: scope)""")
    text = change(text, "model = try await native.promptModel(directory)",
                  "model = try await native.promptModel(directory, packedTrial: packedTrial)")
    text = change(text, "        var lastService = matched", """        var lastService = matched
        let measured = try packedTrial?.begin(slot: agent, count: prompt.count, plan: spec, cap: shareable,
                                              creating: creating, match: matched, limit: limit,
                                              reuse: reuse, scope: scope)
        func projectChunk(_ part: ProjectTail, _ range: Range<Int>) throws {
            func graph() {
                _ = self.model(input.text[.newAxis, range], cache: part.layers, state: nil)
            }
            if let measured {
                guard part.layers.count == 40, part.layers.allSatisfy({ $0.offset == range.lowerBound })
                else { throw PackedError.schedule }
                try measured.forward(range, graph)
            } else {
                graph()
            }
        }""")
    # Keep cache finalization, the existing two polling schemes, the explicit
    # eval calls and every existing cancellation boundary in the same order.
    for name, count in (("part", 1), ("tail", 3)):
        old = f"withPreparedCache({name}.layers, lengths: input.text.sequenceLengths)"
        text = change(text, old, "try " + old, count)
        text = change(text, f"_ = model(input.text[.newAxis, range], cache: {name}.layers, state: nil)",
                      f"try projectChunk({name}, range)", count)
    text = change(text, "                autoreleasepool {\n                    try withPreparedCache(tail.layers,",
                  "                try autoreleasepool {\n                    try withPreparedCache(tail.layers,")
    return change(text, "        let first = prediction.item(UInt32.self)", """        let first = prediction.item(UInt32.self)
        try measured?.predicted(DispatchTime.now().uptimeNanoseconds)""")


def interactive(text):
    text = change(text, '    let directory = URL(fileURLWithPath: model)', '''    let directory = URL(fileURLWithPath: model)
    let packed = try PackedTrial(n, stock: profile, option: env["OS_PROJECT_PACKED"])''')
    text = change(text, 'execution: profile)', 'execution: packed.profile)', 2)
    text = change(text, "scope: lease.scope, authorization: lease)",
                  "scope: lease.scope, authorization: lease, packedTrial: packed)")
    text = change(text, '        return result\n    }\n\n    func run(label:', '''        try reader.packedTrial?.record(slot: slot, usage: usage, first: first, visible: visible[slot])
        return result
    }

    func run(label:''')
    anchor = '    try demand(removals == 1 && !lease.active, "Interactive reader not revoked")'
    return change(text, anchor, anchor + '\n    try packed.emit(run: args[4], mode: mode, value: value, owner: lease)')


def build(text, name):
    # The generated file lives three levels below the repository root.
    text = change(text, 'cd "$(dirname "$0")/../.."', '''cd "$(dirname "$0")/../../.."
[[ $# == 1 ]] || { echo "Expected Xcode build directory" >&2; exit 64; }
set -- "$1" "''' + name + '''" interactive
python3 -I -B -S Research/ProjectPacked/stage.py --check --name "$2"''')
    text = change(text, '"$src/InteractiveContract.swift"', '"$out/InteractiveContract.swift"')
    text = change(text, '"$src/CheckpointLease.swift"', '"$out/CheckpointLease.swift"')
    text = change(text, '"$kit/ProjectReader.swift"', '"$out/ProjectReader.swift"')
    return change(text, 'cat "$kit/PromptReader.swift" "$src/ActiveAudit.swift" >"$out/PromptReader.swift"',
                  '''swiftflags+=("$out/PackedSchedule.swift" "$out/PackedProjection.swift"
            "$out/M5Packed.swift" "$out/M5PackedSource.swift")''')


def source(name, pins):
    def raw(path):
        data = (ROOT / path).read_bytes()
        require(digest(data) == pins[path], "pilot changed while staging")
        return data.decode()

    code = {
        "PromptReader.swift": prompt(raw(KIT + "/PromptReader.swift")) + raw(SESSION + "/ActiveAudit.swift"),
        "ProjectReader.swift": reader(raw(KIT + "/ProjectReader.swift")),
        "InteractiveContract.swift": interactive(raw(SESSION + "/InteractiveContract.swift")),
        "CheckpointLease.swift": raw(SESSION + "/CheckpointLease.swift") +
            "\nextension CheckpointLease { var packedProfile: String { execution } }\n",
        "build.sh": build(raw("scripts/project/build.sh"), name)
    }
    return {k: v.encode() for k, v in code.items()} | {f: (HERE / f).read_bytes() for f in LOCAL}


def external(folder):
    result = {}
    for name, pin in GENERATED.items():
        path = folder / name
        require(path.is_file() and not path.is_symlink(), "missing generated " + name)
        raw = path.read_bytes()
        require(digest(raw) == pin, "unrecognized dependency " + name)
        result[name] = raw
    return result


def stage(name, pbench=None):
    require(re.fullmatch("[A-Za-z0-9_-]{1,64}", name) is not None, "bad stage name")
    target = ROOT / ".build/project" / name
    require(target.resolve() == target, "unexpected stage symlink")
    pins = parents()
    files = source(name, pins)
    files.update(external(pbench / "sourcem5extended" if pbench is not None else target))
    staged = {k: digest(v) for k, v in files.items()}
    manifest = dict(schema=1, name=name, parent=PARENT, pilot=PILOT, sources=pins,
                    generator=digest(Path(__file__).read_bytes()), staged=staged)
    files["manifest.json"] = encode(manifest) + b"\n"
    if pbench is not None:
        target.mkdir(parents=True, exist_ok=False)
        for path, data in files.items():
            with (target / path).open("xb") as out:
                out.write(data)
    for path, data in files.items():
        item = target / path
        require(not item.is_symlink() and item.read_bytes() == data, "stage drift " + path)
    return dict(name=name, pilot=PILOT, manifest=digest(files["manifest.json"]), staged=staged)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pbench", type=Path)
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    print(json.dumps(stage(args.name, args.pbench), sort_keys=True))
