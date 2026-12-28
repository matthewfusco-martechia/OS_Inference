"""Derive two 8192-only source trees from sealed parents. Omit --out for a dry check."""
from argparse import ArgumentParser
import ast
from hashlib import sha256
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = {"g64": "bd5bb63c3c362e87aac5ee1cea3a86215655b795e4c550b6269a169bfe820e4b",
          "k32": "82da699b311446c61e414d65218d9aff48cb74c454df8350c0c539bda2427637"}
PROMPT = "05cc02989f4260066170adb39bb6a392f93e4ca114257f19cb8d2f5f3baddb77"
CSV = "naxlocal64,naxlocal64,naxlocal64,nax64,naxlocal64,naxlocal64,naxlocal64"
EXTENDED = "516568451410fdfe41fcfcb6dd23ce911c8f3bc8ef1c7d62c417b6122fae85de"
GEN = "20943f91763d74136af960d4353b4395ba88c20fbf9966e62b05ea7cfd433926"
ACTIVE = "bb3efb2a30ea031a8942b0f6a7543b95b5ed4a9774dcf4cd67594439c1b0f8d6"
FAST = "cf36f5724f188e32b99f15d6454750cd519e8edd2a1dd7537497d624ee6922d5"
BASE = "Apps/BaselineBench/Sources/"
KIT, CLI = BASE+"OscillaSessionKit/", BASE+"oscilla/Command.swift"
READER, SESSION = KIT+"PromptReader.swift", KIT+"Oscilla.swift"
EXTRA = ["M5Packed.swift", "M5PackedSource.swift", "ActiveKV.swift", "FastAudit.swift"]


def digest(data):
    return sha256(data).hexdigest()


def encode(d):
    return (json.dumps(d, separators=(",", ":"), sort_keys=True)+"\n").encode()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, pin):
    check(path.resolve(strict=True) == path and path.is_file(), "source path")
    data = path.read_bytes()
    check(digest(data) == pin, "source hash "+path.name)
    return data


def replace(text, old, new):
    check(text.count(old) == 1, "source anchor "+old[:36])
    return text.replace(old, new)


def before(text, old, addition):
    return replace(text, old, addition + old)


def segment(text, start, stop):
    pos = text.index(start)
    return text[pos:text.index(stop, pos)]


def projections():
    # Import no code from the historical stager or its dependencies.
    t = ast.parse(read(ROOT/"scripts/first_read/m5_extended.py", GEN))
    value, = [ast.literal_eval(a.value) for a in t.body if isinstance(a, ast.Assign)
              and isinstance(a.targets[0], ast.Name) and a.targets[0].id == "PROJECTIONS"]
    return replace(value, segment(value, '        let tag = "M5MORE ', '    }\n}'), "")


def audits(profile):
    s = read(HERE.parent/"ProjectActiveKV/ActiveKV.swift", ACTIVE).decode()
    s = replace(s, '["k32", "v32"].contains(profile), (1...32704).contains(n)',
                f'profile == "{profile}", n == 8192')
    s = replace(s, '(n + 63...33792).contains(pitch)', 'pitch == 9728')
    s = replace(s, 'v = profile == "k32" ? 64 : 32', 'v = 64')
    if profile == "g64":
        s = replace(s, 'active * 48640', 'active * 46080')
    a = read(HERE.parent/"ProjectFastAudit/FastAudit.swift", FAST).decode()
    a = replace(a, segment(a, '    // These identities', '    private let layout:'), '')
    a = replace(a, segment(a, '        let bare = ', '        input.append(10)'), '')
    a = replace(a, 'agents.contains(terminated)', 'terminated == "' + PROMPT + '"')
    a = replace(a, 'profile: "k32"', 'profile: "' + profile + '"')
    a = replace(a, 'prompt.count == 32704', 'prompt.count == 8192')
    a = replace(a, 'capacity == 33792', 'capacity == 9728')
    a = a.replace('32K K32/V64', '8K '+profile).replace('32,767 IDs', '8,255 IDs')
    return s.encode(), a.encode()


def reader(text):
    text = replace(text, "final class NativeHandle {", """final class NativeHandle {
    fileprivate let extended = M5ExtendedState()""")
    text = before(text, "        try model.prepare()\n", """        guard !densePrefill, split == nil, model is Qwen3Model,
              config.layers == 40, config.hidden == 5120, config.intermediate == 17408,
              config.heads == 40, config.kv_heads == 8, config.yarn_factor == 4
        else { throw ActiveKV.Failure.layout }
        if Control8K.packed {
            try M5ExtendedProjection.install(in: model, schedule: extended, csv: Control8K.csv)
        }
""")
    text = replace(text, "final class PromptReader {", """final class PromptReader {
    let control = Control8K()
    func confirmsCursor(_ ids: [UInt32]) -> Bool {
        ids.count == 8256 && osc_reusable(handle.value, ids, ids.count) == 8255
    }""")
    text = before(text, "        let total = input.text.tokens.size - 1", """        let products = handle.extended
        guard reused == 0, matching == 0, !independent, limit == 64, width == 2048,
              extended, kvBits == 4, prefillStep == 2048, prompt.count == 8192, capacity == 9728,
              splitCount == nil, cache.count == 40, cache.allSatisfy({ $0.offset == 0 }),
              products.slots == (Control8K.packed ? 273 : 0),
              products.csv == (Control8K.packed ? Control8K.csv : "")
        else { throw ActiveKV.Failure.layout }
        if Control8K.packed { products.begin(prompt.count) }
""")
    text = before(text, "        let output = withPreparedCache(promptCache, lengths: rem.sequenceLengths)", """        guard rem.tokens.size == 1 else { throw ActiveKV.Failure.layout }
        if Control8K.packed { try products.finish(rem.tokens.size) }
        control.calls = products.counts.reduce(0, +)
        control.tails = products.tails.reduce(0, +)
""")
    text = before(text, "        let ok = withExtendedLifetime((tensors, sink)) {", """        let audit = try FastAudit.begin(enabled: Control8K.audit, prompt: prompt, capacity: capacity,
                                        reused: reused, independent: independent, limit: limit,
                                        buffers: buffers, tensors: tensors)
""")
    text = before(text, "        priorChunks = nil\n        if (independent", """        control.active = try withExtendedLifetime(tensors) {
            try audit?.finish(buffers: buffers, tensors: tensors)
        }
""")
    return text + projections() + """
final class Control8K {
    static let packed = ProcessInfo.processInfo.environment["OS_CONTROL8K"] == "packed"
    static let audit = ProcessInfo.processInfo.environment["OS_CONTROL8K_AUDIT"] == "1"
    static let csv = "%s"
    var calls = 0, tails = 0
    var active: [String: Any]?
}
""" % CSV


def session(text):
    text = before(text, "    package var kvAllocatedBytes:", "    var control: Control8K { reader.control }\n")
    return before(text, "        if !pending.isEmpty { onText(", """        guard fixed, !independent, generated.count == 64, reader.confirmsCursor(prompt + generated)
        else { throw ActiveKV.Failure.history }
""")


def command(text, profile, prompts):
    old = "".join(f'        "{v}": {k.split("/")[0]},\n' for k, v in sorted(prompts.items()))
    text = replace(text, old, f'        "{PROMPT}": 8192,\n')
    text = before(text, "        let args = CommandLine.arguments", """        let entry = DispatchTime.now().uptimeNanoseconds
""")
    text = before(text, '        guard env["OS_CORE_QUEUE"]', """        guard let mode = env["OS_CONTROL8K"], mode == "reference" || mode == "packed",
              let flag = env["OS_CONTROL8K_AUDIT"], flag == "0" || flag == "1",
              !env.keys.contains(where: { $0.hasPrefix("OS_M5") || $0.hasPrefix("OS_FAST_K32") })
        else { throw ActiveKV.Failure.history }
""")
    text = before(text, '        let session = try await Oscilla', '        let setup = DispatchTime.now().uptimeNanoseconds\n')
    text = before(text, '        func runTurn(', """        let ready = DispatchTime.now().uptimeNanoseconds
        var turn: UInt64 = 0
""")
    text = before(text, "            func elapsed()", "            turn = start\n")
    text = before(text, "        let capacity = ", "        let returned = DispatchTime.now().uptimeNanoseconds\n")
    return before(text, "        var json = ", """        let info = session.control
        guard (info.active != nil) == Control8K.audit, turn >= ready,
              info.calls == (Control8K.packed ? 1092 : 0), info.tails == (Control8K.packed ? 273 : 0)
        else { throw ActiveKV.Failure.layout }
        let record: [String: Any] = [
            "schema": 1, "profile": "%s", "mode": mode, "audit": Control8K.audit,
            "n": length, "prompt_sha256": sha256(data), "pitch": capacity,
            "calls": info.calls, "tails": info.tails, "active_kv": info.active as Any? ?? NSNull(),
            "setup_ns": setup - entry, "ready_ns": ready - entry,
            "turn_ns": turn - entry, "returned_ns": returned - entry
        ]
        var marker = Data("CONTROL8K ".utf8)
        marker.append(try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys, .withoutEscapingSlashes]))
        marker.append(10)
        try FileHandle.standardError.write(contentsOf: marker)
""" % profile)


def render(profile, parent, pbench):
    parent = parent.resolve(strict=True)
    base = json.loads(read(parent/"stage.json", PARENT[profile]))
    check(base["prompts"]["8192/baseline"] == PROMPT, "allowlist")
    files = {k: read(parent/k, h) for k, h in base["output"].items()}
    plan = json.loads(read(ROOT/"docs/prefill/m5-packed/m5extended/plan.json", EXTENDED))
    check(plan["settings"]["8192"] == CSV, "mode drift")
    pbench = pbench.resolve(strict=True)
    for name in EXTRA[:2]:
        files[KIT+name] = read(pbench/"sourcem5extended"/name, plan["hashes"][name])
    files[KIT+EXTRA[2]], files[KIT+EXTRA[3]] = audits(profile)
    old = files[READER].decode()
    new = reader(old)
    for start, end in (("private final class ChunkKVCache", "final class PromptReader"),
                       ("    private func reserve(", "    private func resume("),
                       ("        let total = input.text.tokens.size - 1", "        guard case .tokens(let tail)"),
                       ("        let output = withPreparedCache", "        // Cache arrays"),
                       ("        let ok = withExtendedLifetime", "        guard ok else")):
        check(segment(old, start, end) == segment(new, start, end), "cache or decoder drift")
    files[READER] = new.encode()
    files[CLI] = command(files[CLI].decode(), profile, base["prompts"]).encode()
    files[SESSION] = session(files[SESSION].decode()).encode()
    files["build.sh"] = before(files["build.sh"].decode(), '"$kit/../oscilla/Command.swift"',
                               "".join(f'"$kit/{name}" ' for name in EXTRA)).encode()
    output = {k: digest(v) for k, v in files.items()}
    check({k for k, h in base["output"].items() if output[k] != h} == {CLI, READER, SESSION, "build.sh"},
          "changed engine")
    receipt = dict(base, parent_stage=PARENT[profile], prompts={"8192/baseline": PROMPT}, output=output,
                   control8k=profile, extended=EXTENDED, csv=CSV, overlay={
                       "stage.py": digest(Path(__file__).read_bytes()), "m5_extended.py": GEN,
                       "ActiveKV.swift": ACTIVE, "FastAudit.swift": FAST})
    return files, encode(receipt)


def stage(profile, parent, pbench, out=None):
    files, receipt = render(profile, parent, pbench)
    if out is not None:
        root = out.absolute()
        check(".build" in root.parent.parts and ".." not in root.parts and root.resolve() == root and
              not any(x.resolve() in root.parents for x in (parent, pbench)), "new isolated .build stage required")
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, data in {**files, "stage.json": receipt}.items():
            dest = root/name
            dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with dest.open("xb") as f:
                os.fchmod(f.fileno(), 0o700 if name == "build.sh" else 0o600)
                f.write(data)
    return digest(receipt)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=PARENT)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--pbench", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    os.umask(0o077)
    print(stage(a.profile, a.parent, a.pbench, a.out))
