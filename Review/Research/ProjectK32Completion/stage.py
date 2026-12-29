"""Generate an isolated natural-stop overlay from an authenticated Fast-02 source directory."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "ef211da71b490b0f26e3e89410e8a28bcd00e2baa56d670b05d479ceaf718976"
KIT = "Apps/BaselineBench/Sources/OscillaSessionKit/"
CMD = "Apps/BaselineBench/Sources/oscilla/Command.swift"
MAIN = HERE / "Completion.swift.in"
PROBE = b"K32_COMPLETION "


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(raw):
    return sha256(raw).hexdigest()


def enc(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def read(p, digest):
    require(p.resolve() == p and p.is_file() and p.stat().st_size < 32 << 20, "source path")
    data = p.read_bytes()
    require(sha(data) == digest, "source drift " + p.name)
    return data


def once(text, old, new):
    require(text.count(old) == 1, "source anchor " + old[:40])
    return text.replace(old, new)


def cut(text, start, end, new):
    i = text.index(start)
    return once(text, text[i:text.index(end, i)], new)


def command(text):
    text = once(text, "        let args = CommandLine.arguments",
                "        let entry = DispatchTime.now().uptimeNanoseconds\n        let args = CommandLine.arguments")
    text = once(text, 'args.count == 7, args[1] == "probe",', '''args.count == 8, args[1] == "probe",
              env["OS_REQUIRE_POWER"] == "1", env["OS_K32_COMPLETION"] == "1",
              env["OS_BACKEND_CLOCKS"] == "natural", env["OS_FAST_K32_AUDIT"] == "1",
              let rawFD = env["OS_BACKEND_EVENT_FD"], let fd = Int32(rawFD), fd > 2,''')
    text = once(text, '"--max-tokens", "64"]', '"--max-tokens", "64", "--stop-at-eos"]')
    text = once(text, "and 64 predictions", "and a natural 64-ID cap")
    text = once(text, "        let session = try await Oscilla(",
                "        let setup = DispatchTime.now().uptimeNanoseconds\n        let session = try await Oscilla(")
    return text[:text.index("        func runTurn(")] + MAIN.read_text()


def session(text):
    text = once(text, "    var fastK32:", """    func confirmsNatural(_ ids: [UInt32]) -> Bool { reader.confirmsCursor(ids) }
    var fastK32:""")
    text = once(text, "                          onText: @escaping (String) -> Void) throws -> (ids:",
                "                          clock: ((UInt32) -> Void)? = nil,\n"
                "                          onText: @escaping (String) -> Void) throws -> (ids:")
    text = once(text, "        let sink = TokenSink { token in",
                """        guard !fixed, !independent, clock != nil else { throw ActiveKV.Failure.history }
        let sink = TokenSink { token in
            clock?(token)""")
    # The desktop observer renders each prefix using the same tokenizer on both arms.
    text = once(text, "            generated.append(token)",
                "            generated.append(token)\n            if clock != nil { return true }")
    return cut(text, "        guard fixed, !independent,", "        if !pending.isEmpty", "")


def reader(text):
    text = once(text, "ids.count == 32768 && osc_reusable(handle.value, ids, ids.count) == 32767",
                "(32705...32768).contains(ids.count) && osc_reusable(handle.value, ids, ids.count) == ids.count - 1")
    text = cut(text, "        let audit = try FastAudit.begin(", "        let ok = withExtendedLifetime", "")
    # Hold the evaluated arrays, no snapshots before the D frame. The original
    # buffers are reused only after FastAudit verifies exact address and shape.
    return cut(text, "        guard ok else { throw EngineError() }\n        try withExtendedLifetime(tensors)",
               "        priorChunks = nil", """        let drained = DispatchTime.now().uptimeNanoseconds
        guard ok else { throw EngineError() }
        let pitch = capacity
        try fastK32.deferAudit(drained) { rows in
            guard let audit = try FastAudit.begin(enabled: FastK32.audit, prompt: prompt,
                capacity: pitch, reused: reused, independent: independent, limit: limit,
                buffers: buffers, tensors: tensors) else { throw ActiveKV.Failure.history }
            return try audit.finish(rows: rows, buffers: buffers, tensors: tensors)
        }
""")


def marker(text):
    text = once(text, "    private var proof: [String: Any]?", """    private(set) var drained: UInt64 = 0
    private var pending: ((Int) throws -> [String: Any])?""")
    text = cut(text, "    func accept(", "        var marker: [String: Any]", """    func deferAudit(_ stamp: UInt64, _ audit: @escaping (Int) throws -> [String: Any]) throws {
        guard Self.audit, counts != nil, pending == nil, drained == 0 else { throw ActiveKV.Failure.history }
        drained = stamp
        pending = audit
    }

    func receipt(rows: Int, promptSHA: String) throws -> [String: Any] {
        guard let counts, let arm = Self.arm, let audit = pending else { throw ActiveKV.Failure.history }
        pending = nil
        let proof = try audit(rows)
        guard proof["prompt_sha256"] as? String == promptSHA else { throw ActiveKV.Failure.history }
""")
    text = once(text, '"active": 32767', '"active": rows')
    return text[:text.index("        if let proof {")] + """        marker["active_kv"] = proof
        return marker
    }
}
"""


def audit(text):
    text = cut(text, "    // Invoke directly before", "    static func begin(", "    // Called only after native drain.\n")
    text = cut(text, "    // Invoke once after native drain.", "    func finish(buffers:", "")
    text = once(text, "func finish(buffers:", "func finish(rows: Int, buffers:")
    return once(text, "try layout.finish(before: before) {", "try layout.finish(rows: rows, before: before) {")


def logical(text):
    text = once(text, "guard rows == n || rows == n + 63", "guard (n...n+63).contains(rows)")
    text = once(text, "func finish(before:", "func finish(rows: Int, before:")
    text = cut(text, "        let after = try snapshot(", "        return [\"schema\": 1,",
               "        let final = try snapshot(rows: rows, read: read)\n")
    return once(text, '"prefill": before.record, "prefix_after_decode": after.root,',
                '"prompt_after": before.record,')


PATCHES = {CMD: command, KIT+"PromptReader.swift": reader, KIT+"Oscilla.swift": session,
           KIT+"FastK32.swift": marker, KIT+"FastAudit.swift": audit, KIT+"ActiveKV.swift": logical}


def generate(source):
    folder = Path(source).resolve(strict=True)
    base = json.loads(read(folder/"stage.json", BASE))
    files = {p:read(folder/p, pin) for p, pin in base["output"].items()}
    for p, transform in PATCHES.items():
        files[p] = transform(files[p].decode()).encode()
    hashes = {p:sha(raw) for p, raw in files.items()}
    require({p for p, h in hashes.items() if h != base["output"][p]} == set(PATCHES), "overlay scope")
    recipe = dict(schema=1, profile="k32-completion", fast_stage=BASE, natural=True, cap=64,
                  kv_group_size=base["kv_group_size"], row_bytes=base["row_bytes"],
                  prompts=base["prompts"], output=hashes, model=base["model"],
                  generator={p.name:sha(p.read_bytes()) for p in (Path(__file__), MAIN)})
    return files, enc(recipe)


def stage(source, out=None):
    files, receipt = generate(source)
    if out is not None:
        out = out.absolute()
        require(out.resolve() == out and ".build" in out.parts and
                Path(source).resolve() not in out.parents, "fresh private stage")
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, raw in {**files, "stage.json":receipt}.items():
            path = out/name
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with path.open("xb") as f:
                os.fchmod(f.fileno(), 0o700 if name=="build.sh" else 0o600)
                f.write(raw)
    return sha(receipt)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    opt = parser.parse_args()
    os.umask(0o077)
    print(stage(opt.source, opt.out))
