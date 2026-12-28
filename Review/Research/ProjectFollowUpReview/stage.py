"""Small, hash-bound Swift overlay. Never resolve packages or recompile a native object."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NATIVE = ROOT.parent / "project-interactive-check"
BENCH = NATIVE / "Apps/BaselineBench"
XCODE = BENCH / ".build/xcode"
DEP = XCODE / "SourcePackages/checkouts"
LIB = XCODE / "Build/Products/Release"
FIXTURE = NATIVE / "tests/fixtures/context_16k.qwen3.ids.json"
STOCK = LIB / "oscilla"
CLI = ["probe", str(FIXTURE), "--max-tokens", "64", "--stop-at-eos", "--follow-up",
       "What was at Central? Reply with only the cargo name."]
NATIVE_PIN = "a21dc7fac2ce96e5e376af82a3367e11bbeb2167"
STOCK_PIN = "717fd8541c5a3796603cdd71f05c0baac86778bb9b5bf49734859a80ada122bc"
FIXTURE_PIN = "e317709ad2b6effaa1ab3be625461721ba220b339911681ac7869053e883dcb4"
SOURCE = {
    "OscillaSessionKit/Oscilla.swift": "7cd92dbcb36321e94ee601713de61762792d91adde0c90a13f7effae6947203b",
    "OscillaSessionKit/PromptReader.swift": "d33e6621949dd6aee07252e07752e0fd6b4970142b568dda704a9df1ad0dffba",
    "oscilla/Command.swift": "0ee4b689f7bbcac8e66f6dd6a2a64292f9228f6f68951f1d7443fa26b1e5a73f",
}
OBJECTS = ("Cmlx ComplexModule Crypto EventSource Hub HuggingFace InternalCollectionsUtilities "
           "Jinja MLX MLXLLM MLXLMCommon MLXNN MLXOptimizers Numerics OrderedCollections "
           "OscillaKernels RealModule Tokenizers _NumericsShims yyjson OscillaCore OscillaEngine").split()
BUNDLES = ["mlx-swift_Cmlx.bundle", "swift-crypto_Crypto.bundle", "swift-transformers_Hub.bundle"]
HEADERS = {
    "OscillaEngine": NATIVE / "Sources/OscillaEngine/include/OscillaEngine.h",
    "yyjson": DEP / "yyjson/src/yyjson.h",
    "_NumericsShims": DEP / "swift-numerics/Sources/_NumericsShims/include/_NumericsShims.h",
}
CMLX = DEP / "mlx-swift/Source/Cmlx/include"
INPUTS_PIN = "aafc282bfc578fb4819d3030db99b791f5962cd4a83a1b757585f9f63949e194"
MARKS = ("assembled matched reserved ready prepared graph predicted cache buffers "
         "native_return").split()
GEOMETRY = "capacity_before capacity_after new_rows remaining_rows planes".split()
MEMORY = "faults pageins cowFaults majorFaults minorFaults compressed physFootprint".split()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def inventory():
    files = list(HEADERS.values()) + [HEADERS["OscillaEngine"].with_name("OscillaProjectBudget.h")]
    files.extend(p for p in CMLX.rglob("*") if p.is_file())
    for name in OBJECTS:
        files.append(LIB / (name + ".o"))
        if name not in {"Cmlx", "_NumericsShims", "yyjson", "OscillaEngine"}:
            files.append(LIB / (name + ".swiftmodule/arm64-apple-macos.swiftmodule"))
    for name in BUNDLES:
        files.extend(p for p in (LIB / name).rglob("*") if p.is_file())
    return {str(p.relative_to(NATIVE)): digest(p) for p in files}


def once(s, old, new):
    require(s.count(old) == 1, "Swift anchor: " + old)
    return s.replace(old, new)


def render(sources):
    require({k: sha256(v).hexdigest() for k, v in sources.items()} == SOURCE, "Swift source drift")
    s = {Path(k).name: v.decode() for k, v in sources.items()}
    reader = once(s["PromptReader.swift"], "final class PromptReader {",
                  "final class PromptReader {\n    let probe = FollowClock()")
    # Stamp the existing synchronous path. Add no new eval, array conversion or fence.
    t = "DispatchTime.now().uptimeNanoseconds"
    for anchor, label, extra in [
        ("reserve(prompt.count + limit, keep: reused)", "matched", "capacity_before = capacity"),
        ("let input = LMInput(tokens:", "reserved", "capacity_after = capacity"),
        ("let rem: LMInput.Text", "ready", "new_rows = input.text.tokens.size"),
        ("let output = withPreparedCache", "prepared", "remaining_rows = rem.tokens.size"),
        ("eval(prediction)", "graph", ""),
        ("let tensors = cache.flatMap", "predicted", ""),
        ("guard cache.allSatisfy", "cache", "planes = tensors.count"),
        ("let ok = withExtendedLifetime", "buffers", ""),
        ("guard ok else", "native_return", ""),
    ]:
        extra = f"probe.{extra}\n        " if extra else ""
        reader = once(reader, anchor, f"probe.{label} = {t}\n        {extra}{anchor}")
    fields = "".join(f"    var {name}: UInt64 = 0\n" for name in MARKS)
    fields += "".join(f"    var {name}: Int = 0\n" for name in GEOMETRY)
    clocks = ", ".join(f'"{name}": {name} - start' for name in MARKS)
    counts = ", ".join(f'"{name}": {name}' for name in GEOMETRY)
    reader += f"""
final class FollowClock {{
{fields}
    func read(_ start: UInt64) -> [String: Any] {{
        let offsets: [String: UInt64] = [{clocks}]
        return ["elapsed_ns": offsets, {counts}]
    }}
}}
"""
    s["PromptReader.swift"] = reader
    s["Oscilla.swift"] = once(s["Oscilla.swift"], "private let reader: PromptReader",
                               "private let reader: PromptReader\n    var probe: FollowClock { reader.probe }")
    cmd = once(s["Command.swift"], "import OscillaSessionKit\n", "")
    # Limit this disposable binary to the one registered command. Bind the fixture
    # path in the launch environment instead of interpolating local paths into Swift.
    anchor = "var args = CommandLine.arguments"
    cmd = once(cmd, anchor, '''let env = ProcessInfo.processInfo.environment
        guard env["OS_FOLLOW_PHASE"] == "1", env["OS_LOCAL_M5_QUEUE"] == "1",
              env["OS_CORE_QUEUE"] == "1", env["OS_REQUIRE_POWER"] == "1",
              let fixture = env["OS_FOLLOW_FIXTURE"], !fixture.isEmpty,
              Array(CommandLine.arguments.dropFirst()) ==
                ["probe", fixture, "--max-tokens", "64", "--stop-at-eos", "--follow-up",
                 "What was at Central? Reply with only the cargo name."]
        else { throw Usage("Unregistered diagnostic") }
        ''' + anchor)
    cmd = once(cmd, "let tokens = try prompt()", "let tokens = try prompt()\n                session.probe.assembled = " + t)
    counters = ", ".join(f'"{k}": memory.{k}' for k in MEMORY)
    anchor = '"engine": "oscilla-cpp-metal"'
    cmd = once(cmd, anchor, '"phase": session.probe.read(start), "memory": [' + counters +
               '],\n                    ' + anchor)
    s["Command.swift"] = cmd
    return {name: value.encode() for name, value in s.items()}


def staged():
    def revision(path):
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    require(revision(NATIVE) == NATIVE_PIN, "native checkout")
    require(revision(DEP / "mlx-swift-lm") == "f7184693987515412daf57f0fc2f4e2066a57524", "LM revision")
    require(revision(DEP / "mlx-swift") == "7ede4fd6d05f63305c1c0ebf4f8c1909a637c574", "MLX revision")
    require(digest(STOCK) == STOCK_PIN and digest(FIXTURE) == FIXTURE_PIN, "stock/fixture")
    require(sha256(compact(inventory())).hexdigest() == INPUTS_PIN, "Release object/module/header drift")
    files = render({k: (BENCH / "Sources" / k).read_bytes() for k in SOURCE})
    files["headers/module.modulemap"] = "".join(
        f'module {name} {{header "{path}" export *}}\n' for name, path in HEADERS.items()).encode()
    return files


def check(slot):
    for name, data in staged().items():
        path = slot / name
        require(not path.is_symlink() and path.read_bytes() == data, "stale staged file")
    for name in BUNDLES:
        require((slot / name).is_symlink() and (slot / name).resolve() == LIB / name, "bundle")
    exe = slot / "follow-probe"
    require(exe.is_file() and not exe.is_symlink(), "missing Swift diagnostic")
    return digest(exe)


def build(slot):
    files = staged()
    slot.mkdir(mode=0o700)
    (slot / "headers").mkdir()
    for name, data in files.items():
        (slot / name).write_bytes(data)
    for name in BUNDLES:
        (slot / name).symlink_to(LIB / name)
    with tempfile.TemporaryDirectory(dir=slot) as cache:
        subprocess.run([
            "/usr/bin/swiftc", "-target", "arm64-apple-macos14.0", "-parse-as-library",
            "-swift-version", "5", "-O", "-whole-module-optimization",
            "-package-name", "BaselineBench", "-module-name", "FollowProbe",
            "-module-cache-path", cache, "-I", LIB, "-I", slot / "headers", "-Xcc", "-I" + str(CMLX),
            *(slot / n for n in files if n.endswith(".swift")),
            *(LIB / (n + ".o") for n in OBJECTS),
            "-Xlinker", "-dead_strip", "-Xlinker", "-rpath", "-Xlinker", "/usr/lib/swift", "-lc++",
            "-framework", "Foundation", "-framework", "Metal", "-framework", "Accelerate",
            "-o", slot / "follow-probe",
        ], check=True, timeout=180)
    return check(slot)
