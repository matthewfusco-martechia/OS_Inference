"""Stage an isolated overlay from the reviewed finer prompt schedule. No checkout writes."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
HELPER = HERE.parent / "ProjectDecodeYield/stage.py"
if HELPER.resolve() != HELPER or sha256(HELPER.read_bytes()).hexdigest() != "de429d325c07049db4a68143d2cd24682f96843a9de9afd41590bab0a2648dbb":
    raise ValueError("wrong source inventory")
D = runpy.run_path(str(HELPER))
inventory, digest, read, check = (D[k] for k in ("inventory", "digest", "READ", "CHECK"))
BASE = "7b8a66cdb8cd6d1d2ccb48021e39d367a96311b46dadda5fb5a7db78c48e3ae7"
SOURCE = "2891babe6bcc1a7a5b7de8753cfabdd8b9fc7a9f09731c8207b5e3c18d4fe123"
SESSION = "Research/ProjectSession/"
GATES, STEPS, WARM, HOST = [SESSION + name + ".swift" for name in
                            ("PromptGates", "PromptBoundary", "WarmControl", "InteractiveContract")]
READER = "Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift"
BUILD = "scripts/project/build.sh"
DEPENDENCIES = {
    "mlx-swift-lm/Libraries/MLXLLM/Models/Qwen3.swift":
        "669a5bc17db782184758072d96fe6ce1a58c8eee1d2af548890ef6d415722c31",
    "mlx-swift/Source/MLXNN/Quantized.swift":
        "ba8252d70aab7ecf93eb3d050abc6a59962e66ad5f96e61cfeeafd6c2a86ad5c",
    "mlx-swift/Source/MLX/MLXArray.swift":
        "2ca6b2d77d9b66d046ced282ff54d69b98be7de785b38fa487701f2a7d5e3a92",
}

MODE = '''
enum PromptPolling: String, Sendable {
    case fine, four

    static let selected = Result {
        guard let mode = ProcessInfo.processInfo.environment["OS_PROJECT_PROMPT_POLLING"],
              let choice = PromptPolling(rawValue: mode) else { throw LiveError.boundary }
        return choice
    }

    func validate(n: Int, mode: InteractiveMode, label: String, value: Int) throws {
        let deadlines = [50, 848, 442, 1240, 246, 1030, 638, 1436]
        guard n == 8192, mode == .deadline, let pair = deadlines.firstIndex(of: value) else {
            throw LiveError.boundary
        }
        let index = 2 * pair + ((self == .fine) == pair.isMultiple(of: 2) ? 0 : 1)
        guard label == String(format: "polling-8192-%02d", index) else { throw LiveError.boundary }
    }
}
'''
SUCCESSOR = '''        if try PromptPolling.selected.get() == .four {
            // KV0, then normalized input, gate, up, next layer KV.
            switch code {
            case 41: return 81
            case 81...119: return code - 39
            case 42...80: return code + 78
            case 120...158: return code - 119
            case 1...38: return code + 81
            default: throw LiveError.boundary
            }
        }
'''
LOOP = '''                    for offset in promptGates.offsets {
                        let code = offset + layer - 1
                        try promptGates.evaluate(code, at: layer - 1)
                        try liveOpportunity(pass, job, end: end, layer: code)
                        if !pass.inbox.polling(job) { break }
                        try checkpoint()
                    }
                    if !pass.inbox.polling(job) { break }'''


def render(source):
    data = dict(source)
    check(digest(data) == BASE, "wrong finer prompt parent")

    def edit(key, anchor, value):
        text = data[key].decode()
        check(text.count(anchor) == 1, "stale source " + key)
        data[key] = text.replace(anchor, value).encode()

    def region(key, start, end, value):
        text = data[key].decode()
        a = text.index(start)
        edit(key, text[a:text.index(end, a)], value)

    edit(STEPS, "import Foundation", "import Foundation\n" + MODE)
    edit(STEPS, "        switch code {", SUCCESSOR + "        switch code {")
    guard = '              let choice = env["OS_PROJECT_BOUNDARIES"], let arm = PromptArm(rawValue: choice)'
    edit(STEPS, guard, guard + ", arm == .fine")
    at = "    let cases = try Fixture.load("
    edit(HOST, at, '''    #if OS_PROJECT_BOUNDARIES
    try PromptPolling.selected.get().validate(n: n, mode: mode, label: args[4], value: value)
    #endif
''' + at)

    region(GATES, "private final class ObservedGate", "final class PromptGates {",
           read(HERE, "Projections.swift.in").decode() + "\n")
    edit(GATES, "    private let window = PromptWindow<MLXArray>()",
         '''    private let window = ProjectionWindow()
    let mode: PromptPolling
    let offsets: [Int]
    private(set) var samples = [[Evidence]]()''')
    init = "        try ObservedGate.install(window, in: model, native: native)"
    edit(GATES, init, '''        let selected = try PromptPolling.selected.get()
        mode = selected
        offsets = selected == .four ? [81, 42, 120] : [42]
''' + init)
    region(GATES, "    func evaluateGate(", "    func evaluated(", '''    func evaluate(_ code: Int, at index: Int) throws {
        guard active != nil, pickup == nil else { throw LiveError.boundary }
        try window.evaluate(code, at: index, four: mode == .four)
    }

''')
    edit(GATES, '        records.append(["slot":', '''        samples.append(window.samples)
        records.append(["slot":''')
    edit(GATES, '"evaluated": window.consumed', '"evaluated": window.evaluations')
    edit(READER, '''                    try promptGates.evaluateGate(layer - 1)
                    try liveOpportunity(pass, job, end: end, layer: 41 + layer)
                    if !pass.inbox.polling(job) { break }
                    try checkpoint()''', LOOP)
    edit(WARM, '        var line = Data("PROJECT_BOUNDARIES ".utf8)', '''        guard let gates, gates.samples.count == 2 else { throw LiveError.boundary }
        augmented["polling"] = gates.mode.rawValue
        augmented["samples"] = gates.samples
        var line = Data("PROJECT_PROMPT_POLLING ".utf8)''')

    lines = ['[[ "$3" == boundaries ]] || exit 64']
    for key, pin in DEPENDENCIES.items():
        lines.append(f'[[ "$(shasum -a 256 "$dep/{key}" | cut -d" " -f1)" == "{pin}" ]] || exit 65')
    edit(BUILD, "for b in ", "\n".join(lines) + "\nfor b in ")
    return data


def stage(base, out=None, verify=False):
    data = render(inventory(Path(base)))
    check(digest(data) == SOURCE, "changed polling overlay")
    check(out is not None or not verify, "missing output")
    if out is not None:
        path = Path(out).absolute()
        check(path.resolve() == path, "unsafe staging path")
        if not verify:
            path.mkdir(mode=0o700, exist_ok=False)
            for key, contents in data.items():
                target = path / key
                target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                with target.open("xb") as f:
                    f.write(contents)
        check(inventory(path) == data, "native source drift")
    return SOURCE


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    print(stage(args.base, args.out, args.check))
