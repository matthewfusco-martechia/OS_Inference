"""In-memory, non-launchable warm command-lifetime comparator. Python 3.10+."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOST = "Research/ProjectSession/"
ENGINE = "Sources/OscillaEngine/"
READER = "Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift"
PARENT = "348c97fe2972419aa1ad33ed8cd2d78eee13301ddcaaf281cbf0ea26148d9dea"
STAGED = "5d415b4174f630e46a83f5228219a19564fe49f8ff731feb32c29048b5f65b90"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def pinned(rel, expected):
    path = ROOT / rel
    require(path.resolve() == path and sha256(path.read_bytes()).hexdigest() == expected, rel)
    return runpy.run_path(str(path))


N = pinned("Research/ChatTailControl/stage.py",
           "931847453eb79f878ff5c245a7f0671bcfbd69b4a2bfa923d915cbea9907baf7")
inventory = N["inventory"]


def patch(base):
    require(inventory(base) == PARENT and len(base) == 44, "native parent drift")
    f = dict(base)

    def edit(path, anchor, new):
        text = f[path].decode()
        require(text.count(anchor) == 1, path)
        f[path] = text.replace(anchor, new).encode()

    def local(name):
        file = HERE / name
        require(file.resolve() == file, "linked template")
        return file.read_text()

    build = "scripts/project/build.sh"
    edit(build, "umask 077", '''umask 077
[[ "$#" == 3 && "$2" == release-order && "$3" == warm ]] || exit 64''')
    edit(build, "swiftflags=(-swift-version 5 -DOS_PROJECT_PROBE)",
         "swiftflags=(-swift-version 5 -DOS_PROJECT_PROBE -DOS_PROJECT_RETIREMENT -Xcc -DOS_PROJECT_RETIREMENT)")
    edit(build, "opts=(-fvisibility=hidden)", "opts=(-fvisibility=hidden -DOS_PROJECT_RETIREMENT)")
    edit(HOST + "Probe.swift", "        _ = try WarmMode.selection.get()", '''        guard try WarmMode.selection.get() == .one, ["before", "after"].contains(retirementVariant),
              CommandLine.arguments.count == 7, CommandLine.arguments[2] == "32704",
              CommandLine.arguments[3] == "interactive",
              (CommandLine.arguments[5] == "alone" && CommandLine.arguments[6] == "0") ||
              (CommandLine.arguments[5] == "decode" && ["8", "16"].contains(CommandLine.arguments[6]))
        else { throw LiveError.boundary }''')
    warm = HOST + "WarmControl.swift"
    edit(warm, "struct WarmControl {", '''let retirementVariant = ProcessInfo.processInfo.environment["OS_COMPLETED_RELEASE"] ?? ""

struct WarmControl {''')
    edit(warm, '''        var line = Data("PROJECT_WARM ".utf8)
        line.append(try JSONSerialization.data(withJSONObject: report,''',
         '''        var measured = report
        measured["release_order"] = retirementVariant
        var line = Data("PROJECT_COMPLETED_RELEASE ".utf8)
        line.append(try JSONSerialization.data(withJSONObject: measured,''')
    ring = HOST + "WarmRing.h"
    edit(ring, "typedef struct {\n    void *receiver;", '''#ifdef OS_PROJECT_RETIREMENT
typedef struct {
    uint64_t ready_ns, drop_ns, dropped_ns, hint_ns;
    uint32_t ordinal;
} OscRetirement;
#endif

typedef struct {
    void *receiver;''')
    edit(ring, "    OscWarmSegment initial, resumed;", '''    OscWarmSegment initial, resumed;
#ifdef OS_PROJECT_RETIREMENT
    uint64_t (*retire_clock)(void);
    OscRetirement *retire_marks;
    uint32_t retire_capacity, retire_mode, retire_count;
#endif''')
    t = HOST + "WarmTrace.swift"
    edit(t, "final class WarmTrace {", local("Retire.swift.in") + '''
final class WarmTrace {
    private let releases = RetirementLog()''')
    edit(t, "func begin(_ bridge: DynamicBridge, accepting: Bool)",
         "func begin(_ bridge: DynamicBridge, accepting: Bool, slot: Int)")
    edit(t, "        return input", "        releases.bind(input, slot: slot)\n        return input")
    edit(t, "        counts = (context.pointee.initial,", "        releases.finish(context)\n        counts = (context.pointee.initial,")
    edit(t, '"initial": part(counts.0),', '"releases": try releases.evidence(), "initial": part(counts.0),')
    edit(READER, "trace.ring.begin(bridge, accepting: pass.inbox.polling(job))",
         "trace.ring.begin(bridge, accepting: pass.inbox.polling(job), slot: job.slot)")
    edit(ENGINE + "Backend.hpp", "    virtual void finish() = 0;", '''#ifdef OS_PROJECT_RETIREMENT
    virtual void waitAndRelease(uint32_t, OscDynamicContext&, OscRetirement&, void *,
                                void (*)(void *, uint32_t)) = 0;
#endif
    virtual void finish() = 0;''')
    edit(ENGINE + "Metal/MetalBackend.mm", "    void finish() override {",
         local("Retire.mm.in") + "    void finish() override {")
    edit(ENGINE + "Engine.cpp", "        auto begin = [&](uint32_t anchor)", '''#ifdef OS_PROJECT_RETIREMENT
        if (input->retire_mode) {
            require(input->retire_mode <= 2 && input->depth == 1 && input->retire_clock &&
                    input->retire_marks && input->retire_capacity == 63 && !input->retire_count &&
                    prefix.length == 30660 && prefix.capacity == 30720 && capacity == 2560 &&
                    count == 32704 && kvCount == 240 && limit == 64, "Wrong release probe");
        } else {
            require(!input->retire_clock && !input->retire_marks &&
                    !input->retire_count && !input->retire_capacity, "Unexpected release marks");
        }
#endif
        auto begin = [&](uint32_t anchor)''')
    edit(ENGINE + "DynamicDecode.hpp", "                anchor = gpu.wait(i);", '''#ifdef OS_PROJECT_RETIREMENT
                if (initial && trace.retire_mode) {
                    if (depth != 1 || queued != i+1 || requested || emitted != i+1 ||
                        trace.retire_count != i || i >= trace.retire_capacity)
                        throw std::logic_error("Unsafe delivery boundary");
                    auto& mark = trace.retire_marks[i];
                    mark = {};
                    mark.ordinal = i+2;
                    auto deliver = [&](uint32_t token) {
                        if (token >= vocab || emitted != i+1)
                            throw std::logic_error("Invalid completed prediction");
                        anchor = token;
                        ++stats.waited;
                        ++emitted;
                        stopped = !emit(anchor);
                    };
                    gpu.waitAndRelease(i, trace, mark, &deliver, [](void *ctx, uint32_t token) {
                        (*static_cast<decltype(deliver)*>(ctx))(token);
                    });
                    if (emitted != mark.ordinal || !mark.ready_ns || mark.ready_ns > mark.drop_ns ||
                        mark.drop_ns > mark.dropped_ns)
                        throw std::logic_error("Incomplete retirement");
                    ++trace.retire_count;
                    if (stopped) break;
                    if (emitted < limit) {
                        mark.hint_ns = trace.retire_clock();
                        if (pending(emitted)) requested = emitted;
                    }
                    continue;
                }
#endif
                anchor = gpu.wait(i);''')
    return f


def render():
    files = patch(N["read"](ROOT))
    require(inventory(files) == STAGED, "generated inventory mismatch")
    return files


if __name__ == "__main__":
    print(json.dumps(dict(base=PARENT, staged=inventory(render()), launch=False), sort_keys=True))
