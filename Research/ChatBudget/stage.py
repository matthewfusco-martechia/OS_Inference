"""In-memory rendering only. No build or launch path. Uses the checked-out sources."""
from hashlib import sha256
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
DEV=HERE.parents[1]
BASE='Sources/OscillaEngine/'
METAL=BASE+'Metal/MetalBackend.mm'
BACK=BASE+'Backend.hpp'
CAPI=BASE+'include/OscillaEngine.h'
ENGINE=BASE+'Engine.cpp'
READER='Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift'
TRIAL='Research/ProjectSession/InteractiveContract.swift'
PINS={METAL:'3bf0380565cc7fbc3533cfbe2a94907ac35d127f25fad51cb91ace23c1dd5794',
      BACK:'252293ec1832bc0b05cd0bd1bd10b8147754555311cdfbc1519fcdb49e654360',
      CAPI:'87152c71ef1f1d44cc7b6f0bbc7234f68f9ef07d094f0d5de5cc9ba07ef27c17',
      ENGINE:'7fc895344fa73ede29fbc12bd0570adbbff376c45f1448c5b47bf3ef3425a2fe',
      READER:'e86b7750198e8a548bb27a936e2731cab45788a74b876578aabe10014e7d4345',
      TRIAL:'5d2f2e9465f2b93a10e73a4a0bb02d7609848ed09820c533180575d2f12dad6a'}
NAMES=('action','shard0','shard1','arm_ns','allocations','allocated_size','armed_ns','begin_ns','bound_ns',
       'encode0_ns','commit0_ns','encode1_ns','commit1_ns','wait0_ns','ready0_ns',
       'kernel_duration','gpu_duration','drop_ns','dropped_ns','schema','submitted','waited','requests','ends')
FLAG='OS_PROJECT_CHAT_BUDGET'


def need(ok):
    if not ok:
        raise ValueError('unexpected source or ambiguous anchor')


def sha(data):
    return sha256(data).hexdigest()


def text(path):
    need(path.resolve()==path)
    return path.read_bytes()


def original():
    return {f:text(DEV/f) for f in PINS}


def additions(impl):
    # All changes are guarded pure insertions, with no replacement of an
    # existing expression or alteration of a stock return / catch / emit.
    sig='bool osc_chat_probe(OscModel *m, uint32_t action, uint64_t *dst, size_t n)'
    yield CAPI,'bool osc_prepare_project(OscModel *model);',True,sig+';'
    yield BACK,'    virtual void finish() = 0;',True,'    virtual bool weightProbe(uint32_t, uint64_t *, size_t) = 0;'
    yield ENGINE,'bool osc_prepare_project(OscModel *m) {',False,sig+''' {
    if (!m || !m->gpu || !m->projectPrepared || m->projectDecoding || m->dynamicSession)
        return false;
    try { return m->gpu->weightProbe(action,dst,n); }
    catch (...) { return false; }
}'''
    yield METAL,'#include <array>',True,'''#include <time.h>
#if !defined(OS_PROJECT_WARM) || !defined(OS_PROJECT_DYNAMIC) || !defined(OS_PROJECT_COMBINED) || defined(OS_PROJECT_VETO) || !TARGET_OS_OSX
#error Only the dedicated macOS warm reader is supported
#endif'''
    yield METAL,'class MetalBackend final : public Backend {',False,impl
    yield METAL,'    std::vector<Buffer> files, cache, projectCache;',True,'    WeightWindow window;'
    yield METAL,'    void prepareProject() override {',False,'''    bool weightProbe(uint32_t action, uint64_t *dst, size_t n) override {
        return window.control(device,files,action,dst,n);
    }'''
    yield METAL,'        require(c.yarn_factor == 1.0f || frequencies != nil, "Missing YaRN frequencies");',True,'''        window.starting(packed && c.layers==40 && capacity==512 && project &&
                        !project->length && !project->resumeRows && cache.empty() && projectCache.empty());'''
    yield METAL,'        *(uint32_t *)tokens.contents = first;',True,'        window.started();'
    yield METAL,'        [cb commit];',False,'        window.commit(position,step,false);'
    yield METAL,'        [cb commit];',True,'        window.commit(position,step,true);'
    yield METAL,'            require(cb != nil, "Missing decode step");',True,'            window.waiting(step);'
    yield METAL,'            commands[s] = nil;',False,'            window.waited(step,cb);'
    yield METAL,'        if (!failure.empty()) throw std::runtime_error(failure);',False,'        window.finished(failure.empty());'
    yield READER,'    private func enter(_ scope: String) throws {',False,'''    // No token or cache enters this probe. Arm only on a live, empty, authorized reader.
    func weightWindow(_ scope: String, _ inbox: LiveInbox, _ action: UInt32) throws -> [UInt64] {
        try claimLane(scope)
        defer { lane.unlock() }
        guard liveInbox === inbox else { throw LiveError.unbound }
        if action == 4 {
            guard osc_chat_probe(handle.value, 4, nil, 0) else { throw LiveError.boundary }
            return []
        }
        guard !removal.revoked, let authorization, cacheBudget == (2560 << 20),
              action == 3 || ((action == 1 || action == 2) && project == nil && branches.isEmpty)
        else { throw LiveError.boundary }
        try Task.checkCancellation()
        try authorization.requireActive(owner: owner)
        var words = [UInt64](repeating: 0, count: 24)
        guard words.withUnsafeMutableBufferPointer({ osc_chat_probe(handle.value, action,
                                                        $0.baseAddress, $0.count) })
        else { throw LiveError.boundary }
        return words
    }'''
    yield TRIAL,'    private var callbacks = [[UInt64]](repeating: [], count: 3)',True,'''    private var windowProof: [String: UInt64]?'''
    yield TRIAL,'    let cases = try Fixture.load(URL(fileURLWithPath: args[1]), manifest: manifest, size: n)',False,'''    guard n == 32704, env["OS_REQUIRE_POWER"] == "1", ack == "1",
          env["OS_PROJECT_WARM"] == "1", env["OS_PROJECT_WARM_RING"] == "two",
          ["trace", "request"].contains(env["OS_CHAT_BUDGET"] ?? ""),
          (mode == .alone && value == 0) || (mode == .deadline && [638, 1240].contains(value))
    else { throw LiveError.boundary }'''
    yield TRIAL,'        let (answer, route) = try single ? (direct(), "alone") : loaded(sender)',False,'''        let choice = ProcessInfo.processInfo.environment["OS_CHAT_BUDGET"]
        guard choice == "trace" || choice == "request" else { throw LiveError.boundary }
        var closed = false
        defer { if !closed { _ = try? reader.weightWindow(scope, inbox, 4) } }
        _ = try reader.weightWindow(scope, inbox, choice == "trace" ? 1 : 2)'''
    yield TRIAL,'        let (answer, route) = try single ? (direct(), "alone") : loaded(sender)',True,'''        let words = try reader.weightWindow(scope, inbox, 3)
        closed = true
        let names = '''+json.dumps(NAMES)+'''
        guard words.count == names.count, windowProof == nil else { throw LiveError.boundary }
        windowProof = Dictionary(uniqueKeysWithValues: zip(names, words))'''
    yield TRIAL,'        result["visible_ns"] = visible[slot] as Any',True,'''        if slot == 2 {
            guard let windowProof else { throw LiveError.boundary }
            result["weight_window"] = windowProof
        }'''


def render(frozen=None):
    source=original() if frozen is None else dict(frozen)
    need({k:sha(v) for k,v in source.items()}==PINS)
    out={k:v.decode() for k,v in source.items()}
    additions_by_file=[]
    raw=text(HERE/'WeightWindow.mm.in')
    need(sha(raw)=='516f6144c4c12da928e8138fda8fdb3aa9013682718a8b4705d7b5b0852ac724')
    impl=raw.decode()
    for f,anchor,after,code in additions(impl):
        needle=anchor+'\n'
        patch='#if '+FLAG+'\n'+code.rstrip()+'\n#endif\n' if f.endswith('swift') else (
            '#ifdef '+FLAG+'\n'+code.rstrip()+'\n#endif\n')
        # Match complete lines, including indentation in the two Swift event constructors.
        lines=out[f].splitlines(keepends=True)
        need(lines.count(needle)==1)
        lines.insert(lines.index(needle)+int(after),patch)
        out[f]=''.join(lines)
        additions_by_file.append((f,patch))
    importable={k:v.encode() for k,v in out.items()}
    for f,block in reversed(additions_by_file):
        need(out[f].count(block)==1)
        out[f]=out[f].replace(block,'')
    need(all(v.encode()==source[k] for k,v in out.items()))
    return importable


def proof():
    out=render()
    return dict(base=PINS,rendered={k:sha(v) for k,v in out.items()},
                template=sha(text(HERE/'WeightWindow.mm.in')),build=False,authorized=False)


if __name__=='__main__':
    print(json.dumps(proof(),sort_keys=True,separators=(',',':')))
