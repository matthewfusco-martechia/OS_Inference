"""Pure in-memory overlay for the disabled FitTransferRetry natural template."""
from hashlib import sha256
import json

TEMPLATE = 'a9c4706ceeefb1fb338fa41a1f1eb12a0e18dcb297b1b80f4f5484037fe02244'
OUTPUT = '408df1a5f5aec6325ca1c3dd9dc03285f5cb7f8b23a83a96c2feb2c5c34c666e'
ENGINE = 'Sources/OscillaEngine/Engine.cpp'
HEADER = 'Sources/OscillaEngine/include/OscillaEngine.h'
KIT = 'Apps/BaselineBench/Sources/OscillaSessionKit/'
READER, SESSION = KIT+'PromptReader.swift', KIT+'Oscilla.swift'
CLI = 'Apps/BaselineBench/Sources/oscilla/Command.swift'
DISABLED = 'guard false /* NATURAL_PHASE_DISABLED */'

STORE = """
// No global state. Only completed calls expose a snapshot.
// Header: emitted, submitted, waited, prefix rows, drained, stop reason.
// Each event: ordinal, prediction, callback return, submitted, waited.
struct FitEnd {
    uint32_t words[6 + 5 * 64]{};
    bool ready = false;
};
"""
TAKE = """
bool osc_fit_take_end(OscModel *m, uint32_t *out, size_t count) {
    if (!m || !m->fitEnd.ready) return false;
    bool ok = out && count == 6 + 5 * 64;
    if (ok) std::copy_n(m->fitEnd.words, count, out);
    m->fitEnd = {};
    return ok;
}
"""
EMIT = """
        FitEnd end{};
        bool contiguous = true;
        auto& w = end.words;
        auto observe = [&](uint32_t token) {
            if (w[0] >= 64) throw std::runtime_error("Fit callback overflow");
            bool keep = emit(context, token);
            uint32_t ordinal = w[0]++;
            auto *event = w + 6 + ordinal * 5;
            event[0] = ordinal;
            event[1] = token;
            event[2] = keep;
            event[3] = w[1];
            event[4] = w[2];
            if (!keep) w[5] = token == 151645 ? 1u : 2u;
            return keep;
        };
"""
EXTRACT = """
        var words = [UInt32](repeating: 0, count: 326)
        let taken = words.withUnsafeMutableBufferPointer { buffer in
            osc_fit_take_end(native, buffer.baseAddress, buffer.count)
        }
        guard taken, Int(words[0]) == sink.emitted, words[4] == 1, words[5] == 1,
              Int(words[3]) == prompt.count + sink.emitted - 1
        else { throw ActiveKV.Failure.history }"""


def _changes():
    h = 'typedef struct OscModel OscModel;'
    yield HEADER, h, h+"""
// Disabled research target only. Synchronous one-shot extraction after generation.
bool osc_fit_take_end(OscModel *model, uint32_t *words, size_t count);
"""
    yield ENGINE, 'struct OscModel {', STORE+'struct OscModel {\n    FitEnd fitEnd{};'
    yield ENGINE, 'void osc_reset(OscModel *m) { m->prefix.clear(); }', (
        TAKE+'void osc_reset(OscModel *m) { m->fitEnd = {}; m->prefix.clear(); }')
    guard = '        require(m && prompt && count && limit && emit,'
    yield ENGINE, guard, '        if (m) m->fitEnd = {};\n'+guard
    yield ENGINE, '            m->prefix.clear();', '            m->fitEnd = {};\n            m->prefix.clear();'
    yield ENGINE, '        if (!emit(context, first) || limit == 1) return true;', (
        EMIT+'        if (!observe(first) || limit == 1) return true;')
    submit = '                gpu.submit(uint32_t(count) + queued, queued);'
    wait = '            uint32_t token = gpu.wait(i);'
    yield ENGINE, submit, submit+'\n                contiguous = contiguous && queued == w[1];\n                ++w[1];'
    yield ENGINE, wait, wait+'\n            contiguous = contiguous && i == w[2];\n            ++w[2];'
    yield ENGINE, 'if (!emit(context, token)) break;', 'if (!observe(token)) break;'
    yield ENGINE, '        gpu.finish();\n', """        gpu.finish();
        w[3] = static_cast<uint32_t>(m->prefix.size());
        w[4] = 1;
        end.ready = contiguous;
        m->fitEnd = end;
"""
    yield READER, 'sink: TokenSink) throws -> Int {', 'sink: TokenSink) throws -> (Int, [UInt32]) {'
    count = '        guard (2...limit).contains(sink.emitted) else { throw ActiveKV.Failure.history }'
    yield READER, count, count+EXTRACT
    yield READER, '        return reused\n', '        return (reused, words)\n'
    yield SESSION, 'throws -> (ids: [UInt32], reused: Int) {', (
        'throws -> (ids: [UInt32], reused: Int, endWords: [UInt32]) {')
    yield SESSION, 'let reused = try reader.generate(', 'let (reused, words) = try reader.generate('
    yield SESSION, 'return (generated, reused)', 'return (generated, reused, words)'
    turn = 'func runTurn(_ prompt: () throws -> [UInt32]) throws -> '
    yield CLI, turn+'[String: Any] {', turn+'([String: Any], [UInt32]) {'
    yield CLI, '            return [\n                "engine":', '            return ([\n                "engine":'
    yield CLI, '            ]\n        }\n\n        var output = try runTurn { ids }', """            ], result.endWords)
        }

        let (turn, endWords) = try runTurn { ids }
        var output = turn"""
    write = '        try FileHandle.standardOutput.write(contentsOf: json)'
    yield CLI, write, """        func retainPrivateEnd(_ words: [UInt32], stdout: Data) throws {
            throw ActiveKV.Failure.history // FIT_END_TRANSPORT_DISABLED
        }
        try retainPrivateEnd(endWords, stdout: json)
"""+write


def inventory(files):
    table = {name:sha256(raw).hexdigest() for name,raw in files.items()}
    return sha256((json.dumps(table,sort_keys=True,separators=(',',':'))+'\n').encode()).hexdigest()


def _apply(files):
    out = files.copy()
    for key,old,new in _changes():
        if out[key].count(old.encode()) != 1:
            raise ValueError('missing or ambiguous source anchor')
        out[key] = out[key].replace(old.encode(),new.encode())
    if DISABLED.encode() not in out[CLI]:
        raise ValueError('natural gate')
    return out


def overlay(files):
    if inventory(files) != TEMPLATE:
        raise ValueError('disabled template drift')
    out = _apply(files)
    if inventory(out) != OUTPUT:
        raise ValueError('observer drift')
    return out
