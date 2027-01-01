"""Disabled 32K natural-stop source composition shared by staging and replay."""
from hashlib import sha256
from pathlib import Path
import runpy
from types import FunctionType

ROOT = Path(__file__).resolve().parents[1]
KNOWN = "a3660636daf3aa385c185eb5025df67cd592e7aa9034c9143dc90e7464721703"


def need(condition, why):
    if not condition:
        raise ValueError(why)


def source(name, pin):
    path = ROOT/name
    need(path.resolve(strict=True) == path, "source path")
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == pin, "source drift")
    return raw


BIND = "NaturalSource/binding.py"
RECEIPTS = "FitTransferRetry/receipts.py"
source(BIND, "4b1e758b1497aa34290c8964834cd2e3feec173c6f35d169cf1b018d340045cd")
source(RECEIPTS, "a58e47d86ce4643abe769e9cf785d0f5b30e3779b5e50d22daa54346b290be7c")
M = runpy.run_path(str(ROOT/BIND))
C = runpy.run_path(str(ROOT/RECEIPTS))
CLI, once, hold, F = (M[k] for k in ("CLI", "once", "HOLD", "FIXTURE"))
swift = source("NaturalExchange/Exchange.swift",
               "bb2992568a75e368d17640679ca7859ce3512d34bcb9e261b72584a76ffa1dc3")
helpers, main = swift.split(b'@main\n')
# Reuse only the generic constructor. The synthetic constants never enter the CLI.
frame = F[F.index(b'            func frame('):F.index(b'                let synthetic')]
send = main[main.index(b'        try BeforeOutput().check('):main.index(b'        try wire.send(STDOUT_FILENO')]
replacement = b"""            func transportDisabled() throws {
"""+hold+b"""
            }
            try transportDisabled()
"""+frame+b"""            let wire = Wire(end: DispatchTime.now().uptimeNanoseconds + 2_000_000_000)
            try wire.configure(3, O_WRONLY)
            try wire.configure(4, O_RDONLY)
            var prefix = Data()
            while prefix.count < 40 {
                guard let bytes = try wire.readReply(40 - prefix.count), !bytes.isEmpty
                else { throw ActiveKV.Failure.history }
                prefix.append(bytes)
            }
            guard prefix.count == 40, prefix.prefix(8) == Data("FITPRE01".utf8)
            else { throw ActiveKV.Failure.history }
            let pin = Data(prefix.suffix(32))
            let frameBytes = try frame(pin)
"""+once(send,b'.check(frame,',b'.check(frameBytes,')+b"""            try wire.check()"""
write = b'try FileHandle.standardOutput.write(contentsOf: json)'


def undo(joined):
    out = joined.copy()
    need(out[CLI].startswith(helpers),'helper')
    out[CLI] = once(out[CLI][len(helpers):],replacement,F+hold)
    return out


def _splice(bound, evidence):
    raw = bound[CLI]
    for part in (M['gate'](evidence),b'json.append(10)',F+hold,
                 b'try retainPrivateEnd(endWords, stdout: json)',write):
        need(raw.count(part)==1,'anchor')
        raw = raw.split(part)[1]
    raw = bound[CLI]
    for name in (b'BeforeOutput',b'private struct Wire',b'enum Reject',b'FITPRE01',b'@main\nenum Fixture'):
        need(name not in raw,'collision')
    out = bound.copy()
    out[CLI] = helpers+once(raw,F+hold,replacement)
    need(undo(out)==bound,'reverse')
    return out


def derive(template, evidence):
    """Require the entire pinned template. Never enable either disabled Swift guard."""
    out = _splice(M["derive"](template, evidence), evidence)
    need(M["undo"](undo(out), evidence) == template, "reversal")
    raw = out[CLI]
    for marker in (M["gate"](evidence), hold, b"try transportDisabled()", b"try frame(pin)",
                   b"try BeforeOutput().check(frameBytes", write):
        need(raw.count(marker) == 1, "missing or duplicate guard")
        raw = raw.split(marker)[1]
    result = M["O"]["inventory"](out)
    if evidence == M["EXAMPLE"]:
        need(result == KNOWN, "published example drift")
    return out, result


def compatible(doc):
    """Additional veto after the original gate. This check cannot establish quality."""
    x = C["X"]
    need(len(doc["cases"]) == len(x["SCHEDULE"]) == 21, "fixed coverage")
    for i, (case, role) in enumerate(zip(doc["cases"], x["SCHEDULE"], strict=True)):
        state, answer = case["state"], case["answer"]
        end = state["stop_index"]
        need(type(case["index"]) is int and case["index"] == i
             and (case["name"], case["mode"]) == role and case["failures"] == []
             and type(end) is int and 0 < end < 64 and type(state["stop_id"]) is int
             and state["stop_id"] == 151645 and x["same"]([end, 151645],
                     [answer["stop_index"], answer["stop_id"]]), "incompatible stop at " + str(i))


def compose_after_replay(repo, trial, tokenizer, data, pin, evidence):
    """The same prerequisite checks run on both paths before source construction."""
    n, v = C["N"], C["V"]
    v["verify"](repo, trial, tokenizer)
    doc = C["X"]["replay"](data, pin, evidence, tokenizer, stopped=False)
    n["gate"](doc, pin, evidence)
    compatible(doc)
    return derive(n["overlay"](v["compose"](repo)[0]), evidence)


def linked():
    """Return a private module view. Keep the original viewer and all checks intact."""
    fn = C["open_chain"]
    need(fn.__globals__["N"] is C["N"] and fn.__globals__["X"] is C["X"]
         and fn.__closure__ is None, "consumer identity")
    # run_path returns a copy. Updating only that dictionary leaves the old
    # compositor in the replay function's global namespace.
    natural = dict(C["N"], compose_after_replay=compose_after_replay)
    replay = FunctionType(fn.__code__, dict(fn.__globals__, N=natural), fn.__name__, fn.__defaults__)
    replay.__kwdefaults__ = fn.__kwdefaults__
    return dict(C, N=natural, open_chain=replay)
