"""In-memory natural EOS source overlay. The public command only checks an inert template."""
from pathlib import Path
from hashlib import sha256
import json
import runpy

HERE = Path(__file__).resolve().parent
for filename, want in (
    ("retry.py", "2e0f652177a6f9410e233dfac0923b30bb1f316a24b7dad537df72ef03255459"),
    ("verify.py", "de777d36608cf52d1e31786db11f77b4715766da56796e46ef29ebc310c8a21e"),
):
    if sha256((HERE/filename).read_bytes()).hexdigest() != want:
        raise ValueError("verifier drift")
V = runpy.run_path(str(HERE/"verify.py"))
X, G, R, require = (V[k] for k in ("X", "G", "R", "require"))
CLI, READER = G["COMMAND"], G["READER"]
SESSION = READER.replace("PromptReader.swift", "Oscilla.swift")
ENGINE = "Sources/OscillaEngine/Engine.cpp"
BLOCK = "NATURAL_PHASE_DISABLED"


def overlay(files):
    require(X["pin"]({k:X["digest"](v) for k,v in files.items()}) == G["MAP"], "forced source drift")
    output = files.copy()

    def edit(key, old, new):
        require(output[key].count(old.encode()) == 1, "ambiguous edit")
        output[key] = output[key].replace(old.encode(), new.encode())

    # No next-step submission before the current token is tested for EOS.
    edit(ENGINE, "queued < i + 2", "queued < i + 1")
    edit(SESSION, "let push: (UInt32) -> Bool", """private(set) var emitted = 0
    let push: (UInt32) -> Bool
    func emit(_ token: UInt32) -> Bool {
        emitted += 1
        return push(token)
    }""")
    edit(SESSION, "if !fixed && (token == 151645 || token == 151643) { return false }", "")
    edit(SESSION, "generated.append(token)", """generated.append(token)
            if token == 151645 || token == 151643 { return false }""")
    edit(SESSION, "guard fixed, !independent, generated.count == 64,",
         "guard !fixed, !independent, (2...64).contains(generated.count), generated.last == 151645,")
    edit(SESSION, "history = prompt + generated + [151645, 198]", "history = prompt + generated + [198]")
    edit(SESSION, "Benchmarks pass frozen ids and require a fixed output length, including EOS.",
         "The retry records the first EOS and never feeds it back.")
    edit(READER, "takeUnretainedValue().push(token)", "takeUnretainedValue().emit(token)")
    edit(READER, "freshKVAudit = try withExtendedLifetime", "guard (2...limit).contains(sink.emitted) else { throw ActiveKV.Failure.history }\n        freshKVAudit = try withExtendedLifetime")
    edit(READER, "audit.finish(before: before, read: plane)",
         "audit.finish(before: before, consumed: sink.emitted - 1, read: plane)")
    edit(READER, "rows == n || rows == n + 63", "(n...n + 63).contains(rows)")
    edit(READER, "func finish(before: Mark, read:", "func finish(before: Mark, consumed: Int, read:")
    edit(READER, "snapshot(rows: n + 63,", "snapshot(rows: n + consumed,")
    edit(CLI, 'guard env["OS_FIT_TRANSFER"]', 'guard false /* '+BLOCK+' */, env["OS_FIT_TRANSFER"]')
    edit(CLI, "fixed: true", "fixed: false")
    edit(CLI, "result.ids.count == limit", """callbacks.count == result.ids.count,
                  (2...limit).contains(result.ids.count), result.ids.last == 151645""")
    edit(CLI, 'output["native_active_rows"] = length + 63', '''guard let predicted = output["token_ids"] as? [UInt32],
              let final = proof["final"] as? [String: Any],
              final["active_tokens"] as? Int == length + predicted.count - 1
        else { throw ActiveKV.Failure.history }
        output["native_active_rows"] = length + predicted.count - 1
        output["finish"] = "eos"
        output["forced_evidence"] = env["OS_FIT_FORCED_EVIDENCE"]''')
    return output


def gate(replayed, pin, evidence):
    info = X["summary"](replayed)
    require(info["complete"] and info["spent"] == info["responses_checked"] == 21
            and info["retained_questions"] == 6 and info["retained_fields"] == 32
            and info["verdict"] == "review_only" and info["plan"] == pin
            and info["evidence"] == evidence and X["valid"](evidence), "forced phase incomplete")


def compose_after_replay(repo, trial, tokenizer, data, pin, evidence):
    """Supply authenticated fresh forced export pins. Operator authority remains external."""
    V["verify"](repo, trial, tokenizer)
    replayed = X["replay"](data, pin, evidence, tokenizer, stopped=False)
    gate(replayed, pin, evidence)
    files = overlay(V["compose"](repo)[0])
    require(X["pin"]({k:X["digest"](v) for k,v in files.items()}) == TEMPLATE, "template drift")
    files[CLI] = files[CLI].replace(('false /* '+BLOCK+' */').encode(),
                                  ('env["OS_FIT_FORCED_EVIDENCE"] == "'+evidence+'"').encode())
    return files, X["pin"]({k:X["digest"](v) for k,v in files.items()})


TEMPLATE = "a9c4706ceeefb1fb338fa41a1f1eb12a0e18dcb297b1b80f4f5484037fe02244"
