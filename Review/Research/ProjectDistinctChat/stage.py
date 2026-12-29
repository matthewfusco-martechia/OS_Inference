"""Add the isolated equal-length private chat test to a pinned release build."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
BASE = HERE.with_name("ProjectRetainedChat")
INPUT = HERE.with_name("ProjectDistinctChatCheck") / "fixtures.json"
INPUT_SHA = "c3d407ed2f5f4a7afe54e60710e4fffcea2ecf1769799e67f6fda174301059e0"
TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
PARENT = "2cb44321e6ac441625f90bae527850910de90b6d643f5bc3d6368c55a3c00005"
PINS = {
    "stage.py": "25e079fb6c0d3504dcdca0f7120e883053c64a09f2fcdaa95a05a3538bf12b32",
    "mock.py": "af2bda316537856a2cfd147296b53ec0178dfd13dc8946793f85cee2fe1a0fee",
    "RetainedHost.swift": "158485d786a1ddeb0a8a78418f3c644f9652710eeb7a59929bffba7920751be9",
    "RetainedReader.swift": "b4e378140712032386924e6508d21a296211a074e288b8c984a8c2f345680743",
}
for filename, pin in PINS.items():
    path = BASE / filename
    if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("stale retained source " + filename)
R = runpy.run_path(str(BASE / "stage.py"))
G = R["G"]
read, digest, encode, once, require = [G[k] for k in ("read","digest","encode","once","require")]
READER, ENTRY, CONTRACT = [G[k] for k in ("READER","ENTRY","CONTRACT")]
FLAG = "OS_PROJECT_DISTINCT_CHAT"


def inputs(raw):
    require(digest(raw) == INPUT_SHA, "unregistered private inputs")
    obj = json.loads(raw)
    require(raw == encode(obj) and obj["schema"] == 1 and obj["input_tokens"] == 128 and
            obj["output_limit"] == 64 and obj["tokenizer_sha256"] == TOKENIZER and
            len(obj["rows"]) == 2, "private registry")
    rows = obj["rows"]
    for i, row in enumerate(rows):
        ids, digits = row["prompt_ids"], row["digits"]
        require(row["case"] == f"chat_t{i}" and row["answer"] == ("128204","973695")[i]
                and len(ids) == 128 and all(type(n) is int and 0 <= n < 151936 for n in ids)
                and ids[:3] == [151644,872,198] and digits == ids[3:9]
                and digits == [15 + int(c) for c in row["answer"]]
                and row["prompt_sha256"] == digest(encode(ids)), "private prompt")
    require(set(rows[0]["digits"]).isdisjoint(rows[1]["digits"]) and
            rows[0]["prompt_ids"][9:] == rows[1]["prompt_ids"][9:], "distinct early digits only")
    return rows


def reader(text):
    # Only a separately issued authority accepts 134 active rows. The old
    # 191-row rule and the empty-session combined entry are unchanged.
    anchor = "extension ProjectReader {\n    private var independentChat: Bool {"
    text = once(text, anchor, """#if OS_PROJECT_DISTINCT_CHAT
protocol DistinctChatAuthorization: RetainedAuthorization {
    var expectedPrivateHistory: [UInt32] { get }
}

extension ProjectReader {
    private func exactPrivateChat(_ grant: any DistinctChatAuthorization) -> Bool {
        guard let chat = branches[2] else { return false }
        return chat.prefixUsed == 0 && chat.capacity == 512 && chat.privateRows == 128 + 7 - 1 &&
               chat.history == grant.expectedPrivateHistory
    }
}
#endif

""" + anchor)
    anchor = "    private var independentChat: Bool {\n"
    text = once(text, anchor, anchor + """        #if OS_PROJECT_DISTINCT_CHAT
        if let grant = authorization as? any DistinctChatAuthorization {
            return project == nil && branches.count == 1 && exactPrivateChat(grant)
        }
        #endif
""")
    anchor = "        let bytes = branches.values.reduce(project?.allocated ?? 0)"
    return once(text, anchor, """        #if OS_PROJECT_DISTINCT_CHAT
        if let grant = authority as? any DistinctChatAuthorization, !exactPrivateChat(grant) {
            throw EngineError("distinct_state")
        }
        #endif
""" + anchor)


def trial(parent):
    # Duplicate the private host only inside the new compile guard. Keep the
    # synchronized offer, cancellation, service and resume code from its parent.
    a, b = "private final class ContinuationTrial {", "\nfunc retainedProbe("
    require(parent.count(a) == parent.count(b) == 1, "unknown trial")
    t = parent[parent.index(a):parent.index(b)]
    require(t.count("ContinuationGrant") == 2, "wrong grant type")
    t = once(t, a, "private final class DistinctTrial {").replace("ContinuationGrant","DistinctGrant")
    t = once(t, "let ref = t.forced ? previousChat : naturalReplies[slot]",
             "let name = try grant.verifyTurn(t, cancelledAt: count, reader: reader)")
    t = once(t, "t.tokenTimes.count == t.ids.count, t.fixture.pin == ref.prompt",
             "t.tokenTimes.count == t.ids.count")
    t = once(t, '"case": ref.name', '"case": name')
    t = once(t, """        if let count {
            guard case .failure(let error) = result, error is CancellationError,
                  t.ids == Array(ref.ids.prefix(count)) else""", """        if count != nil {
            guard case .failure(let error) = result, error is CancellationError else""")
    t = once(t, "let u = try t.validate()", "let u = try t.validate()\n            try grant.accept(t, u)")
    t = once(t, """hash == ref.cache, u.activeTokens == ref.active,
                  t.ids == ref.ids, u.sharedTokens""", "u.sharedTokens")
    require("ref." not in t and "previousChat" not in t, "old control reference")
    t = once(t, "let f = inputs[slot]", "let f = try slot == 2 ? grant.issueDirect() : inputs[slot]")
    t = once(t, "forced: slot == 2, reuse: slot != 2", "forced: false, reuse: slot != 2")
    marker = "        let a = Turn(inputs[0], plan, reuse: true), chat = Turn(inputs[2], nested)"
    t = once(t, marker, """        let small = UInt64(512 * rowBytes)
        guard privateBytes == small, nested.budget.tail_bytes == small,
              nested.budget.held_bytes == small + plan.budget.extra_bytes,
              nested.budget.required_bytes == 2 * small + plan.budget.extra_bytes
        else { throw EngineError("distinct_state") }
""" + marker)
    marker = "        try interrupted(permit)"
    t = once(t, marker, """        guard try !grant.allowReplacement(grant.next, prompt: grant.direct.fixture.prompt),
              grant.replacements == 0 else { throw ProjectAccessError.mismatched }
""" + marker)
    t = once(t, "guard grant.approvals == 1 else", "guard grant.approvals == 1, grant.replacements == 1 else")
    t = once(t, '"replay_denied": true,', '"replay_denied": true, "stale_chat_denied": true,')
    return once(t, '"mode": "retained-chat"', '"mode": "distinct-chat"')


def compose(combined):
    files, parent = R["compose"](combined)
    require(digest(encode(parent)) == PARENT, "different retained stage")
    controls = inputs(read(INPUT))
    helpers = {s: read(HERE / s) for s in ("stage.py", "DistinctGrant.swift", "DistinctHost.swift")}
    swift = '\n'.join('    PrivateTest("{case}", "{answer}", digits: {digits}, '
                      'ids: {prompt_ids}, pin: "{prompt_sha256}"),'.format(**row) for row in controls)
    grant = once(helpers["DistinctGrant.swift"].decode(), "    // PINNED DISTINCT INPUTS", swift)
    base = files[CONTRACT].decode()
    condition = "#if OS_PROJECT_COMBINED && OS_PROJECT_BACKGROUND_RELEASE && OS_PROJECT_RETAINED_CHAT && "
    files[CONTRACT] = "\n".join((base, condition + FLAG, grant, trial(base),
                                  helpers["DistinctHost.swift"].decode(), "#endif\n")).encode()
    files[READER] = reader(files[READER].decode()).encode()
    old = "        try await retainedProbe(manifest: pin, profile: profile, emit: record)"
    files[ENTRY] = once(files[ENTRY].decode(), old, """        #if OS_PROJECT_DISTINCT_CHAT
        if CommandLine.arguments.dropFirst(3).first == "distinct-chat" {
            try await distinctProbe(manifest: pin, profile: profile, emit: record)
            return
        }
        #endif
""" + old).encode()
    marker = "-DOS_PROJECT_RETAINED_CHAT "
    files["build.sh"] = once(files["build.sh"].decode(), marker, marker + "-D" + FLAG + " ").encode()
    manifest = dict(schema=1, revision=G["BASE"], source_sha256=G["NATIVE"], parent_stage=PARENT,
                    controls=parent["controls"], fixtures=INPUT_SHA, helpers=G["hashes"](helpers),
                    files=G["hashes"](files))
    return files, manifest


def check(combined, out):
    files, manifest = compose(combined)
    out = Path(out)
    require(not out.is_symlink() and read(out / "stage.json") == encode(manifest), "stage registration")
    require(G["inventory"](out) == {k:v for k,v in files.items() if k != "build.sh"} and
            read(out / "build.sh") == files["build.sh"], "different source inventory")
    return manifest


def stage(combined, out):
    files, manifest = compose(combined)
    out = Path(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, raw in {**files, "stage.json":encode(manifest)}.items():
        dest = out / name
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(raw)
    return check(combined, out)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--combined", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    obj = (check if args.check else stage)(args.combined, args.out)
    print(encode(dict(schema=1,source_sha256=G["NATIVE"],stage_sha256=digest(encode(obj)))).decode(),end="")
