"""Compose the natural-stop receiver test over the exact shared K32/V64 host."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "ProjectSharedKeys" / "stage.py"
GENERATOR = "5e42a80996409007bb910dc275fc6fe23817df9026a6da34ea6d2285585aec26"
PARENT = "cfb7081532a8f1e58d3538c54882ceca9e38a020a9094b548236ae765a26c7b1"
if SOURCE.resolve() != SOURCE or sha256(SOURCE.read_bytes()).hexdigest() != GENERATOR:
    raise ValueError("different shared K32 source generator")
K = runpy.run_path(str(SOURCE))
G = K["G"]
PROFILE = K["PROFILE"]
read, encode, digest, once, require = (K[k] for k in ("read", "encode", "digest", "once", "require"))
READER, CONTRACT = G["READER"], G["CONTRACT"]
PLAN = G["HOST"] + "/CombinedPlan.swift"
STOP = G["HOST"] + "/StopContract.swift"


def commands():
    # Re-run all three fresh controls. The prior contract is repeated with
    # the same binary, then only the processing order is reversed.
    source = K["commands"]()
    result = []
    for i, parent in enumerate((3, 4, 5, 8, 8)):
        cmd = source[parent].copy()
        cmd[1] = f"32704-receiver-{i:03d}"
        if i == 4:
            cmd[6], cmd[7] = cmd[7], cmd[6]
        result.append(cmd)
    return result


def _allowlist(rows):
    return ",\n        ".join(json.dumps(row) for row in rows)


def _plan(text):
    text = once(text, '    var eligible: Bool { !alone && names[1] == "agent_b" }',
                '''    private static func pair(_ names: [String]) -> Bool {
        names == ["agent_a", "agent_b", "chat_short"] ||
        names == ["agent_b", "agent_a", "chat_short"]
    }
    var eligible: Bool { Self.pair(names) }''')
    text = once(text, 'case "agent_b": return "shared"', 'case "agent_a", "agent_b": return "shared"')
    text = once(text, '        if trigger == "alone" {',
                '''        guard n == 32704, !forced else { return nil }
        if trigger == "alone" {''')
    text = once(text, '(["agent_a"] + Self.candidates + Self.tickets).contains(names[0])',
                '["agent_a", "agent_b", "chat_short"].contains(names[0])')
    # Restrict loaded runs to the two exact authenticated pairs. The CLI
    # independently checks each full argument vector, including the run label.
    return once(text, '''        guard names.count == 3, names[0] == "agent_a", Self.candidates.contains(names[1]),
              Self.tickets.contains(names[2]) else { return nil }
        if trigger == "contract" {
            guard !forced, n == 8192 || share, names == ["agent_a", "agent_b", "chat_short"] else { return nil }
            arrivalMS = 250
            ordinal = 0
        } else if trigger == "decode-8" || trigger == "decode-20" {
            arrivalMS = 0
            ordinal = trigger == "decode-8" ? 8 : 20
        } else {
            guard let ms = Int(trigger.dropFirst(5)), (50...1450).contains(ms),
                  trigger == "read-\\(ms)" else { return nil }
            arrivalMS = ms
            ordinal = 0
        }''', '''        guard share, priority, trigger == "contract", Self.pair(names) else { return nil }
        arrivalMS = 250
        ordinal = 0''')


def _reader(text):
    # Only this private combined entry point can offer a chat. The producer
    # slot follows its actual fixture, independent of its position in the pair.
    text = once(text, "struct CombinedOffer {", "struct CombinedOffer {\n    let producer: Int")
    text = once(text, "[8192, 32704].contains(prompt.count), [0, 8, 20].contains(job.ordinal)",
                "prompt.count == 32704, share, job.ordinal == 0, [0, 1].contains(job.producer)")
    text = once(text, "scope: scope, agent: 0, shareable: share ? cap : 0",
                "scope: scope, agent: job.producer, shareable: share ? cap : 0")
    text = once(text, "guard agent == 0, paused == 0, reserved > 0,",
                "guard agent == job.producer, paused == 0, reserved > 0,")
    return once(text, "chat.prompt.count == (prompt.count == 8192 ? 128 : 160) || chat.prompt.count == 1024,",
                "chat.prompt.count == 160,")


def _stop(text):
    # Admission is still checked again inside ProjectReader. Only a creator
    # can request a candidate mapping. The receiver must hit the full cap.
    text = once(text, "let create = share && fixture.slot == 0",
                """guard !share || ([0, 1].contains(fixture.slot) && fixture.cap == 30660 &&
                         fixture.width == 2044 && fixture.prompt.count == 32704)
        else { throw EngineError("Invalid shared reservation") }
        let create = share && prefix == 0""")
    return once(text, "let match = reuse && fixture.slot == 1 ? fixture.cap : 0",
                "let match = reuse && plan.budget.candidate_bytes == 0 ? fixture.cap : 0")


def _contract(text):
    text = once(text, _allowlist(K["commands"]()), _allowlist(commands()))
    text = once(text, "        let a = try Reservation(cases[0], share: p.applied)",
                '''        let producer = p.names[0] == "agent_a" ? 0 : 1
        guard p.contract, p.applied, p.priority, !p.deferB, !p.forced,
              cases.map({ $0.slot }) == [producer, 1 - producer, 2],
              cases[0].cap == 30660, cases[1].cap == 30660,
              cases[2].cap == 0, cases[2].prompt.count == 160 else {
            throw EngineError("Invalid receiver roles")
        }
        let a = try Reservation(cases[0], share: p.applied)''')
    text = once(text, "CombinedOffer(ordinal: plan.ordinal,",
                "CombinedOffer(producer: a.fixture.slot, ordinal: plan.ordinal,")
    text = once(text, "    private func cancelB(_ b: Turn) throws {",
                '''    private func cancelReceiver(_ b: Turn) throws {
        guard committed[turns[0].fixture.slot] != nil, committed[2] != nil,
              committed[b.fixture.slot] == nil, b.reuse, published == b.fixture.cap else {
            throw EngineError("Expected only the producer and private chat before cancellation")
        }''')
    text = once(text, "try cancelB(b)", "try cancelReceiver(b)")
    text = once(text, "agent: 1,\n                                    shareable: b.reuse",
                "agent: b.fixture.slot,\n                                    shareable: b.reuse")
    text = once(text, "agent: 1, shareable: 0, limit: limit,",
                "agent: b.fixture.slot, shareable: 0, limit: limit,")
    return once(text, "reader.auditBranch(scope: scope, agent: 0)",
                "reader.auditBranch(scope: scope, agent: turns[0].fixture.slot)")


def compose(combined):
    files, base = K["compose"](combined)
    require(digest(encode(base)) == PARENT and base["files"] == G["hashes"](files),
            "changed parent stage")
    transforms = {PLAN: _plan, READER: _reader, STOP: _stop, CONTRACT: _contract}
    for key, transform in transforms.items():
        files[key] = transform(files[key].decode()).encode()
    manifest = dict(base, commands=commands(), parent_stage=PARENT, parent_commands=[3, 4, 5, 8, 8],
                    helpers={"ProjectSharedKeys/stage.py": GENERATOR, "stage.py": digest(read(HERE/"stage.py"))},
                    files=G["hashes"](files))
    return files, manifest


def check(combined, out):
    files, manifest = compose(combined)
    out = Path(out).absolute()
    require(out.resolve() == out and read(out / "stage.json") == encode(manifest), "unregistered stage")
    require(G["inventory"](out) == {k: v for k, v in files.items() if k != "build.sh"} and
            read(out / "build.sh") == files["build.sh"], "different generated files")
    return manifest


def stage(combined, out):
    out = Path(out).absolute()
    require(out.resolve() == out and ".build" in out.parent.parts, "new private .build directory required")
    files, manifest = compose(combined)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, raw in {**files, "stage.json": encode(manifest)}.items():
        dest = out / name
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(raw)
    return check(combined, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.check:
        require(args.out is not None, "missing stage path")
        result = check(args.combined, args.out)
    elif args.out:
        result = stage(args.combined, args.out)
    else:
        result = compose(args.combined)[1]
    print(digest(encode(result)))
