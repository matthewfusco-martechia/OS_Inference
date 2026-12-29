"""Stage a one-ticket cancellation regression over the approved transfer host."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
DOCS = HERE.parents[1] / "docs/prefill"
GEN = HERE.parent / "ProjectBackgroundProbe/stage.py"
GENERATOR = "4f0a257e23506bc80e9881c371070ccee1ad124d6e5f1acceb655d5dffbbf983"
REVISION = "3e51caaa6cb02ba5a5416d4cb3b7f8c5c8bd5396"
NATIVE = "9c1da3245ad1fede6f5e149a682fced2d4172b8b2d9708f4b1eafdb86f9b9a66"
PARENT = "3f0b825985f5c41283cc6a4489289756e0e1c5fc8e5043a4ede246a1e696fbae"
CONTROLS = (
    "7a47e01c5198b2fa00ddc6c47374b119edc0c186193588dce2fa1f7ca9a5d68e",
    "b168559c37935cde2c0ccb3c47440bcd9fa2f0bc86fa89b6725579a543d1e698",
    "42fc82e59e18651cff845f9459957424174b3b29943ed075b86d77008285605e",
)
FAULTS = ("success", "cancel-gap", "cancel-four")
if GEN.resolve() != GEN or sha256(GEN.read_bytes()).hexdigest() != GENERATOR:
    raise ValueError("different source inventory helper")
G = runpy.run_path(str(GEN))
read, encode, digest, once, require = (G[k] for k in ("read", "encode", "digest", "once", "require"))
ENTRY, BUILD = G["ENTRY"], G["BUILD"]
HOST = G["HOST"] + "/InteractiveContract.swift"
INBOX = G["HOST"] + "/LiveInbox.swift"
FLAG = "OS_PROJECT_TRANSFER_CANCEL"


def commands():
    return [["transfer-cancel", f"transfer-32704-{i:02d}", name, "64"] for i, name in enumerate(FAULTS)]


def pinned(path, pin):
    raw = read(path)
    require(path == path.resolve() and digest(raw) == pin, "different public evidence")
    return json.loads(raw)


def anchors():
    p = pinned(DOCS / "project-cycle2/evidence/t-edge-32704-02/data/plan.json", PARENT)
    require(p["n"] == 32704 and p["revision"] == REVISION and p["sources"] == NATIVE
            and p["study"] == "transition" and len(p["controls"]) == 3, "different transfer parent")
    for slot, pin in enumerate(CONTROLS):
        path = DOCS / f"project-cycle/evidence/stop-32704/0{slot+3}.json"
        row, = pinned(path, pin)["events"]
        ref = {k: row[k] for k in ("ids", "active_tokens", "cache_sha256", "prompt_sha256")}
        require(row["slot"] == slot and row["forced"] is False and row["reused"] == 0
                and row["size"] == 32704 and row["case"] == ("agent_a", "agent_b", "chat_short")[slot]
                and ref == p["controls"][slot], "different natural control")
    return p["controls"]


def guarded(text):
    return f"#if {FLAG}\n{text}\n#endif\n"


def instrument(text):
    # Observe accepted or rejected requests at the one locked inbox boundary.
    # Read item.transfer even for a child cancelled before publication. The
    # original handoffProof field continues to describe served tickets only.
    key = "    private var transferred: [String: UInt64]?"
    text = once(text, key, key + "\n" + guarded("""    private var requests = 0, retries = 0
    func transferWitness(_ receipt: LiveReceipt, _ job: LiveJob, _ grant: LiveGrant)
        throws -> (requests: Int, retries: Int, transfer: [String: UInt64]?) {
        try lock.withLock {
            guard receipt.inbox === self, receipt.job === job, job.key === key,
                  job.grant === grant, valid(grant), grant.slot == 2, job.state.terminal,
                  requests == 1, retries == 0 else { throw LiveError.boundary }
            return (requests, retries, job.transfer)
        }
    }"""))
    for anchor, counter in (
        ("            let job = LiveJob(key, grant, prompt, limit, 0, stops)", "requests += 1"),
        ("            let job = LiveJob(key, grant, prompt, limit, share ? visible.count : 0, stops)",
         "if grant.slot == 2 { retries += 1 }"),
        ("                let direct = LiveJob(key, foreground, item.prompt, item.limit, 0, item.stops)",
         "retries += 1"),
    ):
        text = once(text, anchor, guarded("            " + counter) + anchor)
    return text


def host(text, source):
    # Retain the real detached producer, read lane, callbacks, branch evidence,
    # model fingerprint, grant checks and post-ACK revocation from the parent.
    key = "    private var visible = [Int: UInt64]()"
    text = once(text, key, key + "\n" + guarded("""    fileprivate var originalReceipt: LiveReceipt?
    private var cancelFourth = false
    private var cancelTime: UInt64?"""))
    key = "        callbacks[slot].append(at)"
    text = once(text, key, key + "\n" + guarded("""        if slot == 2, let receipt = originalReceipt {
            guard inbox.identify(receipt) === job, receipt.status == .running,
                  receipt.delivered.count == ordinal else { throw LiveError.boundary }
            if cancelFourth && ordinal == 4 { try cancelOriginal(receipt) }
        }"""))
    begin = "    let cases = try Fixture.load("
    end = "    let trial = InteractiveRun(reader, scope, inbox, grants, cases, mode, value)"
    require(text.count(begin) == text.count(end) == 1, "different authority setup")
    authority = text[text.index(begin):text.index(end)+len(end)]
    source = once(source, "    // PINNED AUTHORITY", authority)
    source = once(source, "    // EXACT COMMANDS", "    let allowed = " + json.dumps(commands()))
    refs = ",\n".join('        TransferReference(prompt: "{prompt_sha256}", cache: "{cache_sha256}", '
                      'active: {active_tokens}, ids: {ids})'.format(**ref) for ref in anchors())
    source = once(source, "        // NATURAL CONTROLS", refs)
    return text + "\n" + guarded(source.rstrip())


def compose(base):
    root = Path(base).resolve(strict=True)
    files = G["inventory"](root)
    build = read(root / BUILD)
    require(digest(encode(G["hashes"]({**files, BUILD: build}))) == NATIVE, "different transition base")
    source = read(HERE / "Transfer.swift.in")
    files[HOST] = host(files[HOST].decode(), source.decode()).encode()
    files[INBOX] = instrument(files[INBOX].decode()).encode()
    start = "    static func launch() async throws {\n        #if OS_PROJECT_COMBINED"
    files[ENTRY] = once(files[ENTRY].decode(), start, """    static func launch() async throws {
        #if OS_PROJECT_TRANSFER_CANCEL
        try await transferCancel(manifest: pin, profile: profile, emit: record)
        #elseif OS_PROJECT_COMBINED""").encode()
    builder = G["builder"](build).decode()
    builder = once(builder, 'set -- "$xroot" background combined', 'set -- "$xroot" transfercancel handoff')
    builder = once(builder, "-DOS_PROJECT_BACKGROUND_RELEASE ", "-D" + FLAG + " ")
    files["build.sh"] = builder.encode()
    return files, dict(schema=1, revision=REVISION, source_sha256=NATIVE, parent_plan=PARENT,
                       controls=list(CONTROLS), commands=commands(), flag=FLAG, wait_limit_ms=5000,
                       timing_eligible=False, files=G["hashes"](files),
                       helpers={"stage.py": digest(read(HERE / "stage.py")), "Transfer.swift.in": digest(source),
                                "ProjectBackgroundProbe/stage.py": GENERATOR})


def check(base, out):
    files, manifest = compose(base)
    out = Path(out).absolute()
    require(out.resolve() == out and read(out/"stage.json") == encode(manifest), "different stage")
    require(G["inventory"](out) == {k:v for k,v in files.items() if k != "build.sh"}
            and read(out/"build.sh") == files["build.sh"], "different staged sources")
    return manifest


def stage(base, out):
    files, manifest = compose(base)
    out = Path(out).absolute()
    require(out.resolve() == out and ".build" in out.parent.parts, "new private .build slot required")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, raw in {**files, "stage.json": encode(manifest)}.items():
        dest = out / name
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with dest.open("xb") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(raw)
    return check(base, out)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.check:
        require(args.out is not None, "missing slot")
        result = check(args.base, args.out)
    elif args.out:
        result = stage(args.base, args.out)
    else:
        result = compose(args.base)[1]
    print(digest(encode(result)))
