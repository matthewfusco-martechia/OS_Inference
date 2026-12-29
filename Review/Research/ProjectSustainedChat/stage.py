"""Render only the disposable sustained host. The parent and hardware paths remain read-only."""
from hashlib import sha256
from pathlib import Path
import argparse
import runpy

HERE = Path(__file__).resolve().parent
PINS = {
    "ProjectDecodeYield/stage.py": "de429d325c07049db4a68143d2cd24682f96843a9de9afd41590bab0a2648dbb",
    "ProjectPathCheck/veto.py": "1d3bc2baab79bc8a58af58a6def43f2ba41c6bced3e07d39dd0e3f9a43889848",
    "ProjectLiveCheck/check_warm.py": "39112c576a3025dea325015d400de665ce0ebf75e93d152d199924d7a4d14411",
}
for path, pin in PINS.items():
    f = HERE.parent / path
    if f.resolve() != f or sha256(f.read_bytes()).hexdigest() != pin:
        raise ValueError("changed source dependency " + path)
Y = runpy.run_path(str(HERE.parent / "ProjectDecodeYield/stage.py"))
V, SRC, BUILD, inventory, digest, check, encode = (
    Y[k] for k in ("V","SRC","BUILD","inventory","digest","CHECK","ENC"))
BASE = V["Veto"].source
SOURCE = "0645178e3cd275335f8b8fb896e2cc992de248b2ff52cbdbea87b675026f4d1f"
READER = "Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift"
PARTS = ("Inbox.swift.in","Reader.swift.in","Windows.swift.in","Control.swift.in")


def generate(base):
    files = inventory(base)
    check(digest(files) == BASE, "expected pinned project-before-commit")
    def patch(path, old, new):
        text = files[path].decode()
        check(text.count(old) == 1, "changed anchor " + path)
        files[path] = text.replace(old, new).encode()
    def append(path, part):
        files[path] += b"\n" + V["read"](HERE, part) + b"\n"

    anchor = "swiftflags+=(-DOS_PROJECT_VETO -Xcc -DOS_PROJECT_VETO"
    patch(BUILD, anchor, anchor + " -DOS_PROJECT_SUSTAINED")
    inbox = SRC + "LiveInbox.swift"
    # The veto build does not compile ReliableContract. Expose its two
    # model-free synchronization helpers without opening that command.
    for path, declaration in ((inbox, "var idle: Bool"),
                              (SRC + "InteractiveProducer.swift", "func finished(by deadline: DispatchTime)")):
        guard = "    #if OS_PROJECT_RELIABLE"
        patch(path, guard + "\n    " + declaration,
              guard + " || OS_PROJECT_SUSTAINED\n    " + declaration)
    anchor = "    private var closed = false"
    patch(inbox, anchor, anchor + """
    #if OS_PROJECT_SUSTAINED
    private var sustainedTerminal: LiveJob?
    private var sustainedEpoch = 0
    private var sustainedMarks = [Int: Int]()
    private var sustainedOwners = [Int: LiveGrant]()
    #endif""")
    anchor = "            let grant = LiveGrant(key, slot)"
    patch(inbox, anchor, """            #if OS_PROJECT_SUSTAINED
            // Closing a grant cannot silently transfer its committed state.
            guard sustainedMarks[slot] == nil, slot != 2 || sustainedTerminal == nil
            else { return nil }
            #endif
""" + anchor)
    anchor = "            if !shape || !valid(grant) { finish(job, .denied) }"
    check(files[inbox].count(anchor.encode()) == 2, "changed direct or submitted entry")
    files[inbox] = files[inbox].replace(anchor.encode(),("""            #if OS_PROJECT_SUSTAINED
            if grant.slot == 2 && sustainedTerminal != nil {
                finish(job, .denied)
                return job
            }
            #endif
""" + anchor).encode())
    anchor = "        job.finished = DispatchTime.now().uptimeNanoseconds"
    patch(inbox, anchor, anchor + """
        #if OS_PROJECT_SUSTAINED
        trackSustained(job, status)
        #endif""")
    append(inbox, PARTS[0])
    append(READER, PARTS[1])
    files[SRC+"WarmControl.swift"] += b"""
#if OS_PROJECT_SUSTAINED
func sustainedMemory() throws -> Evidence { try watermarks() }
#endif
"""
    host = SRC + "InteractiveContract.swift"
    load = "    let cases = try Fixture.load("
    patch(host, load, """    #if OS_PROJECT_SUSTAINED
    guard let arm = env["OS_PROJECT_SUSTAINED"], ["idle","cancel","loaded"].contains(arm),
          args[4] == "sustained-8192-" + arm, n == 8192, ack == "1",
          args[5] == (arm == "idle" ? "alone" : "decode"), value == (arm == "idle" ? 0 : 8),
          try VetoArm.selected.get() == .recheck else { throw LiveError.boundary }
    #endif
""" + load)
    start = "    let grants = try (0...2).map { slot -> LiveGrant in"
    patch(host, start, """    #if OS_PROJECT_SUSTAINED
    guard let warm else { throw LiveError.boundary }
    let result = try sustainedTrial(reader, inbox, scope, cases, warm, arm, args[4])
    try emit(result)
    try withExtendedLifetime(reader) { try acknowledge() }
    #else
""" + start)
    patch(host, "    var removals = 0", "    #endif\n    var removals = 0")
    patch(host, "#if OS_PROJECT_WARM\n    if let telemetry",
          "#if OS_PROJECT_WARM && !OS_PROJECT_SUSTAINED\n    if let telemetry")
    for part in PARTS[2:]:
        append(host, part)
    return files


def render(base, out=None, verify=False):
    files = generate(base)
    observed = digest(files)
    check(observed == SOURCE, "unexpected generated source")
    proof = dict(parent=BASE, revision=V["Veto"].revision, generated=observed,
                 paths=sorted(files), inputs={f:V["digest"](V["read"](HERE,f)) for f in (*PARTS,"stage.py")})
    if out:
        if not verify:
            out.mkdir(mode=0o700)
            for path,data in files.items():
                target = out/path
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as handle:
                    handle.write(data)
            with (out/"stage.json").open("xb") as handle:
                handle.write(encode(proof))
        check(not out.is_symlink() and inventory(out) == files and V["read"](out,"stage.json") == encode(proof),
              "unexpected stage content")
    else:
        check(not verify, "missing stage")
    return proof


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=HERE.parents[2]/"project-before-commit")
    p.add_argument("--out", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    print(encode(render(args.base,args.out,args.check)).decode().rstrip())
