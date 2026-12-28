"""Render a private retained-chat continuation from one pinned combined release probe."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"ProjectBackgroundProbe"
PARENT = "24b302b38d6179ca6f6be5cd3dd9114f5b1216d26d7fbaa17ee7cab02f13b186"
PINS = {
    "ProjectBackgroundProbe/stage.py": "4f0a257e23506bc80e9881c371070ccee1ad124d6e5f1acceb655d5dffbbf983",
    "ProjectBackgroundProbe/mock.py": "6427d9791903b321dd94e60c8a76503c162d02d99dc3ca0df2526c389188b6e2",
    "ProjectBackgroundProbe/BackgroundProbe.swift": "12f175d1d2a16136a05891be418e43bc604b2538b1c998106b784b602d16d8d6",
}
for name, pin in PINS.items():
    path = HERE.parent/name
    if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("stale source "+name)
G = runpy.run_path(str(BASE/"stage.py"))
M = runpy.run_path(str(HERE/"mock.py"))
read, digest, encode, once, require = [G[k] for k in ("read","digest","encode","once","require")]
READER, ENTRY, CONTRACT = [G[k] for k in ("READER","ENTRY","CONTRACT")]


def reader(text):
    # The combined reader still requires initial emptiness on its original entry.
    old = "    private var backgroundEpoch = BackgroundEpoch()"
    text = once(text, old, """    private var retainedReady: RetainedPermit?
    private var retainedActive: (permit: RetainedPermit, next: BackgroundBatch)?
    private var backgroundEpoch = BackgroundEpoch() {
        didSet { retainedReady = nil }
    }""")
    old = "        branches[0] = nil\n        branches[1] = nil\n        project = nil\n"
    text = once(text, old, old+"        retainedAfterRelease(ticket)\n")
    # Only this already-authorized, paused combined turn may replace an old chat.
    left = "        func serve(_ chat: ProjectChat, job: CombinedOffer) throws {"
    right = "        func pollLayers(_ part: ProjectTail, job: CombinedOffer) throws {"
    require(text.count(left)==text.count(right)==1, "combined service anchor")
    before, tail = text.split(left)
    body, after = tail.split(right)
    body = once(body, "project == nil, branches.isEmpty,", "project == nil, retainedBoundary(),")
    body = once(body, """            guard !chat.cancelled() else { throw CancellationError() }
            do {""", """            try checkReplacement(chat)
            let retaining = retainedActive != nil
            var childStopped = false
            func childCancelled() -> Bool {
                let cancelled = chat.cancelled()
                childStopped = childStopped || cancelled
                return cancelled
            }
            if !retaining && chat.cancelled() { throw CancellationError() }
            do {
                if retaining && childCancelled() { throw CancellationError() }""")
    body = once(body, "cancelled: chat.cancelled, serviceChat: nil,",
                "cancelled: childCancelled, serviceChat: nil,")
    body = once(body, """                chat.completion(.failure(error))
                throw error""", """                chat.completion(.failure(error))
                // Only an observed child cancellation on the unchanged reader
                // can resume A. Global cancellation and all other errors unwind.
                guard retaining, childStopped, error is CancellationError, !Task.isCancelled,
                      retainedBoundary() else { throw error }""")
    return before+left+body+right+after+"\n"+read(HERE/"RetainedReader.swift").decode()


def compose(combined):
    files,parent = G["compose"](combined)
    require(digest(encode(parent))==PARENT,"unknown background-release probe")
    files[READER] = reader(files[READER].decode()).encode()
    files[ENTRY] = once(files[ENTRY].decode(),"try await backgroundProbe(manifest: pin,",
                        "try await retainedProbe(manifest: pin,").encode()
    old = M["old_chat"]()
    forced = ('ExpectedReply(name: "{case}", prompt: "{prompt_sha256}", cache: "{cache_sha256}", '
              'ids: {ids}, active: {active_tokens})').format(**old)
    source = once(read(HERE/"RetainedHost.swift").decode(), "/* FORCED CONTROL */", forced)
    anchor = "// One synthetic host, one serialized transaction."
    base = files[CONTRACT].decode()
    require(base.count(anchor)==1 and base.endswith("#endif\n"), "host anchor")
    files[CONTRACT] = (base.split(anchor)[0] + source + "\n#endif\n").encode()
    files["build.sh"] = once(files["build.sh"].decode(),"-DOS_PROJECT_BACKGROUND_RELEASE ",
                              "-DOS_PROJECT_BACKGROUND_RELEASE -DOS_PROJECT_RETAINED_CHAT ").encode()
    helpers = {s:digest(read(HERE/s)) for s in ("RetainedHost.swift","RetainedReader.swift","mock.py","stage.py")}
    manifest = dict(schema=1, parent_stage=PARENT, source_sha256=G["NATIVE"], revision=G["BASE"],
                    helpers=helpers, controls=parent["controls"], files=G["hashes"](files))
    return files,manifest


def check(combined, out):
    files,manifest = compose(combined)
    out = Path(out)
    require(not out.is_symlink() and read(out/"stage.json")==encode(manifest),"stage registration")
    require(G["inventory"](out)=={k:v for k,v in files.items() if k!="build.sh"} and
            read(out/"build.sh")==files["build.sh"],"stale reader or host")
    return manifest


def stage(combined, out):
    files,manifest = compose(combined)
    out = Path(out)
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name, raw in {**files,"stage.json":encode(manifest)}.items():
        dest = out/name
        dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with dest.open("xb") as f:
            f.write(raw)
    return check(combined,out)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--combined",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    record = (check if args.check else stage)(args.combined,args.out)
    print(encode(dict(schema=1,source_sha256=G["NATIVE"],stage_sha256=digest(encode(record)))).decode(),end="")
