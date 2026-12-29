"""Prepare an in-memory, pinned Swift inbox experiment. Native execution is explicit."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
BASE = HERE.with_name("ProjectBackgroundRelease")
PINS = {
    "Research/ProjectSession/LiveInbox.swift":
        "81e0560d6be96b0061e7724fcaa4887f0d7745a115edbf494d40751938faec5d",
    "Research/ProjectSession/InteractiveProducer.swift":
        "5c89431ef9756bec7bc1536f65492f3f5190a79e929de27f88ea23c06d08c4f1",
    "Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift":
        "e86b7750198e8a548bb27a936e2731cab45788a74b876578aabe10014e7d4345",
    "Apps/BaselineBench/Sources/OscillaSessionKit/ProjectStorage.swift":
        "929b785cb45294d63e066016cd7259128324aeed77bc0cf034800a7d972c2d06",
}
RELEASE = "55f0f5339bbfd4de88b45f8dbc4809feb5eec2392b2e13d6da98606507708c63"
HELPER = "5442eb60290592cb0a76bf02ff3c791b650e000ac9f414fcb72b0c5115e2d52a"
DEFINES = ("LIVE", "DYNAMIC", "RELIABLE", "INTERACTIVE", "BACKGROUND_RELEASE", "INBOX_RETIREMENT")
RESULT = "PASS baseline-queued retired-denied fresh-served reissue-refused epoch-checked"


def digest(raw):
    return sha256(raw).hexdigest()


def read(path, pin=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing regular source {path.name}")
    raw = path.read_bytes()
    if pin is not None and digest(raw) != pin:
        raise ValueError(f"unexpected source {path.name}")
    return raw.decode()


def change(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError("missing or ambiguous insertion")
    return text.replace(anchor, replacement)


def add_ledger(source):
    # These are the only changes inside the original inbox. Record the
    # publishing grant inside the existing successful publication lock.
    inserts = (
        ("    fileprivate let received: UInt64\n", "    fileprivate let stamp = Publication()\n"),
        ("    private var grants = [Int: LiveGrant]()\n",
         "    private var published = [Int: (Publication, LiveGrant)]()\n"),
        ("            mutation()\n", "            published[job.slot] = (job.stamp, job.grant)\n"),
    )
    for anchor, extra in inserts:
        source = change(source, anchor, anchor + "    #if OS_PROJECT_INBOX_RETIREMENT\n"
                        + extra + "    #endif\n")
    return source


def render(repo):
    inbox, producer, reader, storage = (read(repo / key, pin) for key, pin in PINS.items())
    release = read(BASE / "Release.swift", RELEASE)
    # Reuse precisely the state observers and section extractor of the existing
    # experiment, without executing its CLI or re-reading unchecked source.
    helper = {"__name__": "release_helper", "__file__": str(BASE / "check.py")}
    exec(compile(read(BASE / "check.py", HELPER), helper["__file__"], "exec"), helper)
    section = helper["section"]
    for anchor in (helper["FIELDS"], "    private var liveInbox: LiveInbox?\n",
                   "        if liveInbox != nil {\n"):
        if reader.count(anchor) != 1:
            raise ValueError("reader binding changed")
    parts = {
        "SYNC": section(reader, "    private let authorization: (any ProjectAuthorization)?",
                        "    private let prefill = "),
        "FIELDS": helper["REVISION"],
        "OPERATIONS": section(reader, "    private func claimLane(", "    package func auditBranch("),
        "BIND": section(reader, "    func connectLive(", "    func auditLive("),
    }
    fixture = read(HERE / "Fixture.swift")
    for name, part in parts.items():
        fixture = change(fixture, "// INJECT " + name, part)
    return "\n".join((storage, add_ledger(inbox), producer, release,
                      read(HERE / "Retirement.swift"), fixture))


def run(source):
    with tempfile.TemporaryDirectory(prefix="inbox-retirement-") as cache:
        command = ["swift", "-swift-version", "6", "-package-name", "InboxRetirement",
                   "-module-cache-path", cache, *["-DOS_PROJECT_" + x for x in DEFINES], "-"]
        process = subprocess.run(command, input=source, text=True, check=True,
                                 stdout=subprocess.PIPE, timeout=60)
    if process.stdout != RESULT + "\n":
        raise ValueError("Swift fixture did not finish as specified")
    return RESULT


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("repo", type=Path)
    p.add_argument("--run", action="store_true", help="also interpret Swift using a temporary module cache")
    args = p.parse_args()
    swift = render(args.repo)
    print(json.dumps(dict(schema=1, swift_sha256=digest(swift.encode()), sources=PINS,
                          result=run(swift) if args.run else None, device_tested=False,
                          eligible_for_release=False), sort_keys=True))
