"""Offline Swift source composition only. Does not provide the C API or a launch path."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "SeparateReaders"
DRIVER = "4efd08c90aaa077f8cc4f5ed3e50a1a4be14eb7ce5c1809b0bcddeb1d6cc61c3"
PRIOR = "21fba7ff835dd366c7957661802685a6cfe81dfbbf5983e805a24586b500eb3b"
AUDIT = "Research/ProjectSession/ActiveAudit.swift"
EXTRA = {
    AUDIT: "6bf6e36cebbe8fe325fae7386452c1fa80cd444e307bca5b508907791f189830",
    "Peer.swift.in": "57d3a103c829f1e97b41911ad326123bb82baf572533199bc5f4471b9bfc8440",
    "Reader.swift.in": "92df8071683bf5276ea0b8ef1cbb79e8100920885866e371071ebe9702b7845b",
    "Handle.swift.in": "cfa014366a0071d26e45ce43b042f4630912282bb5ea2f04ee01c00701d81fca",
}


def verify(data, pin):
    if sha256(data).hexdigest() != pin:
        raise ValueError("source identity")


verify((BASE/"stage.py").read_bytes(), DRIVER)
base = runpy.run_path(str(BASE/"stage.py"))
once = base["once"]


def inputs(root):
    raw = base["inputs"](root)
    raw.update({name: ((root if name == AUDIT else HERE)/name).read_bytes() for name in EXTRA})
    return raw


def stage(raw):
    data = dict(raw)
    for key, pin in EXTRA.items():
        if key not in data:
            raise ValueError("missing source")
        verify(data.pop(key), pin)
    prior = base["stage"](data)
    verify(prior, PRIOR)
    source = prior.decode()
    source = once(source, "!OS_WILLOW_PAIR", "!OS_PROJECT_PROBE || !OS_SHARED_CHECKPOINT")
    # Remove the prior two-mapping refusal only in this independent peer composition.
    begin = source.index("    static func admit(_ auto: Bool)")
    end = source.index("\n}", begin)
    source = once(source, source[begin:end], "")
    for line in ("        try PairPlan.admit(enabled)\n",
                 "        try PairPlan.admit(slot == 1 || slot == 2 || slot == 7)\n"):
        source = once(source, line, "")
    source = once(source, "_ parent: CheckpointLease, _ pin: Data, _ enabled: Bool)",
                  "_ parent: CheckpointLease, _ pin: Data, _ enabled: Bool, _ host: ProjectReader)")
    source = once(source, "Willow(manifest, root, directory, lease, modelBytes, auto)",
                  "Willow(manifest, root, directory, lease, modelBytes, auto, reader)")
    source = once(source, "child = try await ProjectReader(directory: directory, scope: auth.scope, authorization: auth)",
                  "child = try await ProjectReader(peerOf: host, parent: parent, willow: auth, pin: pin, auto: enabled)")
    anchor = "    package func decode(_ tokens: [UInt32]) -> String {"
    source = once(source, anchor, raw["Reader.swift.in"].decode()+"\n"+anchor)
    source = once(source, "let name, path, sha256, project: String",
                  "let name, path, sha256, project, session: String")
    anchor = "        let single = (4...6).contains(slot)"
    source = once(source, anchor, "        try manifest.checkPair()\n"+anchor)
    anchor = '            try verifyPairOwner(parent, "orchard", guest.model)'
    source = once(source, anchor, """            try verifyLeases(parent, guest.lease, guest.model)
            _ = try verifiedCharge(child, guest.auto)""")
    anchor = '        guest.record = ["setup_ns": guest.setup, "ready_ns": guest.provisioned,'
    source = once(source, anchor, """        let accounted = try verifiedCharge(child, guest.auto)
        guest.record = ["mapped_and_reserved_bytes": accounted, "peer_verified": true,
                        "setup_ns": guest.setup, "ready_ns": guest.provisioned,""")
    source = once(source, "    var visible: UInt64 = 0",
                  "    var visible: UInt64 = 0\n    var visibleCount = 0")
    source = once(source, "                visible = now()", "                visible = now()\n                visibleCount = ids.count")
    anchor = "        try require(u.generated == ids.count && u.prefixUsed == u.reused)"
    source = once(source, anchor, anchor + """
        guard ids.count <= 64, ids.count == times.count, ids.last == 151643 || ids.last == 151645,
              !ids.dropLast().contains(where: { $0 == 151643 || $0 == 151645 }),
              visibleCount > 0, visibleCount < times.count, arrival < first,
              times[visibleCount-1] <= visible, visible <= times[visibleCount], last <= end,
              u.activeTokens == entry.length + ids.count - 1,
              u.activeBytes == u.activeTokens * 46080,
              u.privateTokens + u.prefixUsed == u.activeTokens,
              u.processed + u.reused == entry.length else { throw EngineError("Incomplete turn") }""")
    # Metadata is pinned first. Authorize every actual fixture read, including B and donor.
    start = source.index("        let single = (4...6).contains(slot)")
    stop = source.index("        let modelBytes =", start)
    source = once(source, source[start:stop], """        let lease = try CheckpointLease(directory: directory, account: "synthetic",
                                        project: "orchard", execution: profile)
        defer { lease.revoke() }
""")
    start = source.index("        let expected = try ProjectIdentity(", source.index("        let modelBytes ="))
    stop = source.index("        let scope = lease.scope", start)
    source = once(source, source[start:stop], """        let agentAccess = try accessRecord(lease, "orchard", modelBytes)
        let (item, prompt) = try manifest.input(root, 8192, "agent_b")
        try lease.requireActive(owner: lease.scope)
""")
    begin = source.index("        if single {")
    end = source.index('            let (base, seed) = try manifest.input', begin)
    source = once(source, source[begin:end], """        do {
            let donorAccess = try accessRecord(lease, "orchard", modelBytes)
""")
    anchor = '            try require(base.project == "orchard"'
    source = once(source, anchor, "            try lease.requireActive(owner: lease.scope)\n" + anchor)
    source = once(source, "    var record: JSON?", "    var record: JSON?\n    var access: JSON?")
    read = '            let (entry, ids) = try guest.manifest.input(guest.root, 8192, "chat_short")'
    source = once(source, read, """            guest.access = try accessRecord(guest.lease, "willow", guest.model)
""" + read)
    source = once(source, '            result["guest"] = metadata', """            guard let chatAccess = guest.access else { throw ProjectAccessError.mismatched }
            result["access"] = ["agent_b": agentAccess, "baseline": donorAccess, "chat_short": chatAccess]
            result["guest"] = metadata""")
    source += "\n" + raw["Peer.swift.in"].decode()
    prompt = (raw[base["KIT"]+"PromptReader.swift"] + raw[AUDIT]).decode()
    anchor = "    deinit { osc_close(value) }"
    prompt = once(prompt, anchor, raw["Handle.swift.in"].decode()+anchor)
    return {"PromptReader.swift": prompt.encode(), "ProjectReader.swift": source.encode()}
