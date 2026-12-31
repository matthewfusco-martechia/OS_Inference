"""Pure, disabled source overlay. No writes, environment, compiler, or launch."""
from hashlib import sha256
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
KIT = "Apps/BaselineBench/Sources/OscillaSessionKit/"
READER = KIT + "ProjectReader.swift"
WORKER = "Research/PrefixWorker/PrefixWorker.swift"
TRACE = "Review/docs/prefill/project-cycle2/evidence/footprint-02/verified.json"
REGISTRY = "docs/prefill/project-verification/manifest.json"
PINS = {
    READER: "e86b7750198e8a548bb27a936e2731cab45788a74b876578aabe10014e7d4345",
    WORKER: "7950810d01c0f1e1d4400af47417f12360a568c960de4f59d566a881d59f250e",
    KIT+"ProjectStorage.swift": "929b785cb45294d63e066016cd7259128324aeed77bc0cf034800a7d972c2d06",
    KIT+"ProjectPlan.swift": "237462e1cae84b92a0f41379d0d1ffa1411ceecbdcccf3318df9c4d858c3ef16",
    KIT+"PromptReader.swift": "d33e6621949dd6aee07252e07752e0fd6b4970142b568dda704a9df1ad0dffba",
    "Research/ProjectSession/CheckpointLease.swift": "be2b8d52aabf4c773d4efa946efa304f885d2398820beb77f7e87fd9b58b2a19",
    "Research/ProjectSession/AppleArchive.swift": "5686283f89aecf5d484c731b7c82386de571d72a2112dc072e040d3ff00026a1",
    "Sources/OscillaEngine/Engine.cpp": "7fc895344fa73ede29fbc12bd0570adbbff376c45f1448c5b47bf3ef3425a2fe",
    "Sources/OscillaEngine/Metal/MetalBackend.mm": "3bf0380565cc7fbc3533cfbe2a94907ac35d127f25fad51cb91ace23c1dd5794",
    "Sources/OscillaEngine/ProjectBudget.cpp": "42c726c7640864665ac12709060c558f2cab381c5113d9056406f6ba34ec6012",
    "Sources/OscillaEngine/ProjectPrefix.cpp": "f0ecc52ac94e9c7dde9d0656e41418ea57c82a498282e84952e01bf8c32a217e",
    TRACE: "6068ebf87c0afb25dbebcd9695b73cc965a4b31d511a1ccc3be5f016cf83b57e",
    REGISTRY: "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7",
    "Guest.swift.in": "e6e71bc3af7a77212c4e4b4cd4fbe80fbc21aa117d7cfc7c707d76c2fd32f17b",
}


def inputs(root):
    return {name: ((HERE if name == "Guest.swift.in" else root)/name).read_bytes() for name in PINS}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def budget(slot):
    check(type(slot) is int and slot in (0, 1, 2, 3, 7), "unregistered pair")
    mapped = 2*sum(((n+16383)//16384)*16384 for n in (5354381380, 2953517136))
    tail = (2560 if slot in (1, 2, 7) else 8704)*46080
    held = 6144*46080
    protected = 2560*46080
    charged = mapped + held + tail + protected
    return dict(mapped=mapped, held=held, paused=tail, protected=protected, child=512*46080,
                charged=charged, refused=charged >= 12*2**30, launch=False)


def once(text, old, new):
    check(text.count(old) == 1, "anchor")
    return text.replace(old, new)


def stage(raw):
    check(raw.keys() == PINS.keys(), "inventory")
    for name, pin in PINS.items():
        check(sha256(raw[name]).hexdigest() == pin, name)
    trace = json.loads(raw[TRACE])
    check(trace["shard_bytes"] == [5354381380, 2953517136] and
          all(sum(r["memory"]["observed_shard_spans"])*2 == budget(0)["mapped"]
              for r in trace["rows"]), "maps")
    cases = json.loads(raw[REGISTRY])["cases"]
    for role, owner, cap in [("agent_b","orchard",6144), ("baseline","orchard",6144),
                             ("chat_short","willow",0)]:
        check([(r["project"],r["project_tokens"]) for r in cases
               if r["name"] == role and r["size"] == 8192] == [(owner,cap)], "registry")
    reader = raw[READER].decode()
    anchor = "serviceChat: ProjectService?, paused: UInt64 = 0,"
    reader = once(reader, anchor, anchor + " willow: Willow? = nil,")
    boundary = "        func boundary(_ completed: Int) throws {"
    reader = once(reader, boundary, boundary + """
            if let guest = willow {
                try checkpoint()
                if guest.event == nil && now() >= guest.arrival {
                    try serveWillow(guest, completed, spec.width, &lastService, reserved)
                }
                try checkpoint()
                return
            }""")
    worker = raw[WORKER].decode()
    anchor = "        try send([\"ready\":slot], ack: 71)"
    worker = once(worker, anchor, """        try require([0, 1, 2, 3, 7].contains(slot))
        try PairPlan.admit(slot == 1 || slot == 2 || slot == 7)
""" + anchor)
    worker = once(worker, "let length, size: Int", "let length, size, project_tokens: Int")
    worker = once(worker, '            let (ticket, chat) = try manifest.input(root, 8192, "chat_short")',
                  '''            try require(base.project == "orchard" && item.project == "orchard" &&
                        base.project_tokens == 6144 && item.project_tokens == 6144)''')
    start = worker.index("            let b = Turn(item, now()),")
    stop = worker.index("            try require(try Witness", start)
    worker = once(worker, worker[start:stop], """            let guest = try await Willow(manifest, root, directory, lease, modelBytes, auto)
            let b = Turn(item, now())
            b.finish(try reader.pairedB(prompt, guest, b))
            guard let ce = guest.event, let metadata = guest.record else {
                throw EngineError("Missing independent guest")
            }
            result["guest"] = metadata
            let be = try b.event(reader, scope, 1, auto, donor.sharedBytes)
""")
    worker = once(worker, 'result["boundary"] = offered', 'result["boundary"] = guest.boundary')
    worker = once(worker, """            try require(child.allocatedBytes == donor.sharedBytes + 512*46080)
            result["reserved"] = parent.allocatedBytes - 512*46080 + 117964800""",
                  """            try require(parent.allocatedBytes == donor.sharedBytes + PairPlan.tail(auto))
            result["reserved"] = parent.allocatedBytes + PairPlan.protection""")
    guard = """#if !OS_WILLOW_PAIR || OS_PROJECT_LIVE || OS_PROJECT_COMBINED || OS_PROJECT_DYNAMIC
#error("Disabled standalone serial research input")
#endif
"""
    return (guard + reader + "\n" + raw["Guest.swift.in"].decode() + "\n" + worker).encode()
