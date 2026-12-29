"""Read reviewed inputs and compose the edited-tail slice in RAM. No build or runner."""
from hashlib import sha256
from pathlib import Path
import json
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REVIEW = "Review/"
CORE = REVIEW+"Sources/OscillaEngine/"
RK = REVIEW+"Research/"
CH = RK+"ProjectRestoreChatPitch/"
EA = "Research/EditedAgentPitch/"
READER = REVIEW+"Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift"
API = CORE+"include/OscillaEngine.h"
BUDGET = CORE+"ProjectBudget.cpp"
HEADER = CORE+"include/OscillaProjectBudget.h"
PREFIX = CORE+"ProjectPrefix.cpp"
BACKEND = CORE+"Metal/MetalBackend.mm"
ENGINE = CORE+"Engine.cpp"
ATTN = CORE+"Metal/ProjectAttention.hpp"
KERNEL = CORE+"Metal/LongContext.hpp"
BASE = CORE+"Backend.hpp"
PINS = {
    READER:"467c01c1d21e64d20379d68589c22b065f53fb9601737649eacc1890a5f9ac1c",
    API:"c75e7cb40e18e1272fbc78d366019d82deb270c99f919fed4dd5f67a3b0aa1b4",
    HEADER:"d3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98",
    BASE:"e1ad7e0247922c9e592038438853f274e261edb30d210a697981c7dc5b95536c",
    BUDGET:"42c726c7640864665ac12709060c558f2cab381c5113d9056406f6ba34ec6012",
    PREFIX:"df2f6ac0c55969d00c2c281f29db6140c87fac309aa163cfbeb8136a72ea923d",
    ENGINE:"855a36323653e9f8be6705763ac4dae2a32e29d4886b0b7c92782ce19b2b0d5d",
    ATTN:"851df1facb2bb055c9e5e81a77a36446a63e67850c100e2e9288cb600378395f",
    BACKEND:"ab5e01fed3e5d182209bdfb7639af682331743c9273ecf4d0eb34e5b44674a16",
    KERNEL:"7a001f5cb98c58af5a7bfb7d172794cf451b231507006e8a9cfe1a4ce196937c",
}
SUPPORT = {
    EA+"Layout.h":"7e9e2c79d71d5709b48190fc16b89a5326db1b162a29cb85b2657616eb0b5ec8",
    EA+"estimate.py":"46737787d6e33e76aff78e634844e865f9b3317a489b8aa0cd19f0208a0f0a79",
    CH+"Owners.cpp.in":"704b1e4bc140bba69723a328242fb4592c6ee69ab6e2ce2748e5c84d2d10fd99",
    CH+"Owners.swift.in":"0b6ce0f09a7b7cbaeee58382b3ab1648456c340f776d037f57209f5c37e90163",
    RK+"ProjectSharedKeys/stage.py":"5e42a80996409007bb910dc275fc6fe23817df9026a6da34ea6d2285585aec26",
    RK+"ProjectRestoreKeys/stage.py":"f4d1972e64201ba200ae97f6b6c197b910d946c263cd2cc48adc0b3d8f5b3edf",
    RK+"ProjectSession/AppleArchive.swift":"6e2b0d5e9c6779cef7a14a75bbd04bb7efeccc3592bc1688add18d081669fa2c",
    RK+"ProjectRestoreService/Service.swift.in":"1ae155c640fa404acb1c7344059e74fc478ef115dff918884e1b3ebe12d7136c",
    RK+"ProjectRestoreFit/RestoreFit.swift.in":"8f48b5569ec53faca06fe448eeb1306e65b6d2bc7978a8def09df67451b27a69",
    RK+"ProjectAdmissionMetrics/AdmissionMetrics.cpp":"87318af3a06522a423682a89937e0c9765b6274ef5fd45b6594bf1c015409c6b",
}
LOCAL = {"Guard.cpp.in":"d926488b7c956601c8a5bb2430d5c97c37e0100365304115e0c2ffc22f4a7e3a",
         "Gate.swift.in":"e32aae8f6bedc5f86390eb22f50b5d6cca98adbb608bde04aa06e34d173978c7"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(text):
    return sha256(text.encode()).hexdigest()


def pins(root, expected):
    out = {}
    for name, pin in expected.items():
        path = root/name
        require(path.resolve(strict=True) == path and path.is_file() and
                path.stat().st_size < 1<<20, "unknown source "+name)
        data = path.read_bytes()
        require(sha256(data).hexdigest() == pin, "drift "+name)
        out[name] = data.decode()
    return out


def inventory(files):
    return digest(json.dumps({k:digest(v) for k,v in files.items()},
                             sort_keys=True, separators=(",",":"))+"\n")


def once(text, old, new, count=1):
    require(text.count(old)==count, "changed anchor "+old[:52])
    return text.replace(old,new)


def k32(files):
    """Reproduce RK's four matched native units, with no archive or host substitution."""
    s = runpy.run_path(str(ROOT/(RK+"ProjectSharedKeys/stage.py")))
    src = files[KERNEL]
    files[KERNEL] = s["S"]["kernel"](src,s["M"]["_metal"](src),32)
    files[BACKEND] = once(files[BACKEND],"size(c.kv_heads*2,2),size(32)","size(c.kv_heads*2,3),size(32)")
    files[ATTN] = once(files[ATTN],"float4 key = osc_unpack4(project ? pkc : kc,",
                       "float4 key = osc_unpack_narrow(project ? pkc : kc,",2)
    for path in (ENGINE,PREFIX):
        files[path] = once(files[path],"i % 3 == 0 ? 64 : 4","i % 3 == 0 ? 64 : (i % 6 < 3 ? 8 : 4)")
    for path in (PREFIX,BUDGET):
        files[path] = once(files[path],"2 * (64 + 4 + 4)","(64 + 8 + 8 + 64 + 4 + 4)")
    files[BUDGET] = once(files[BUDGET],"Every scale plane stores four bytes per head and row across eight heads.",
                         "Value scales still need the largest alignment of 512 rows for 16 KiB pages.")
    expected = {KERNEL:s["KERNEL"], ATTN:"634257d2d38dffed84ce529cfea31bb9cb515fa8307dfb5a5ea40ad0280c171d",
                BACKEND:"b76e3f70bfe962502650f6fbd15fe4f90058875dcc0d1b0b794916d8b59d1dea",
                BUDGET:"fe0736d4becc397eaa6ad3015197029963ffc8136e5e502b7c48a431825fa490"}
    require(all(digest(files[path])==pin for path,pin in expected.items()),"RK arithmetic")
    files[READER] = s["reader"](files[READER])


def native(files, owner, guard):
    def patch(path,old,new):
        files[path]=once(files[path],old,new)
    patch(HEADER,"    OscProjectWork work;", """    uint32_t edited_pitch;
    uint64_t other_kv;
    OscProjectWork work;""")
    patch(BUDGET,'#include "OscillaProjectBudget.h"', '''#include "OscillaProjectBudget.h"
#include "EditedLayout.h"
static_assert(osc::edited::bank(2560,true) == 128450560);''')
    patch(BUDGET,"    // ProjectReader releases",'''    // The isolated experiment only accepts the verified fit, A, nested ticket,
    // B and an independently precharged replacement refusal.
    using namespace osc::edited;
    if (r.page_bytes != osc::edited::page || row != 48640 ||
        r.ceiling_bytes != osc::edited::limit || r.chat_reserve_bytes != bank(chat,true))
        return false;
    if (r.work == OSC_KV_RESTORE) {
        if (n != prompt || r.output_limit || r.candidate_rows != matched || r.shared_rows ||
            r.edited_pitch || r.held_prefix_bytes || r.held_private_bytes || r.in_flight_bytes)
            return false;
    } else {
        if (r.held_prefix_bytes != bank(mapping,false)) return false;
        if (r.work == OSC_KV_CHAT) {
            if (n != 2048 || r.output_limit != 256 || r.edited_pitch != chat ||
                r.held_private_bytes || (r.in_flight_bytes != bank(compact,true) &&
                                         r.in_flight_bytes != bank(stock,true))) return false;
        } else if (r.work != OSC_KV_RUN || n != prompt || r.output_limit != output ||
                   r.shared_rows != matched || r.in_flight_bytes ||
                   (r.edited_pitch != compact && r.edited_pitch != stock)) return false;
        next.tail_bytes = bank(r.edited_pitch,true);
    }
    // ProjectReader releases''')
    patch(BUDGET,"r.work == OSC_KV_CHAT ? 0 : r.chat_reserve_bytes","r.chat_reserve_bytes")
    patch(BUDGET,"!add(next.candidate_bytes, temporary, next.extra_bytes)",
          """!add(next.held_bytes, r.other_kv, next.held_bytes) ||
        !add(next.candidate_bytes, temporary, next.extra_bytes)""")
    patch(BASE,"    uint32_t capacity, length;","    uint32_t capacity, length;\n    const OscBuffer *verified = nullptr;")
    patch(API,"bool osc_generate_project(",'''typedef struct OscChatOwners OscChatOwners;
OscChatOwners *osc_chat_hold(const OscModel *, const char *, void *const *, size_t,
                             uint32_t, uint32_t, OscBuffer *, uint64_t *);
bool osc_chat_present(OscChatOwners *, void *const *, size_t, bool);
void osc_chat_drop(OscChatOwners *);
bool osc_generate_project(''')
    patch(API,"                          OscEmit emit, void *context);",
          """                          OscEmit emit, void *context, OscChatOwners *writer,
                          OscChatOwners *a, OscChatOwners *chat, const OscProjectPrefix *ledger);""")
    owner=once(owner,"// Only the isolated RK foreground reader may pass trusted, live MLX handles.",
               "// The isolated edited-replay reader passes only trusted, live MLX handles.")
    owner=once(owner,"    uint32_t pitch;", "    uint32_t pitch, slot = UINT32_MAX;")
    owner=once(owner,"(pitch == 2304 || pitch == 2560)",
               "(slot == 2 ? pitch == 2560 : (slot < 2 && (pitch == 16448 || pitch == 16896)))")
    owner=once(owner,"uint32_t pitch,\n", "uint32_t pitch, uint32_t slot,\n")
    owner=once(owner,"        result->scan(ctx, n, true);","        result->slot = slot;\n        result->scan(ctx, n, true);")
    owner=once(owner,"size_t n) {\n    return checked","size_t n, bool paused) {\n    return checked")
    owner=once(owner,"owners && owners->consumed && owners->drained",
               """owners && (paused ? (owners->slot == 0 && !owners->consumed && !owners->drained)
                                  : (owners->consumed && owners->drained))""")
    patch(PREFIX,"// One mapping",'#include "EditedLayout.h"\n'+owner+"\n// One mapping")
    patch(PREFIX,"bool osc_generate_project(",guard+"\nbool osc_generate_project(")
    patch(PREFIX,"OscEmit emit, void *context) {","""OscEmit emit, void *context, OscChatOwners *writer,
                          OscChatOwners *a, OscChatOwners *chat, const OscProjectPrefix *ledger) {""")
    patch(PREFIX,"        if (!reused) {",'''        checkEditedBanks(ledger, p, model, scope, width, shareable, reused,
                         count, limit, capacity, suffix, writer, a, chat);
        if (!reused) {''')
    patch(PREFIX,"p ? p->capacity : 0, reused};\n    return projectDecode",
          """p ? p->capacity : 0, reused, writer->aligned.data()};
    writer->consumed = true;
    writer->drained = projectDecode""")
    patch(PREFIX,"limit, emit, context);\n}","limit, emit, context);\n    return writer->drained;\n}")
    patch(BACKEND,'#include "../Backend.hpp"','#include "../Backend.hpp"\n#include "../EditedLayout.h"')
    patch(BACKEND,"            cache.push_back(wrap(kv[i].data, kv[i].bytes));",'''        {
            if (!project) {
                cache.push_back(wrap(kv[i].data, kv[i].bytes));
                continue;
            }
            require(project->verified && packed && c.layers == 40 && c.kv_heads == 8 &&
                    getpagesize() == osc::edited::page, "Missing verified bank");
            const auto plane = project->verified[i];
            const auto extent = osc::edited::layout(capacity,i);
            require(extent.logical && kv[i].bytes == extent.logical && plane.bytes == extent.wrap &&
                    plane.data == kv[i].data, "Wrong wrapper size");
            Buffer view = wrap(plane.data, plane.bytes);
            require(view.contents == plane.data && view.length == plane.bytes &&
                    view.storageMode == MTLStorageModeShared &&
                    view.hazardTrackingMode != MTLHazardTrackingModeUntracked, "Unsafe cache view");
            cache.push_back(view);
        }''')


def swift(src, owner, gate):
    def patch(old,new,count=1):
        nonlocal src
        src=once(src,old,new,count)
    owner=once(owner,"    let handle: OpaquePointer","    let slot: Int\n    let charged: UInt64\n    let handle: OpaquePointer")
    owner=once(owner,"_ pitch: Int) throws {","""_ pitch: Int, slot: Int) throws {
        self.slot = slot
        charged = editedBank(pitch)""")
    owner=once(owner,"UInt32(pitch), &planes","UInt32(pitch), UInt32(slot), &planes")
    owner=once(owner,"func verify(_ states: [MLXArray])", "func verify(_ states: [MLXArray], paused: Bool = false)")
    owner=once(owner,"osc_chat_present(handle, ctx, ctx.count)","osc_chat_present(handle, ctx, ctx.count, paused)")
    patch("private struct ProjectBranch {","""#if OS_PROJECT_LAYER_CHAT || OS_PROJECT_SCALE
#error("Edited-tail scope requires the serial reader")
#endif
"""+gate+owner+'''
private func editedBank(_ pitch: Int) -> UInt64 {
    // Same upper bound as edited::bank. Charge a possible spare page per owner.
    [64,8,8,64,4,4].reduce(UInt64(0)) { sum, stride in
        let pages = (8 * pitch * stride + 16383) / 16384
        return sum + 40 * UInt64(pages + 1) * 16384
    }
}

private struct ProjectBranch {
    let roots: ChatOwners''')
    patch("        var hash = SHA256()","        try roots.verify(tensors)\n        var hash = SHA256()")
    patch("private static let chatReserve = UInt64(2560 * tokenBytes)",
          "private static let chatReserve = editedBank(2560)\n    private let edited: any EditedLease")
    patch('        guard cacheBudget >= Self.chatReserve', '''        guard let trusted = authorization as? any EditedLease,
              trusted.eligibleExecution == editedExecution, cacheBudget == 2560 << 20,
              getpagesize() == 16384 else { throw ProjectAccessError.mismatched }
        try trusted.requireCurrent()
        edited = trusted
        guard cacheBudget >= Self.chatReserve''')
    patch('rows: Int, ordinary: Bool = false) throws {','rows: Int, ordinary: Bool = false, fitted: Int? = nil) throws {')
    patch("        let pitch = (rows + 511) / 512 * 512",'''        let pitch = fitted ?? ((rows + 511) / 512 * 512)
        guard pitch >= rows else { throw ProjectAccessError.mismatched }''')
    patch("candidate: Int = 0, paused: UInt64 = 0) throws -> UInt64",
          "candidate: Int = 0, paused: UInt64 = 0, pitch: UInt32 = 0) throws -> UInt64")
    patch("        let admitted = osc_project_budget", "        try edited.requireCurrent()\n        let admitted = osc_project_budget")
    patch("        input.held_private_bytes = UInt64(branches.values.reduce(0) { $0 + $1.capacity * tokenBytes })",
          """        try edited.requireCurrent()
        input.edited_pitch = pitch
        input.other_kv = try edited.otherOutstandingKV()
        input.held_private_bytes = branches.values.reduce(UInt64(0)) { $0 + $1.roots.charged }""")
    patch("$1.capacity * tokenBytes","$1.roots.allocated",2)
    # This source slice has no save path, including zero-length exports.
    start=src.index("        guard let authorization else",src.index("package func exportPrefix("))
    end=src.index("    }\n\n    /// A miss terminates", start)
    src=src[:start]+"        throw ProjectAccessError.mismatched\n"+src[end:]
    patch('        _ = try admit(OSC_KV_RESTORE, count: prompt.count, limit: 0, shared: 0, candidate: spec.authorized)',
          '''        guard let disk = records as? any EditedK32Archive, prompt.count == 32704,
              disk.authenticatedExecution == editedExecution, disk.authenticatedLayerBytes == layerBytes,
              spec.width == 2044, spec.authorized == 30660, shareable == 30660, layerBytes == 1216
        else { throw ProjectAccessError.mismatched }
        try edited.requireRestore(disk, prompt)
        let rows = try disk.fittedRows(prompt, width: spec.width, authorized: spec.authorized,
                                       lease: authorization, owner: owner)
        guard rows == 16352 else { throw ProjectAccessError.mismatched }
        _ = try admit(OSC_KV_RESTORE, count: prompt.count, limit: 0, shared: 0, candidate: rows)''')
    patch("                guard data.count == layerBytes * spec.width",
          "                guard complete < rows, data.count == layerBytes * spec.width")
    patch("ids: Array(prompt.prefix(spec.authorized)), width: spec.width)\n                }",
          "ids: Array(prompt.prefix(rows)), width: spec.width)\n                }")
    patch("        if complete > 0, let p = candidate {",'''        try disk.confirmFit(complete)
        guard complete == rows, candidate?.capacity == 16384 else { throw ProjectAccessError.mismatched }
        if complete > 0, let p = candidate {''')
    patch("            try p.seal(completed: complete)\n            project = p",'''            try p.seal(completed: complete)
            try authorization.authorize(records, owner: owner)
            try edited.requireCurrent()
            try Task.checkCancellation()
            project = p''')
    patch("serviceChat: ProjectOffer?, paused: UInt64 = 0,",
          "serviceChat: ProjectOffer?, paused: UInt64 = 0, pausedA: PausedA? = nil,")
    patch("            try self.authorization?.requireActive(owner: self.owner)",
          "            try self.authorization?.requireActive(owner: self.owner)\n            try self.edited.requireCurrent()")
    patch("        let reserved = try admit(work,",'''        guard let ledger = project, ledger.ids.count == 16352, ledger.capacity == 16384,
              ledger.allocated == 760 << 20, ledger.width == 2044, !creating, audit
        else { throw ProjectAccessError.mismatched }
        let slots = Set(branches.keys)
        let replacement = agent == 0 && slots == [0,1,2]
        let pitch = try edited.requireTurn(agent, prompt, prefix: ledger.value, held: slots, paused: paused)
        if agent == 2 {
            guard prompt.count == 2048, limit == 256, shareable == 0, !reuse,
                  matched == 0, paused > 0, let pa = pausedA, pa.roots.charged == paused,
                  slots.isEmpty, serviceChat == nil, pitch == 2560 else { throw ProjectAccessError.mismatched }
        } else {
            guard prompt.count == 32704, limit == 64, shareable == 30660, spec.authorized == 30660,
                  spec.width == 2044, reuse, matched == 16352, paused == 0, pausedA == nil,
                  pitch == 16448 || pitch == 16896,
                  (agent == 0 && slots.isEmpty && serviceChat != nil) ||
                  (agent == 1 && slots == [0,2] && serviceChat == nil) ||
                  (replacement && serviceChat == nil)
            else { throw ProjectAccessError.mismatched }
        }
        func verifyPeers() throws {
            if let pa = pausedA { try pa.roots.verify(pa.tensors, paused: true) }
            for (slot, held) in branches {
                guard slot == held.roots.slot else { throw ProjectAccessError.mismatched }
                try held.roots.verify(held.tensors)
            }
        }
        try verifyPeers()
        let reserved = try admit(work,''')
    patch("candidate: creating ? spec.authorized : 0, paused: paused)",
          """candidate: creating ? spec.authorized : 0, paused: paused, pitch: pitch)
        guard !replacement, reserved == editedBank(Int(pitch)) else { throw ProjectAccessError.mismatched }""")
    patch("func boundary(_ completed: Int) throws {","func boundary(_ completed: Int, _ borrower: ProjectTail? = nil) throws {")
    nested = """                    try generateLocked(chat.prompt, scope: chat.scope, agent: 2, shareable: 0,
                                       limit: chat.limit, reuse: false, audit: chat.audit,"""
    patch(nested,'''                    // Borrow evaluated A only across the nested call. Never pin
                    // its backing into the resumed writer or the chat branch.
                    guard let borrower, agent == 0, completed == 18396 else { throw ProjectAccessError.mismatched }
                    let current = try borrower.evaluated(completed)
                    let root = try ChatOwners(current, handle.value, scope, borrower.capacity, slot: 0)
                    guard root.charged == reserved, UInt64(root.allocated) <= reserved
                    else { throw ProjectAccessError.mismatched }
                    return '''+nested.lstrip())
    patch("audit: chat.audit,\n                                       cancelled: chat.cancelled, serviceChat: nil, paused: reserved,\n                                       onToken: chat.onToken)",
          """audit: chat.audit,
                                       cancelled: chat.cancelled, serviceChat: nil, paused: reserved,
                                       pausedA: PausedA(roots: root, tensors: current), onToken: chat.onToken)""")
    patch("ordinary: prompt.count <= prefill.resolvedStepSize())",
          "ordinary: prompt.count <= prefill.resolvedStepSize(), fitted: Int(pitch))")
    patch("try boundary(range.upperBound)","try boundary(range.upperBound, tail)")
    patch("        let buffers = try tail.buffers(tensors)",'''        let roots = try ChatOwners(tensors, handle.value, scope, tail.capacity, slot: agent)
        guard roots.charged == reserved, UInt64(roots.allocated) <= reserved
        else { throw ProjectAccessError.mismatched }
        let buffers = roots.buffers
        let previousA = pausedA?.roots ?? branches[0]?.roots
        let ticket = branches[2]?.roots
        try verifyPeers()''')
    patch("withExtendedLifetime((mapping, tensors, sink))",
          "withExtendedLifetime((mapping, tensors, sink, roots, ledger, previousA, ticket))")
    patch("}, Unmanaged.passUnretained(sink).toOpaque())",
          "}, Unmanaged.passUnretained(sink).toOpaque(), roots.handle, previousA?.handle, ticket?.handle, ledger.value)")
    patch("        let branch = ProjectBranch(history:",'''        try roots.verify(tensors)
        try verifyPeers()
        let branch = ProjectBranch(roots: roots, history:''')
    return src


def render(*, candidate=False):
    require(type(candidate) is bool,"explicit switch")
    files=pins(ROOT,PINS)
    if not candidate:
        return files
    support=pins(ROOT,SUPPORT)
    local=pins(HERE,LOCAL)
    k32(files)
    require(inventory(files)=="4fbdb8993669e860c59ca1f1b07751cbe58ebfd1c03958da9c9b48b5cd6ac3f4","K32 origin")
    files[CORE+"EditedLayout.h"]=support[EA+"Layout.h"]
    native(files,support[CH+"Owners.cpp.in"],local["Guard.cpp.in"])
    files[READER]=swift(files[READER],support[CH+"Owners.swift.in"],local["Gate.swift.in"])
    return files


if __name__ == "__main__":
    print(json.dumps(dict(original=inventory(render()), proposal=inventory(render(candidate=True)),
                          authenticated_archive=False, authority=False, live=False),sort_keys=True))
