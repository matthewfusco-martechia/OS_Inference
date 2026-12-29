"""Dry in-memory source composition. No materialization, launch or archive support."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
RK = "f4d1972e64201ba200ae97f6b6c197b910d946c263cd2cc48adc0b3d8f5b3edf"
PARENT = "cc8318f7d9ac781040506f08f4edbf2a1625cd6dd3d955415831441bf362a591"
STAMP = "c1420dd74bf8052e8847af1667aa04bd3a6ff8ac7a5cf4fe848f24af2d9ff1c3"
CAP = "416394dd87d8f354a4ef5400070afdf88da7bd3aec0bb6ffd43a52638a1686d7"
CHECK = "62858851267640140428c1a174f42b795d21915218ca1d45cb3672be9b878a77"
CPP = "704b1e4bc140bba69723a328242fb4592c6ee69ab6e2ce2748e5c84d2d10fd99"
SWIFT = "0b6ce0f09a7b7cbaeee58382b3ab1648456c340f776d037f57209f5c37e90163"
SOURCE = "8c9a5c16fe439a237954ecdce5ff05f82e72815954549df22ba5240c905afc08"
FLAG = "OS_PROJECT_RESTORE_CHAT_PITCH"
PROFILE = "private-fresh-only-affine4-k32v64-chat-owner-v1"
# Relative to the pinned Source/Cmlx checkout. No compiler or runtime import.
SDK = {
    "mlx/mlx/backend/metal/allocator.cpp":"b317edbeda67afbafe63a4abe685c810b1fb0fd7d94f5f5ee17a7773bf97c65f",
    "mlx/mlx/backend/metal/allocator.h":"5ca3b085cc210f23c719175960921b51c39aed823a10736f95edd5b9bfbb0fff",
    "mlx/mlx/backend/common/buffer_cache.h":"a4b4ea74476ad681a9a5db2063ae3939108a60b0df2014b590338bd1cccf0205",
    "mlx/mlx/array.h":"997716aa5c07907092d087f26809a9c4b4dcb21b219c653cc3a11c6e62039b58",
    "mlx-c/mlx/c/private/array.h":"d3bab0904e1f6ba1477a439ef8268b8156b36b02fc924cf13fc5938246fea7f0",
    "metal-cpp/Metal/MTLResource.hpp":"a4a77dec0cd9410f1fd880fa7f145a9c92662d46702cc878630516bede6b07d3",
    "metal-cpp/Metal/MTLBuffer.hpp":"3eee7d7359d018f12be988a603c4ad7135cd5d5a2dee97704d03babf7cc95e14",
}


def pinned(path, expected):
    if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size > 1<<20:
        raise ValueError("source")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("source drift: "+path.name)
    return raw.decode()


def sdk_check(folder):
    for name, pin in SDK.items():
        pinned(folder/name, pin)


rk = HERE.parent/"ProjectRestoreKeys/stage.py"
pinned(rk,RK)
S = runpy.run_path(str(rk))
tree, require, encode, digest = (S[k] for k in ("tree","require","encode","digest"))
H, R, C, B = (S[k] for k in ("HOST","READER","CORE","BUILD"))
P, M = C+"ProjectPrefix.cpp", C+"Metal/MetalBackend.mm"


def proof():
    pinned(rk,RK)
    pinned(HERE.parent/"ProjectRestoreCapCheck/study.py",CAP)
    pinned(HERE.parent/"ProjectRestoreKeyCheck/study.py",CHECK)
    pinned(HERE/"Owners.cpp.in",CPP)
    pinned(HERE/"Owners.swift.in",SWIFT)
    require(S["SOURCE"] == PARENT and digest(encode(S["receipt"]())) == STAMP,
            "fresh parent")


def overlay(rkfiles):
    proof()
    require(tree(rkfiles) == PARENT, "wrong RK inventory")
    files = dict(rkfiles)

    def patch(name, old, new):
        files[name] = S["K"]["once"](files[name].decode(),old,new).encode()

    # The only enabled job in this separate source inventory is fresh 04.
    patch(H,S["PROFILE"],PROFILE)
    patch(H,"(0..<5).contains(index)",'''index == 4,
              let pitchChoice = env["OS_PROJECT_RESTORE_CHAT_PITCH"],
              ["stock","tight"].contains(pitchChoice)''')
    patch(H,"cacheBudget: 2560 << 20)","cacheBudget: 2560 << 20, ticketPitch: pitchChoice == \"tight\" ? 2304 : 2560)")
    patch(H,'return ["schema":1, "size":n,','''let sizes = try runner.chatSizes(scope: scope)
        return ["chat_pitch":pitchChoice, "owner_bytes":sizes, "schema":1, "size":n,''')

    # Same reserve, reserve the conservative entire new tail including potential
    # oversized reuses. The charged branch then reports every actual owner once.
    patch(C+"include/OscillaProjectBudget.h","    OscProjectWork work;",
          "    uint32_t ticket_pitch;\n    OscProjectWork work;")
    patch(C+"ProjectBudget.cpp","    // ProjectReader releases",'''    if (r.ticket_pitch) {
        if (r.work != OSC_KV_CHAT || page != 16384 || n != 2048 || r.output_limit != 256 ||
            r.shared_rows || r.candidate_rows || r.chat_reserve_bytes != 2560 * row ||
            (r.ticket_pitch != 2304 && r.ticket_pitch != 2560)) return false;
        auto aligned = [page](uint64_t x) { return (x + page - 1) / page * page; };
        const uint64_t k = 8ULL * r.ticket_pitch;
        next.tail_bytes = 40 * (2 * aligned(k*64) + 2 * aligned(k*8) +
                                2 * aligned(k*4) + 6ULL * page);
    }
    // ProjectReader releases''')
    patch(R,"private struct ProjectBranch {",pinned(HERE/"Owners.swift.in",SWIFT)+'''
private struct ProjectBranch {
    let roots: ChatOwners''')
    patch(R,"        var hash = SHA256()","        try roots.verify(tensors)\n        var hash = SHA256()")
    patch(R,"    private let cacheBudget: UInt64",'''    private let ticketPitch: Int
    func chatSizes(scope: String) throws -> [UInt64] {
        try enter(scope)
        defer { lane.unlock() }
        guard let authorization, branches.count == 1, let ticket = branches[2],
              ticket.privateRows == 2303, ticket.capacity == ticketPitch, project == nil
        else { throw ProjectAccessError.mismatched }
        try authorization.requireActive(owner: owner)
        try ticket.roots.verify(ticket.tensors)
        try authorization.requireActive(owner: owner)
        return ticket.roots.sizes
    }
    private let cacheBudget: UInt64''')
    patch(R,"cacheBudget: UInt64 = 2560 << 20) async throws {",'''cacheBudget: UInt64 = 2560 << 20, ticketPitch: Int = 0) async throws {
        self.ticketPitch = ticketPitch''')
    patch(R,"        input.work = work",'''        guard work == OSC_KV_CHAT, [2304,2560].contains(ticketPitch) else {
            throw ProjectAccessError.mismatched
        }
        input.ticket_pitch = UInt32(ticketPitch)
        input.work = work''')
    old = "$1.capacity * tokenBytes"
    require(files[R].count(old.encode()) == 2, "held and reported")
    files[R] = files[R].replace(old.encode(),b"$1.roots.allocated")
    patch(R,'''              ((agent == 0 || agent == 1) && prompt.count == 32704 && limit == 64 && shareable == 30660)
                || (agent == 2 && prompt.count == 2048 && limit == 256 && shareable == 0)''',
          '''              agent == 2, prompt.count == 2048, limit == 256, shareable == 0,
              [2304,2560].contains(ticketPitch), cacheBudget == 2560 << 20''')
    patch(R,"        let pitch = (rows + 511) / 512 * 512",
          "        let pitch = ordinary ? rows : (rows + 511) / 512 * 512")
    patch(R,'''        let tail = try ProjectTail(project: mapping, shared: shared, rows: prompt.count + limit - shared,
                                   ordinary: prompt.count <= prefill.resolvedStepSize())''',
          '''        guard foreground, shared == 0, mapping == nil, !reuse, spec.width == 0,
              paused == 0, prompt.count == 2048, limit == 256, ticketPitch >= prompt.count + limit
        else { throw ProjectAccessError.mismatched }
        let tail = try ProjectTail(project: nil, shared: 0, rows: ticketPitch, ordinary: true)''')
    patch(R,"        let buffers = try tail.buffers(tensors)",'''        let roots = try ChatOwners(tensors, handle.value, scope, ticketPitch)
        let buffers = roots.buffers
        guard roots.allocated <= reserved else { throw ProjectAccessError.deferForMemory }''')
    patch(R,"withExtendedLifetime((mapping, tensors, sink))","withExtendedLifetime((mapping, tensors, sink, roots))")
    patch(R,"}, Unmanaged.passUnretained(sink).toOpaque())","}, Unmanaged.passUnretained(sink).toOpaque(), roots.handle)")
    patch(R,"        let branch = ProjectBranch(history:",'''        try roots.verify(tensors)
        let branch = ProjectBranch(roots: roots, history:''')

    header = C+"include/OscillaEngine.h"
    patch(header,"bool osc_generate_project(",'''typedef struct OscChatOwners OscChatOwners;
OscChatOwners *osc_chat_hold(const OscModel *, const char *, void *const *, size_t,
                             uint32_t, OscBuffer *, uint64_t *);
bool osc_chat_present(OscChatOwners *, void *const *, size_t);
void osc_chat_drop(OscChatOwners *);
bool osc_generate_project(''')
    patch(header,"                          OscEmit emit, void *context);",
          "                          OscEmit emit, void *context, OscChatOwners *owners);")
    patch(C+"Backend.hpp","    uint32_t capacity, length;",
          "    uint32_t capacity, length;\n    const OscBuffer *verified = nullptr;")
    patch(P,"// One mapping",pinned(HERE/"Owners.cpp.in",CPP)+"\n// One mapping")
    patch(P,"OscEmit emit, void *context) {","OscEmit emit, void *context, OscChatOwners *owners) {")
    patch(P,"        if (!reused) {",'''        require(owners && !owners->consumed && owners->reader == model &&
                owners->scope == scope && !shareable && !width && !reused && !p &&
                count == 2048 && limit == 256 && capacity == owners->pitch,
                "Unverified ticket");
        owners->consumed = true;
        for (size_t i = 0; i < kvCount; ++i)
            require(suffix[i].data == owners->logical[i].data &&
                    suffix[i].bytes == owners->logical[i].bytes, "Changed binding");
        if (!reused) {''')
    patch(P,'''p ? p->capacity : 0, reused};
    return projectDecode''','''p ? p->capacity : 0, reused, owners->aligned.data()};
    owners->drained = projectDecode''')
    patch(P,"limit, emit, context);\n}","limit, emit, context);\n    return owners->drained;\n}")
    # MLX uses untracked hazards. Keep the existing shared, tracked wrapper.
    # The padding is storage after the final head, never a new head stride.
    patch(M,'''            cache.push_back(wrap(kv[i].data, kv[i].bytes));''','''        {
            if (!project || !project->verified) {
                cache.push_back(wrap(kv[i].data, kv[i].bytes));
                continue;
            }
            const auto plane = project->verified[i];
            const size_t pad = (capacity == 2304 && i % 6 >= 4) ? 8192 : 0;
            require(!project->length && packed && c.layers == 40 && c.kv_heads == 8 &&
                    plane.data == kv[i].data && plane.bytes == kv[i].bytes + pad,
                    "Unverified wrapper extent");
            Buffer view = wrap(plane.data, plane.bytes);
            require(view.contents == plane.data && view.length == plane.bytes &&
                    view.storageMode == MTLStorageModeShared &&
                    view.hazardTrackingMode != MTLHazardTrackingModeUntracked, "Unsafe cache view");
            cache.push_back(view);
        }''')
    patch(B,'    if [[ "$f" == *.mm ]];',r'''    if [[ "$f" == "$core/ProjectPrefix.cpp" ]]; then
        m="$dep/mlx-swift/Source/Cmlx"
        opts+=(-std=gnu++20 -DMLX_USE_ACCELERATE -DACCELERATE_NEW_LAPACK -D_METAL_ '-DMLX_VERSION="0.32.0"'
               -I"$m/mlx" -I"$m/mlx-c" -I"$m/fmt/include" -I"$m/metal-cpp" -I"$m/json/single_include/nlohmann")
    fi
    if [[ "$f" == *.mm ]];''')
    return files


def render(parent):
    result = overlay(S["render"](S["F"]["inventory"](parent)))
    require(tree(result)==SOURCE,"changed generated source")
    return result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--cmlx", type=Path)
    args=p.parse_args()
    files=render(args.parent)
    if args.cmlx:
        sdk_check(args.cmlx.resolve(strict=True))
    print(json.dumps(dict(parent=STAMP, source=tree(files), execution=PROFILE,
                          sdk_checked=bool(args.cmlx), launch=False),sort_keys=True))
