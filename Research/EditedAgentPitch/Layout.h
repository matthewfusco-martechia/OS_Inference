#ifndef OSCILLA_RESEARCH_EDITED_AGENT_LAYOUT_H
#define OSCILLA_RESEARCH_EDITED_AGENT_LAYOUT_H

// CPU-only layout for the specific K32/V64 edited-restore fixture.
// Neither an authority check nor a device allocator. No reader calls this code.
#include <array>
#include <cstdint>
#include <limits>

namespace osc::edited {

using Bytes = std::uint64_t;
constexpr Bytes page = 16384, limit = Bytes{2560} << 20;
constexpr unsigned heads = 8, layers = 40, planes = layers * 6;
constexpr unsigned matched = 16352, prompt = 32704, output = 64;
constexpr unsigned firstLocal = prompt - matched;
constexpr unsigned rows = firstLocal + output;
constexpr unsigned active = rows - 1; // final prediction has no KV of its own
constexpr unsigned compact = (rows + 63) / 64 * 64;
constexpr unsigned stock = (rows + 511) / 512 * 512;
constexpr unsigned chat = 2560, mapping = 16384;
constexpr std::array<unsigned,6> widths = {64, 8, 8, 64, 4, 4};
static_assert(compact == 16448 && stock == 16896 && active == 16415);

struct Plane {
    Bytes row, stride, logical, wrap;
};

// Padding belongs to the end of the whole allocation, never to every head.
constexpr Plane layout(unsigned pitch, unsigned id) {
    if (id >= planes || (pitch != compact && pitch != stock &&
                         pitch != chat && pitch != mapping)) return {};
    const Bytes width = widths[id % widths.size()];
    const Bytes stride = pitch * width;
    const Bytes payload = heads * stride;
    return {width, stride, payload, (payload + page - 1) / page * page};
}

constexpr Bytes offset(unsigned pitch, unsigned id, unsigned h, unsigned row) {
    const auto p = layout(pitch,id);
    if (!p.row || h >= heads || row >= pitch)
        return std::numeric_limits<Bytes>::max();
    return h * p.stride + row * p.row;
}

constexpr Bytes bank(unsigned pitch, bool allowCacheSlack) {
    Bytes bytes = 0;
    for (unsigned i=0; i<planes; ++i) {
        auto extent = layout(pitch,i).wrap;
        if (!extent) return 0;
        bytes += extent + (allowCacheSlack ? page : 0);
    }
    return bytes;
}

struct Request {
    unsigned input, reusable, authorized, outputLimit, keyGroup, valueGroup;
    unsigned bits, pageBytes, aPitch, bPitch;
    Bytes ceiling, otherKV;
};

enum class Status { Unsupported, Over, FitsGeometry };
struct Result {
    Status status;
    Bytes total, remaining;
};

// The owner must establish these facts before comparing shapes. In particular
// this estimate is invalid for a copy, an unbounded cache hit or a replacement
// while an older B still exists. No future allocation receives release credit.
struct Bounds {
    bool exactMapping, distinctBackings, directWrap, maxOneSparePage,
         allOwnersCounted, reserveProtected;
};

constexpr Result estimate(const Request &r, const Bounds &proof) {
    if (r.input != prompt || r.reusable != matched || r.authorized != 30660 ||
        r.outputLimit != output || r.keyGroup != 32 || r.valueGroup != 64 ||
        r.bits != 4 || r.pageBytes != page || r.ceiling == 0 || r.ceiling > limit ||
        (r.aPitch != stock && r.aPitch != compact) ||
        (r.bPitch != stock && r.bPitch != compact) ||
        !proof.exactMapping || !proof.distinctBackings || !proof.directWrap ||
        !proof.maxOneSparePage || !proof.allOwnersCounted || !proof.reserveProtected)
        return {};
    // Charge the immutable mapping once. Two agents, one retained private
    // chat and a different future chat may each hold 240 extra pages.
    const Bytes held = bank(mapping,false) + bank(r.aPitch,true) + bank(r.bPitch,true)
                     + 2 * bank(chat,true);
    if (r.otherKV > std::numeric_limits<Bytes>::max() - held) return {};
    const Bytes total = held + r.otherKV;
    if (total > r.ceiling) return {Status::Over,total,0};
    return {Status::FitsGeometry,total,r.ceiling-total};
}

// Compare a trusted host's single-plane observation with the intended
// logical MLX shape and the byte extent given to native code. Identity,
// lifetime and pairwise disjointness must be checked at the source.
struct View {
    Bytes headStride, logicalBytes, wrapBytes, ownerBytes, byteOffset;
};
constexpr bool matches(unsigned pitch, unsigned id, View v) {
    const auto p = layout(pitch,id);
    return p.row != 0 && v.byteOffset == 0 && v.headStride == p.stride &&
           v.logicalBytes == p.logical && v.wrapBytes == p.wrap &&
           (v.ownerBytes == p.wrap ||
            (pitch != mapping && v.ownerBytes == p.wrap + page));
}

} // namespace osc::edited
#endif
