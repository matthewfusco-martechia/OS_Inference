#include "WidthAdmission.h"
#include <algorithm>

// The source-checked K32 ProjectBudget.cpp, linked with a distinct symbol.
extern "C" bool osc_project_budget_k32(const OscProjectBudgetInput*, OscProjectBudget*);

namespace osc::research::width {
namespace {
constexpr uint32_t tokens = 32704, hit = 30660, mapped = 30720;
constexpr uint64_t maximum = 2560ULL << 20;

bool same(const Identity& a, const Identity& b) {
    return a.device == b.device && a.reader == b.reader && a.profile == b.profile &&
           a.lease == b.lease && a.generation == b.generation && a.scope == b.scope &&
           a.checkpoint == b.checkpoint && a.binary == b.binary &&
           a.execution == b.execution && a.source == b.source;
}

uint64_t widthOf(const Snapshot& s) {
    const auto& i = s.current;
    if (!s.serial || !s.ledger || !s.nowNs || !i.device || !i.reader || !i.profile ||
        !i.lease || !i.generation || !i.scope || !i.checkpoint || !i.binary ||
        !s.ceilingTotal || !s.ceilingKV || s.ceilingKV > maximum) return 0;
    const bool k = i.execution == narrow && (i.source == sharedKeys || i.source == receiver);
    if (!k && !(i.execution == original && i.source == combined)) return 0;
    const uint32_t stride = k ? 8 : 4;
    const auto& l = s.layout;
    if (l.page != 16384 || l.layers != 40 || l.heads != 8 || l.dimension != 128 ||
        l.bits != 4 || l.keyGroup != (k ? 32u : 64u) || l.valueGroup != 64 ||
        l.plane != std::array<uint32_t,6>{64,stride,stride,64,4,4}) return 0;
    uint64_t row = 0;
    for (auto b : l.plane) row += 40 * 8 * b;
    return l.bytesPerRow == row ? row : 0;
}

bool validGrant(const Snapshot& s, const Job& j, const Grant& g) {
    const auto& a = g.approved;
    return g.authorized && g.issuedNs && g.issuedNs <= s.nowNs && s.nowNs < g.expiresNs &&
           same(j.id,s.current) && same(j.id,a.id) && j.slot < 3 &&
           j.ledger == s.ledger && j.ledger == a.ledger && j.request && j.request == a.request &&
           j.route && j.route == a.route && j.owner && j.owner == s.owners[j.slot] &&
           j.owner == a.owner && j.prompt && j.prompt == a.prompt &&
           j.slot == a.slot && j.tokens == a.tokens && j.limit == a.limit && j.work == a.work &&
           j.publicRevision == a.publicRevision && j.sharedRows == a.sharedRows;
}

bool geometry(const Snapshot& s, uint32_t slot, uint32_t n, uint32_t limit, uint32_t shared,
              uint64_t revision, OscProjectWork work) {
    if (slot == 2)
        return work == OSC_KV_CHAT && !shared && !revision && n && n <= 2048 && limit && limit <= 256;
    if (slot > 1 || n != tokens || limit != 64) return false;
    if (work == OSC_KV_CREATE) return !s.mapping && revision && shared == hit;
    if (work != OSC_KV_RUN) return false;
    if (!shared) return !revision;
    return shared == hit && s.mapping && revision == s.mapping->revision;
}

bool held(const Snapshot& s, Result& r) {
    for (unsigned i=0; i<3; ++i) {
        if (!s.owners[i]) return false;
        for (unsigned j=0; j<i; ++j) if (s.owners[i] == s.owners[j]) return false;
    }
    auto& q = r.input;
    if (s.mapping) {
        const auto& m = *s.mapping;
        if (!same(m.id,s.current) || !m.sealed || !m.backing || !m.revision ||
            m.active != hit || m.capacity != mapped || m.bytes != m.capacity*r.rowBytes) return false;
        q.held_prefix_bytes = m.bytes;
        r.activeHeldRows = m.active;
        r.storedHeldRows = m.capacity;
    }
    for (unsigned i=0; i<3; ++i) {
        if (!s.slots[i]) continue;
        const auto& h = *s.slots[i];
        if (!same(h.id,s.current) || !h.backing || h.owner != s.owners[i] ||
            !geometry(s,i,h.tokens,h.limit,h.sharedRows,h.publicRevision,i==2 ? OSC_KV_CHAT : OSC_KV_RUN) ||
            !h.emitted || h.emitted > h.limit ||
            h.capacity != (h.tokens+h.limit-h.sharedRows+511)/512*512 ||
            h.bytes != h.capacity*r.rowBytes ||
            (s.mapping && h.backing==s.mapping->backing)) return false;
        for (unsigned j=0; j<i; ++j)
            if (s.slots[j] && h.backing == s.slots[j]->backing) return false;
        // Shared rows have already been charged once for the mapping.
        r.activeHeldRows += h.tokens - h.sharedRows + h.emitted - 1;
        r.storedHeldRows += h.capacity;
        q.held_private_bytes += h.bytes;
    }
    return true;
}

void request(OscProjectBudgetInput& q, const Job& j) {
    q.prompt_tokens = j.tokens;
    q.output_limit = j.limit;
    q.shared_rows = j.sharedRows;
    q.candidate_rows = j.work == OSC_KV_CREATE ? j.sharedRows : 0;
    q.work = j.work;
}

// The stock call used by AdmissionMetrics is a real independent geometry
// control. Both planners receive the SAME physical held and reserve buckets.
// Only the candidate, construction chunk and new private tail change width.
bool plan(const OscProjectBudgetInput& q, uint64_t row, OscProjectBudget& physical,
          OscProjectBudget& stock) {
    const bool base = osc_project_budget(&q,&stock);
    if (!stock.required_bytes || base != (stock.required_bytes <= q.ceiling_bytes) ||
        stock.tail_bytes != uint64_t((q.prompt_tokens + q.output_limit - q.shared_rows + 511)/512)*512*46080)
        return false;
    physical = stock;
    if (row == 46080) return true;
    const bool accepted = osc_project_budget_k32(&q,&physical);
    const auto scaled = [row](uint64_t x) { return x / 46080 * row; };
    return physical.required_bytes && accepted == (physical.required_bytes <= q.ceiling_bytes) &&
           physical.held_bytes == stock.held_bytes &&
           physical.candidate_bytes == scaled(stock.candidate_bytes) &&
           physical.chunk_bytes == scaled(stock.chunk_bytes) &&
           physical.tail_bytes == scaled(stock.tail_bytes) &&
           physical.extra_bytes == scaled(stock.extra_bytes) &&
           physical.peak_bytes == stock.held_bytes + physical.extra_bytes &&
           physical.required_bytes == physical.peak_bytes + (q.work==OSC_KV_CHAT ? 0 : q.chat_reserve_bytes);
}

// The adapter checks unique IDs and exact category totals. Also reconcile
// each specific allocation, since equal-size slot substitutions are unsafe.
bool backed(const Snapshot& s, const OscMetricBounds& b) {
    const auto has = [&](uint64_t id,uint32_t kind,uint64_t bytes) {
        for (size_t i=0; i<b.count; ++i) {
            const auto& x = b.charges[i];
            if (x.id==id && x.kind==kind && x.bytes==bytes) return true;
        }
        return false;
    };
    if (s.mapping && !has(s.mapping->backing,OSC_METRIC_PREFIX,s.mapping->bytes)) return false;
    for (const auto& h : s.slots)
        if (h && !has(h->backing,OSC_METRIC_PRIVATE,h->bytes)) return false;
    return !s.paused || has(s.paused->reservation,OSC_METRIC_FLIGHT,s.paused->extraBytes);
}

bool sameResources(const OscMetricBounds& a, const OscMetricBounds& b) {
    if (a.verifiedZero != b.verifiedZero) return false;
    auto contains = [](const OscMetricBounds& x,const OscMetricBounds& y) {
        for (size_t i=0; i<x.count; ++i) {
            const auto& c=x.charges[i];
            if (c.kind==OSC_METRIC_ROUTE) continue;
            bool seen=false;
            for (size_t j=0; j<y.count; ++j) {
                const auto& d=y.charges[j];
                if (c.id==d.id && c.kind==d.kind && c.bytes==d.bytes) seen=true;
            }
            if (!seen) return false;
        }
        return true;
    };
    return contains(a,b) && contains(b,a);
}
} // namespace

Result inspect(const Snapshot& s, const Call& call) noexcept {
    Result r;
    const auto& j=call.job;
    r.rowBytes=widthOf(s);
    if (!r.rowBytes || !validGrant(s,j,call.grant) || !held(s,r) ||
        !geometry(s,j.slot,j.tokens,j.limit,j.sharedRows,j.publicRevision,j.work)) return {};
    auto& q = r.input;
    q.page_bytes=s.layout.page;
    q.ceiling_bytes=s.ceilingKV;
    q.chat_reserve_bytes=2560*r.rowBytes;
    if (s.slots[j.slot]) r.replacingBytes=s.slots[j.slot]->bytes;
    if (s.paused) {
        const auto& p=*s.paused;
        const auto& a=p.current;
        if (j.work!=OSC_KV_CHAT || a.slot==2 || !p.reservation || a.request==j.request ||
            !validGrant(s,a,p.parent) || !geometry(s,a.slot,a.tokens,a.limit,a.sharedRows,
                                                  a.publicRevision,a.work) ||
            (s.mapping && s.mapping->backing==p.reservation)) return {};
        for (const auto& h : s.slots) if (h && h->backing==p.reservation) return {};
        OscProjectBudget parent{},base{};
        request(q,a);
        if (!plan(q,r.rowBytes,parent,base) || parent.required_bytes>s.ceilingKV ||
            parent.extra_bytes!=p.extraBytes) return {};
        q.in_flight_bytes=p.extraBytes;
    }
    request(q,j);
    OscProjectBudget stock{};
    if (!plan(q,r.rowBytes,r.kv,stock)) return {};
    const bool fits=r.kv.required_bytes<=s.ceilingKV;
    r.status=fits ? Status::Unknown : Status::KVShort;
    if (!call.bounds) return call.reservedFor ? Result{} : r;
    if (!call.reservedFor || !validGrant(s,*call.reservedFor,call.grant)) return {};

    const auto& i=s.current;
    const OscMetricKey key{i.device,i.reader,i.profile,i.lease,i.generation,s.ledger,j.request,j.route};
    const OscMetricCall shadow{key,s.nowNs,s.ceilingTotal,q,stock,stock.required_bytes<=s.ceilingKV};
    const auto observation=observeMemory(shadow,call.bounds);
    if (observation.status!=OSC_METRIC_CONFIRMED || !backed(s,*call.bounds)) return {};
    // Protect existing reservations exactly once, including paused jobs.
    const uint64_t delta=r.kv.required_bytes-stock.required_bytes;
    if (observation.estimate.required > UINT64_MAX-delta) return {};
    r.requiredTotal=observation.estimate.required+delta;
    r.proof=observation.status;
    if (fits) r.status=r.requiredTotal<=s.ceilingTotal ? Status::WithinBounds : Status::TotalShort;
    return r;
}

Comparison compareFresh(const Snapshot& a, const Call& x, const Snapshot& b, const Call& y) noexcept {
    Comparison pair{inspect(a,x),inspect(b,y),false};
    const auto& i=a.current;
    const auto& j=b.current;
    pair.comparable = pair.fallback.proof==OSC_METRIC_CONFIRMED &&
        pair.candidate.proof==OSC_METRIC_CONFIRMED && i.execution==original && j.execution==narrow &&
        !pair.fallback.kv.held_bytes && !pair.candidate.kv.held_bytes &&
        x.job.work==OSC_KV_RUN && y.job.work==OSC_KV_RUN &&
        x.job.request==y.job.request && x.job.prompt==y.job.prompt && x.job.slot==y.job.slot &&
        a.owners==b.owners && i.scope==j.scope && i.checkpoint==j.checkpoint &&
        i.device==j.device && i.generation==j.generation && a.ledger==b.ledger &&
        a.nowNs==b.nowNs && a.ceilingKV==b.ceilingKV && a.ceilingTotal==b.ceilingTotal &&
        i.profile!=j.profile && i.reader!=j.reader && i.lease!=j.lease && i.binary!=j.binary &&
        x.job.route!=y.job.route && sameResources(*x.bounds,*y.bounds);
    return pair;
}
} // namespace osc::research::width
