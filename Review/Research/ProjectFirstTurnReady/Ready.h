// One post-visible CPU worker in the disposable two-turn diagnostic only.
// Inserted inline in the Metal device TU after the registered Trace.h.
#include <dispatch/dispatch.h>
#include <sys/resource.h>
#include <unistd.h>

extern "C" MTL::ComputePipelineState* osc_first_build() noexcept;

namespace osc_first {
using osc_follow::u64;
using osc_follow::tick;
static constexpr std::string_view key = "@KEY@";
static constexpr u64 max_job = 2000000000ULL;
static u64 entry, offer, begin, end, join_begin, joined, cpu[6];
static bool on;
static dispatch_group_t group;
static std::atomic<bool> isolated{false}, aborting{false};
static thread_local bool owner = false;
static std::atomic<MTL::ComputePipelineState*> held{nullptr};
static std::atomic<unsigned> jobs{0}, stray{0}, calls{0}, hits{0}, same{0};

static u64 usage() noexcept {
  rusage r{};
  if (getrusage(RUSAGE_SELF, &r)) return 0;
  return (u64(r.ru_utime.tv_sec) + u64(r.ru_stime.tv_sec)) * 1000000000ULL +
         (u64(r.ru_utime.tv_usec) + u64(r.ru_stime.tv_usec)) * 1000ULL;
}

static void worker(void*) noexcept {
  ++jobs;
  begin = tick();
  owner = true;
  if (!aborting.load() && begin - offer < max_job) {
    auto* p = osc_first_build();
    if (p) {
      p->retain();
      held.store(p);
    }
  }
  owner = false;
  end = tick();
}

// The MLX singleton owns both caches. Reject a second MLX user in the
// owner's interval, any encoder submission, and any nonmatching 32-row key.
static void request(std::string_view name) noexcept {
  if (isolated.load() && (!owner || name != key)) ++stray;
  if (osc_follow::family(name) != 3) return;
  if (name != key) ++stray;
  if (osc_follow::turn.load() == 2) ++calls;
}
static void hit(std::string_view name, MTL::ComputePipelineState* p) noexcept {
  if (osc_follow::turn.load() != 2 || name != key) return;
  ++hits;
  if (p && p == held.load()) ++same;
}

// An uninterruptible driver call never escapes into a second request or
// object teardown. The parent keeps a terminal failure for this child.
static void drain() noexcept {
  if (group) {
    const u64 elapsed = tick() - offer;
    const auto deadline = elapsed < max_job
        ? dispatch_time(DISPATCH_TIME_NOW, int64_t(max_job - elapsed))
        : DISPATCH_TIME_NOW;
    if (dispatch_group_wait(group, deadline) != 0) _exit(78);
    dispatch_release(group);
    group = nullptr;
  }
  isolated.store(false);
}
} // namespace osc_first

extern "C" void osc_first_entry() {
  osc_first::entry = osc_first::tick();
  osc_first::cpu[0] = osc_first::usage();
}

extern "C" void osc_first_offer(int enable) {
  using namespace osc_first;
  if (offer || !entry || osc_follow::turn.load() != 1 || (enable != 0 && enable != 1) ||
      osc_follow::hits[1][3].load() || !osc_follow::hits[1][4].load()) _exit(76);
  on = enable;
  cpu[2] = usage();
  offer = tick();
  isolated.store(true);
  if (!on) return;
  group = dispatch_group_create();
  dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
  if (!group || !queue) _exit(77);
  dispatch_group_async_f(group, queue, nullptr, worker);
}

extern "C" int osc_first_join() {
  using namespace osc_first;
  if (joined || !offer || osc_follow::turn.load() != 1) return 0;
  join_begin = tick();
  cpu[3] = usage();
  drain();
  cpu[4] = usage();
  joined = tick();
  if (aborting.load() || stray.load() || jobs.load() != unsigned(on)) return 0;
  return on ? (held.load() && begin >= offer && end > begin &&
               end - offer <= max_job && end <= joined) : !held.load();
}

extern "C" void osc_first_close() {
  using namespace osc_first;
  aborting.store(true);
  drain();
  if (auto* p = held.exchange(nullptr)) p->release();
}

extern "C" const char* osc_first_report() {
  using namespace osc_first;
  using std::to_string;
  const u64 base = osc_follow::starts[0], until = tick();
  cpu[5] = usage();
  if (!entry || !joined || entry > base || !cpu[0] || stray.load() ||
      isolated.load() || aborting.load() || osc_follow::turn.load() != 2 ||
      calls.load() != 81 || hits.load() != (on ? 81u : 80u) ||
      same.load() != (on ? 81u : 0u)) return nullptr;
  auto rel = [base](u64 t) { return to_string(t ? t - base : 0); };
  static std::string j;
  j = std::string("{\"enabled\":") + (on ? "true" : "false") +
      ",\"startup_ns\":" + to_string(base-entry) +
      ",\"offer_ns\":" + rel(offer) + ",\"begin_ns\":" + rel(begin) +
      ",\"end_ns\":" + rel(end) + ",\"join_begin_ns\":" + rel(join_begin) +
      ",\"joined_ns\":" + rel(joined) + ",\"until_ns\":" + rel(until) +
      ",\"jobs\":" + to_string(jobs.load()) + ",\"calls\":" + to_string(calls.load()) +
      ",\"hits\":" + to_string(hits.load()) + ",\"same\":" + to_string(same.load()) +
      ",\"stray\":" + to_string(stray.load()) + ",\"cpu_ns\":[";
  for (unsigned i = 0; i < 6; ++i) {
    if (i && cpu[i] < cpu[i-1]) return nullptr;
    j += (i ? "," : "") + to_string(cpu[i]-cpu[0]);
  }
  j += "]}";
  return j.c_str();
}
