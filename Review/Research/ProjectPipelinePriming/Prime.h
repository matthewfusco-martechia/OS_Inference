// Inserted after the approved timing code, in a private instrumented copy only.
#include <sys/resource.h>

extern "C" const void* osc_prime_build(unsigned);
namespace osc_prime {
using osc_follow::tick;
using osc_follow::u64;
constexpr unsigned mask = @MASK@;
static u64 entry, begin, end, cpu[6];
static bool enabled;
static std::atomic<bool> preparing{false};
static std::atomic<unsigned> commits{0}, hits[7]{};
static std::atomic<const void*> expected[7]{};
static u64 used() {
  rusage r{};
  if (getrusage(RUSAGE_SELF, &r)) return 0;
  return (u64(r.ru_utime.tv_sec) + u64(r.ru_stime.tv_sec)) * 1000000000ULL
      + (u64(r.ru_utime.tv_usec) + u64(r.ru_stime.tv_usec)) * 1000ULL;
}
static void hit(const std::string& name, const void* pso) {
  if (osc_follow::turn.load() != 2) return;
  unsigned f = osc_follow::family(name);
  if (pso && pso == expected[f].load()) ++hits[f];
}
} // namespace osc_prime

extern "C" void osc_prime_entry() {
  osc_prime::entry = osc_prime::tick();
  osc_prime::cpu[0] = osc_prime::used();
}
extern "C" int osc_prime_prepare(int on) {
  using namespace osc_prime;
  if (!entry || begin || osc_follow::turn.load() || (on != 0 && on != 1)) return 0;
  enabled = on;
  begin = tick();
  cpu[1] = used();
  preparing.store(true);
  bool ok = true;
  if (enabled) {
    for (unsigned f=1; f<=3; ++f) if (mask & (1u << (f-1))) {
      const void* p = osc_prime_build(f);
      if (!p) { ok = false; break; }
      expected[f].store(p);
    }
  }
  preparing.store(false);
  cpu[2] = used();
  end = tick();
  return ok ? 1 : 0;
}
extern "C" const char* osc_prime_report() {
  using namespace osc_prime;
  using std::to_string;
  const u64 until = tick();
  cpu[5] = used();
  if (!entry || begin < entry || end < begin || osc_follow::starts[0] < end ||
      osc_follow::turn.load() != 2 || !cpu[0]) return nullptr;
  static std::string j;
  j = std::string("{\"on\":") + (enabled ? "true" : "false") +
      ",\"mask\":" + to_string(mask) + ",\"begin_ns\":" + to_string(begin-entry) +
      ",\"end_ns\":" + to_string(end-entry) + ",\"until_ns\":" + to_string(until-entry) +
      ",\"startup_ns\":" + to_string(osc_follow::starts[0]-entry) +
      ",\"commits\":" + to_string(commits.load()) + ",\"cpu_ns\":[";
  for (unsigned i=0; i<6; ++i) {
    if (i && cpu[i] < cpu[i-1]) return nullptr;
    j += (i ? "," : "") + to_string(cpu[i]-cpu[0]);
  }
  j += "],\"hits\":[";
  for (unsigned i=0; i<7; ++i) j += (i ? "," : "") + to_string(hits[i].load());
  j += "]}";
  return j.c_str();
}
