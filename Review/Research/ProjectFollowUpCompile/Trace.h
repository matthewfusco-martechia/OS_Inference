// Diagnostic-only insertion into the pinned Metal backend translation unit.
// Fixed storage, no device calls outside the original completion, no raw names.
#pragma once
#include <atomic>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <time.h>

namespace osc_follow {
using u64 = uint64_t;
constexpr unsigned cap = 4096;
inline u64 tick() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
struct Call {
  unsigned turn, op, family;
  u64 a, b;
  std::atomic<bool> done{false};
};
struct Buffer {
  u64 count, submitted, begin, end, callback;
  std::atomic<int> state{0};
};
static Call calls[cap]{};
static Buffer buffers[cap]{};
static std::atomic<unsigned> nc{0}, nb{0}, turn{0}, hits[3][7]{};
static u64 starts[2]{}, check[2]{};

static unsigned family(std::string_view s) {
  if (s.find("_qmm_t_splitk_") != s.npos) return 1;
  if (s.find("steel_gemm_splitk_accum_") != s.npos) return 2;
  if (s.find("_qmm_t_nax_") != s.npos) return s.find("_bm32_") != s.npos ? 3 : 4;
  if (s.find("steel_attention_") != s.npos) return 5;
  if (s.find("_qmv") != s.npos) return 6;
  return 0;
}
static void request(const std::string& name) {
  const auto t = turn.load(std::memory_order_relaxed);
  if (t < 3) hits[t][family(name)].fetch_add(1, std::memory_order_relaxed);
}
template<class F>
static auto timed(unsigned op, std::string_view name, F fn) {
  const auto t = turn.load();
  if (t >= 3) return fn();
  const auto i = nc.fetch_add(1);
  if (i >= cap) return fn();
  Call& c = calls[i];
  c.turn = t;
  c.op = op;
  c.family = family(name);
  c.a = tick();
  auto result = fn();
  c.b = tick();
  c.done.store(true, std::memory_order_release);
  return result;
}
static Buffer* reserve(u64 ops) {
  if (turn.load(std::memory_order_relaxed) != 2) return nullptr;
  const auto i = nb.fetch_add(1);
  if (i >= cap) return nullptr;
  buffers[i].count = ops;
  return &buffers[i];
}
static u64 ns(double s) {
  return (s > 0 && s < 9.e9 && std::isfinite(s)) ? u64(std::llround(s * 1.e9)) : 0;
}
static void completed(Buffer* row, MTL::CommandBuffer* cb) {
  if (!row) return;
  row->callback = tick();
  row->begin = ns(cb->GPUStartTime());
  row->end = ns(cb->GPUEndTime());
  row->state.store(cb->status() == MTL::CommandBufferStatusCompleted ? 1 : -1,
                   std::memory_order_release);
}
} // namespace osc_follow

extern "C" void osc_follow_turn(uint64_t start) {
  using namespace osc_follow;
  const auto i = turn.load();
  if (i >= 2) { turn.store(4); return; }
  starts[i] = start;
  check[i] = tick();
  turn.store(i + 1);
}

// Called once, after both turns have returned. Return no partial or raced rows.
extern "C" const char* osc_follow_report() {
  using namespace osc_follow;
  using std::to_string;
  const u64 stop = tick();
  if (turn.exchange(3) != 2 || nc > cap || nb > cap) return nullptr;
  const auto rel = [](u64 value, u64 zero) {
    return std::to_string(int64_t(value) - int64_t(zero));
  };
  static std::string j;
  j = "{\"between_ns\":" + rel(starts[1], starts[0]) +
      ",\"stop_ns\":" + rel(stop, starts[1]) + ",\"calibration_ns\":[" +
      rel(check[0], starts[0]) + "," + rel(check[1], starts[1]) + "],\"requests\":[";
  for (unsigned t = 0; t < 3; ++t) {
    j += t ? ",[" : "[";
    for (unsigned f = 0; f < 7; ++f)
      j += (f ? "," : "") + to_string(hits[t][f].load());
    j += "]";
  }
  j += "],\"calls\":[";
  const auto total = nc.load(), commands = nb.load();
  for (unsigned i = 0; i < total; ++i) {
    const auto& r = calls[i];
    if (!r.done.load(std::memory_order_acquire)) return nullptr;
    const auto zero = starts[r.turn == 2];
    j += (i ? ",[" : "[") + to_string(r.turn) + "," + to_string(r.op) + "," +
         to_string(r.family) + "," + rel(r.a, zero) + "," + rel(r.b, zero) + "]";
  }
  j += "],\"commands\":[";
  for (unsigned i = 0; i < commands; ++i) {
    const auto& r = buffers[i];
    const int status = r.state.load(std::memory_order_acquire);
    j += i ? ",[" : "[";
    if (!status) { j += "0,0,0,0,0,0]"; continue; }
    const auto zero = starts[1];
    j += to_string(status) + "," + to_string(r.count) + "," +
         rel(r.submitted, zero) + "," + (r.begin ? rel(r.begin, zero) : "0") +
         "," + (r.end ? rel(r.end, zero) : "0") + "," + rel(r.callback, zero) + "]";
  }
  j += "]}";
  if (total != nc.load() || commands != nb.load()) return nullptr;
  return j.c_str();
}
