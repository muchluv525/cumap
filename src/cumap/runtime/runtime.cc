// SPDX-License-Identifier: BSD-3-Clause
#include "cumap/runtime/runtime.h"

#include <algorithm>
#include <atomic>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#ifdef CUMAP_RUNTIME_CUDA
#include <cuda_runtime_api.h>
#endif
#ifdef CUMAP_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

namespace cumap {
namespace {
constexpr const char* kStages[] = {
    "ba_local", "ba_global", "pose", "two_view", "triangulation"};
struct Entry : Counters {
  std::string name, reason;
  size_t calls = 0, failures = 0, accelerated = 0;
  double wall_ms = 0;
};
struct Runtime {
  Options options;
  std::set<std::string> selected;
  std::mutex mutex;
  std::map<std::string, Entry> data;
  std::atomic<bool> failed{false};
};
Runtime& State() {
  static Runtime state;
  return state;
}
std::string Quote(const std::string& value) {
  std::ostringstream out;
  out << '"';
  for (unsigned char c : value) {
    if (c == '"' || c == '\\') out << '\\';
    if (c < 32) {
      out << "\\u" << std::hex << std::setfill('0') << std::setw(4) << int(c);
    } else
      out << c;
  }
  out << '"';
  return out.str();
}
}  // namespace

void Configure(const Options& o) {
  if (o.mode != "off" && o.mode != "auto" && o.mode != "strict")
    throw std::invalid_argument("CuMap.mode must be off, auto or strict");
  if (o.device < -1) throw std::invalid_argument("Invalid CuMap.device");
  std::set<std::string> stages;
  if (o.stages == "all") {
    stages.insert(std::begin(kStages), std::end(kStages));
  } else {
    if (o.stages.empty() || o.stages.back() == ',')
      throw std::invalid_argument("Empty CuMap stage");
    std::stringstream ss(o.stages);
    std::string name;
    while (std::getline(ss, name, ',')) {
      if (std::find(std::begin(kStages), std::end(kStages), name) ==
              std::end(kStages) ||
          !stages.insert(name).second)
        throw std::invalid_argument("Unknown or duplicate CuMap stage " + name);
    }
  }
  auto& s = State();
  std::lock_guard<std::mutex> lock(s.mutex);
  s.options = o;
  s.selected = std::move(stages);
  s.failed = false;
  s.data.clear();
}
const Options& Settings() { return State().options; }
bool Failed() { return State().failed; }
int Device() { return std::max(0, Settings().device); }
bool Strict(const std::string& stage) {
  return Settings().mode == "strict" && State().selected.count(stage);
}

Scope::Scope(const char* stage, const char* backend)
    : stage_(stage),
      backend_(backend),
      strict_(cumap::Strict(stage)),
      active_(strict_ || !Settings().report.empty()) {
  if (!active_) return;
  start_ = std::chrono::steady_clock::now();
#ifdef CUMAP_NVTX
  nvtxRangePushA(stage);
#endif
}
void Scope::Gpu(double ms, size_t in, size_t out) {
  metrics.gpu_ms += ms;
  metrics.upload += in;
  metrics.download += out;
}
void Scope::Fail(const std::string& reason) {
  error_ = reason;
  if (!State().failed.exchange(true))
    std::cerr << "cuMAP " << stage_ << " failed: " << reason << '\n';
}
Scope::~Scope() {
  if (!active_) return;
#ifdef CUMAP_NVTX
  nvtxRangePop();
#endif
  if (skip_) return;
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start_)
                        .count();
  auto& s = State();
  std::lock_guard<std::mutex> lock(s.mutex);
  auto& e = s.data[stage_];
  ++e.calls;
  e.wall_ms += ms;
  if (error_.empty() && (backend_ == "CUNLS" || backend_ == "CUDA")) {
    ++e.accelerated;
  }
  if (!error_.empty()) {
    ++e.failures;
    if (e.reason.empty()) e.reason = error_;
  }
  if (e.name.empty()) e.name = backend_;
  if (e.name != backend_) e.name = "MIXED";
  if (!metrics.solver.empty()) e.solver = metrics.solver;
  e.problems += metrics.problems;
  e.residuals += metrics.residuals;
  e.blocks += metrics.blocks;
  e.cameras += metrics.cameras;
  e.points += metrics.points;
  e.upload += metrics.upload;
  e.download += metrics.download;
  e.allocations += metrics.allocations;
  e.reused += metrics.reused;
  e.iterations += metrics.iterations;
  e.gpu_ms += metrics.gpu_ms;
  e.setup_ms += metrics.setup_ms;
  e.solve_ms += metrics.solve_ms;
  e.sync_ms += metrics.sync_ms;
  e.pack_ms += metrics.pack_ms;
  e.write_ms += metrics.write_ms;
}

int Finish(int status) {
  auto& s = State();
  std::lock_guard<std::mutex> lock(s.mutex);
  if (s.failed) status = 1;
  if (s.options.mode == "strict") {
    bool covered = false;
    for (const auto& stage : s.selected) {
      const auto& e = s.data[stage];
      if (e.calls > 0 && e.accelerated != e.calls) status = 1;
      if (e.calls > 0) covered = true;
    }
    if (!covered) {
      std::cerr << "cuMAP strict: no selected stage ran\n";
      status = 1;
    }
  }
  if (s.options.report.empty()) return status;
  std::ofstream out(s.options.report);
  if (!out) {
    std::cerr << "Cannot write cuMAP report " << s.options.report << '\n';
    return 1;
  }
  out << std::setprecision(12) << "{\"mode\":" << Quote(s.options.mode)
      << ",\"device\":" << Device() << ",\"exit_status\":" << status;
#ifdef CUMAP_RUNTIME_CUDA
  // Never create a CUDA context for CPU-only runs just to report statistics.
  if (std::any_of(s.data.begin(), s.data.end(), [](const auto& item) {
        return item.second.accelerated != 0;
      })) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, Device()) == cudaSuccess)
      out << ",\"device_name\":" << Quote(prop.name);
    int current = -1;
    size_t available = 0, total = 0;
    if (cudaGetDevice(&current) == cudaSuccess && current == Device() &&
        cudaMemGetInfo(&available, &total) == cudaSuccess)
      out << ",\"free_vram_at_exit\":" << available
          << ",\"total_vram\":" << total;
  }
#endif
  out << ",\"stages\":[";
  bool first = true;
  for (const auto* stage : kStages) {
    const auto& e = s.data[stage];
    const bool selected = s.selected.count(stage) != 0;
    if (!first) out << ',';
    first = false;
    std::string reason = e.reason;
    if (!e.calls)
      reason = "NOT_COVERED";
    else if (selected && s.options.mode == "auto" && !e.accelerated &&
             reason.empty())
      reason = "No validated device and workload crossover; upstream selected";
    out << "\n{\"stage\":" << Quote(stage)
        << ",\"selected\":" << (selected ? "true" : "false")
        << ",\"calls\":" << e.calls
        << ",\"accelerated_calls\":" << e.accelerated
        << ",\"valid_problems\":" << e.problems
        << ",\"actual_backend\":" << Quote(e.name.empty() ? "NONE" : e.name)
        << ",\"failures\":" << e.failures
        << ",\"fallback_count\":0,\"reason\":" << Quote(reason)
        << ",\"wall_ms\":" << e.wall_ms << ",\"gpu_ms\":" << e.gpu_ms
        << ",\"upload_bytes\":" << e.upload
        << ",\"download_bytes\":" << e.download
        << ",\"iterations\":" << e.iterations
        << ",\"allocations\":" << e.allocations
        << ",\"reuse_hits\":" << e.reused << ",\"setup_ms\":" << e.setup_ms
        << ",\"solve_ms\":" << e.solve_ms << ",\"sync_ms\":" << e.sync_ms
        << ",\"pack_ms\":" << e.pack_ms << ",\"write_ms\":" << e.write_ms
        << ",\"residuals\":" << e.residuals
        << ",\"parameter_blocks\":" << e.blocks << ",\"cameras\":" << e.cameras
        << ",\"points\":" << e.points
        << ",\"linear_solver\":" << Quote(e.solver) << "}";
  }
  out << "\n]}\n";
  out.close();
  return out ? status : 1;
}
}  // namespace cumap
