// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <chrono>
#include <cstddef>
#include <string>

namespace cumap {
struct Options {
  std::string mode = "off", stages = "all", report;
  int device = -1;
  bool cache = true;
  bool iterative = false;
};

// Configured once by the CLI before its worker threads are started.
void Configure(const Options& options);
bool Strict(const std::string& stage);
bool Failed();
int Finish(int status);
int Device();
const Options& Settings();

struct Counters {
  size_t problems = 0, residuals = 0, blocks = 0, cameras = 0, points = 0;
  size_t upload = 0, download = 0, allocations = 0, reused = 0;
  size_t iterations = 0;
  double gpu_ms = 0, setup_ms = 0, solve_ms = 0, sync_ms = 0;
  double pack_ms = 0, write_ms = 0;
  std::string solver;
};

class Scope {
 public:
  Scope(const char* stage, const char* backend);
  ~Scope();
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
  bool Strict() const { return strict_; }
  void Backend(const std::string& name) { backend_ = name; }
  void Count(size_t n) { metrics.problems = n; }
  void Skip() { skip_ = true; }
  void Gpu(double ms, size_t in, size_t out);
  void Fail(const std::string& reason);
  Counters metrics;

 private:
  const char* stage_;
  std::string backend_, error_;
  bool strict_, active_;
  bool skip_ = false;
  std::chrono::steady_clock::time_point start_;
};
}  // namespace cumap
