// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace cumap {

// Matches COLMAP camera IDs and parameter order for the supported models.
enum class Model {
  SimplePinhole = 0,
  Pinhole,
  SimpleRadial,
  Radial,
  OpenCV,
  Equirectangular
};
enum class Loss { Trivial, SoftL1, Cauchy, Huber };

struct Pose {
  // Row-major 3x4 rig_from_world (or cam_from_rig for optional extrinsics).
  std::array<double, 12> matrix{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
  bool refine_rotation = true;
  std::array<bool, 3> refine_translation{true, true, true};
};

struct Camera {
  Model model = Model::SimplePinhole;
  std::array<double, 8> params{};
  std::array<bool, 8> refine{};
};

struct Point {
  std::array<double, 3> xyz{};
  bool fixed = false;
};

struct Observation {
  int pose, camera, point;
  double x, y;
  int extrinsic = -1;  // Optional second pose index in poses, else identity.
};

struct Scene {
  std::vector<Pose> poses;
  std::vector<Camera> cameras;
  std::vector<Point> points;
  std::vector<Observation> observations;
};

struct SolveOptions {
  int device = 0;
  int max_iterations = 50;
  Loss loss = Loss::Trivial;
  double loss_scale = 1;
  double loss_weight = 1;
  double extra_params_weight = 0;  // L2 prior on active distortion entries.
  bool reuse = true;
  bool iterative = false;  // Compare assembled block-PCG with sparse Schur.
};

struct SolveResult {
  bool success = false;
  bool converged = false;
  bool reused = false;
  std::string message;
  std::string linear_solver;
  int iterations = 0;
  double initial_cost = 0, final_cost = 0;
  double gpu_ms = 0, setup_ms = 0, solve_ms = 0, sync_ms = 0;
  std::size_t upload_bytes = 0, download_bytes = 0, allocations = 0;
};

// One session owns one graph and its device scratch space. Serialize use per
// instance. On failure the caller's input scene remains unchanged.
class SolveSession {
 public:
  SolveSession();
  ~SolveSession();
  SolveSession(const SolveSession&) = delete;
  SolveSession& operator=(const SolveSession&) = delete;

  SolveResult Solve(const SolveOptions& options, Scene& scene);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cumap
