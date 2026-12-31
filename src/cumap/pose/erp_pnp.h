// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cumap::pose {

struct ErpPnpInput {
  float width = 0.0f;
  float height = 0.0f;
  // Row-major 4x4 world_from_cam initial pose.
  std::array<float, 16> init_world_from_cam{
      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  std::vector<std::array<float, 2>> obs_xy;
  std::vector<std::array<float, 3>> points_xyz;
  float inlier_threshold = 4.0f;
  float confidence = 0.9999f;
  size_t max_rounds = 4;
  size_t hypotheses_per_round = 128;
  int device = 0;
};

struct ErpPnpResult {
  bool ok = false;
  std::array<float, 16> world_from_cam{
      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  std::vector<uint8_t> inlier_mask;
  size_t num_inliers = 0;
  float inlier_ratio = 0.0f;
  size_t num_rounds = 0;
  std::string message;
};

bool SolveErpPnpRansac(const ErpPnpInput& input, ErpPnpResult* result);

}  // namespace cumap::pose
