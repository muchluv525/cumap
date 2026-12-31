// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace cumap::geometry {

enum class Metric {
  Angular,
  Reprojection,
  Fundamental,
  Essential,
  OneSided,
  Homography,
  RayHomography
};

// Plain data shared with CUDA. All matrices are row-major except the two
// 3x2 Jacobians, stored as contiguous gradient columns in aux[0:6], aux[6:12].
// For triangulation aux is a 3x4 camera matrix, a is the bearing, b the pixel.
struct Sample {
  double a[3]{};
  double b[3]{};
  double aux[12]{};
  double params[8]{};
  int camera = -1;
};

struct Hypothesis {
  double model[9]{};  // xyz for a track, otherwise the 3x3 epipolar map or H.
  double rotations[18]{};  // Two decompositions of E.
  double translation[3]{};
};

struct Stats {
  std::size_t calls = 0, upload = 0, download = 0, allocations = 0;
  bool reused = false;
  double gpu_ms = 0;
};

// One workspace per serial RANSAC worker. A fresh Upload always replaces
// observations even when capacity is reused across unrelated tracks or pairs.
class ResidualBatch {
 public:
  ResidualBatch();
  ~ResidualBatch();
  ResidualBatch(const ResidualBatch&) = delete;
  ResidualBatch& operator=(const ResidualBatch&) = delete;

  bool Upload(int device, Metric metric, const std::vector<Sample>& samples);
  bool Evaluate(const Hypothesis& model, std::vector<double>* errors);
  const std::string& Error() const;
  const Stats& Metrics() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cumap::geometry
