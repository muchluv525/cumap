// SPDX-License-Identifier: BSD-3-Clause

// Standalone numerical test: no COLMAP, Ceres or cuNLS runtime is required.
#include "cumap/geometry/residuals.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace cumap::geometry;
constexpr double kMax = std::numeric_limits<double>::max();
constexpr double kPi = 3.14159265358979323846;

struct Check {
  ResidualBatch batch;
  size_t total = 0, mask_mismatch = 0;
  double worst = 0, gpu_ms = 0;

  void Score(Metric metric,
             const std::vector<Sample>& samples,
             const Hypothesis& h,
             const std::vector<double>& ref,
             double threshold) {
    std::vector<double> out;
    if (!batch.Upload(0, metric, samples) || !batch.Evaluate(h, &out))
      throw std::runtime_error(batch.Error());
    if (out.size() != ref.size())
      throw std::runtime_error("Wrong output length");
    const auto& stats = batch.Metrics();
    if (stats.calls != 1 || stats.download != out.size() * sizeof(double) ||
        stats.upload != samples.size() * sizeof(Sample))
      throw std::runtime_error("Wrong transfer counters");
    gpu_ms += stats.gpu_ms;
    for (size_t i = 0; i < out.size(); ++i) {
      const double diff =
          std::abs(out[i] - ref[i]) / std::max(1., std::abs(ref[i]));
      if (!std::isfinite(diff) || diff > 1e-10)
        throw std::runtime_error(
            "Mismatch metric " + std::to_string(static_cast<int>(metric)) +
            " at " + std::to_string(i) + ": " + std::to_string(out[i]) +
            " versus " + std::to_string(ref[i]));
      worst = std::max(worst, diff);
      mask_mismatch += ((out[i] <= threshold) != (ref[i] <= threshold));
      ++total;
    }
  }
};

void CheckTracks(Check& check, size_t n) {
  std::vector<Sample> samples(n);
  std::vector<double> angular(n), pixels(n);
  Hypothesis h{};
  h.model[0] = 0.21;
  h.model[1] = 0.37;
  h.model[2] = 3.;
  for (size_t i = 0; i < n; ++i) {
    auto& s = samples[i];
    // A rotated, translated camera. Every 17th observation is behind it.
    const double x = -0.37 + 0.0002 * i, y = 0.21 - 0.07,
                 z = i % 17 ? 3.5 : -1.;
    s.aux[1] = -1.;
    s.aux[3] = 0.0002 * i;
    s.aux[4] = 1.;
    s.aux[7] = -0.07;
    s.aux[10] = 1.;
    s.aux[11] = z - 3.;
    s.a[2] = 1.;
    angular[i] = std::pow(std::atan2(std::hypot(x, y), z), 2);
    s.camera = i % 6 == 5 ? 17 : static_cast<int>(i % 6);
    if (s.camera == 17) {
      s.params[0] = 1600.;
      s.params[1] = 800.;
      pixels[i] = angular[i] * std::pow(800. / kPi, 2);
      continue;
    }
    const bool dual = s.camera == 1 || s.camera == 4;
    const double fx = 400., fy = dual ? 620. : 400.;
    s.params[0] = fx;
    if (dual) s.params[1] = fy;
    s.params[dual ? 2 : 1] = 320.;
    s.params[dual ? 3 : 2] = 240.;
    double* k = s.params + (dual ? 4 : 3);
    if (s.camera >= 2) k[0] = -0.13;
    if (s.camera >= 3) k[1] = 0.018;
    if (s.camera == 4) {
      k[2] = -0.004;
      k[3] = 0.002;
    }
    const double u = x / z, v = y / z, r = u * u + v * v;
    const double q = 1 + r * (k[0] + r * k[1]);
    const double dx = fx * (q * u + 2 * k[2] * u * v + k[3] * (r + 2 * u * u));
    const double dy = fy * (q * v + 2 * k[3] * u * v + k[2] * (r + 2 * v * v));
    s.b[0] = 320. + dx + double(i % 13) - 4.3;
    s.b[1] = 240. + dy + 0.22;
    pixels[i] = z > 0 ? std::pow(double(i % 13) - 4.3, 2) + 0.22 * 0.22 : kMax;
  }
  check.Score(Metric::Angular, samples, h, angular, 0.025);
  check.Score(Metric::Reprojection, samples, h, pixels, 16.);
  if (!check.batch.Metrics().reused)
    throw std::runtime_error("Allocation reuse failed");
}

void CheckPairs(Check& check) {
  constexpr size_t n = 1031;
  std::vector<Sample> samples(n);
  std::vector<double> f(n), h_error(n), one(n), e(n);
  Hypothesis h{};
  h.model[5] = -1.;
  h.model[7] = 1.;
  h.translation[0] = 1.;
  h.rotations[0] = h.rotations[4] = h.rotations[8] = 1.;
  h.rotations[9] = 1.;
  h.rotations[13] = h.rotations[17] = -1.;
  for (size_t j = 0; j < n; ++j) {
    auto& s = samples[j];
    // Translation parallel to x, almost horizontal disparity. Every 9th
    // correspondence is behind both cameras, every 10th has a large error.
    const double dx = (j % 9 ? 0.15 : -0.15);
    const double dy = (j % 10 ? .005 : .03);
    const double norm = std::sqrt(1 + dx * dx + dy * dy);
    s.a[2] = 1.;
    s.b[0] = dx / norm;
    s.b[1] = dy / norm;
    s.b[2] = 1. / norm;
    s.aux[0] = s.aux[4] = 1. / 600.;
    s.aux[6] = s.aux[10] = 1. / 800.;
    e[j] = j % 9 ? dy * dy / (1. / 360000. + norm * norm / 640000.) : kMax;
    one[j] = dy * dy / (1. + norm * norm / 640000.);
    f[j] = dy * dy / 2.;
    h_error[j] = dx * dx + dy * dy;
  }
  check.Score(Metric::Essential, samples, h, e, 16.);
  check.Score(Metric::OneSided, samples, h, one, .0001);
  for (auto& s : samples) {
    s.b[0] /= s.b[2];
    s.b[1] /= s.b[2];
    s.b[2] = 1.;
  }
  check.Score(Metric::Fundamental, samples, h, f, .0001);
  Hypothesis identity{};
  identity.model[0] = identity.model[4] = identity.model[8] = 1.;
  check.Score(Metric::Homography, samples, identity, h_error, .023);
  for (auto& s : samples) {
    s.camera = 0;
    s.params[0] = 1.;
  }
  check.Score(Metric::RayHomography, samples, identity, h_error, .023);
  check.Score(Metric::Fundamental,
              samples,
              Hypothesis{},
              std::vector<double>(n, kMax),
              16.);
  Sample seam{};
  seam.camera = 17;
  seam.params[0] = 1600;
  seam.params[1] = 800;
  seam.a[2] = -1.;
  seam.b[0] = 1.;
  seam.b[1] = 400.;
  check.Score(Metric::RayHomography, {seam}, identity, {1.}, 4.);
  if (check.batch.Upload(0, Metric::Reprojection, {Sample{}}))
    throw std::runtime_error("Unsupported camera accepted");
  std::vector<double> saved{42.};
  if (check.batch.Evaluate(h, &saved) || saved[0] != 42.)
    throw std::runtime_error("Failed upload reused stale input");
  if (check.batch.Upload(0, Metric::Angular, {}))
    throw std::runtime_error("Empty input accepted");
}

}  // namespace

int main() {
  try {
    Check check;
    for (size_t n : {2, 3, 15, 32, 33, 127, 128, 129, 257, 2049})
      CheckTracks(check, n);
    CheckPairs(check);
    std::cout << "errors_compared=" << check.total
              << " worst_rel_or_abs=" << check.worst
              << " inlier_mismatches=" << check.mask_mismatch
              << " kernel_ms=" << check.gpu_ms << "\n";
    return check.mask_mismatch == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
