// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/triangulation.h"
#include "colmap/estimators/two_view_geometry.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

#include "cumap/runtime/runtime.h"

namespace {
using namespace colmap;

void Require(bool condition, const char* reason) {
  if (!condition) throw std::runtime_error(reason);
}

void Select(const char* stage, bool strict, bool cache = true) {
  cumap::Options options;
  options.stages = stage;
  options.mode = strict ? "strict" : "off";
  options.cache = cache;
  cumap::Configure(options);
}

void CheckTracks() {
  Camera c = Camera::CreateFromModelId(
      7, CameraModelId::kSimpleRadial, 700, 1280, 960, CameraSource::USER);
  c.params[3] = -0.034;
  std::vector<Eigen::Vector2d> pixels;
  std::vector<Rigid3d> poses;
  const Eigen::Vector3d xyz(.45, -.31, 5.8);
  for (int i = 0; i < 8; ++i) {
    const auto q = Eigen::Quaterniond(
        Eigen::AngleAxisd(.04 * i, Eigen::Vector3d::UnitY()));
    poses.emplace_back(q, Eigen::Vector3d(-.19 * i, .02 * i, .03));
    pixels.push_back(*c.ImgFromCam(poses.back() * xyz) +
                     Eigen::Vector2d(.07 * std::cos(i), .13 * std::sin(i)));
  }
  pixels[3] += Eigen::Vector2d(132., -81.);
  std::vector<const Camera*> cameras(poses.size(), &c);
  using Residual = TriangulationEstimator::ResidualType;
  for (auto metric : {Residual::ANGULAR_ERROR, Residual::REPROJECTION_ERROR}) {
    EstimateTriangulationOptions options;
    options.residual_type = metric;
    options.ransac_options.max_error =
        metric == Residual::ANGULAR_ERROR ? .01 : 3.;
    options.ransac_options.random_seed = 42;
    options.min_tri_angle = .02;
    std::vector<char> ref, mask;
    Eigen::Vector3d a, b;
    Select("triangulation", false);
    Require(EstimateTriangulation(options, pixels, poses, cameras, &ref, &a),
            "CPU triangulation failed");
    Require(ref.size() == 8 && !ref[3], "Wrong CPU inlier mask");
    for (bool cache : {false, true}) {
      Select("triangulation", true, cache);
      Require(EstimateTriangulation(options, pixels, poses, cameras, &mask, &b),
              "GPU triangulation failed");
      Require(cumap::Finish(0) == 0, "No CUDA triangulation coverage");
      Require(ref == mask && (a - b).norm() < 1e-9,
              "Triangulation mask or point changed");
    }
  }

  // Reject every minimal set via geometry, before scoring. A completed call
  // with no residual launch cannot pass a strict coverage check.
  Select("triangulation", true);
  EstimateTriangulationOptions degenerate;
  degenerate.min_tri_angle = 3.14;
  std::vector<char> sentinel{7};
  Eigen::Vector3d unchanged = xyz;
  Require(!EstimateTriangulation(
              degenerate, pixels, poses, cameras, &sentinel, &unchanged),
          "Invalid triangulation succeeded");
  Require(!cumap::Failed() && cumap::Finish(0) != 0,
          "Empty RANSAC scored as covered");
  Require(sentinel == std::vector<char>{7} && unchanged == xyz,
          "Rejected track changed output");
  std::cout << "Triangulation masks, points, cache and zero-candidate coverage "
               "passed\n";
}

void CheckPair(bool planar,
               bool pure_rotation,
               bool distorted,
               bool calibrated) {
  const auto source = calibrated ? CameraSource::USER : CameraSource::GUESS;
  Camera c = Camera::CreateFromModelId(
      5, CameraModelId::kSimpleRadial, 700, 1280, 960, source);
  c.params[3] = distorted ? -0.07 : 0.;
  Camera d = c;
  d.camera_id = 17;
  const auto q = Eigen::Quaterniond(
      Eigen::AngleAxisd(.09, Eigen::Vector3d(.2, .7, .4).normalized()));
  Eigen::Vector3d t(-.6, .07, .04);
  if (pure_rotation) t.setZero();
  std::vector<Eigen::Vector2d> x, y;
  FeatureMatches matches;
  for (int i = 0; i < 80; ++i) {
    const Eigen::Vector3d p(1.4 * std::cos(.21 * i),
                            .9 * std::sin(.77 * i),
                            planar ? 5.0 : 4.7 + .8 * std::cos(.54 * i));
    x.push_back(*c.ImgFromCam(p));
    y.push_back(*d.ImgFromCam(q * p + t) +
                Eigen::Vector2d(.12 * std::sin(i), .16 * std::cos(i)));
    matches.emplace_back(i, i % 8 == 0 ? (i + 3) % 80 : i);
  }
  TwoViewGeometryOptions options;
  options.ransac_options.random_seed = 42;
  Select("two_view", false);
  auto ref = EstimateTwoViewGeometry(c, x, d, y, matches, options);
  Select("two_view", true);
  auto gpu = EstimateTwoViewGeometry(c, x, d, y, matches, options);
  Require(cumap::Finish(0) == 0, "No CUDA two-view coverage");
  Require(!ref.inlier_matches.empty(), "Insufficient CPU inliers");
  Require(ref.config == gpu.config && ref.inlier_matches == gpu.inlier_matches,
          "Geometry classification or ordered inlier matches changed");
  std::cout << "Pair planar=" << planar << " rotation_only=" << pure_rotation
            << " distorted=" << distorted << " calibrated=" << calibrated
            << " inliers=" << gpu.inlier_matches.size()
            << " config=" << int(gpu.config) << "\n";
}

}  // namespace

int main() {
  try {
    CheckTracks();
    CheckPair(false, false, false, true);
    CheckPair(true, false, false, true);
    CheckPair(false, true, false, true);
    CheckPair(false, false, true, true);
    CheckPair(false, false, false, false);
    CheckPair(true, false, true, true);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << "\n";
    return 1;
  }
}
