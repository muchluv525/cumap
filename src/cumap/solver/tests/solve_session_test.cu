// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "cumap/factors/pixel_projection.cuh"
#include "cumap/solver/solve_session.h"

namespace {
using namespace cumap;

void Check(bool value, const char* what) {
  if (!value) throw std::runtime_error(what);
}

template <Model M>
void CheckDerivatives() {
  // Also check the second camera block on thin-prism models.
  constexpr int stride = pixel::kStride<M, true>;
  float t[] = {0.8f, 0, 0.6f, -1, 0, 1, 0, 0.1f, -0.6f, 0, 0.8f, 2, 13};
  float e[] = {1, 0, 0, 0.2f, 0, 0.8f, -0.6f, 0, 0, 0.6f, 0.8f, 1, 15};
  float x[] = {-1.1f, 0.7f, 5.3f};
  constexpr bool two = Layout(M).first_extra == 4;
  constexpr bool is_erp = M == Model::Equirectangular;
  float k[] = {is_erp ? 2048.f : 900.f,
               is_erp ? 1024.f : (two ? 800.f : 600.f),
               is_erp ? 0.f : 500.f,
               is_erp ? 0.f : (two ? 450.f : -0.01f),
               is_erp ? 0.f : 0.012f,
               is_erp ? 0.f : 0.009f,
               is_erp ? 0.f : -0.0003f,
               is_erp ? 0.f : 0.001f,
               is_erp ? 0.f : 255.f};
  float extra[] = {0.003f, -0.001f, 0.001f, -0.002f,
                   0.0004f, -0.0005f, 0.0001f, -0.0002f, 255.f};
  float jac[2 * stride], r[2];
  pixel::Evaluate<M, true>(t, k, x, e, 720, 512, r, jac, extra);
  float max_ratio = 0;
  for (int col = 0; col < stride; ++col) {
    const float h =
        (!is_erp && col >= 9 && col < (two ? 13 : 12)) ? 0.25f : 0.002f;
    float tmp[2][2];
    for (int side = 0; side < 2; ++side) {
      float d[stride] = {}, tt[13], ee[13], kk[9], xx[3], ext[9] = {};
      d[col] = side ? h : -h;
      pixel::PosePlus(t, d, tt);
      pixel::CameraPlus(k, d + 9, kk);
      pixel::PosePlus(e, d + 21, ee);
      if constexpr (pixel::kExtended<M>) pixel::CameraPlus(extra, d + 30, ext);
      for (int i = 0; i < 3; ++i) xx[i] = x[i] + d[18 + i];
      pixel::Evaluate<M, true>(
          tt, kk, xx, ee, 720, 512, tmp[side], nullptr, ext);
    }
    for (int row = 0; row < 2; ++row) {
      const float fd = (tmp[1][row] - tmp[0][row]) / (2 * h);
      const float err = std::abs(fd - jac[stride * row + col]);
      const float tolerance = 0.05f + std::abs(fd) * 0.0003f;
      max_ratio = std::max(max_ratio, err / tolerance);
      if (!(err <= tolerance)) {
        std::cerr << "model=" << int(M) << " row=" << row << " col=" << col
                  << " expected=" << fd << " analytic=" << jac[stride * row + col]
                  << "\n";
        throw std::runtime_error("Tangent derivative mismatch");
      }
    }
  }
  if constexpr (is_erp) {
    // Degenerate pole / zero vector returns zero residual and Jacobian.
    float pole[] = {0.f, 0.f, 0.f};
    float zero_t[] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 15};
    pixel::Evaluate<M, false>(zero_t, k, pole, nullptr, 0, 0, r, jac);
    Check(r[0] == 0 && r[1] == 0, "Degenerate ERP has nonzero residual");
    for (int i = 0; i < 42; ++i)
      Check(jac[i] == 0, "Degenerate ERP has nonzero derivative");
    // Wrap horizontal seam: point slightly left of -Z projects near x=2047.
    float seam_p[] = {-0.01f, 0.f, -5.f};
    pixel::Evaluate<M, false>(zero_t, k, seam_p, nullptr, 1.f, 512.f, r, nullptr);
    Check(std::abs(r[0]) < 10.f, "ERP horizontal seam wrap failed");
  } else {
    x[2] = -100;
    pixel::Evaluate<M, true>(t, k, x, e, 720, 0, r, jac, extra);
    Check(r[0] == 0 && r[1] == 0, "Invalid depth has nonzero residual");
    for (float z : jac) Check(z == 0, "Invalid depth has nonzero derivative");
  }
  if constexpr (IsFisheye(M)) {
    constexpr int cols = pixel::kStride<M, false>;
    float identity[] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 15};
    float axis[] = {0, 0, 2};
    pixel::Evaluate<M, false>(
        identity, k, axis, nullptr, k[two ? 2 : 1], k[two ? 3 : 2], r, jac, extra);
    Check(r[0] == 0 && r[1] == 0, "Fisheye optical axis moved");
    Check(jac[18] == k[0] / 2 && jac[cols + 19] == k[two ? 1 : 0] / 2,
          "Wrong fisheye derivative on axis");
    for (float depth : {2.0f, 1e-8f}) {
      float p[] = {1e-4f, -1e-4f, depth};
      k[8] = extra[8] = 0;
      pixel::Evaluate<M, false>(identity, k, p, nullptr, 0, 0, r, jac, extra);
      for (int i = 0; i < 2 * cols; ++i) {
        Check(std::isfinite(jac[i]), "Non-finite fisheye derivative");
        const int col = i % cols;
        if ((col >= 9 && col < 18) || col >= 21)
          Check(jac[i] == 0, "Frozen fisheye calibration changed");
      }
    }
  }
  std::cout << "model=" << int(M)
            << " derivative max error/tolerance=" << max_ratio << "\n";
}

Scene MakeScene(Model model, bool pnp, bool rig) {
  Scene scene;
  Camera cam;
  cam.model = model;
  const bool two = model == Model::Pinhole || model == Model::OpenCV;
  const bool radial = int(model) >= 2;
  cam.params = {800, two ? 850. : 620., 480., two ? 410. : -0.02, 0, 0, 0, 0};
  if (model == Model::Pinhole || model == Model::OpenCV) {
    cam.params[2] = 620;
  }
  if (model == Model::OpenCV) {
    cam.params[4] = -0.02;
    cam.params[6] = 0.001;
    cam.params[7] = -0.0008;
  }
  if (!pnp && radial) {
    cam.refine[0] = true;
    cam.refine[two ? 4 : 3] = true;
    cam.params[0] += 5;
  }
  scene.cameras.push_back(cam);
  const int views = pnp ? 1 : 5;
  for (int i = 0; i < views; ++i) {
    Pose pose;
    pose.matrix[3] = -0.45 * i;
    if (i == 0 && !pnp) {
      pose.refine_rotation = false;
      pose.refine_translation = {false, false, false};
    } else {
      if (i == 1) pose.refine_translation[0] = false;
      pose.matrix[7] = 0.032;
      pose.matrix[11] = 0.045;
    }
    scene.poses.push_back(pose);
  }
  if (rig) {
    Pose extra;
    extra.matrix[3] = -0.041;
    extra.refine_rotation = false;
    extra.refine_translation = {false, false, false};
    scene.poses.push_back(extra);
  }
  for (int i = 0; i < 320; ++i) {
    const double x = 0.2 * (i % 20) - 1.2;
    const double y = 0.2 * (i / 20) - 1.4;
    const double z = 5 + 0.1 * ((i * 17) % 33);
    const bool fixed = pnp || (i % 31 == 0);
    scene.points.push_back({{x, y, fixed ? z : z + 0.19}, fixed});
    for (int c = 0; c < views; ++c) {
      bool ext = rig && (c % 2 == 1);
      double u = (x - 0.45 * c - (ext ? 0.041 : 0.0)) / z;
      double v = y / z;
      const double d = u * u + v * v;
      const double a = radial ? 1 - 0.02 * d : 1.0;
      const double px =
          a * u + 2 * cam.params[6] * u * v + cam.params[7] * (d + 2 * u * u);
      const double py =
          a * v + 2 * cam.params[7] * u * v + cam.params[6] * (d + 2 * v * v);
      scene.observations.push_back({c,
                                    0,
                                    i,
                                    800 * px + 620,
                                    (two ? 850 : 800) * py + (two ? 410 : 480),
                                    ext ? views : -1});
    }
  }
  return scene;
}

SolveResult Run(SolveSession& session, Scene& scene, const SolveOptions& opt) {
  auto result = session.Solve(opt, scene);
  std::cout << result.linear_solver << " " << result.initial_cost << " -> "
            << result.final_cost << ", iters=" << result.iterations
            << ", gpu_ms=" << result.gpu_ms << ", reused=" << result.reused
            << ", H2D=" << result.upload_bytes
            << ", D2H=" << result.download_bytes << ", " << result.message
            << std::endl;
  Check(result.success, "Solver rejected the scene");
  Check(result.final_cost <= 0.001 * result.initial_cost,
        "Poor cost reduction");
  return result;
}

void CheckMixedFisheyeBlocks() {
  Scene scene;
  Pose fixed;
  fixed.refine_rotation = false;
  fixed.refine_translation.fill(false);
  scene.poses = {fixed, fixed};
  Camera prism, pinhole;
  prism.model = Model::RadTanThinPrismFisheye;
  prism.params = {420, 450, 600, 500};
  prism.refine[15] = true;
  pinhole.model = Model::Pinhole;
  pinhole.params = {720, 730, 640, 480};
  pinhole.refine[0] = true;
  scene.cameras = {prism, pinhole};
  for (int i = 0; i < 64; ++i) {
    const double x = (i % 8 - 3.5) / 4.0;
    const double y = (i / 8 - 3.5) / 4.0;
    const double scale = std::atan(std::hypot(x, y)) / std::hypot(x, y);
    scene.points.push_back({{x, y, 1}, true});
    // Identity auxiliary sensor exercises all five slots of this factor.
    scene.observations.push_back(
        {0, 0, i, 600 + 420 * x * scale, 500 + 450 * y * scale, 1});
    scene.observations.push_back({0, 1, i, 640 + 720 * x, 480 + 730 * y});
  }
  SolveSession session;
  for (int pass = 0; pass < 3; ++pass) {
    if (pass < 2) scene.cameras[0].params[15] = pass ? -0.02 : 0.01;
    scene.cameras[0].refine[15] = pass < 2;
    const auto frozen = scene.cameras[0].params;
    scene.cameras[1].params[0] = 725;
    const auto result = Run(session, scene, {});
    Check(result.reused == (pass == 1), "Tail mask cache invalidation failed");
    Check(std::abs(scene.cameras[0].params[15]) < 1e-5,
          "Second intrinsics block not updated");
    Check(std::equal(frozen.begin(), frozen.begin() + (pass < 2 ? 15 : 16),
                     scene.cameras[0].params.begin()), "Fixed intrinsics changed");
    Check(std::abs(scene.cameras[1].params[0] - 720) < 1e-3,
          "Incorrect camera offset after thin prism");
  }
}

void CheckZeroStepWriteback() {
  // A quarter turn with non-binary-exact translation, points, and camera
  // parameters. In float the image coordinates are exact multiples of 1/8.
  Scene scene;
  Pose pose;
  const double c = std::cos(std::acos(-1.0) / 2);
  pose.matrix = {
      c, -1, 0, 0.25 + 1e-12, 1, c, 0, 0.5 - 1e-12, 0, 0, 1, 1 + 1e-12};
  scene.poses.push_back(pose);
  Camera cam;
  cam.model = Model::Pinhole;
  cam.params = {512 + 1e-11, 256 - 1e-11, 320 + 1e-11, 240 - 1e-11};
  cam.refine = {true, true, true, true};
  scene.cameras.push_back(cam);
  for (int i = 0; i < 8; ++i) {
    const double x = 0.125 * (i + 1), y = 0.25 * (i + 1);
    scene.points.push_back({{x + 1e-12, y - 1e-12, 3.0 + 1e-12}, false});
    scene.observations.push_back(
        {0, 0, i, 320 + 128 * (0.25 - y), 240 + 64 * (x + 0.5)});
  }
  SolveSession session;
  for (int repeat = 0; repeat < 2; ++repeat) {
    // Two different double inputs can map to the same cached native values.
    scene.points[0].xyz[0] += 1e-13;
    const Scene original = scene;
    const auto result = session.Solve({}, scene);
    Check(result.success && result.initial_cost == 0 && result.final_cost == 0,
          "Expected an exact native zero step");
    Check(result.reused == (repeat != 0), "Unexpected zero-step cache state");
    Check(scene.poses[0].matrix == original.poses[0].matrix,
          "Zero step rounded an active pose");
    Check(scene.cameras[0].params == original.cameras[0].params,
          "Zero step rounded active intrinsics");
    for (size_t i = 0; i < scene.points.size(); ++i) {
      Check(scene.points[i].xyz == original.points[i].xyz,
            "Zero step rounded an active point");
    }
  }
  std::cout << "Zero-step double preservation (cold and reused): PASS\n";
}

void ExerciseSolver() {
  SolveSession session;
  SolveOptions opt;
  for (int m = 0; m < 5; ++m) {
    auto scene = MakeScene(static_cast<Model>(m), false, m == 3);
    const auto copy = scene;
    opt.loss = static_cast<Loss>(m % 4);
    opt.loss_scale = 3;
    opt.loss_weight = 0.75;
    opt.extra_params_weight = 5;
    auto r = Run(session, scene, opt);
    Check(!r.reused, "Changed model retained stale topology");
    Check(scene.poses[0].matrix == copy.poses[0].matrix, "Fixed pose changed");
    Check(scene.poses[1].matrix[3] == copy.poses[1].matrix[3], "Gauge changed");
    Check(scene.points[0].xyz == copy.points[0].xyz, "Fixed landmark changed");
    Check(scene.cameras[0].params[1] == copy.cameras[0].params[1],
          "Frozen camera parameter changed");
    scene = copy;
    scene.points[1].xyz[0] += 0.1;
    r = Run(session, scene, opt);
    Check(r.reused && r.allocations == 0, "Unchanged topology was not reused");
    scene = copy;
    scene.points[1].fixed = true;
    scene.points[1].xyz[2] -= 0.19;
    Check(!Run(session, scene, opt).reused, "Changed fixed mask was ignored");
  }
  Scene pose = MakeScene(Model::Pinhole, true, false);
  opt = {};
  opt.loss = Loss::Cauchy;
  opt.loss_scale = 2.5;
  Run(session, pose, opt);
  pose = MakeScene(Model::Pinhole, true, false);
  const auto snapshot = pose;
  pose.observations[0].camera = 9;
  Check(!session.Solve(opt, pose).success, "Invalid camera accepted");
  Check(snapshot.poses[0].matrix == pose.poses[0].matrix,
        "Failed solve wrote pose");
  auto scene = MakeScene(Model::SimplePinhole, false, false);
  opt.iterative = true;
  opt.reuse = false;
  opt.loss = Loss::Trivial;
  Run(session, scene, opt);
}

void CheckEquirectangularSolve() {
  constexpr double kPi = 3.14159265358979323846;
  constexpr double W = 2048.0, H = 1024.0;
  Scene scene;
  Camera cam;
  cam.model = Model::Equirectangular;
  cam.params = {W, H, 0, 0, 0, 0, 0, 0};
  scene.cameras.push_back(cam);
  const int views = 5;
  for (int i = 0; i < views; ++i) {
    Pose pose;
    pose.matrix[3] = -0.5 * i;
    if (i == 0) {
      pose.refine_rotation = false;
      pose.refine_translation = {false, false, false};
    } else if (i == 1) {
      pose.refine_translation[0] = false;
    }
    scene.poses.push_back(pose);
  }
  for (int i = 0; i < 200; ++i) {
    const double ang = (2.0 * kPi * i) / 200.0;
    const double elev = 0.4 * std::sin(i * 0.7);
    const double rad = 6.0 + 0.5 * (i % 5);
    const double wx = rad * std::cos(elev) * std::sin(ang);
    const double wy = rad * std::sin(elev);
    const double wz = rad * std::cos(elev) * std::cos(ang);
    const bool fixed = (i % 25 == 0);
    scene.points.push_back({{wx, wy, fixed ? wz : wz + 0.08}, fixed});
    for (int c = 0; c < views; ++c) {
      const double u = wx - 0.5 * c, v = wy, w = wz;
      const double h = std::hypot(u, w);
      const double px = (std::atan2(u, w) / (2.0 * kPi) + 0.5) * W;
      const double py = (0.5 - std::atan2(-v, h) / kPi) * H;
      scene.observations.push_back({c, 0, i, px, py, -1});
    }
  }
  for (int i = 1; i < views; ++i) {
    scene.poses[i].matrix[7] += 0.03;
    scene.poses[i].matrix[11] -= 0.04;
  }
  SolveSession session;
  SolveOptions opt;
  opt.loss = Loss::SoftL1;
  opt.loss_scale = 2.0;
  const auto r = Run(session, scene, opt);
  Check(r.final_cost < 1e-2, "ERP BA did not converge accurately");
  std::cout << "Equirectangular SolveSession: PASS\n";
}
}  // namespace

int main() {
  try {
    CheckDerivatives<Model::SimplePinhole>();
    CheckDerivatives<Model::Pinhole>();
    CheckDerivatives<Model::SimpleRadial>();
    CheckDerivatives<Model::Radial>();
    CheckDerivatives<Model::OpenCV>();
    CheckDerivatives<Model::OpenCVFisheye>();
    CheckDerivatives<Model::SimpleRadialFisheye>();
    CheckDerivatives<Model::RadialFisheye>();
    CheckDerivatives<Model::ThinPrismFisheye>();
    CheckDerivatives<Model::RadTanThinPrismFisheye>();
    CheckDerivatives<Model::SimpleFisheye>();
    CheckDerivatives<Model::Fisheye>();
    CheckDerivatives<Model::Equirectangular>();
    CheckZeroStepWriteback();
    CheckMixedFisheyeBlocks();
    ExerciseSolver();
    CheckEquirectangularSolve();
    std::cout << "PASS\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
