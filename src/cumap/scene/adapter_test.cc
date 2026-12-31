// SPDX-License-Identifier: BSD-3-Clause
#include "cumap/scene/adapter.h"

#include "colmap/estimators/bundle_adjustment_ceres.h"
#include "colmap/scene/synthetic.h"

#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace colmap {
namespace {

void DisableCuMap() {
  cumap::Options runtime;
  runtime.mode = "off";
  cumap::Configure(runtime);
}

class CuMapAdapter : public testing::Test {
 protected:
  void SetUp() override {
    DisableCuMap();
    SyntheticDatasetOptions data;
    data.num_rigs = 1;
    data.num_frames_per_rig = 5;
    data.num_points3D = 64;
    SynthesizeDataset(data, &rec);
    SyntheticNoiseOptions noise;
    noise.point3D_stddev = 0.006;
    noise.rig_from_world_translation_stddev = 0.002;
    SynthesizeNoise(noise, &rec);
    options.backend = BundleAdjustmentBackend::CUNLS;
    options.refine_focal_length = false;
    options.refine_extra_params = false;
    options.print_summary = false;
    for (const auto id : rec.RegImageIds()) config.AddImage(id);
  }
  void TearDown() override { cumap::Configure({}); }
  Reconstruction rec;
  BundleAdjustmentOptions options;
  BundleAdjustmentConfig config;
};

TEST_F(CuMapAdapter, LocalWindowPreservesExternalContributions) {
  const auto excluded = rec.RegImageIds().back();
  config.RemoveImage(excluded);
  const auto fixed = rec.Points3D().begin()->first;
  for (const auto& [id, pt] : rec.Points3D()) {
    if (id != fixed) config.AddVariablePoint(id);
  }
  config.AddConstantPoint(fixed);
  const auto frame = rec.Image(*config.Images().begin()).FrameId();
  config.SetConstantRigFromWorldPose(frame);
  options.stage = BundleAdjustmentOptions::Stage::LOCAL;
  rec.UpdatePoint3DErrors();
  const Reconstruction original(rec);
  auto ceres_options = options;
  ceres_options.backend = BundleAdjustmentBackend::CERES;
  Reconstruction baseline(rec);
  auto cpu = CreateDefaultBundleAdjuster(ceres_options, config, baseline);
  const auto expected = cpu->Solve();
  ASSERT_TRUE(expected->IsSolutionUsable());
  auto ba = CreateDefaultBundleAdjuster(options, config, rec);
  const auto summary = ba->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_EQ(summary->num_reprojection_observations,
            expected->num_reprojection_observations);
  EXPECT_EQ(summary->num_residuals, expected->num_residuals);
  EXPECT_EQ(original.Image(excluded).CamFromWorld().params,
            rec.Image(excluded).CamFromWorld().params);
  EXPECT_EQ(rec.Frame(frame).RigFromWorld().params,
            original.Frame(frame).RigFromWorld().params);
  EXPECT_EQ(rec.Point3D(fixed).xyz, original.Point3D(fixed).xyz);
  EXPECT_EQ(rec.Cameras().begin()->second.params,
            original.Cameras().begin()->second.params);
  ASSERT_TRUE(rec.CuMapSession());
  Reconstruction other(rec);
  EXPECT_FALSE(other.CuMapSession());
  rec.UpdatePoint3DErrors();
  EXPECT_LT(rec.ComputeMeanReprojectionError(),
            original.ComputeMeanReprojectionError());
}

TEST_F(CuMapAdapter, FrozenIntrinsicsIgnoreBounds) {
  const Reconstruction original(rec);
  options.refine_principal_point = false;
  options.camera_bounds.mode = CameraParamBoundsMode::ON;
  auto ba = CreateDefaultBundleAdjuster(options, config, rec);
  ASSERT_TRUE(ba->Solve()->IsSolutionUsable());
  for (const auto& [id, camera] : rec.Cameras())
    EXPECT_EQ(camera.params, original.Camera(id).params);
}

TEST_F(CuMapAdapter, AbortIsTransactional) {
  const Reconstruction original(rec);
  int count = 0;
  options.check_if_stopped = [&count]() { return ++count > 1; };
  auto ba = CreateDefaultBundleAdjuster(options, config, rec);
  EXPECT_FALSE(ba->Solve()->IsSolutionUsable());
  EXPECT_TRUE(cumap::Failed());
  EXPECT_EQ(count, 2);
  for (const auto& [id, pt] : rec.Points3D())
    EXPECT_EQ(pt.xyz, original.Point3D(id).xyz);
  for (const auto& [id, image] : rec.Images())
    EXPECT_EQ(image.CamFromWorld().params,
              original.Image(id).CamFromWorld().params);
}

TEST_F(CuMapAdapter, InvalidDeviceDoesNotFallBack) {
  cumap::Options runtime;
  runtime.mode = "strict";
  runtime.device = 9999;
  cumap::Configure(runtime);
  options.backend = BundleAdjustmentBackend::CERES;
  const auto point = *rec.Points3D().begin();
  auto ba = CreateDefaultBundleAdjuster(options, config, rec);
  EXPECT_FALSE(ba->Solve()->IsSolutionUsable());
  EXPECT_EQ(rec.Point3D(point.first).xyz, point.second.xyz);
  EXPECT_NE(cumap::Finish(0), 0);
}

TEST(CuMapRuntime, InvalidOrUncoveredStages) {
  cumap::Options opts;
  opts.mode = "strict";
  opts.stages = "not_a_stage";
  EXPECT_THROW(cumap::Configure(opts), std::invalid_argument);
  opts.stages = "ba_global";
  cumap::Configure(opts);
  EXPECT_NE(cumap::Finish(0), 0);
  cumap::Configure({});
}

class CuMapFisheye : public testing::TestWithParam<CameraModelId> {
 protected:
  void SetUp() override {
    DisableCuMap();
    camera = Camera::CreateFromModelId(1, GetParam(), 460, 1600, 1600);
    if (camera.FocalLengthIdxs().size() == 2) camera.params[1] = 475;
    for (const auto i : camera.ExtraParamsIdxs()) {
      camera.params[i] = (i % 2 == 0 ? 0.003 : -0.002) / (i - 2);
    }

    // Include the optical axis and a wide range of polar angles. Separate
    // radii help distinguish high-order distortion from focal-length changes.
    points.emplace_back(0.0, 0.0, 4.0);
    for (int i = 0; i < 120; ++i) {
      const double angle = i * 2.399963229728653;
      const double depth = 3.0 + (i % 7) * 0.3;
      const double radius = depth * std::tan(0.01 * (i + 1));
      points.emplace_back(
          radius * std::cos(angle), radius * std::sin(angle), depth);
    }
  }

  void TearDown() override { cumap::Configure({}); }

  Camera camera;
  std::vector<Eigen::Vector3d> points;
};

TEST_P(CuMapFisheye, SharedIntrinsicsMatchCeres) {
  Reconstruction rec;
  rec.AddCameraWithTrivialRig(camera);
  BundleAdjustmentConfig config;
  constexpr image_t kViews = 4;
  for (image_t id = 1; id <= kViews; ++id) {
    const Rigid3d pose(Eigen::Quaterniond::Identity(),
                       Eigen::Vector3d(-0.33 * (id - 1), 0, 0));
    std::vector<Eigen::Vector2d> observations;
    for (const auto& xyz : points) {
      // Generate observations with COLMAP's double-precision model, never
      // with the cuNLS factor under test.
      const auto xy = camera.ImgFromCam(pose * xyz);
      ASSERT_TRUE(xy.has_value());
      observations.push_back(*xy);
    }
    Image image;
    image.SetImageId(id);
    image.SetCameraId(camera.camera_id);
    image.SetName(std::to_string(id) + ".png");
    image.SetPoints2D(observations);
    rec.AddImageWithTrivialFrame(std::move(image), pose);
    config.AddImage(id);
    if (id <= 2) {
      config.SetConstantRigFromWorldPose(id);
    } else {
      rec.Frame(id).RigFromWorld().translation() +=
          Eigen::Vector3d(0.01, -0.02, 0.015);
    }
  }
  for (point2D_t i = 0; i < points.size(); ++i) {
    Track track;
    for (image_t id = 1; id <= kViews; ++id) track.AddElement(id, i);
    const bool fixed = i % 3 != 1;
    Eigen::Vector3d xyz = points[i];
    if (!fixed) xyz += Eigen::Vector3d(-0.012, 0.009, 0.025);
    const auto point_id = rec.AddPoint3D(xyz, std::move(track));
    if (fixed) config.AddConstantPoint(point_id);
  }
  auto& params = rec.Camera(camera.camera_id).params;
  params[0] += 4.0;
  // For both thin-prism models the last parameter lives beyond slot eight.
  if (!camera.ExtraParamsIdxs().empty()) params.back() += 0.004;
  rec.UpdatePoint3DErrors();
  const double before = rec.ComputeMeanReprojectionError();
  ASSERT_GT(before, 0.5);

  BundleAdjustmentOptions options;
  options.print_summary = false;
  options.refine_focal_length = true;
  options.refine_principal_point = false;
  options.refine_extra_params = true;
  options.camera_prior.extra_params_weight = 0.5;
  options.backend = BundleAdjustmentBackend::CERES;
  Reconstruction baseline(rec);
  const auto cpu = CreateDefaultBundleAdjuster(options, config, baseline);
  const auto expected = cpu->Solve();
  ASSERT_TRUE(expected->IsSolutionUsable());
  ASSERT_FALSE(baseline.CuMapSession());
  baseline.UpdatePoint3DErrors();

  cumap::Options runtime;
  runtime.mode = "strict";
  runtime.stages = "ba_global";
  cumap::Configure(runtime);
  options.backend = BundleAdjustmentBackend::CUNLS;
  const auto gpu = CreateDefaultBundleAdjuster(options, config, rec);
  const auto actual = gpu->Solve();
  ASSERT_TRUE(actual->IsSolutionUsable());
  ASSERT_EQ(cumap::Finish(0), 0);
  ASSERT_TRUE(rec.CuMapSession());
  EXPECT_EQ(actual->num_reprojection_observations, kViews * points.size());
  EXPECT_EQ(actual->num_residuals, expected->num_residuals);
  rec.UpdatePoint3DErrors();
  EXPECT_LT(rec.ComputeMeanReprojectionError(), before * 0.02);
  EXPECT_NEAR(rec.ComputeMeanReprojectionError(),
              baseline.ComputeMeanReprojectionError(),
              0.02);
  for (const auto i : camera.PrincipalPointIdxs()) {
    EXPECT_EQ(params[i], camera.params[i]);
  }
  if (params.size() > 8) {
    EXPECT_NEAR(params.back(), camera.params.back(), 0.0002);
  }
}

TEST_P(CuMapFisheye, PoseRefinementPreservesCalibrationAndInlierMask) {
  const auto original = camera.params;
  std::vector<char> inliers(points.size(), 1);
  std::vector<Eigen::Vector2d> observations;
  for (const auto& point : points) {
    const auto xy = camera.ImgFromCam(point);
    ASSERT_TRUE(xy.has_value());
    observations.push_back(*xy);
  }
  for (size_t i = 1; i < observations.size(); i += 4) {
    observations[i] += Eigen::Vector2d(8.0, -6.0);
    inliers[i] = 0;
  }
  Rigid3d pose(Eigen::Quaterniond(Eigen::AngleAxisd(
                   0.01, Eigen::Vector3d::UnitY())),
               Eigen::Vector3d(0.01, -0.02, 0.015));
  cumap::Options runtime;
  runtime.mode = "strict";
  runtime.stages = "pose";
  cumap::Configure(runtime);
  AbsolutePoseRefinementOptions options;
  options.loss_function_scale = 5.0;
  ASSERT_TRUE(RefineAbsolutePose(
      options, inliers, observations, points, &pose, &camera));
  ASSERT_EQ(cumap::Finish(0), 0);
  EXPECT_EQ(camera.params, original);
  EXPECT_LT(pose.translation().norm(), 0.0005);
  EXPECT_LT(pose.rotation().angularDistance(Eigen::Quaterniond::Identity()),
            0.0001);
}

INSTANTIATE_TEST_SUITE_P(
    CameraModels,
    CuMapFisheye,
    testing::Values(CameraModelId::kOpenCVFisheye,
                    CameraModelId::kSimpleRadialFisheye,
                    CameraModelId::kRadialFisheye,
                    CameraModelId::kThinPrismFisheye,
                    CameraModelId::kRadTanThinPrismFisheye,
                    CameraModelId::kSimpleFisheye,
                    CameraModelId::kFisheye),
    [](const testing::TestParamInfo<CameraModelId>& info) {
      return CameraModelIdToName(info.param);
    });

TEST(CuMapEquirectangular, BundleAdjustmentAcrossSeam) {
  cumap::Configure({});
  Reconstruction rec;
  constexpr size_t W = 2048, H = 1024;
  Camera cam = Camera::CreateFromModelId(1, CameraModelId::kEquirectangular, 0, W, H);
  Rig rig;
  rig.SetRigId(1);
  rig.AddRefSensor(cam.SensorId());
  rec.AddCamera(cam);
  rec.AddRig(rig);

  constexpr int kViews = 6;
  std::vector<Rigid3d> gt_poses;
  for (int i = 0; i < kViews; ++i) {
    Rigid3d pose(Eigen::Quaterniond::Identity(), Eigen::Vector3d(-0.4 * i, 0, 0));
    gt_poses.push_back(pose);
    Frame frame;
    frame.SetFrameId(i + 1);
    frame.SetRigId(1);
    frame.SetRigFromWorld(pose);
    Image img;
    img.SetImageId(i + 1);
    img.SetCameraId(1);
    img.SetName("erp_" + std::to_string(i) + ".png");
    img.SetFrameId(i + 1);
    frame.AddDataId(img.DataId());
    rec.AddFrame(frame);
    rec.AddImage(img);
    rec.RegisterFrame(i + 1);
  }

  constexpr double kPi = 3.14159265358979323846;
  std::vector<std::vector<Point2D>> per_img_pts(kViews);
  std::vector<std::pair<Eigen::Vector3d, Track>> pending_points;
  for (int p = 0; p < 120; ++p) {
    // Cluster points around theta = +/- pi seam as well as full sphere.
    const double ang = (p < 30) ? (kPi - 0.02 + 0.0015 * p)
                                : (2.0 * kPi * (p - 30)) / 90.0;
    const double elev = 0.35 * std::sin(p * 0.9);
    const double rad = 5.0 + 0.4 * (p % 4);
    const Eigen::Vector3d xyz(rad * std::cos(elev) * std::sin(ang),
                              rad * std::sin(elev),
                              rad * std::cos(elev) * std::cos(ang));
    Track track;
    for (int i = 0; i < kViews; ++i) {
      const Eigen::Vector3d pc = gt_poses[i] * xyz;
      const auto xy = cam.ImgFromCam(pc);
      ASSERT_TRUE(xy.has_value());
      Point2D p2d;
      p2d.xy = *xy;
      const point2D_t idx = static_cast<point2D_t>(per_img_pts[i].size());
      per_img_pts[i].push_back(p2d);
      track.AddElement(i + 1, idx);
    }
    const Eigen::Vector3d perturbed = xyz + Eigen::Vector3d(0.03, -0.02, 0.04);
    pending_points.emplace_back(perturbed, std::move(track));
  }
  for (int i = 0; i < kViews; ++i) {
    rec.Image(i + 1).SetPoints2D(per_img_pts[i]);
  }
  for (auto& [xyz, track] : pending_points) {
    rec.AddPoint3D(xyz, std::move(track));
  }
  for (int i = 2; i < kViews; ++i) {
    rec.Frame(i + 1).RigFromWorld().translation() +=
        Eigen::Vector3d(0.015, -0.02, 0.025);
  }

  BundleAdjustmentOptions opts;
  opts.backend = BundleAdjustmentBackend::CUNLS;
  opts.print_summary = false;
  BundleAdjustmentConfig cfg;
  for (const auto id : rec.RegImageIds()) cfg.AddImage(id);
  cfg.SetConstantRigFromWorldPose(1);
  cfg.SetConstantRigFromWorldPose(2);

  rec.UpdatePoint3DErrors();
  const double err_before = rec.ComputeMeanReprojectionError();
  auto ba = CreateDefaultBundleAdjuster(opts, cfg, rec);
  const auto summary = ba->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  rec.UpdatePoint3DErrors();
  EXPECT_LT(rec.ComputeMeanReprojectionError(), 0.05);
  EXPECT_LT(rec.ComputeMeanReprojectionError(), err_before * 0.05);
}

TEST(CuMapEquirectangular, GpuPnpRansacRecoversPoseWithOutliers) {
  constexpr size_t W = 2048, H = 1024;
  Camera cam = Camera::CreateFromModelId(1, CameraModelId::kEquirectangular, 0, W, H);
  const Eigen::AngleAxisd aa(0.08, Eigen::Vector3d(0.2, 1.0, -0.3).normalized());
  const Rigid3d gt_pose(Eigen::Quaterniond(aa), Eigen::Vector3d(0.35, -0.18, 0.27));
  const Rigid3d init_pose;

  constexpr int kNumInliers = 60;
  constexpr int kNumOutliers = 15;
  constexpr double kPi = 3.14159265358979323846;
  std::vector<Eigen::Vector2d> pts2d;
  std::vector<Eigen::Vector3d> pts3d;
  for (int i = 0; i < kNumInliers; ++i) {
    const double ang = (2.0 * kPi * i) / kNumInliers;
    const double elev = 0.45 * std::sin(i * 1.1);
    const double rad = 4.5 + 0.6 * (i % 5);
    const Eigen::Vector3d xyz(rad * std::cos(elev) * std::sin(ang),
                              rad * std::sin(elev),
                              rad * std::cos(elev) * std::cos(ang));
    const auto xy = cam.ImgFromCam(gt_pose * xyz);
    ASSERT_TRUE(xy.has_value());
    pts3d.push_back(xyz);
    pts2d.push_back(*xy);
  }
  for (int i = 0; i < kNumOutliers; ++i) {
    pts3d.emplace_back(2.0 + i * 0.3, -1.5 + i * 0.2, 5.0);
    pts2d.emplace_back(100.0 + i * 110.0, 200.0 + i * 30.0);
  }

  Rigid3d est_pose;
  size_t num_inliers = 0;
  float inlier_ratio = 0.0f;
  std::vector<char> mask;
  ASSERT_TRUE(EstimateCuMapErpAbsolutePose(pts2d,
                                           pts3d,
                                           cam,
                                           init_pose,
                                           4.0,
                                           0.9999,
                                           &est_pose,
                                           &num_inliers,
                                           &inlier_ratio,
                                           &mask));
  EXPECT_GE(num_inliers, static_cast<size_t>(kNumInliers - 2));
  EXPECT_GT(inlier_ratio, 0.7f);
  EXPECT_NEAR((est_pose.translation() - gt_pose.translation()).norm(), 0.0, 0.05);
  const Eigen::AngleAxisd err_rot(
      est_pose.rotation().inverse() * gt_pose.rotation());
  EXPECT_NEAR(std::abs(err_rot.angle()), 0.0, 0.02);
}
}  // namespace
}  // namespace colmap
