// SPDX-License-Identifier: BSD-3-Clause
#include "cumap/scene/adapter.h"

#include "colmap/estimators/bundle_adjustment_ceres.h"
#include "colmap/scene/synthetic.h"

#include <gtest/gtest.h>

namespace colmap {
namespace {
class CuMapAdapter : public testing::Test {
 protected:
  void SetUp() override {
    cumap::Configure({});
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
