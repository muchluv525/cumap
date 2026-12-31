// SPDX-License-Identifier: BSD-3-Clause
#include "cumap/scene/adapter.h"

#include "colmap/estimators/bundle_adjustment_ceres.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include "cumap/pose/erp_pnp.h"
#include "cumap/runtime/solver_libraries.h"
#include "cumap/solver/solve_session.h"

namespace colmap {
namespace {
#ifdef CUNLS_ENABLED
using Clock = std::chrono::steady_clock;
using Matrix34 = Eigen::Matrix<double, 3, 4, Eigen::RowMajor>;

double Elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

cumap::Pose PackPose(const Rigid3d& t, bool variable, bool fixed_rotation) {
  cumap::Pose out;
  if (!t.params.allFinite() || std::abs(t.rotation().norm() - 1) > 1e-6)
    throw std::runtime_error("Invalid pose");
  Eigen::Map<Matrix34>(out.matrix.data()) = t.ToMatrix();
  out.refine_rotation = variable && !fixed_rotation;
  out.refine_translation.fill(variable);
  return out;
}

cumap::Camera PackCamera(const Camera& camera,
                         bool focal,
                         bool principal,
                         bool extra) {
  cumap::Camera out;
  const bool is_erp = camera.model_id == CameraModelId::kEquirectangular;
  if (!camera.VerifyParams() ||
      (!is_erp && (static_cast<int>(camera.model_id) < 0 ||
                   static_cast<int>(camera.model_id) > 4)) ||
      camera.params.size() > out.params.size())
    throw std::runtime_error("Unsupported or invalid camera " +
                             camera.ModelName());
  out.model = is_erp ? cumap::Model::Equirectangular
                     : static_cast<cumap::Model>(camera.model_id);
  std::copy(camera.params.begin(), camera.params.end(), out.params.begin());
  if (!is_erp) {
    for (auto i : camera.FocalLengthIdxs()) out.refine[i] = focal;
    for (auto i : camera.PrincipalPointIdxs()) out.refine[i] = principal;
    for (auto i : camera.ExtraParamsIdxs()) out.refine[i] = extra;
  }
  return out;
}

// The scene holds a transaction. No pointer in the reconstruction is written
// during packing, optimization or independent double precision validation.
struct Transaction {
  cumap::Scene scene;
  std::vector<Rigid3d*> pose_targets;
  std::vector<Camera*> camera_targets;
  std::vector<Eigen::Vector3d*> point_targets;
  std::vector<std::pair<image_t, point2D_t>> sources;
  std::vector<Rigid3d> poses;
  std::vector<Camera> cameras;
  int active = 0;
  int priors = 0;

  double Evaluate(const cumap::SolveOptions& opts) {
    poses.clear();
    cameras.clear();
    priors = active = 0;
    std::vector<bool> variable_poses, variable_cameras;
    for (size_t i = 0; i < scene.poses.size(); ++i) {
      const auto& src = scene.poses[i];
      Rigid3d pose =
          Rigid3d::FromMatrix(Eigen::Map<const Matrix34>(src.matrix.data()));
      if (pose_targets[i]) {
        // Preserve quaternion sign and exact doubles across a zero update.
        if (!src.refine_rotation ||
            Eigen::Map<const Matrix34>(src.matrix.data()).leftCols<3>() ==
                pose_targets[i]->ToMatrix().leftCols<3>()) {
          pose.rotation() = pose_targets[i]->rotation();
        }
        for (int j = 0; j < 3; ++j)
          if (!src.refine_translation[j])
            pose.translation()[j] = pose_targets[i]->translation()[j];
      }
      if (!pose.params.allFinite())
        throw std::runtime_error("Invalid optimized transform");
      poses.push_back(pose);
      variable_poses.push_back(
          src.refine_rotation || src.refine_translation[0] ||
          src.refine_translation[1] || src.refine_translation[2]);
    }
    double cost = 0;
    for (size_t i = 0; i < scene.cameras.size(); ++i) {
      Camera c = *camera_targets[i];
      const auto& src = scene.cameras[i];
      bool variable = false;
      for (size_t j = 0; j < c.params.size(); ++j) {
        if (src.refine[j]) {
          c.params[j] = src.params[j];
          variable = true;
        }
        if (!std::isfinite(c.params[j]))
          throw std::runtime_error("Nonfinite intrinsic");
      }
      for (auto j : c.FocalLengthIdxs())
        if (c.params[j] <= 0) throw std::runtime_error("Invalid focal length");
      for (auto j : c.ExtraParamsIdxs()) {
        if (src.refine[j] && opts.extra_params_weight > 0) {
          const double e = opts.extra_params_weight * c.params[j];
          cost += e * e;
          ++priors;
        }
      }
      cameras.push_back(std::move(c));
      variable_cameras.push_back(variable);
    }
    const auto loss =
        CreateCeresLossFunction(static_cast<CeresLossFunctionType>(opts.loss),
                                opts.loss_scale,
                                opts.loss_weight);
    for (const auto& obs : scene.observations) {
      Eigen::Vector3d p =
          poses[obs.pose] *
          Eigen::Map<const Eigen::Vector3d>(scene.points[obs.point].xyz.data())
              .eval();
      if (obs.extrinsic >= 0) p = poses[obs.extrinsic] * p;
      if (!p.allFinite())
        throw std::runtime_error("Invalid camera-space point");
      if (variable_poses[obs.pose] || variable_cameras[obs.camera] ||
          !scene.points[obs.point].fixed ||
          (obs.extrinsic >= 0 && variable_poses[obs.extrinsic]))
        ++active;
      const auto xy = cameras[obs.camera].ImgFromCam(p);
      if (!xy) continue;  // COLMAP ComputeImgReprojError returns zero here.
      Eigen::Vector2d diff = *xy - Eigen::Vector2d(obs.x, obs.y);
      if (cameras[obs.camera].model_id == CameraModelId::kEquirectangular) {
        const double w = cameras[obs.camera].params[0];
        diff.x() -= w * std::floor(diff.x() / w + 0.5);
      }
      double rho[3];
      loss->Evaluate(diff.squaredNorm(), rho);
      cost += rho[0];
    }
    if (!std::isfinite(cost))
      throw std::runtime_error("Nonfinite CPU pixel objective");
    return 0.5 * cost;
  }

  void Commit() {
    for (size_t i = 0; i < poses.size(); ++i) {
      if (!pose_targets[i]) continue;
      if (scene.poses[i].refine_rotation)
        pose_targets[i]->rotation() = poses[i].rotation();
      for (int j = 0; j < 3; ++j)
        if (scene.poses[i].refine_translation[j])
          pose_targets[i]->translation()[j] = poses[i].translation()[j];
    }
    for (size_t i = 0; i < cameras.size(); ++i)
      for (size_t j = 0; j < cameras[i].params.size(); ++j)
        if (scene.cameras[i].refine[j])
          camera_targets[i]->params[j] = cameras[i].params[j];
    for (size_t i = 0; i < point_targets.size(); ++i)
      if (!scene.points[i].fixed)
        *point_targets[i] =
            Eigen::Map<const Eigen::Vector3d>(scene.points[i].xyz.data());
  }

  cumap::SolveResult Run(cumap::SolveSession& session,
                         cumap::SolveOptions opts,
                         cumap::Scope& trace,
                         const std::function<bool()>& stopped,
                         Clock::time_point start) {
    if (scene.observations.empty())
      throw std::runtime_error("No usable observations");
    if (stopped && stopped())
      throw std::runtime_error("Cancelled before solve");
    opts.device = cumap::Device();
    opts.reuse = cumap::Settings().cache;
    opts.iterative = cumap::Settings().iterative;
    const double before = Evaluate(opts);
    auto& m = trace.metrics;
    m.blocks = scene.poses.size() + scene.cameras.size() + scene.points.size();
    m.residuals = 2 * active + priors;
    m.cameras = scene.cameras.size();
    m.points = scene.points.size();
    m.pack_ms = Elapsed(start);
    if (!active)
      throw std::runtime_error("No variable block in requested solve");
    cumap::EnsureSolverLibraries();
    const auto r = session.Solve(opts, scene);
    trace.Gpu(r.gpu_ms, r.upload_bytes, r.download_bytes);
    m.setup_ms = r.setup_ms;
    m.solve_ms = r.solve_ms;
    m.sync_ms = r.sync_ms;
    m.allocations = r.allocations;
    m.reused = r.reused;
    m.solver = r.linear_solver;
    m.iterations = r.iterations;
    if (!r.success) throw std::runtime_error(r.message);
    trace.Backend("CUNLS");
    const auto write = Clock::now();
    const double after = Evaluate(opts);
    if (after > before &&
        (!r.converged || after - before > std::max(1e-9, before * 1e-5)))
      throw std::runtime_error(
          "Double precision pixel cost increased: " + std::to_string(before) +
          " -> " + std::to_string(after));
    if (stopped && stopped())
      throw std::runtime_error("Cancelled before writeback");
    if (after <= before) {
      Commit();
    } else {
      LOG(INFO) << "cuNLS converged at native precision. Retaining original "
                   "state because pixel cost increased by "
                << (after - before);
    }
    m.write_ms = Elapsed(write);
    trace.Count(1);
    VLOG(1) << "cuNLS " << r.linear_solver << " cost " << before << " -> "
            << after << " " << r.message;
    return r;
  }
};

template <class Set>
auto Sorted(const Set& values) {
  std::vector<typename Set::value_type> ids(values.begin(), values.end());
  std::sort(ids.begin(), ids.end());
  return ids;
}

struct PackScratch {
  FlatHashMap<point3D_t, int> points;
  FlatHashMap<camera_t, int> cameras;
  FlatHashMap<frame_t, int> frames;
  FlatHashMap<sensor_t, int> sensors;
  FlatHashMap<image_t, int> external;
  FlatHashSet<sensor_t> observed;
  std::vector<size_t> counts;
  std::vector<point3D_t> point_ids;

  void Clear() {
    points.clear();
    cameras.clear();
    frames.clear();
    sensors.clear();
    external.clear();
    observed.clear();
    counts.clear();
    point_ids.clear();
  }
};

Transaction Pack(Reconstruction& rec,
                 const BundleAdjustmentConfig& config,
                 const BundleAdjustmentOptions& opts) {
  if (opts.pose_prior.use_position)
    throw std::runtime_error("Active position priors require Ceres");
  Transaction tx;
  auto& s = tx.scene;
  thread_local PackScratch scratch;
  scratch.Clear();
  auto& points = scratch.points;
  auto& cameras = scratch.cameras;
  auto& frames = scratch.frames;
  auto& sensors = scratch.sensors;
  auto& external = scratch.external;
  auto& observed = scratch.observed;
  auto& counts = scratch.counts;
  auto& point_ids = scratch.point_ids;
  // Each external image has a frozen composite pose, even if another sensor
  // in its frame is part of the variable window. Camera sharing is preserved.
  const auto add = [&](Image& img, point2D_t idx, bool outside) {
    const Point2D& p = img.Point2D(idx);
    if (!p.HasPoint3D() || config.IsIgnoredPoint(p.point3D_id)) return;
    Point3D& pt = rec.Point3D(p.point3D_id);
    if (pt.track.Length() < 2) throw std::runtime_error("Invalid track length");
    if (static_cast<int>(pt.track.Length()) < opts.min_track_length) return;
    if (!img.HasPose() || !p.xy.allFinite() || !pt.xyz.allFinite())
      throw std::runtime_error("Invalid observation");
    const auto [pi, new_point] =
        points.try_emplace(p.point3D_id, static_cast<int>(s.points.size()));
    if (new_point) {
      point_ids.push_back(p.point3D_id);
      counts.push_back(0);
      tx.point_targets.push_back(&pt.xyz);
      s.points.push_back({{pt.xyz.x(), pt.xyz.y(), pt.xyz.z()}, false});
    }
    ++counts[pi->second];
    auto& cam = rec.Camera(img.CameraId());
    const auto [ci, new_camera] =
        cameras.try_emplace(img.CameraId(), static_cast<int>(s.cameras.size()));
    if (new_camera) {
      const bool v =
          !outside && !config.HasConstantCamIntrinsics(img.CameraId());
      if (v && (opts.refine_focal_length || opts.refine_principal_point ||
                opts.refine_extra_params) &&
          ShouldBoundCameraParams(opts.camera_bounds.mode, cam.model_id))
        throw std::runtime_error("Camera bounds require Ceres");
      s.cameras.push_back(PackCamera(cam,
                                     v && opts.refine_focal_length,
                                     v && opts.refine_principal_point,
                                     v && opts.refine_extra_params));
      tx.camera_targets.push_back(&cam);
    }
    int pose = -1, ext = -1;
    if (outside) {
      const auto [it, fresh] =
          external.try_emplace(img.ImageId(), static_cast<int>(s.poses.size()));
      if (fresh) {
        s.poses.push_back(PackPose(img.CamFromWorld(), false, true));
        tx.pose_targets.push_back(nullptr);
      }
      pose = it->second;
    } else {
      auto& frame = rec.Frame(img.FrameId());
      auto& t = frame.RigFromWorld();
      const auto [fi, fresh] =
          frames.try_emplace(img.FrameId(), static_cast<int>(s.poses.size()));
      if (fresh) {
        s.poses.push_back(
            PackPose(t,
                     opts.refine_rig_from_world &&
                         !config.HasConstantRigFromWorldPose(img.FrameId()),
                     opts.constant_rig_from_world_rotation));
        tx.pose_targets.push_back(&t);
      }
      pose = fi->second;
      observed.insert(cam.SensorId());
      if (!img.IsRefInFrame()) {
        const auto [ei, first] = sensors.try_emplace(
            cam.SensorId(), static_cast<int>(s.poses.size()));
        if (first) {
          auto& te = frame.RigPtr()->SensorFromRig(cam.SensorId());
          s.poses.push_back(
              PackPose(te,
                       opts.refine_sensor_from_rig &&
                           !config.HasConstantSensorFromRigPose(cam.SensorId()),
                       false));
          tx.pose_targets.push_back(&te);
        }
        ext = ei->second;
      }
    }
    tx.sources.emplace_back(img.ImageId(), idx);
    s.observations.push_back(
        {pose, ci->second, pi->second, p.xy.x(), p.xy.y(), ext});
  };
  for (auto id : Sorted(config.Images())) {
    auto& img = rec.Image(id);
    for (point2D_t i = 0; i < img.NumPoints2D(); ++i) add(img, i, false);
  }
  auto include_point = [&](point3D_t id) {
    auto& pt = rec.Point3D(id);
    if (static_cast<int>(pt.track.Length()) < opts.min_track_length) return;
    if (config.IsIgnoredPoint(id))
      throw std::runtime_error("Ignored point also requested");
    for (const auto& el : pt.track.Elements()) {
      auto& img = rec.Image(el.image_id);
      if (el.point2D_idx >= img.NumPoints2D() ||
          img.Point2D(el.point2D_idx).point3D_id != id)
        throw std::runtime_error("Broken external track");
      if (!config.HasImage(el.image_id)) add(img, el.point2D_idx, true);
    }
  };
  for (auto id : Sorted(config.VariablePoints())) include_point(id);
  for (auto id : Sorted(config.ConstantPoints())) include_point(id);
  for (size_t i = 0; i < point_ids.size(); ++i) {
    const auto id = point_ids[i];
    const auto& track = rec.Point3D(id).track;
    if (counts[i] > track.Length() ||
        (config.HasPoint(id) && counts[i] != track.Length()))
      throw std::runtime_error("Inconsistent track cardinality");
    if (counts[i] == track.Length()) {
      FlatHashSet<uint64_t> seen;
      for (const auto& el : track.Elements()) {
        const auto& img = rec.Image(el.image_id);
        const auto key = (uint64_t(el.image_id) << 32) | el.point2D_idx;
        if (!seen.insert(key).second || el.point2D_idx >= img.NumPoints2D() ||
            img.Point2D(el.point2D_idx).point3D_id != id ||
            (!config.HasImage(el.image_id) && !config.HasPoint(id)))
          throw std::runtime_error("Duplicate or inconsistent observation");
      }
    }
    s.points[i].fixed = !opts.refine_points3D || config.HasConstantPoint(id) ||
                        counts[i] < track.Length();
  }
  for (const auto& [frame_id, index] : frames) {
    const auto& rig = *rec.Frame(frame_id).RigPtr();
    if (observed.count(rig.RefSensorId())) continue;
    for (const auto& [sensor, unused] : rig.NonRefSensors()) {
      auto it = sensors.find(sensor);
      if (it != sensors.end()) {
        auto& pose = s.poses[it->second];
        pose.refine_rotation = false;
        pose.refine_translation.fill(false);
      }
    }
  }
  return tx;
}
#endif

class CuMapAdjuster final : public BundleAdjuster {
 public:
  CuMapAdjuster(const BundleAdjustmentOptions& options,
                const BundleAdjustmentConfig& config,
                Reconstruction& rec)
      : BundleAdjuster(options, config), rec_(rec) {}
  std::shared_ptr<BundleAdjustmentSummary> Solve() override {
    auto summary = std::make_shared<BundleAdjustmentSummary>();
    cumap::Scope trace(options_.StageName(), "NONE");
    if (cumap::Failed()) {
      trace.Skip();
      return summary;
    }
#ifdef CUNLS_ENABLED
    try {
      const auto start = Clock::now();
      if (options_.ceres->loss_function_type ==
          CeresLossFunctionType::GEMAN_MCCLURE)
        throw std::runtime_error("Unsupported robust loss");
      auto tx = Pack(rec_, config_, options_);
      cumap::SolveOptions o;
      o.max_iterations = options_.ceres->solver_options.max_num_iterations;
      o.loss = static_cast<cumap::Loss>(options_.ceres->loss_function_type);
      o.loss_scale = options_.ceres->loss_function_scale;
      o.loss_weight = options_.ceres->loss_function_weight;
      o.extra_params_weight = options_.camera_prior.extra_params_weight;
      auto& session = rec_.CuMapSession();
      if (!session) session = std::make_shared<cumap::SolveSession>();
      auto result =
          tx.Run(*session, o, trace, options_.check_if_stopped, start);
      summary->num_reprojection_observations = tx.active;
      summary->num_residuals = 2 * tx.active + tx.priors;
      summary->termination_type =
          result.converged ? BundleAdjustmentTerminationType::CONVERGENCE
                           : BundleAdjustmentTerminationType::NO_CONVERGENCE;
      if (options_.print_summary)
        LOG(INFO) << "cuNLS " << result.linear_solver << " "
                  << summary->BriefReport()
                  << ", iterations=" << result.iterations
                  << ", GPU ms=" << result.gpu_ms;
    } catch (const std::exception& e) {
      trace.Fail(e.what());
    }
#else
    trace.Fail("This build has CUNLS_ENABLED=OFF");
#endif
    return summary;
  }

 private:
  Reconstruction& rec_;
};
}  // namespace

std::unique_ptr<BundleAdjuster> CreateCuMapBundleAdjuster(
    const BundleAdjustmentOptions& o,
    const BundleAdjustmentConfig& c,
    Reconstruction& r) {
  return std::make_unique<CuMapAdjuster>(o, c, r);
}

bool RefineCuMapPose(const AbsolutePoseRefinementOptions& options,
                     const std::vector<char>& mask,
                     const std::vector<Eigen::Vector2d>& x,
                     const std::vector<Eigen::Vector3d>& X,
                     Rigid3d* pose,
                     Camera* cam,
                     cumap::Scope& trace) {
#ifdef CUNLS_ENABLED
  try {
    const auto start = Clock::now();
    Transaction tx;
    auto& s = tx.scene;
    s.cameras.push_back(PackCamera(
        *cam, options.refine_focal_length, false, options.refine_extra_params));
    tx.camera_targets.push_back(cam);
    s.poses.push_back(PackPose(*pose, true, false));
    tx.pose_targets.push_back(pose);
    for (size_t i = 0; i < x.size(); ++i)
      if (mask[i]) {
        s.observations.push_back(
            {0, 0, static_cast<int>(s.points.size()), x[i].x(), x[i].y()});
        s.points.push_back({{X[i].x(), X[i].y(), X[i].z()}, true});
      }
    cumap::SolveOptions o;
    o.max_iterations = options.max_num_iterations;
    o.loss = cumap::Loss::Cauchy;
    o.loss_scale = options.loss_function_scale;
    cumap::SolveSession session;
    tx.Run(session, o, trace, {}, start);
    return true;
  } catch (const std::exception& e) {
    trace.Fail(e.what());
  }
#else
  trace.Fail("This build has CUNLS_ENABLED=OFF");
#endif
  return false;
}

bool EstimateCuMapErpAbsolutePose(const std::vector<Eigen::Vector2d>& points2D,
                                  const std::vector<Eigen::Vector3d>& points3D,
                                  const Camera& camera,
                                  const Rigid3d& init_cam_from_world,
                                  double max_error_px,
                                  double confidence,
                                  Rigid3d* cam_from_world,
                                  size_t* num_inliers,
                                  float* inlier_ratio,
                                  std::vector<char>* inlier_mask) {
#ifdef CUNLS_ENABLED
  if (!cam_from_world || !num_inliers || !inlier_mask ||
      camera.model_id != CameraModelId::kEquirectangular ||
      points2D.size() < 16 || points2D.size() != points3D.size()) {
    return false;
  }
  try {
    cumap::EnsureSolverLibraries();
    cumap::pose::ErpPnpInput input;
    input.width = static_cast<float>(camera.width);
    input.height = static_cast<float>(camera.height);
    input.inlier_threshold = static_cast<float>(max_error_px);
    input.confidence = static_cast<float>(confidence);
    input.device = cumap::Device();
    Eigen::Matrix4f world_from_cam_f = Eigen::Matrix4f::Identity();
    world_from_cam_f.topLeftCorner<3, 4>() =
        Inverse(init_cam_from_world).ToMatrix().cast<float>();
    Eigen::Map<Eigen::Matrix<float, 4, 4, Eigen::RowMajor>>(
        input.init_world_from_cam.data()) = world_from_cam_f;
    const size_t n = points2D.size();
    input.obs_xy.resize(n);
    input.points_xyz.resize(n);
    for (size_t i = 0; i < n; ++i) {
      input.obs_xy[i] = {static_cast<float>(points2D[i].x()),
                         static_cast<float>(points2D[i].y())};
      input.points_xyz[i] = {static_cast<float>(points3D[i].x()),
                             static_cast<float>(points3D[i].y()),
                             static_cast<float>(points3D[i].z())};
    }
    cumap::pose::ErpPnpResult res;
    if (!cumap::pose::SolveErpPnpRansac(input, &res)) {
      LOG(WARNING) << "cuMAP ERP PnP RANSAC failed: " << res.message;
      return false;
    }
    const Eigen::Matrix4d out_wfc =
        Eigen::Map<const Eigen::Matrix<float, 4, 4, Eigen::RowMajor>>(
            res.world_from_cam.data())
            .cast<double>();
    const Eigen::Quaterniond q_wfc(out_wfc.topLeftCorner<3, 3>());
    if (!out_wfc.allFinite() || q_wfc.norm() < 1e-6) {
      return false;
    }
    *cam_from_world =
        Inverse(Rigid3d(q_wfc.normalized(), out_wfc.topRightCorner<3, 1>()));
    *num_inliers = res.num_inliers;
    if (inlier_ratio) *inlier_ratio = res.inlier_ratio;
    inlier_mask->resize(n);
    for (size_t i = 0; i < n; ++i) {
      (*inlier_mask)[i] = res.inlier_mask[i] ? 1 : 0;
    }
    return true;
  } catch (const std::exception& e) {
    VLOG(1) << "cuMAP ERP PnP RANSAC failed: " << e.what();
    return false;
  }
#else
  (void)points2D;
  (void)points3D;
  (void)camera;
  (void)init_cam_from_world;
  (void)max_error_px;
  (void)confidence;
  (void)cam_from_world;
  (void)num_inliers;
  (void)inlier_ratio;
  (void)inlier_mask;
  return false;
#endif
}
}  // namespace colmap
