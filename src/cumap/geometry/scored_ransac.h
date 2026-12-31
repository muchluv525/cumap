// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/geometry/essential_matrix.h"
#include "colmap/optim/loransac.h"
#include "colmap/scene/camera.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <type_traits>

#include "cumap/geometry/residuals.h"
#include "cumap/runtime/runtime.h"

namespace colmap {
namespace cumap_detail {

using cumap::geometry::Metric;

#ifdef COLMAP_CUDA_ENABLED
using cumap::geometry::Hypothesis;
using cumap::geometry::ResidualBatch;
using cumap::geometry::Sample;

inline bool PackCamera(const Camera* camera, Sample& sample) {
  if (!camera || !camera->VerifyParams() || camera->params.size() > 8)
    return false;
  sample.camera = static_cast<int>(camera->model_id);
  std::copy(camera->params.begin(), camera->params.end(), sample.params);
  return true;
}

template <typename X, typename Y>
bool Pack(const std::vector<X>& x,
          const std::vector<Y>& y,
          Metric metric,
          const Camera* target,
          std::vector<Sample>& samples) {
  samples.resize(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    Sample& s = samples[i];
    if constexpr (std::is_same_v<X, Eigen::Vector2d>) {
      s.a[0] = x[i].x();
      s.a[1] = x[i].y();
      s.a[2] = 1.;
      if constexpr (std::is_same_v<Y, Eigen::Vector2d>) {
        s.b[0] = y[i].x();
        s.b[1] = y[i].y();
        s.b[2] = 1.;
      } else {
        std::copy_n(y[i].ray.data(), 3, s.b);
        std::copy_n(y[i].jacobian.data(), 6, s.aux + 6);
      }
    } else if constexpr (std::is_same_v<X, CamRayWithJac>) {
      std::copy_n(x[i].ray.data(), 3, s.a);
      std::copy_n(y[i].ray.data(), 3, s.b);
      std::copy_n(x[i].jacobian.data(), 6, s.aux);
      std::copy_n(y[i].jacobian.data(), 6, s.aux + 6);
    } else if constexpr (std::is_same_v<X, Eigen::Vector3d>) {
      if (!PackCamera(target, s)) return false;
      std::copy_n(x[i].data(), 3, s.a);
      std::copy_n(y[i].img_point.data(), 2, s.b);
    } else {
      std::copy_n(x[i].cam_ray.data(), 3, s.a);
      std::copy_n(x[i].img_point.data(), 2, s.b);
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c)
          s.aux[4 * r + c] = y[i].cam_from_world(r, c);
      if (metric == Metric::Reprojection && !PackCamera(y[i].camera, s))
        return false;
    }
  }
  return true;
}

inline void RowMajor(const Eigen::Matrix3d& m, double* dst) {
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) dst[3 * r + c] = m(r, c);
}

template <typename Model>
bool MakeHypothesis(const Model& model, Metric metric, Hypothesis& h) {
  if constexpr (std::is_same_v<Model, Eigen::Vector3d>) {
    std::copy_n(model.data(), 3, h.model);
  } else if constexpr (std::is_same_v<Model, Eigen::Matrix3d>) {
    RowMajor(model, h.model);
    if (metric == Metric::Essential) {
      Eigen::Matrix3d r1, r2;
      Eigen::Vector3d t;
      DecomposeEssentialMatrix(model, &r1, &r2, &t);
      // Match the Rigid3d quaternion round trip in PoseFromEssentialMatrix.
      RowMajor(Eigen::Quaterniond(r1).toRotationMatrix(), h.rotations);
      RowMajor(Eigen::Quaterniond(r2).toRotationMatrix(), h.rotations + 9);
      std::copy_n(t.data(), 3, h.translation);
    }
  } else {
    if (!(model.focal > 0)) return false;
    const double f = model.focal;
    const Eigen::DiagonalMatrix<double, 3> d =
        f < 1 ? Eigen::DiagonalMatrix<double, 3>(1., 1., f)
              : Eigen::DiagonalMatrix<double, 3>(1. / f, 1. / f, 1.);
    if (metric == Metric::OneSided)
      RowMajor(model.E * d, h.model);
    else
      RowMajor(d * model.E * d, h.model);
  }
  return true;
}

struct BatchState {
  Metric metric;
  ResidualBatch& batch;
  bool failed = false;
};

// RANSAC copies its estimators. The two wrappers share the single immutable
// observation upload. Only scoring changes; inherited Estimate/Refine still
// use COLMAP's exact samplers, minimal solvers, local fits and stopping rules.
template <typename Base>
class ScoredEstimator : public Base {
 public:
  ScoredEstimator(const Base& estimator, BatchState* state)
      : Base(estimator), state_(state) {}
  void Residuals(const std::vector<typename Base::X_t>& x,
                 const std::vector<typename Base::Y_t>&,
                 const typename Base::M_t& model,
                 std::vector<double>* residuals) const {
    Hypothesis h{};
    if (!state_->failed && MakeHypothesis(model, state_->metric, h)) {
      if (state_->batch.Evaluate(h, residuals)) return;
      state_->failed = true;
    }
    // No exception may escape the OpenMP region. On a CUDA error discard the
    // complete report outside the loop, without committing any CPU estimate.
    residuals->assign(x.size(), std::numeric_limits<double>::max());
  }

 private:
  BatchState* state_;
};

inline ResidualBatch& WorkerBatch() {
  thread_local ResidualBatch batch;
  return batch;
}
#endif

// Returns the upstream report type, including the full original-index mask.
template <typename Estimator,
          typename LocalEstimator,
          typename Support = MEstimatorSupportMeasurer,
          typename Sampler = RandomSampler>
class ScoredLORANSAC {
  using Upstream = LORANSAC<Estimator, LocalEstimator, Support, Sampler>;
  using X = typename Estimator::X_t;
  using Y = typename Estimator::Y_t;

 public:
  using Report = typename Upstream::Report;
  ScoredLORANSAC(Metric metric,
                 const RANSACOptions& options,
                 Estimator estimator = Estimator(),
                 LocalEstimator local = LocalEstimator(),
                 const Camera* target = nullptr)
      : metric_(metric),
        options_(options),
        estimator_(std::move(estimator)),
        local_(std::move(local)),
        target_(target) {}

  Report Estimate(const std::vector<X>& x, const std::vector<Y>& y) {
    const char* stage =
        metric_ == Metric::Angular || metric_ == Metric::Reprojection
            ? "triangulation"
            : "two_view";
    cumap::Scope trace(stage, "CPU");
    if (!trace.Strict()) {
      auto result = Upstream(options_, estimator_, local_).Estimate(x, y);
      trace.Count(result.success ? 1 : 0);
      trace.metrics.iterations = result.num_trials;
      trace.metrics.residuals = x.size();
      return result;
    }
    trace.Backend("NONE");
    if (cumap::Failed() || x.size() < Estimator::kMinNumSamples) {
      trace.Skip();
      return Report{};
    }
    if (x.size() != y.size()) {
      trace.Fail("Mismatched RANSAC observation arrays");
      return Report{};
    }
#ifndef COLMAP_CUDA_ENABLED
    trace.Fail("Geometry scoring requires a CUDA build");
    return Report{};
#else
    if (options_.num_threads != 1) {
      trace.Fail("CUDA scoring requires serial RANSAC per pair");
      return Report{};
    }
    const auto start = std::chrono::steady_clock::now();
    std::vector<Sample> samples;
    if (!Pack(x, y, metric_, target_, samples)) {
      trace.Fail("Invalid or unsupported camera for CUDA scoring");
      return Report{};
    }
    std::optional<ResidualBatch> fresh;
    ResidualBatch& batch =
        cumap::Settings().cache ? WorkerBatch() : fresh.emplace();
    if (!batch.Upload(cumap::Device(), metric_, samples)) {
      trace.Fail(batch.Error());
      return Report{};
    }
    const auto packed = std::chrono::steady_clock::now();
    BatchState state{metric_, batch};
    using E = ScoredEstimator<Estimator>;
    using L = ScoredEstimator<LocalEstimator>;
    auto result = LORANSAC<E, L, Support, Sampler>(
                      options_, E(estimator_, &state), L(local_, &state))
                      .Estimate(x, y);
    const auto& stats = batch.Metrics();
    if (state.failed) {
      trace.Fail(batch.Error());
      return Report{};
    }
    // Degenerate tracks and rejected minimal sets may never produce a model.
    // They never count as CUDA coverage, including in strict mode.
    if (!stats.calls) {
      trace.Skip();
      return Report{};
    }
    trace.Backend("CUDA");
    trace.Count(result.success ? 1 : 0);
    trace.Gpu(stats.gpu_ms, stats.upload, stats.download);
    trace.metrics.iterations = result.num_trials;
    trace.metrics.residuals = stats.calls * x.size();
    trace.metrics.allocations = stats.allocations;
    trace.metrics.reused = stats.reused ? 1 : 0;
    trace.metrics.pack_ms =
        std::chrono::duration<double, std::milli>(packed - start).count();
    trace.metrics.solve_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - packed)
                                 .count();
    Report report{};
    report.success = result.success;
    report.num_trials = result.num_trials;
    report.support = result.support;
    report.inlier_mask = std::move(result.inlier_mask);
    if (result.success) report.model = std::move(result.model);
    return report;
#endif
  }

 private:
  Metric metric_;
  RANSACOptions options_;
  Estimator estimator_;
  LocalEstimator local_;
  const Camera* target_;
};

}  // namespace cumap_detail
}  // namespace colmap
