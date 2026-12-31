// SPDX-License-Identifier: BSD-3-Clause
#include "cumap/factors/pixel_projection.cuh"
#include "cumap/solver/solve_session.h"
#include <cunls/common/cuda_stream.h>
#include <cunls/factor/sized_factor_batch.h>
#include <cunls/minimizer/problem/problem.h>
#include <cunls/minimizer/unconstrained/levenberg_marquardt_minimizer.h>
#include <cunls/robustifier/cauchy_loss_function_batch.h>
#include <cunls/robustifier/huber_loss_function_batch.h>
#include <cunls/robustifier/scaled_loss_function_batch.h>
#include <cunls/robustifier/soft_lone_loss_function_batch.h>
#include <cunls/robustifier/trivial_loss_function_batch.h>
#include <cunls/state/vector_state_batch.h>

#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#endif

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace cumap {
namespace {

using Clock = std::chrono::steady_clock;
using pixel::kCamera;
using pixel::kPose;
using pixel::kRetained;
using LM = cunls::LevenbergMarquardtMinimizer;
constexpr int kThreads = 128;
constexpr int kModels = static_cast<int>(Model::Count);

double Elapsed(Clock::time_point begin) {
  return std::chrono::duration<double, std::milli>(Clock::now() - begin)
      .count();
}

struct Range {
  explicit Range(const char* label) {
#if __has_include(<nvtx3/nvToolsExt.h>)
    nvtxRangePushA(label);
#else
    (void)label;
#endif
  }
  ~Range() {
#if __has_include(<nvtx3/nvToolsExt.h>)
    nvtxRangePop();
#endif
  }
};

void Check(cudaError_t err) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("cuMAP CUDA: ") +
                             cudaGetErrorString(err));
  }
}

void Require(bool condition, const char* reason) {
  if (!condition) throw std::invalid_argument(reason);
}

struct Event {
  cudaEvent_t value{};
  Event() { Check(cudaEventCreate(&value)); }
  ~Event() { cudaEventDestroy(value); }
};

// Restore the calling thread's device even on exceptions.
class DeviceGuard {
 public:
  explicit DeviceGuard(int device) {
    Check(cudaGetDevice(&previous_));
    if (device != previous_) {
      const cudaError_t err = cudaSetDevice(device);
      if (err != cudaSuccess) {
        cudaGetLastError();  // Clear sticky error from invalid device probe.
        Check(err);
      }
    }
  }
  ~DeviceGuard() { cudaSetDevice(previous_); }

 private:
  int previous_ = 0;
};

int Blocks(size_t n) { return static_cast<int>((n + kThreads - 1) / kThreads); }

template <int A>
__global__ void PlusKernel(const float* x,
                           const float* d,
                           float* out,
                           size_t n) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if constexpr (A == kPose) {
    pixel::PosePlus(x + i * A, d + i * kRetained, out + i * A);
  } else {
    pixel::CameraPlus(x + i * A, d + i * kRetained, out + i * A);
  }
}

template <int A>
class MaskedStates final : public cunls::SizedStateBatch<A, kRetained> {
 public:
  using cunls::SizedStateBatch<A, kRetained>::SizedStateBatch;
  void Plus(const float* x,
            const float* d,
            float* out,
            cudaStream_t stream,
            size_t replicas) override {
    const size_t n = this->NumActiveStates() * replicas;
    if (!n) return;
    PlusKernel<A><<<Blocks(n), kThreads, 0, stream>>>(x, d, out, n);
    Check(cudaGetLastError());
  }
};

template <Model M, bool Rig>
__global__ void PixelKernel(const float* xy,
                            size_t count,
                            size_t n,
                            const int* ids,
                            const float* const* states,
                            float* r,
                            float* j) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const size_t f = ids ? ids[i] : (i < count ? i : i % count);
  constexpr int base_slots = Rig ? 4 : 3;
  const auto s = states + i * (base_slots + pixel::kExtended<M>);
  pixel::Evaluate<M, Rig>(s[0],
                          s[1],
                          s[2],
                          Rig ? s[3] : nullptr,
                          xy[2 * f],
                          xy[2 * f + 1],
                          r ? r + 2 * i : nullptr,
                          j ? j + 2 * pixel::kStride<M, Rig> * i : nullptr,
                          pixel::kExtended<M> ? s[base_slots] : nullptr);
}

template <bool Rig>
class Pixels final : public cunls::FactorBatch {
 public:
  Pixels(const float* xy, size_t count, Model model)
      : cunls::FactorBatch(count), xy_(xy), model_(model) {
    this->SetNumActiveFactors(count);
  }
  size_t ResidualsSize() const override { return 2; }
  std::vector<size_t> StateSizes() const override {
    std::vector<size_t> slots{kRetained, kRetained, 3};
    if constexpr (Rig) slots.push_back(kRetained);
    if (Layout(model_).Extended()) slots.push_back(kRetained);
    return slots;
  }
  bool Evaluate(float* r,
                float* j,
                const float* const* states,
                cudaStream_t stream,
                const int* ids,
                size_t n) const override {
    const size_t count = this->NumActiveFactors();
    if (!count) return true;
    if (!n) n = count;
    // Dispatch once per batch, outside the pixel kernel.
#define CUMAP_CASE(m)                                               \
  case Model::m:                                                    \
    PixelKernel<Model::m, Rig><<<Blocks(n), kThreads, 0, stream>>>( \
        xy_, count, n, ids, states, r, j);                          \
    break
    switch (model_) {
      CUMAP_CASE(SimplePinhole);
      CUMAP_CASE(Pinhole);
      CUMAP_CASE(SimpleRadial);
      CUMAP_CASE(Radial);
      CUMAP_CASE(OpenCV);
      CUMAP_CASE(OpenCVFisheye);
      CUMAP_CASE(SimpleRadialFisheye);
      CUMAP_CASE(RadialFisheye);
      CUMAP_CASE(ThinPrismFisheye);
      CUMAP_CASE(RadTanThinPrismFisheye);
      CUMAP_CASE(SimpleFisheye);
      CUMAP_CASE(Fisheye);
      CUMAP_CASE(Equirectangular);
      default:
        return false;
    }
#undef CUMAP_CASE
    Check(cudaGetLastError());
    return true;
  }

 private:
  const float* xy_;
  Model model_;
};

__global__ void PriorKernel(const int* params,
                            float weight,
                            size_t count,
                            size_t n,
                            const int* ids,
                            const float* const* states,
                            float* r,
                            float* j) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int k = params[ids ? ids[i] : i % count];
  if (r) r[i] = weight * states[i][k];
  if (j) {
    for (int q = 0; q < kRetained; ++q) {
      j[i * kRetained + q] = (q == k) ? weight : 0;
    }
  }
}

// COLMAP adds one Gaussian row per active distortion coefficient,
// independently of the robust loss of the pixel observations.
class Priors final : public cunls::SizedFactorBatch<1, kRetained> {
 public:
  Priors(const int* params, float weight, size_t n)
      : SizedFactorBatch(n), params_(params), weight_(weight) {
    SetNumActiveFactors(n);
  }
  bool Evaluate(float* r,
                float* j,
                const float* const* states,
                cudaStream_t stream,
                const int* ids,
                size_t n) const override {
    const size_t count = NumActiveFactors();
    if (!count) return true;
    if (!n) n = count;
    PriorKernel<<<Blocks(n), kThreads, 0, stream>>>(
        params_, weight_, count, n, ids, states, r, j);
    Check(cudaGetLastError());
    return true;
  }

 private:
  const int* params_;
  float weight_;
};

std::unique_ptr<cunls::LossFunctionBatch> MakeLoss(const SolveOptions& opts) {
  const float a = static_cast<float>(opts.loss_scale);
  const float b = a * a;
  switch (opts.loss) {
    case Loss::Trivial:
      if (opts.loss_weight == 1) return nullptr;
      return std::make_unique<cunls::TrivialLossFunctionBatch>();
    case Loss::SoftL1:
      return std::make_unique<cunls::SoftLOneLossFunctionBatch>(b, 1 / b);
    case Loss::Cauchy:
      return std::make_unique<cunls::CauchyLossFunctionBatch>(b, 1 / b);
    case Loss::Huber:
      return std::make_unique<cunls::HuberLossFunctionBatch>(a);
  }
  throw std::invalid_argument("Unknown pixel loss");
}

// Host and device buffers persist across graph changes. Only the changed
// contiguous span is uploaded. The host mirror tracks the solver's readback.
template <class T>
class Buffer {
 public:
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { cudaFree(data_); }
  T* Data() const { return data_; }
  const std::vector<T>& Host() const { return host_; }

  void Upload(const std::vector<T>& src,
              cudaStream_t stream,
              SolveResult& stats) {
    const size_t n = src.size();
    size_t begin = 0, end = n;
    if (n > capacity_) {
      if (data_) Check(cudaFree(data_));
      data_ = nullptr;
      capacity_ = n + n / 8;
      Check(cudaMalloc(&data_, capacity_ * sizeof(T)));
      ++stats.allocations;
    } else if (n == host_.size()) {
      while (begin < n && src[begin] == host_[begin]) ++begin;
      while (end > begin && src[end - 1] == host_[end - 1]) --end;
    }
    if (begin == end) {
      host_.resize(n);
      return;
    }
    host_ = src;
    const size_t bytes = (end - begin) * sizeof(T);
    Check(cudaMemcpyAsync(data_ + begin,
                          host_.data() + begin,
                          bytes,
                          cudaMemcpyHostToDevice,
                          stream));
    stats.upload_bytes += bytes;
  }

  void Download(cudaStream_t stream, SolveResult& stats) {
    const size_t bytes = host_.size() * sizeof(T);
    Check(cudaMemcpyAsync(
        host_.data(), data_, bytes, cudaMemcpyDeviceToHost, stream));
    stats.download_bytes += bytes;
  }

 private:
  T* data_ = nullptr;
  size_t capacity_ = 0;
  std::vector<T> host_;
};

struct Bucket {
  std::vector<int> indices;
  std::vector<float> xy;
};

struct Packed {
  std::vector<float> poses, cameras, points;
  std::vector<int> camera_offsets;
  std::vector<int> fixed_poses, fixed_cameras, fixed_points;
  std::vector<int> prior_cameras, prior_params;
  std::array<Bucket, kModels * 2> buckets;

  void Clear() {
    poses.clear();
    cameras.clear();
    camera_offsets.clear();
    points.clear();
    fixed_poses.clear();
    fixed_cameras.clear();
    fixed_points.clear();
    prior_cameras.clear();
    prior_params.clear();
    for (auto& g : buckets) {
      g.indices.clear();
      g.xy.clear();
    }
  }
};

// No pointer values or probabilistic hashes are used as cache keys.
template <int A>
bool SameMasks(const std::vector<float>& old, const std::vector<float>& next) {
  if (old.size() != next.size()) return false;
  for (size_t i = A - 1; i < next.size(); i += A) {
    if (old[i] != next[i]) return false;
  }
  return true;
}

float PackFloat(double value) {
  const float f = static_cast<float>(value);
  Require(std::isfinite(f), "Non-finite input or outside native cuNLS range");
  return f;
}

const Packed& Pack(const Scene& scene, const SolveOptions& opts) {
  const size_t np = scene.poses.size(), nc = scene.cameras.size();
  const size_t nx = scene.points.size(), no = scene.observations.size();
  Require(np && nc && nx && no, "Empty BA graph");
  Require(np <= INT_MAX / kPose && nc <= INT_MAX / (2 * kCamera) &&
              nx <= INT_MAX / 3 && no <= INT_MAX / 78,
          "Graph exceeds 32-bit cuNLS indexing");
  Require(opts.max_iterations > 0 && PackFloat(opts.loss_weight) > 0 &&
              PackFloat(opts.extra_params_weight) >= 0,
          "Invalid iteration limit or loss weight");
  if (opts.loss != Loss::Trivial) {
    const float a = PackFloat(opts.loss_scale);
    Require(a > 0 && std::isfinite(a * a) && std::isfinite(1 / (a * a)),
            "Invalid robust loss scale");
  }

  thread_local Packed b;
  b.Clear();
  b.poses.reserve(kPose * np);
  b.cameras.reserve(kCamera * nc);
  b.points.reserve(3 * nx);
  for (int i = 0; i < static_cast<int>(np); ++i) {
    const auto& p = scene.poses[i];
    int mask = p.refine_rotation ? 1 : 0;
    for (int k = 0; k < 3; ++k) {
      if (p.refine_translation[k]) mask |= 2 << k;
    }
    if (!mask) b.fixed_poses.push_back(i);
    for (double x : p.matrix) b.poses.push_back(PackFloat(x));
    b.poses.push_back(static_cast<float>(mask));
  }
  // Keep both halves of a thin-prism camera in the same batch. They use
  // consecutive state IDs, shared by all views of the original camera.
  b.camera_offsets.reserve(nc);
  for (int i = 0; i < static_cast<int>(nc); ++i) {
    const auto& c = scene.cameras[i];
    const auto layout = Layout(c.model);
    Require(layout.params > 0, "Unsupported camera model");
    for (int k = layout.params; k < static_cast<int>(c.refine.size()); ++k)
      Require(!c.refine[k], "Active camera parameter out of bounds");
    b.camera_offsets.push_back(static_cast<int>(b.cameras.size() / kCamera));
    for (int base = 0; base < layout.params; base += 8) {
      const int state = static_cast<int>(b.cameras.size() / kCamera);
      int mask = 0;
      for (int k = 0; k < 8; ++k) {
        b.cameras.push_back(PackFloat(c.params[base + k]));
        if (!c.refine[base + k]) continue;
        mask |= 1 << k;
        if (opts.extra_params_weight > 0 && base + k >= layout.first_extra) {
          b.prior_cameras.push_back(state);
          b.prior_params.push_back(k);
        }
      }
      if (!mask) b.fixed_cameras.push_back(state);
      b.cameras.push_back(static_cast<float>(mask));
    }
  }
  for (int i = 0; i < static_cast<int>(nx); ++i) {
    const auto& x = scene.points[i];
    if (x.fixed) b.fixed_points.push_back(i);
    for (double q : x.xyz) b.points.push_back(PackFloat(q));
  }

  std::array<size_t, kModels * 2> counts_per_bucket{};
  for (const auto& o : scene.observations) {
    Require(size_t(o.pose) < np && size_t(o.camera) < nc &&
                size_t(o.point) < nx && o.pose != o.extrinsic &&
                (o.extrinsic == -1 || size_t(o.extrinsic) < np),
            "Observation index outside compact graph or duplicate pose slot");
    ++counts_per_bucket[2 * int(scene.cameras[o.camera].model) +
                        (o.extrinsic >= 0)];
  }
  for (size_t i = 0; i < b.buckets.size(); ++i) {
    const bool extended = Layout(static_cast<Model>(i / 2)).Extended();
    b.buckets[i].indices.reserve(counts_per_bucket[i] * (3 + (i & 1) + extended));
    b.buckets[i].xy.reserve(counts_per_bucket[i] * 2);
  }
  for (const auto& o : scene.observations) {
    auto& g =
        b.buckets[2 * int(scene.cameras[o.camera].model) + (o.extrinsic >= 0)];
    g.indices.push_back(o.pose);
    const int state = b.camera_offsets[o.camera];
    g.indices.push_back(state);
    g.indices.push_back(o.point);
    if (o.extrinsic >= 0) g.indices.push_back(o.extrinsic);
    if (Layout(scene.cameras[o.camera].model).Extended())
      g.indices.push_back(state + 1);
    g.xy.push_back(PackFloat(o.x));
    g.xy.push_back(PackFloat(o.y));
  }
  return b;
}

struct Graph {
  std::unique_ptr<MaskedStates<kPose>> poses;
  std::unique_ptr<MaskedStates<kCamera>> cameras;
  std::unique_ptr<cunls::VectorStateBatch<3>> points;
  std::vector<std::unique_ptr<cunls::FactorBatch>> batches;
  std::unique_ptr<cunls::LossFunctionBatch> loss, scaled;
  cunls::Problem problem;
  std::unique_ptr<LM> lm;
  SolveOptions options;
  std::string linear_solver;
};

}  // namespace

struct SolveSession::Impl {
  explicit Impl(int id) : device(id) {}
  int device;
  cunls::CudaStream stream{true};
  Event start, finish;
  Buffer<float> pose, camera, point;
  Buffer<int> fixed_pose, fixed_camera, fixed_point;
  Buffer<int> prior_cameras, prior_params;
  std::array<Buffer<float>, kModels * 2> xy;
  std::array<Buffer<int>, kModels * 2> indices;
  std::unique_ptr<Graph> graph;

  bool Compatible(const SolveOptions& opts, const Packed& b) const {
    if (!opts.reuse || !graph) return false;
    const auto& old = graph->options;
    if (old.max_iterations != opts.max_iterations ||
        old.iterative != opts.iterative || old.loss != opts.loss ||
        old.loss_weight != opts.loss_weight ||
        old.loss_scale != opts.loss_scale ||
        old.extra_params_weight != opts.extra_params_weight ||
        !SameMasks<kPose>(pose.Host(), b.poses) ||
        !SameMasks<kCamera>(camera.Host(), b.cameras) ||
        point.Host().size() != b.points.size() ||
        fixed_point.Host() != b.fixed_points ||
        prior_cameras.Host() != b.prior_cameras ||
        prior_params.Host() != b.prior_params) {
      return false;
    }
    for (size_t i = 0; i < indices.size(); ++i) {
      if (indices[i].Host() != b.buckets[i].indices) return false;
    }
    return true;
  }

  void Upload(const Packed& b, SolveResult& stats) {
    auto s = stream.GetStream();
    pose.Upload(b.poses, s, stats);
    camera.Upload(b.cameras, s, stats);
    point.Upload(b.points, s, stats);
    fixed_pose.Upload(b.fixed_poses, s, stats);
    fixed_camera.Upload(b.fixed_cameras, s, stats);
    fixed_point.Upload(b.fixed_points, s, stats);
    prior_cameras.Upload(b.prior_cameras, s, stats);
    prior_params.Upload(b.prior_params, s, stats);
    for (size_t i = 0; i < indices.size(); ++i) {
      indices[i].Upload(b.buckets[i].indices, s, stats);
      xy[i].Upload(b.buckets[i].xy, s, stats);
    }
  }

  void Build(const SolveOptions& opts) {
    graph = std::make_unique<Graph>();
    auto& g = *graph;
    g.options = opts;
    const size_t np = pose.Host().size() / kPose;
    const size_t nc = camera.Host().size() / kCamera;
    const size_t nx = point.Host().size() / 3;
    const size_t fp = fixed_pose.Host().size();
    const size_t fc = fixed_camera.Host().size();
    const size_t fx = fixed_point.Host().size();
    g.poses = std::make_unique<MaskedStates<kPose>>(
        pose.Data(), np, fp ? fixed_pose.Data() : nullptr, fp);
    g.cameras = std::make_unique<MaskedStates<kCamera>>(
        camera.Data(), nc, fc ? fixed_camera.Data() : nullptr, fc);
    g.points = std::make_unique<cunls::VectorStateBatch<3>>(
        point.Data(), nx, fx ? fixed_point.Data() : nullptr, fx);
    g.poses->SetNumActiveStates(np, fp);
    g.cameras->SetNumActiveStates(nc, fc);
    g.points->SetNumActiveStates(nx, fx);
    g.problem.AddStateBatch(g.poses.get());
    g.problem.AddStateBatch(g.cameras.get());
    g.problem.AddStateBatch(g.points.get());
    g.loss = MakeLoss(opts);
    if (opts.loss_weight != 1) {
      g.scaled = std::make_unique<cunls::ScaledLossFunctionBatch>(
          *g.loss, static_cast<float>(opts.loss_weight));
    }
    for (size_t i = 0; i < indices.size(); ++i) {
      const size_t n = xy[i].Host().size() / 2;
      if (!n) continue;
      const auto model = static_cast<Model>(i / 2);
      std::vector<cunls::StateBatch*> slots{
          g.poses.get(), g.cameras.get(), g.points.get()};
      if (i & 1) {
        slots.push_back(g.poses.get());
        g.batches.push_back(
            std::make_unique<Pixels<true>>(xy[i].Data(), n, model));
      } else {
        g.batches.push_back(
            std::make_unique<Pixels<false>>(xy[i].Data(), n, model));
      }
      if (Layout(model).Extended()) slots.push_back(g.cameras.get());
      g.problem.AddFactorBatch(g.batches.back().get(),
                               g.scaled ? g.scaled.get() : g.loss.get(),
                               slots,
                               indices[i].Data());
    }
    if (!prior_params.Host().empty()) {
      g.batches.push_back(
          std::make_unique<Priors>(prior_params.Data(),
                                   static_cast<float>(opts.extra_params_weight),
                                   prior_params.Host().size()));
      g.problem.AddFactorBatch(g.batches.back().get(),
                               std::vector<cunls::StateBatch*>{g.cameras.get()},
                               prior_cameras.Data());
    }
    g.problem.CheckSizes();

    cunls::LevenbergMarquardtMinimizerOptions lm;
    auto& base = lm.base_options;
    base.max_num_iterations = opts.max_iterations;
    base.state_tolerance = 1e-12f;
    base.cost_tolerance = 1e-10f;
    base.column_scaling = cunls::ColumnScaling::HessianDiagonal;
    base.disable_safety_checks = false;
    base.reuse_structure = opts.reuse;
    lm.relative_reduction_tolerance = 1e-7f;
    if (opts.iterative) {
      base.sparse_linear_solver_type =
          cunls::SparseLinearSolverType::BlockSparsePCG;
      g.linear_solver = "BlockSparsePCG";
    } else if (fx < nx && (fp < np || fc < nc)) {
      g.problem.SetEliminatedStateBatches({g.points.get()});
      base.linear_system = cunls::LinearSystemType::SchurComplement;
      g.linear_solver = "SchurComplement/BlockSparseCholesky";
    } else {
      g.linear_solver = "BlockSparseCholesky";
    }
    g.lm = std::make_unique<LM>(lm);
  }

  void Sync(SolveResult& stats) {
    auto t = Clock::now();
    Check(cudaStreamSynchronize(stream.GetStream()));
    stats.sync_ms += Elapsed(t);
  }

  void Readback(Scene& scene, SolveResult& stats) {
    Range range("cuMAP readback");
    auto s = stream.GetStream();
    if (fixed_pose.Host().size() < scene.poses.size()) pose.Download(s, stats);
    if (fixed_camera.Host().size() < camera.Host().size() / kCamera)
      camera.Download(s, stats);
    if (fixed_point.Host().size() < scene.points.size())
      point.Download(s, stats);
    Sync(stats);
    for (const auto* array : {&pose.Host(), &camera.Host(), &point.Host()}) {
      Require(std::all_of(array->begin(),
                          array->end(),
                          [](float f) { return std::isfinite(f); }),
              "Non-finite optimized state");
    }
    // All fallible operations precede writeback. A zero native step must
    // preserve the original double, including on the very first solve and
    // on cache hits. The host buffer now holds the *result*, so compare
    // with the caller's input rounded in the same way as Pack().
    const auto update = [](double& value, const float result) {
      if (static_cast<float>(value) != result) value = result;
    };
    for (size_t i = 0; i < scene.poses.size(); ++i) {
      auto& p = scene.poses[i];
      const float* out = pose.Host().data() + i * kPose;
      // Rotation lives on SO(3). Keep or replace its complete matrix.
      if (p.refine_rotation) {
        bool changed = false;
        for (int k = 0; k < 12; ++k) {
          if (k % 4 != 3 && static_cast<float>(p.matrix[k]) != out[k]) {
            changed = true;
            break;
          }
        }
        if (changed) {
          for (int k = 0; k < 12; ++k) {
            if (k % 4 != 3) p.matrix[k] = out[k];
          }
        }
      }
      for (int k = 0; k < 3; ++k) {
        if (p.refine_translation[k])
          update(p.matrix[4 * k + 3], out[4 * k + 3]);
      }
    }
    size_t offset = 0;
    for (auto& c : scene.cameras) {
      for (int base = 0; base < Layout(c.model).params; base += 8) {
        for (int k = 0; k < 8; ++k) {
          if (c.refine[base + k])
            update(c.params[base + k], camera.Host()[offset + k]);
        }
        offset += kCamera;
      }
    }
    for (size_t i = 0; i < scene.points.size(); ++i) {
      if (scene.points[i].fixed) continue;
      for (int k = 0; k < 3; ++k) {
        update(scene.points[i].xyz[k], point.Host()[i * 3 + k]);
      }
    }
  }

  void Run(const SolveOptions& opts, Scene& scene, SolveResult& stats) {
    const auto t = Clock::now();
    {
      Range range("cuMAP graph and upload");
      const auto& b = Pack(scene, opts);
      stats.reused = Compatible(opts, b);
      if (!stats.reused) graph.reset();
      Upload(b, stats);
      if (!stats.reused) Build(opts);
    }

    stats.linear_solver = graph->linear_solver;
    stats.setup_ms = Elapsed(t);
    auto s = stream.GetStream();
    const auto lm_start = Clock::now();
    cunls::MinimizerSummary summary;
    {
      Range range("cuMAP cuNLS LM");
      Check(cudaEventRecord(start.value, s));
      summary = graph->lm->Minimize(s, graph->problem);
      Check(cudaEventRecord(finish.value, s));
      Sync(stats);
    }
    stats.solve_ms = Elapsed(lm_start);
    float ms = 0;
    Check(cudaEventElapsedTime(&ms, start.value, finish.value));
    stats.gpu_ms = ms;
    stats.iterations = static_cast<int>(summary.num_iterations);
    stats.initial_cost = summary.initial_cost;
    stats.final_cost = summary.final_cost;
    stats.converged = summary.Converged();
    stats.message = std::string(cunls::ToString(summary.termination_reason)) +
                    ": " + summary.message;
    if (!stats.converged &&
        summary.termination_reason != cunls::TerminationReason::MaxIterations) {
      return;
    }
    Require(std::isfinite(stats.initial_cost) &&
                std::isfinite(stats.final_cost) && stats.final_cost >= 0 &&
                stats.final_cost <= stats.initial_cost,
            "Non-finite or increased cuNLS objective");
    Readback(scene, stats);
    stats.success = true;
  }
};

SolveSession::SolveSession() = default;

SolveSession::~SolveSession() {
  if (!impl_) return;
  int prev = 0;
  const bool restore = cudaGetDevice(&prev) == cudaSuccess;
  cudaSetDevice(impl_->device);
  impl_.reset();
  if (restore) cudaSetDevice(prev);
}

SolveResult SolveSession::Solve(const SolveOptions& opts, Scene& scene) {
  SolveResult stats;
  try {
    if (impl_ && impl_->device != opts.device) {
      DeviceGuard guard(impl_->device);
      impl_.reset();
    }
    DeviceGuard guard(opts.device);
    try {
      if (!impl_) impl_ = std::make_unique<Impl>(opts.device);
      impl_->Run(opts, scene, stats);
      if (!stats.success || !opts.reuse) impl_.reset();
    } catch (...) {
      // Discard incomplete transfers and stale solver state before any retry.
      if (impl_) cudaStreamSynchronize(impl_->stream.GetStream());
      impl_.reset();
      throw;
    }
  } catch (const std::exception& e) {
    stats.message = e.what();
  }
  return stats;
}

}  // namespace cumap
