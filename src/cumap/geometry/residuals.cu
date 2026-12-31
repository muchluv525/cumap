// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>

#include "cumap/geometry/residuals.h"
#include <cuda_runtime.h>

namespace cumap::geometry {
namespace {

constexpr double kPi = 3.14159265358979323846;

__device__ double Dot(const double* x, const double* y) {
  return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
}

__device__ void Apply(const double* m, const double* x, double* y) {
  for (int i = 0; i < 3; ++i) y[i] = Dot(m + 3 * i, x);
}

__device__ double Gradient(const double* jac, const double* g) {
  const double x = Dot(jac, g);
  const double y = Dot(jac + 3, g);
  return x * x + y * y;
}

__device__ double Project(const Sample& s, const double* xyz) {
  const double* p = s.params;
  const double z = xyz[2];
  double dx, dy;
  if (s.camera == 17) {
    const double r = sqrt(xyz[0] * xyz[0] + z * z);
    if (r + fabs(xyz[1]) < DBL_EPSILON) return DBL_MAX;
    dx = (atan2(xyz[0], z) / (2 * kPi) + 0.5) * p[0] - s.b[0];
    dx -= p[0] * round(dx / p[0]);
    dy = (0.5 - atan2(-xyz[1], r) / kPi) * p[1] - s.b[1];
  } else {
    if (!(z >= DBL_EPSILON)) return DBL_MAX;
    const bool dual = s.camera == 1 || s.camera == 4;
    const double fx = p[0], fy = dual ? p[1] : p[0];
    const double cx = p[dual ? 2 : 1], cy = p[dual ? 3 : 2];
    if (s.camera <= 1) {
      dx = fx * xyz[0] / z + cx - s.b[0];
      dy = fy * xyz[1] / z + cy - s.b[1];
    } else {
      const double x = xyz[0] / z, y = xyz[1] / z;
      const double r2 = x * x + y * y;
      const double* k = p + (dual ? 4 : 3);
      const double radial = k[0] * r2 + (s.camera == 2 ? 0.0 : k[1] * r2 * r2);
      double du = x * radial, dv = y * radial;
      if (s.camera == 4) {
        const double uv = x * y;
        du = du + 2 * k[2] * uv + k[3] * (r2 + 2 * (x * x));
        dv = dv + 2 * k[3] * uv + k[2] * (r2 + 2 * (y * y));
      }
      dx = fx * (x + du) + cx - s.b[0];
      dy = fy * (y + dv) + cy - s.b[1];
    }
  }
  return dx * dx + dy * dy;
}

__device__ double Track(const Sample& s, const double* xyz, Metric metric) {
  double xyz_in_cam[3];
  for (int k = 0; k < 3; ++k)
    xyz_in_cam[k] = Dot(s.aux + 4 * k, xyz) + s.aux[4 * k + 3];
  if (metric == Metric::Reprojection && s.camera != 17)
    return Project(s, xyz_in_cam);
  const double length = sqrt(Dot(xyz_in_cam, xyz_in_cam));
  if (length > 0) {
    for (double& coordinate : xyz_in_cam) coordinate /= length;
  }
  double error = acos(fmin(1., fmax(-1., Dot(s.a, xyz_in_cam))));
  if (metric == Metric::Reprojection) error *= s.params[0] / (2 * kPi);
  return error * error;
}

// The same four poses as PoseFromEssentialMatrix, including later-wins ties.
// Accumulate integer votes in a first pass and apply the winning mask below.
__global__ void Vote(const Sample* samples,
                     int count,
                     Hypothesis h,
                     unsigned int* votes,
                     unsigned char* masks) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const Sample& s = samples[i];
  unsigned char mask = 0;
  for (int j = 0; j < 2; ++j) {
    double ray[3];
    Apply(h.rotations + 9 * j, s.a, ray);
    const double a = -Dot(ray, s.b);
    const double b1 = -Dot(ray, h.translation), b2 = Dot(s.b, h.translation);
    const double z1 = b1 - a * b2, z2 = b2 - a * b1;
    int pose = -1;
    if (z1 > 0 && z2 > 0) pose = j;
    if (z1 < 0 && z2 < 0) pose = j + 2;
    if (pose >= 0) {
      atomicAdd(votes + pose, 1u);
      mask |= static_cast<unsigned char>(1u << pose);
    }
  }
  masks[i] = mask;
}

__global__ void Score(const Sample* samples,
                      int count,
                      Hypothesis h,
                      Metric metric,
                      const unsigned int* votes,
                      const unsigned char* masks,
                      double* errors) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const Sample& s = samples[i];
  if (metric == Metric::Angular || metric == Metric::Reprojection) {
    errors[i] = Track(s, h.model, metric);
    return;
  }
  double forward[3];
  Apply(h.model, s.a, forward);
  if (metric == Metric::RayHomography) {
    errors[i] = Project(s, forward);
    return;
  }
  if (metric == Metric::Homography) {
    const double inv = 1. / forward[2];
    const double dx = s.b[0] - forward[0] * inv, dy = s.b[1] - forward[1] * inv;
    errors[i] = dx * dx + dy * dy;
    return;
  }
  if (metric == Metric::Essential) {
    int best = 0;
    for (int k = 1; k < 4; ++k)
      if (votes[k] >= votes[best]) best = k;
    if ((masks[i] & (1u << best)) == 0) {
      errors[i] = DBL_MAX;
      return;
    }
  }
  double backward[3];
  for (int j = 0; j < 3; ++j) {
    backward[j] =
        h.model[j] * s.b[0] + h.model[j + 3] * s.b[1] + h.model[j + 6] * s.b[2];
  }
  const double num = Dot(s.b, forward);
  const double g1 = metric == Metric::Essential
                        ? Gradient(s.aux, backward)
                        : backward[0] * backward[0] + backward[1] * backward[1];
  const double g2 = metric == Metric::Fundamental
                        ? forward[0] * forward[0] + forward[1] * forward[1]
                        : Gradient(s.aux + 6, forward);
  const double denom = g1 + g2;
  errors[i] = denom > 0 ? num * num / denom : DBL_MAX;
}

struct DeviceGuard {
  int previous = -1;
  cudaError_t Select(int device) {
    const auto status = cudaGetDevice(&previous);
    if (status != cudaSuccess) return status;
    if (previous == device) {
      previous = -1;
      return cudaSuccess;
    }
    return cudaSetDevice(device);
  }
  ~DeviceGuard() {
    if (previous >= 0) cudaSetDevice(previous);
  }
};

}  // namespace

struct ResidualBatch::Impl {
  int device = -1, count = 0;
  Metric metric = Metric::Angular;
  size_t capacity = 0;
  cudaStream_t stream = nullptr;
  cudaEvent_t begin = nullptr, end = nullptr;
  Sample* samples = nullptr;
  double *scores = nullptr, *host = nullptr;
  unsigned char* masks = nullptr;
  unsigned int* votes = nullptr;
  std::string error;
  Stats stats;

  ~Impl() {
    if (device < 0) return;
    DeviceGuard guard;
    if (guard.Select(device) != cudaSuccess) return;
    if (stream) cudaStreamSynchronize(stream);
    if (samples) cudaFree(samples);
    if (scores) cudaFree(scores);
    if (host) cudaFreeHost(host);
    if (masks) cudaFree(masks);
    if (votes) cudaFree(votes);
    if (begin) cudaEventDestroy(begin);
    if (end) cudaEventDestroy(end);
    if (stream) cudaStreamDestroy(stream);
  }

  bool Check(cudaError_t status, const char* op) {
    if (status == cudaSuccess) return true;
    error = std::string(op) + ": " + cudaGetErrorString(status);
    count = 0;
    if (stream) cudaStreamSynchronize(stream);
    return false;
  }
};

ResidualBatch::ResidualBatch() : impl_(std::make_unique<Impl>()) {}
ResidualBatch::~ResidualBatch() = default;

const std::string& ResidualBatch::Error() const { return impl_->error; }
const Stats& ResidualBatch::Metrics() const { return impl_->stats; }

#define CUMAP_CUDA_TRY(op) \
  if (!p.Check((op), #op)) return false

bool ResidualBatch::Upload(int device,
                           Metric metric,
                           const std::vector<Sample>& samples) {
  const size_t n = samples.size();
  if (n == 0 || n > INT_MAX || device < 0) {
    impl_->count = 0;
    impl_->error = "Invalid geometry batch size or CUDA device";
    return false;
  }
  if (metric == Metric::Reprojection || metric == Metric::RayHomography) {
    for (const auto& s : samples) {
      if ((s.camera < 0 || s.camera > 4) && s.camera != 17) {
        impl_->count = 0;
        impl_->error =
            "Unsupported projection model ID " + std::to_string(s.camera);
        return false;
      }
    }
  }
  const bool reuse =
      impl_->device == device && impl_->capacity >= n && impl_->error.empty();
  if (!reuse) impl_ = std::make_unique<Impl>();
  Impl& p = *impl_;
  DeviceGuard guard;
  CUMAP_CUDA_TRY(guard.Select(device));
  p.stats = {};
  p.stats.reused = reuse;
  if (!reuse) {
    p.device = device;
    size_t capacity = 32;
    while (capacity < n) capacity *= 2;
    CUMAP_CUDA_TRY(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
    CUMAP_CUDA_TRY(cudaEventCreate(&p.begin));
    CUMAP_CUDA_TRY(cudaEventCreate(&p.end));
    CUMAP_CUDA_TRY(cudaMalloc(&p.samples, capacity * sizeof(Sample)));
    CUMAP_CUDA_TRY(cudaMalloc(&p.scores, capacity * sizeof(double)));
    CUMAP_CUDA_TRY(cudaMallocHost(&p.host, capacity * sizeof(double)));
    CUMAP_CUDA_TRY(cudaMalloc(&p.masks, capacity));
    CUMAP_CUDA_TRY(cudaMalloc(&p.votes, 4 * sizeof(unsigned int)));
    p.stats.allocations = 4;
    p.capacity = capacity;
  }
  p.metric = metric;
  p.stats.upload = n * sizeof(Sample);
  CUMAP_CUDA_TRY(cudaMemcpyAsync(p.samples,
                                 samples.data(),
                                 p.stats.upload,
                                 cudaMemcpyHostToDevice,
                                 p.stream));
  // Caller owns pageable host input and may release it as soon as we return.
  CUMAP_CUDA_TRY(cudaStreamSynchronize(p.stream));
  p.count = static_cast<int>(n);
  return true;
}

bool ResidualBatch::Evaluate(const Hypothesis& h, std::vector<double>* errors) {
  Impl& p = *impl_;
  if (p.count <= 0 || !errors) {
    if (p.error.empty())
      p.error = "Geometry batch has no valid input or output";
    return false;
  }
  DeviceGuard guard;
  CUMAP_CUDA_TRY(guard.Select(p.device));
  const int threads = p.count <= 32 ? 32 : p.count <= 128 ? 128 : 256;
  const int blocks = 1 + (p.count - 1) / threads;
  CUMAP_CUDA_TRY(cudaEventRecord(p.begin, p.stream));
  if (p.metric == Metric::Essential) {
    CUMAP_CUDA_TRY(
        cudaMemsetAsync(p.votes, 0, 4 * sizeof(unsigned int), p.stream));
    Vote<<<blocks, threads, 0, p.stream>>>(
        p.samples, p.count, h, p.votes, p.masks);
    CUMAP_CUDA_TRY(cudaGetLastError());
  }
  Score<<<blocks, threads, 0, p.stream>>>(
      p.samples, p.count, h, p.metric, p.votes, p.masks, p.scores);
  CUMAP_CUDA_TRY(cudaGetLastError());
  CUMAP_CUDA_TRY(cudaEventRecord(p.end, p.stream));
  const size_t bytes = p.count * sizeof(double);
  CUMAP_CUDA_TRY(cudaMemcpyAsync(
      p.host, p.scores, bytes, cudaMemcpyDeviceToHost, p.stream));
  CUMAP_CUDA_TRY(cudaStreamSynchronize(p.stream));
  float elapsed = 0;
  CUMAP_CUDA_TRY(cudaEventElapsedTime(&elapsed, p.begin, p.end));
  p.stats.gpu_ms += elapsed;
  p.stats.download += bytes;
  ++p.stats.calls;
  errors->assign(p.host, p.host + p.count);
  return true;
}

#undef CUMAP_CUDA_TRY

}  // namespace cumap::geometry
