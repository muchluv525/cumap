// SPDX-License-Identifier: BSD-3-Clause
#include "cumap/pose/erp_pnp.h"

#include <cuda_runtime.h>

#include <cmath>
#include <exception>
#include <stdexcept>
#include <string>

#include <cunls/common/helper.h>
#include <cunls/common/types.h>
#include <cunls/factor/sized_factor_batch.h>
#include <cunls/minimizer/problem/problem.h>
#include <cunls/minimizer/ransac/ransac_minimizer.h>
#include <cunls/state/se3_state_batch.h>

namespace cumap::pose {
namespace {

using cunls::dvector;
using cunls::LogError;
using cunls::SE3Transform;

static_assert(sizeof(std::array<float, 2>) == sizeof(float2),
              "float2 layout mismatch");
static_assert(sizeof(std::array<float, 3>) == sizeof(float3),
              "float3 layout mismatch");
static_assert(sizeof(std::array<float, 16>) == sizeof(SE3Transform),
              "SE3Transform layout mismatch");

class DeviceGuard {
 public:
  explicit DeviceGuard(int device) {
    THROW_ON_CUDA_ERROR(cudaGetDevice(&previous_));
    if (device != previous_) {
      const cudaError_t err = cudaSetDevice(device);
      if (err != cudaSuccess) {
        cudaGetLastError();  // Clear sticky error from invalid device probe.
        THROW_ON_CUDA_ERROR(err);
      }
    }
  }
  ~DeviceGuard() { cudaSetDevice(previous_); }

 private:
  int previous_ = 0;
};

__device__ __forceinline__ void ErpPoseResidualAndJac(
    const float* __restrict__ T,
    const float* __restrict__ P,
    float ox,
    float oy,
    float W,
    float H,
    float* rOut,
    float (*jPose)[6]) {
  // p_c = R^T * (P - t), T is row-major world_from_cam.
  const float d0 = P[0] - T[3];
  const float d1 = P[1] - T[7];
  const float d2 = P[2] - T[11];
  const float u = T[0] * d0 + T[4] * d1 + T[8] * d2;
  const float v = T[1] * d0 + T[5] * d1 + T[9] * d2;
  const float w = T[2] * d0 + T[6] * d1 + T[10] * d2;

  const float h2 = u * u + w * w;
  const float r2 = h2 + v * v;
  const float h = sqrtf(h2);
  if (h < 1e-6f || r2 < 1e-12f) {
    if (rOut) {
      rOut[0] = 0.0f;
      rOut[1] = 0.0f;
    }
    if (jPose) {
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        jPose[0][i] = 0.0f;
        jPose[1][i] = 0.0f;
      }
    }
    return;
  }

  constexpr float kInvTwoPi = 0.15915494309189533577f;
  constexpr float kInvPi = 0.31830988618379067154f;

  if (rOut) {
    const float theta = atan2f(u, w);
    const float phi = atan2f(-v, h);
    const float px = (theta * kInvTwoPi + 0.5f) * W;
    const float py = (0.5f - phi * kInvPi) * H;
    float dx = px - ox;
    dx -= W * floorf(dx / W + 0.5f);
    rOut[0] = dx;
    rOut[1] = py - oy;
  }

  if (jPose) {
    const float sx = W * kInvTwoPi;
    const float sy = H * kInvPi;
    const float invH2 = 1.0f / h2;
    const float invR2 = 1.0f / r2;
    const float invHR2 = invR2 / h;
    const float a00 = sx * w * invH2;
    const float a01 = 0.0f;
    const float a02 = -sx * u * invH2;
    const float a10 = -sy * u * v * invHR2;
    const float a11 = sy * h * invR2;
    const float a12 = -sy * w * v * invHR2;

    // Right perturbation T * Exp([omega, v]): d/domega = A x p_c, d/dv = -A.
    jPose[0][0] = a01 * w - a02 * v;
    jPose[0][1] = a02 * u - a00 * w;
    jPose[0][2] = a00 * v - a01 * u;
    jPose[0][3] = -a00;
    jPose[0][4] = -a01;
    jPose[0][5] = -a02;

    jPose[1][0] = a11 * w - a12 * v;
    jPose[1][1] = a12 * u - a10 * w;
    jPose[1][2] = a10 * v - a11 * u;
    jPose[1][3] = -a10;
    jPose[1][4] = -a11;
    jPose[1][5] = -a12;
  }
}

__global__ void ErpPoseOnlyKernel(
    const float2* __restrict__ obs,
    const float3* __restrict__ fixed_pts,
    float W,
    float H,
    const int* __restrict__ factor_ids,
    size_t num_factors,
    float const* const* __restrict__ state_pointers,
    float* __restrict__ residuals,
    float* __restrict__ jacobians,
    size_t num_items) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_items) return;
  const size_t f = factor_ids ? static_cast<size_t>(factor_ids[idx])
                              : (idx < num_factors ? idx : idx % num_factors);
  const float* T = state_pointers[idx];
  const float3 fp = fixed_pts[f];
  const float P[3] = {fp.x, fp.y, fp.z};
  const float2 o = obs[f];
  float r[2];
  float jp[2][6];
  ErpPoseResidualAndJac(
      T, P, o.x, o.y, W, H, residuals ? r : nullptr, jacobians ? jp : nullptr);
  if (residuals) {
    residuals[idx * 2 + 0] = r[0];
    residuals[idx * 2 + 1] = r[1];
  }
  if (jacobians) {
    float* jb = jacobians + idx * 12;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      jb[i] = jp[0][i];
      jb[6 + i] = jp[1][i];
    }
  }
}

class ErpPoseOnlyFactorBatch final : public cunls::SizedFactorBatch<2, 6> {
 public:
  ErpPoseOnlyFactorBatch(const float2* obs,
                         const float3* fixed_pts,
                         size_t capacity,
                         float W,
                         float H)
      : SizedFactorBatch(capacity),
        obs_(obs),
        fixed_pts_(fixed_pts),
        W_(W),
        H_(H) {}

  bool Evaluate(float* residuals,
                float* jacobians,
                float const* const* state_pointers,
                cudaStream_t stream,
                const int* factor_ids = nullptr,
                size_t num_factor_ids = 0) const override {
    const size_t nf = NumActiveFactors();
    const size_t ni = num_factor_ids == 0 ? nf : num_factor_ids;
    if (ni == 0 || nf == 0) return true;
    constexpr int kBlock = 256;
    const int grid = static_cast<int>((ni + kBlock - 1) / kBlock);
    ErpPoseOnlyKernel<<<grid, kBlock, 0, stream>>>(obs_,
                                                   fixed_pts_,
                                                   W_,
                                                   H_,
                                                   factor_ids,
                                                   nf,
                                                   state_pointers,
                                                   residuals,
                                                   jacobians,
                                                   ni);
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    return true;
  }

 private:
  const float2* obs_;
  const float3* fixed_pts_;
  float W_, H_;
};

}  // namespace

bool SolveErpPnpRansac(const ErpPnpInput& input, ErpPnpResult* result) {
  if (!result) return false;
  *result = ErpPnpResult{};
  const size_t n = input.obs_xy.size();
  if (n < 16 || input.points_xyz.size() != n || !(input.width > 0.0f) ||
      !(input.height > 0.0f)) {
    result->message = "insufficient or invalid correspondences";
    return false;
  }
  try {
    DeviceGuard guard(input.device);
    dvector<SE3Transform> d_pose(1);
    d_pose.CopyFromHost(
        reinterpret_cast<const SE3Transform*>(&input.init_world_from_cam), 1);
    dvector<float2> d_obs(n);
    d_obs.CopyFromHost(reinterpret_cast<const float2*>(input.obs_xy.data()), n);
    dvector<float3> d_pts(n);
    d_pts.CopyFromHost(reinterpret_cast<const float3*>(input.points_xyz.data()),
                       n);
    dvector<int> d_pose_ids(0, n);

    cunls::SE3StateBatch pose_state(
        reinterpret_cast<const float*>(d_pose.data()), 1);
    pose_state.SetNumActiveStates(1);

    ErpPoseOnlyFactorBatch factor(
        d_obs.data(), d_pts.data(), n, input.width, input.height);
    factor.SetNumActiveFactors(n);

    cunls::Problem problem;
    problem.AddStateBatch(&pose_state);
    problem.AddFactorBatch(&factor, nullptr, {&pose_state}, d_pose_ids.data());

    cunls::RansacLevenbergMarquardtMinimizerOptions opts;
    opts.base_options.hypotheses_per_round = input.hypotheses_per_round;
    opts.base_options.max_rounds = input.max_rounds;
    opts.base_options.sample_size = 4;
    opts.base_options.confidence = input.confidence;
    opts.base_options.default_inlier_threshold = input.inlier_threshold;
    opts.base_options.scoring = cunls::RansacScoring::kMSAC;
    opts.base_options.hypothesis_iterations = 6;
    opts.base_options.final_iterations = 15;
    opts.base_options.linear_solver = cunls::RansacLinearSolverType::kLDLT;
    opts.base_options.require_informative_inliers = true;

    cunls::RansacLevenbergMarquardtMinimizer minimizer(opts);
    const cunls::MinimizerSummary summary =
        minimizer.Minimize(nullptr, problem);
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(nullptr));

    const auto& stats = minimizer.Statistics();
    result->num_inliers = stats.num_inliers;
    result->inlier_ratio = stats.inlier_ratio;
    result->num_rounds = stats.num_rounds;
    result->message = summary.message;

    d_pose.CopyToHost(
        reinterpret_cast<SE3Transform*>(&result->world_from_cam), 1);
    const uint8_t* d_mask = minimizer.InlierMask(0);
    const size_t mask_sz = minimizer.InlierMaskSize(0);
    if (d_mask != nullptr && mask_sz == n) {
      result->inlier_mask.resize(n);
      THROW_ON_CUDA_ERROR(cudaMemcpy(
          result->inlier_mask.data(), d_mask, n, cudaMemcpyDeviceToHost));
      result->ok = true;
    } else {
      result->message = "missing inlier mask from cuNLS RANSAC";
    }
    return result->ok;
  } catch (const std::exception& e) {
    result->ok = false;
    result->message = e.what();
    return false;
  }
}

}  // namespace cumap::pose
