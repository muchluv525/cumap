// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cmath>

#include "cumap/solver/solve_session.h"
#include <cuda_runtime.h>

namespace cumap::pixel {

// In THIN_PRISM_FISHEYE the two tangential coefficients split k1,k2
// from k3,k4. All other radial polynomials have contiguous coefficients.
template <Model M>
__host__ __device__ constexpr int FisheyeRadialIndex(int i) {
  if constexpr (M == Model::SimpleRadialFisheye || M == Model::RadialFisheye) {
    return 3 + i;
  } else if constexpr (M == Model::ThinPrismFisheye) {
    return 4 + i + (i >= 2 ? 2 : 0);
  } else {
    return 4 + i;
  }
}

// Positive-depth input. The caller zeroes the two Jacobian rows, then masks
// the native intrinsic columns and propagates grad through the pose chain.
template <Model M>
__host__ __device__ inline void ProjectFisheye(const float* cam,
                                               const float* k,
                                               float ox,
                                               float oy,
                                               float* r,
                                               float* grad,
                                               float* intrinsics) {
  constexpr bool thin = M == Model::ThinPrismFisheye;
  constexpr bool radtan = M == Model::RadTanThinPrismFisheye;
  constexpr bool single = M == Model::SimpleFisheye ||
                          M == Model::SimpleRadialFisheye ||
                          M == Model::RadialFisheye;
  constexpr int cx = single ? 1 : 2;
  constexpr int num_radial = radtan                              ? 6
                             : thin || M == Model::OpenCVFisheye ? 4
                             : M == Model::RadialFisheye         ? 2
                             : M == Model::SimpleRadialFisheye   ? 1
                                                                 : 0;
  static_assert(num_radial || M == Model::SimpleFisheye || M == Model::Fisheye);

  // atan2 avoids dividing by a near-zero depth. On the optical axis any
  // unit radial direction gives the same limiting derivative, I / z.
  const float z = cam[2];
  const float rho = hypotf(cam[0], cam[1]);
  const float nx = rho > 0 ? cam[0] / rho : 1.0f;
  const float ny = rho > 0 ? cam[1] / rho : 0.0f;
  const float theta = atan2f(rho, z);
  const float u = theta * nx, v = theta * ny;
  const float t = u * u + v * v;

  // Evaluate A(t) = 1 + k1 t + ... and its derivative together.
  float a = 0, da = 0;
  for (int i = num_radial - 1; i >= 0; --i) {
    da = da * t + a;
    a = a * t + k[FisheyeRadialIndex<M>(i)];
  }
  da = da * t + a;
  a = a * t + 1;

  // THIN_PRISM adds its corrections in the equidistant plane. RAD_TAN
  // applies them after radial distortion and swaps the tangential order.
  [[maybe_unused]] constexpr int px = radtan ? 10 : 7;
  [[maybe_unused]] constexpr int py = radtan ? 11 : 6;
  const float x = radtan ? a * u : u;
  const float y = radtan ? a * v : v;
  [[maybe_unused]] const float s = x * x + y * y;
  float dx = a * u, dy = a * v;
  if constexpr (thin || radtan) {
    const float dot2 = 2 * (k[px] * x + k[py] * y);
    dx += x * dot2 + s * (k[px] + (radtan ? k[12] + s * k[13] : k[10]));
    dy += y * dot2 + s * (k[py] + (radtan ? k[14] + s * k[15] : k[11]));
  }

  const float fx = k[0], fy = k[single ? 0 : 1];
  if (r) {
    r[0] = fx * dx + (k[cx] - ox);
    r[1] = fy * dy + (k[cx + 1] - oy);
  }
  if (!grad) return;

  // In the XY plane the equidistant map scales radial displacements by
  // d(theta)/d(rho) and tangential displacements by theta/rho.
  const float inv_d2 = 1.0f / (rho * rho + z * z);
  const float dr = z * inv_d2;
  const float dt = rho > 0 ? theta / rho : 1.0f / z;
  const float xx = dr * nx * nx + dt * ny * ny;
  const float yy = dr * ny * ny + dt * nx * nx;
  const float xy = (dr - dt) * nx * ny;

  for (int row = 0; row < 2; ++row) {
    const float f = row ? fy : fx;
    float* jk = intrinsics + 16 * row;
    jk[single ? 0 : row] = row ? dy : dx;
    jk[cx + row] = 1;

    // Pull the image row back through the tangential and prism terms.
    float tx = 0, ty = 0;
    if constexpr (thin || radtan) {
      constexpr int first = radtan ? 12 : 10;
      const int prism = first + (radtan ? 2 : 1) * row;
      jk[px] = f * (row ? 2 * x * y : s + 2 * x * x);
      jk[py] = f * (row ? s + 2 * y * y : 2 * x * y);
      jk[prism] = f * s;
      if constexpr (radtan) jk[prism + 1] = f * s * s;
      const float dp = k[prism] + (radtan ? 2 * s * k[prism + 1] : 0);
      const float cross = 2 * (k[px] * y + k[py] * x);
      tx = (row ? cross : 6 * k[px] * x + 2 * k[py] * y) + 2 * x * dp;
      ty = (row ? 2 * k[px] * x + 6 * k[py] * y : cross) + 2 * y * dp;
    }

    const float bx = (row == 0 ? 1.0f : 0.0f) + (radtan ? tx : 0);
    const float by = (row == 1 ? 1.0f : 0.0f) + (radtan ? ty : 0);
    const float dot = bx * u + by * v;
    float coeff = f * dot;
    for (int i = 0; i < num_radial; ++i) {
      coeff *= t;
      jk[FisheyeRadialIndex<M>(i)] = coeff;
    }

    // D(A(t) [u,v]) = A I + 2 A' [u,v]^T [u,v].
    const float du = f * (a * bx + 2 * da * dot * u + (thin ? tx : 0));
    const float dv = f * (a * by + 2 * da * dot * v + (thin ? ty : 0));
    grad[3 * row] = du * xx + dv * xy;
    grad[3 * row + 1] = du * xy + dv * yy;
    grad[3 * row + 2] = -(du * cam[0] + dv * cam[1]) * inv_d2;
  }
}

}  // namespace cumap::pixel
