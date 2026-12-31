// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cfloat>
#include <cmath>

#include "cumap/factors/fisheye.cuh"
#include "cumap/solver/solve_session.h"
#include <cuda_runtime.h>

namespace cumap::pixel {

// cuNLS Schur requires every retained block touching a landmark to share
// tangent dimension 3, 6 or 9. Mask inactive/padding columns both here and in
// Plus. The LM diagonal floor makes their step zero. No prior is added.
constexpr int kRetained = 9;
constexpr int kPose = 13;   // R|t (row-major), then active mask.
constexpr int kCamera = 9;  // Up to 8 native parameters, then active mask.

template <Model M>
constexpr bool kExtended = Layout(M).Extended();

template <Model M, bool Rig>
constexpr int kStride = 21 + (Rig ? kRetained : 0) +
                        (kExtended<M> ? kRetained : 0);

__host__ __device__ inline void Rotate(const float* t,
                                       const float* p,
                                       float* q) {
  for (int i = 0; i < 3; ++i) {
    q[i] = t[4 * i] * p[0] + t[4 * i + 1] * p[1] + t[4 * i + 2] * p[2];
  }
}

// Product manifold with R' = Exp(w) R, t' = t + dt. Rotation updates
// never translate a fixed component of COLMAP's scale anchor.
__host__ __device__ inline void PosePlus(const float* t,
                                         const float* d,
                                         float* out) {
  const int mask = static_cast<int>(t[12]);
  if (mask & 1) {
    const float x = d[0], y = d[1], z = d[2];
    const float sq = x * x + y * y + z * z;
    const float th = sqrtf(sq);
    const float a = sq < 1e-4f ? 1 - sq / 6 : sinf(th) / th;
    const float b = sq < 1e-4f ? 0.5f - sq / 24 : (1 - cosf(th)) / sq;
    for (int i = 0; i < 3; ++i) {
      const float u = t[i], v = t[i + 4], w = t[i + 8];
      const float dx = y * w - z * v;
      const float dy = z * u - x * w;
      const float dz = x * v - y * u;
      out[i] = u + a * dx + b * (y * dz - z * dy);
      out[i + 4] = v + a * dy + b * (z * dx - x * dz);
      out[i + 8] = w + a * dz + b * (x * dy - y * dx);
    }
  } else {
    for (int i = 0; i < 12; ++i) out[i] = t[i];
  }
  for (int i = 0; i < 3; ++i) {
    out[4 * i + 3] = t[4 * i + 3] + ((mask & (2 << i)) ? d[3 + i] : 0);
  }
  out[12] = t[12];
}

__host__ __device__ inline void CameraPlus(const float* k,
                                           const float* d,
                                           float* out) {
  const int mask = static_cast<int>(k[8]);
  for (int i = 0; i < 8; ++i) {
    out[i] = k[i] + ((mask & (1 << i)) ? d[i] : 0);
  }
  out[8] = k[8];
}

// For a row gradient g in the transformed frame, return [Rp x g, g]
// and pass R^T g to the preceding link. rp excludes translation.
__host__ __device__ inline void Chain(const float* t,
                                      const float* rp,
                                      const float* g,
                                      float* j,
                                      float* input_grad) {
  const int mask = static_cast<int>(t[12]);
  if (mask & 1) {
    j[0] = rp[1] * g[2] - rp[2] * g[1];
    j[1] = rp[2] * g[0] - rp[0] * g[2];
    j[2] = rp[0] * g[1] - rp[1] * g[0];
  }
  for (int i = 0; i < 3; ++i) {
    if (mask & (2 << i)) j[i + 3] = g[i];
    input_grad[i] = g[0] * t[i] + g[1] * t[i + 4] + g[2] * t[i + 8];
  }
}

// Two rows, each ordered [rig_from_world, intrinsics, landmark,
// optional cam_from_rig, optional second intrinsics block].
template <Model M, bool Rig>
__host__ __device__ inline void Evaluate(const float* t,
                                         const float* k,
                                         const float* p,
                                         const float* e,
                                         float ox,
                                         float oy,
                                         float* r,
                                         float* j,
                                         const float* extra = nullptr) {
  constexpr int stride = kStride<M, Rig>;
  constexpr bool two_f = M == Model::Pinhole || M == Model::OpenCV;
  constexpr int cx = two_f ? 2 : 1;
  constexpr bool radial =
      M == Model::SimpleRadial || M == Model::Radial || M == Model::OpenCV;
  constexpr bool k2_present = M == Model::Radial || M == Model::OpenCV;
  constexpr bool tangential = M == Model::OpenCV;
  float rp[3], rig[3], cam[3];
  [[maybe_unused]] float er[3];
  Rotate(t, p, rp);
  for (int i = 0; i < 3; ++i) rig[i] = rp[i] + t[4 * i + 3];
  if constexpr (Rig) {
    Rotate(e, rig, er);
    for (int i = 0; i < 3; ++i) cam[i] = er[i] + e[4 * i + 3];
  } else {
    for (int i = 0; i < 3; ++i) cam[i] = rig[i];
  }
  if (j) {
    for (int i = 0; i < 2 * stride; ++i) j[i] = 0;
  }
  if constexpr (M == Model::Equirectangular) {
    const float cu = cam[0], cv = cam[1], cw = cam[2];
    const float h2 = cu * cu + cw * cw;
    const float r2 = h2 + cv * cv;
    const float h = sqrtf(h2);
    if (h < 1e-6f || r2 < 1e-12f) {
      if (r) r[0] = r[1] = 0;
      return;
    }
    constexpr float kInvTwoPi = 0.15915494309189533577f;
    constexpr float kInvPi = 0.31830988618379067154f;
    const float W = k[0], H = k[1];
    if (r) {
      const float theta = atan2f(cu, cw);
      const float phi = atan2f(-cv, h);
      const float px = (theta * kInvTwoPi + 0.5f) * W;
      const float py = (0.5f - phi * kInvPi) * H;
      float dx = px - ox;
      dx -= W * floorf(dx / W + 0.5f);
      r[0] = dx;
      r[1] = py - oy;
    }
    if (!j) return;
    const float sx = W * kInvTwoPi;
    const float sy = H * kInvPi;
    const float inv_h2 = 1.0f / h2;
    const float inv_r2 = 1.0f / r2;
    const float inv_hr2 = inv_r2 / h;
    const float g0[3] = {sx * cw * inv_h2, 0.0f, -sx * cu * inv_h2};
    const float g1[3] = {
        -sy * cu * cv * inv_hr2, sy * h * inv_r2, -sy * cw * cv * inv_hr2};
    for (int row = 0; row < 2; ++row) {
      float* jr = j + row * stride;
      const float* g = row ? g1 : g0;
      if constexpr (Rig) {
        float back[3];
        Chain(e, er, g, jr + 21, back);
        Chain(t, rp, back, jr, jr + 18);
      } else {
        Chain(t, rp, g, jr, jr + 18);
      }
    }
    return;
  }
  // COLMAP's HasProjectableDepth is evaluated in double. Its pixel
  // reprojection functor zeroes both rows if the projection fails.
  if (cam[2] < static_cast<float>(DBL_EPSILON)) {
    if (r) r[0] = r[1] = 0;
    return;
  }
  constexpr bool fisheye = IsFisheye(M);
  if constexpr (fisheye) {
    [[maybe_unused]] float params[16];
    const float* intrinsics = k;
    if constexpr (kExtended<M>) {
      for (int i = 0; i < 8; ++i) {
        params[i] = k[i];
        params[i + 8] = extra[i];
      }
      intrinsics = params;
    }
    float grad[6], jk[32] = {};
    ProjectFisheye<M>(cam, intrinsics, ox, oy, r, j ? grad : nullptr, jk);
    if (!j) return;
    for (int row = 0; row < 2; ++row) {
      float* jr = j + row * stride;
      const float* g = grad + row * 3;
      if constexpr (Rig) {
        float back[3];
        Chain(e, er, g, jr + 21, back);
        Chain(t, rp, back, jr, jr + 18);
      } else {
        Chain(t, rp, g, jr, jr + 18);
      }
      for (int i = 0; i < 8; ++i) {
        if (static_cast<int>(k[8]) & (1 << i))
          jr[kRetained + i] = jk[16 * row + i];
        if constexpr (kExtended<M>) {
          if (static_cast<int>(extra[8]) & (1 << i))
            jr[stride - kRetained + i] = jk[16 * row + 8 + i];
        }
      }
    }
    return;
  }
  const float u = cam[0] / cam[2], v = cam[1] / cam[2];
  const float u2 = u * u, v2 = v * v, uv = u * v, s = u2 + v2;
  const float k1 = radial ? k[cx + 2] : 0;
  const float k2 = k2_present ? k[cx + 3] : 0;
  const float p1 = tangential ? k[6] : 0;
  const float p2 = tangential ? k[7] : 0;
  const float a = 1 + s * (k1 + s * k2);
  const float xu = u * a + 2 * p1 * uv + p2 * (s + 2 * u2);
  const float yv = v * a + 2 * p2 * uv + p1 * (s + 2 * v2);
  const float fx = k[0], fy = k[two_f ? 1 : 0];
  if (r) {
    r[0] = fx * xu + (k[cx] - ox);
    r[1] = fy * yv + (k[cx + 1] - oy);
  }
  if (!j) return;

  const float b = 2 * (k1 + 2 * k2 * s);
  const float xy = uv * b + 2 * (p1 * u + p2 * v);
  const float xx = a + u2 * b + 2 * p1 * v + 6 * p2 * u;
  const float yy = a + v2 * b + 2 * p2 * u + 6 * p1 * v;
  for (int row = 0; row < 2; ++row) {
    float* jr = j + row * stride;
    const float f = row ? fy : fx;
    const float du = f * (row ? xy : xx) / cam[2];
    const float dv = f * (row ? yy : xy) / cam[2];
    const float g[3] = {du, dv, -(du * u + dv * v)};
    if constexpr (Rig) {
      float back[3];
      Chain(e, er, g, jr + 21, back);
      Chain(t, rp, back, jr, jr + 18);
    } else {
      Chain(t, rp, g, jr, jr + 18);
    }
    float* jk = jr + kRetained;
    jk[two_f ? row : 0] = row ? yv : xu;
    jk[cx + row] = 1;
    if constexpr (radial) jk[cx + 2] = f * (row ? v : u) * s;
    if constexpr (k2_present) jk[cx + 3] = jk[cx + 2] * s;
    if constexpr (tangential) {
      jk[6] = f * (row ? s + 2 * v2 : 2 * uv);
      jk[7] = f * (row ? 2 * uv : s + 2 * u2);
    }
    const int mask = static_cast<int>(k[8]);
    for (int i = 0; i < 8; ++i) {
      if (!(mask & (1 << i))) jk[i] = 0;
    }
  }
}

}  // namespace cumap::pixel
