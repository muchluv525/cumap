// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "colmap/estimators/bundle_adjustment.h"
#include "colmap/estimators/pose.h"

#include "cumap/runtime/runtime.h"

namespace colmap {
std::unique_ptr<BundleAdjuster> CreateCuMapBundleAdjuster(
    const BundleAdjustmentOptions&,
    const BundleAdjustmentConfig&,
    Reconstruction&);
bool RefineCuMapPose(const AbsolutePoseRefinementOptions&,
                     const std::vector<char>&,
                     const std::vector<Eigen::Vector2d>&,
                     const std::vector<Eigen::Vector3d>&,
                     Rigid3d*,
                     Camera*,
                     cumap::Scope&);
bool EstimateCuMapErpAbsolutePose(const std::vector<Eigen::Vector2d>& points2D,
                                  const std::vector<Eigen::Vector3d>& points3D,
                                  const Camera& camera,
                                  const Rigid3d& init_cam_from_world,
                                  double max_error_px,
                                  double confidence,
                                  Rigid3d* cam_from_world,
                                  size_t* num_inliers,
                                  float* inlier_ratio,
                                  std::vector<char>* inlier_mask);
}  // namespace colmap
