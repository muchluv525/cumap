// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/sfm/incremental_triangulator.h"

#include "colmap/estimators/triangulation.h"
#include "colmap/scene/projection.h"
#include "colmap/util/hash_containers.h"

#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace colmap {
namespace {

bool TriangulateTrack(
    const EstimateTriangulationOptions& options,
    const std::vector<IncrementalTriangulator::CorrData>& corrs_data,
    std::vector<char>& inlier_mask,
    Eigen::Vector3d& xyz) {
  std::vector<Eigen::Vector2d> points;
  points.resize(corrs_data.size());
  std::vector<Rigid3d> cams_from_world;
  cams_from_world.resize(corrs_data.size());
  std::vector<Camera const*> cameras;
  cameras.resize(corrs_data.size());
  for (size_t i = 0; i < corrs_data.size(); ++i) {
    const auto& corr_data = corrs_data[i];
    points[i] = corr_data.point2D->xy;
    cams_from_world[i] = corr_data.image->CamFromWorld();
    cameras[i] = corr_data.camera;
  }

  // Enforce exhaustive sampling for small track lengths.
  EstimateTriangulationOptions options_(options);
  const size_t kExhaustiveSamplingThreshold = 15;
  if (points.size() <= kExhaustiveSamplingThreshold) {
    options_.ransac_options.min_num_trials = NChooseK(points.size(), 2);
  }

  return EstimateTriangulation(
      options_, points, cams_from_world, cameras, &inlier_mask, &xyz);
}

}  // namespace

bool IncrementalTriangulator::Options::Check() const {
  CHECK_OPTION_GE(max_transitivity, 0);
  CHECK_OPTION_GT(create_max_angle_error, 0);
  CHECK_OPTION_GT(continue_max_angle_error, 0);
  CHECK_OPTION_GT(merge_max_reproj_error, 0);
  CHECK_OPTION_GT(complete_max_reproj_error, 0);
  CHECK_OPTION_GE(complete_max_transitivity, 0);
  CHECK_OPTION_GT(re_max_angle_error, 0);
  CHECK_OPTION_IN(re_min_ratio, 0, 1);
  CHECK_OPTION_GE(re_max_trials, 0);
  CHECK_OPTION_GT(min_angle, 0);
  CHECK_OPTION_GE(random_seed, -1);
  return true;
}

IncrementalTriangulator::IncrementalTriangulator(
    std::shared_ptr<const CorrespondenceGraph> correspondence_graph,
    Reconstruction& reconstruction,
    std::shared_ptr<ObservationManager> obs_manager)
    : correspondence_graph_(std::move(correspondence_graph)),
      reconstruction_(reconstruction),
      obs_manager_(std::move(obs_manager)) {
  if (!obs_manager_) {
    obs_manager_ = std::make_shared<ObservationManager>(reconstruction_,
                                                        correspondence_graph_);
  }
}

size_t IncrementalTriangulator::TriangulateImage(const Options& options,
                                                 const image_t image_id) {
  THROW_CHECK(options.Check());

  size_t num_tris = 0;

  ClearCaches();

  const Image& image = reconstruction_.Image(image_id);
  if (!image.HasPose()) {
    return num_tris;
  }

  if (HasCameraBogusParams(options, *image.CameraPtr())) {
    return num_tris;
  }

  // Correspondence data for reference observation in given image. We iterate
  // over all observations of the image and each observation once becomes
  // the reference correspondence.
  CorrData ref_corr_data;
  ref_corr_data.image_id = image_id;
  ref_corr_data.image = &image;
  ref_corr_data.camera = image.CameraPtr();

  // Container for correspondences from reference observation to other images.
  std::vector<CorrData> corrs_data;

  // Try to triangulate all image observations.
  for (point2D_t point2D_idx = 0; point2D_idx < image.NumPoints2D();
       ++point2D_idx) {
    const size_t num_triangulated =
        Find(options,
             image_id,
             point2D_idx,
             static_cast<size_t>(options.max_transitivity),
             &corrs_data);
    if (corrs_data.empty()) {
      continue;
    }

    const Point2D& point2D = image.Point2D(point2D_idx);
    ref_corr_data.point2D_idx = point2D_idx;
    ref_corr_data.point2D = &point2D;

    if (num_triangulated == 0) {
      corrs_data.push_back(ref_corr_data);
      num_tris += Create(options, corrs_data);
    } else {
      // Continue correspondences to existing 3D points.
      num_tris += Continue(options, ref_corr_data, corrs_data);
      // Create points from correspondences that are not continued.
      corrs_data.push_back(ref_corr_data);
      num_tris += Create(options, corrs_data);
    }
  }

  return num_tris;
}

size_t IncrementalTriangulator::CompleteImage(const Options& options,
                                              const image_t image_id) {
  THROW_CHECK(options.Check());

  size_t num_tris = 0;

  ClearCaches();

  const Image& image = reconstruction_.Image(image_id);
  if (!image.HasPose()) {
    return num_tris;
  }

  const Camera& camera = *image.CameraPtr();
  if (HasCameraBogusParams(options, camera)) {
    return num_tris;
  }

  // Setup estimation options.
  EstimateTriangulationOptions tri_options;
  tri_options.min_tri_angle = DegToRad(options.min_angle);
  tri_options.residual_type =
      TriangulationEstimator::ResidualType::REPROJECTION_ERROR;
  tri_options.ransac_options.max_error = options.complete_max_reproj_error;
  tri_options.ransac_options.random_seed = options.random_seed;

  // Correspondence data for reference observation in given image. We iterate
  // over all observations of the image and each observation once becomes
  // the reference correspondence.
  CorrData ref_corr_data;
  ref_corr_data.image_id = image_id;
  ref_corr_data.image = &image;
  ref_corr_data.camera = &camera;

  // Container for correspondences from reference observation to other images.
  std::vector<CorrData> corrs_data;

  for (point2D_t point2D_idx = 0; point2D_idx < image.NumPoints2D();
       ++point2D_idx) {
    const Point2D& point2D = image.Point2D(point2D_idx);
    if (point2D.HasPoint3D()) {
      // Complete existing track.
      num_tris += Complete(options, point2D.point3D_id);
      continue;
    }

    if (options.ignore_two_view_tracks &&
        correspondence_graph_->IsTwoViewObservation(image_id, point2D_idx)) {
      continue;
    }

    const size_t num_triangulated =
        Find(options,
             image_id,
             point2D_idx,
             static_cast<size_t>(options.max_transitivity),
             &corrs_data);
    if (num_triangulated || corrs_data.empty()) {
      continue;
    }

    ref_corr_data.point2D = &point2D;
    ref_corr_data.point2D_idx = point2D_idx;
    corrs_data.push_back(ref_corr_data);

    // Estimate triangulation.
    Eigen::Vector3d xyz;
    std::vector<char> inlier_mask;
    if (!TriangulateTrack(tri_options, corrs_data, inlier_mask, xyz)) {
      continue;
    }

    // Add inliers to estimated track.
    Track track;
    track.Reserve(corrs_data.size());
    for (size_t i = 0; i < inlier_mask.size(); ++i) {
      if (inlier_mask[i]) {
        const CorrData& corr_data = corrs_data[i];
        track.AddElement(corr_data.image_id, corr_data.point2D_idx);
        num_tris += 1;
      }
    }

    const point3D_t point3D_id = obs_manager_->AddPoint3D(xyz, track);
    modified_point3D_ids_.insert(point3D_id);
  }

  return num_tris;
}

size_t IncrementalTriangulator::CompleteTracks(
    const Options& options, const FlatHashSet<point3D_t>& point3D_ids) {
  THROW_CHECK(options.Check());

  size_t num_completed = 0;

  ClearCaches();

  for (const point3D_t point3D_id : point3D_ids) {
    num_completed += Complete(options, point3D_id);
  }

  return num_completed;
}

size_t IncrementalTriangulator::CompleteAllTracks(const Options& options) {
  THROW_CHECK(options.Check());

  size_t num_completed = 0;

  ClearCaches();

#ifdef _OPENMP
  const FlatHashSet<point3D_t> all_ids = reconstruction_.Point3DIds();
  if (all_ids.size() >= 1024) {
    std::vector<point3D_t> ids(all_ids.begin(), all_ids.end());
    FlatHashMap<image_t, Rigid3d> cached_poses;
    cached_poses.reserve(reconstruction_.NumRegImages() * 2);
    FlatHashMap<camera_t, bool> cam_bogus;
    for (const frame_t fid : reconstruction_.RegFrameIds()) {
      for (const data_t& did : reconstruction_.Frame(fid).ImageIds()) {
        const Image& im = reconstruction_.Image(did.id);
        cached_poses.emplace(did.id, im.CamFromWorld());
        const Camera& cam = *im.CameraPtr();
        if (cam_bogus.find(cam.camera_id) == cam_bogus.end()) {
          cam_bogus.emplace(cam.camera_id, HasCameraBogusParams(options, cam));
        }
      }
    }
    const double max_sq_err =
        options.complete_max_reproj_error * options.complete_max_reproj_error;
    const int n = static_cast<int>(ids.size());
    const int num_threads = std::max(1, std::min(4, omp_get_max_threads()));
    std::vector<std::vector<point3D_t>> tls(num_threads);
#pragma omp parallel num_threads(num_threads)
    {
      auto& local_cands = tls[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 256)
      for (int idx = 0; idx < n; ++idx) {
        const point3D_t pid = ids[static_cast<size_t>(idx)];
        const Point3D& pt = reconstruction_.Point3D(pid);
        bool has_cand = false;
        for (const TrackElement& el : pt.track.Elements()) {
          const auto corr_range = correspondence_graph_->FindCorrespondences(
              el.image_id, el.point2D_idx);
          for (const auto* corr = corr_range.beg; corr < corr_range.end;
               ++corr) {
            const Image& im = reconstruction_.Image(corr->image_id);
            if (!im.HasPose()) continue;
            const Point2D& p2d = im.Point2D(corr->point2D_idx);
            if (p2d.HasPoint3D()) continue;
            const Camera& cam = *im.CameraPtr();
            if (cam_bogus.at(cam.camera_id)) continue;
            if (CalculateSquaredReprojectionError(
                    p2d.xy, pt.xyz, cached_poses.at(corr->image_id), cam) <=
                max_sq_err) {
              has_cand = true;
              break;
            }
          }
          if (has_cand) break;
        }
        if (has_cand) {
          local_cands.push_back(pid);
        }
      }
    }
    std::vector<point3D_t> candidates;
    for (const auto& v : tls) {
      candidates.insert(candidates.end(), v.begin(), v.end());
    }
    std::sort(candidates.begin(), candidates.end());
    for (const point3D_t pid : candidates) {
      num_completed += Complete(options, pid);
    }
    return num_completed;
  }
#endif

  for (const point3D_t point3D_id : reconstruction_.Point3DIds()) {
    num_completed += Complete(options, point3D_id);
  }

  return num_completed;
}

size_t IncrementalTriangulator::MergeTracks(
    const Options& options, const FlatHashSet<point3D_t>& point3D_ids) {
  THROW_CHECK(options.Check());

  size_t num_merged = 0;

  ClearCaches();

  for (const point3D_t point3D_id : point3D_ids) {
    num_merged += Merge(options, point3D_id);
  }

  return num_merged;
}

size_t IncrementalTriangulator::MergeAllTracks(const Options& options) {
  THROW_CHECK(options.Check());

  size_t num_merged = 0;

  ClearCaches();

#ifdef _OPENMP
  const FlatHashSet<point3D_t> all_ids = reconstruction_.Point3DIds();
  if (all_ids.size() >= 1024) {
    std::vector<point3D_t> ids(all_ids.begin(), all_ids.end());
    FlatHashMap<image_t, Rigid3d> cached_poses;
    cached_poses.reserve(reconstruction_.NumRegImages() * 2);
    for (const frame_t fid : reconstruction_.RegFrameIds()) {
      for (const data_t& did : reconstruction_.Frame(fid).ImageIds()) {
        cached_poses.emplace(did.id,
                             reconstruction_.Image(did.id).CamFromWorld());
      }
    }
    const double max_sq_err =
        options.merge_max_reproj_error * options.merge_max_reproj_error;
    const int n = static_cast<int>(ids.size());
    const int num_threads = std::max(1, std::min(4, omp_get_max_threads()));
    std::vector<std::vector<point3D_t>> tls(num_threads);
#pragma omp parallel num_threads(num_threads)
    {
      auto& local_cands = tls[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 256)
      for (int idx = 0; idx < n; ++idx) {
        const point3D_t pid = ids[static_cast<size_t>(idx)];
        const Point3D& pt = reconstruction_.Point3D(pid);
        bool has_cand = false;
        for (const TrackElement& el : pt.track.Elements()) {
          const auto corr_range = correspondence_graph_->FindCorrespondences(
              el.image_id, el.point2D_idx);
          for (const auto* corr = corr_range.beg; corr < corr_range.end;
               ++corr) {
            const Image& im = reconstruction_.Image(corr->image_id);
            if (!im.HasPose()) continue;
            const Point2D& cp2d = im.Point2D(corr->point2D_idx);
            if (!cp2d.HasPoint3D() || cp2d.point3D_id <= pid) continue;
            const Point3D& cpt = reconstruction_.Point3D(cp2d.point3D_id);
            const Eigen::Vector3d merged_xyz =
                (pt.track.Length() * pt.xyz + cpt.track.Length() * cpt.xyz) /
                (pt.track.Length() + cpt.track.Length());
            bool ok = true;
            for (const Track* tr : {&pt.track, &cpt.track}) {
              for (const auto& te : tr->Elements()) {
                const Image& ti = reconstruction_.Image(te.image_id);
                if (CalculateSquaredReprojectionError(
                        ti.Point2D(te.point2D_idx).xy,
                        merged_xyz,
                        cached_poses.at(te.image_id),
                        *ti.CameraPtr()) > max_sq_err) {
                  ok = false;
                  break;
                }
              }
              if (!ok) break;
            }
            if (ok) {
              has_cand = true;
              break;
            }
          }
          if (has_cand) break;
        }
        if (has_cand) {
          local_cands.push_back(pid);
        }
      }
    }
    std::vector<point3D_t> candidates;
    for (const auto& v : tls) {
      candidates.insert(candidates.end(), v.begin(), v.end());
    }
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()),
                     candidates.end());
    for (const point3D_t pid : candidates) {
      num_merged += Merge(options, pid);
    }
    return num_merged;
  }
#endif

  for (const point3D_t point3D_id : reconstruction_.Point3DIds()) {
    num_merged += Merge(options, point3D_id);
  }

  return num_merged;
}

size_t IncrementalTriangulator::Retriangulate(const Options& options) {
  THROW_CHECK(options.Check());

  size_t num_tris = 0;

  ClearCaches();

  Options re_options = options;
  re_options.continue_max_angle_error = options.re_max_angle_error;

  FeatureMatches matches;
  for (const auto& image_pair : obs_manager_->ImagePairs()) {
    // Only perform retriangulation for under-reconstructed image pairs.
    const double tri_ratio =
        static_cast<double>(image_pair.second.num_tri_corrs) /
        static_cast<double>(image_pair.second.num_total_corrs);
    if (tri_ratio >= options.re_min_ratio) {
      continue;
    }

    // Check if images are registered yet.

    const auto [image_id1, image_id2] = PairIdToImagePair(image_pair.first);

    const Image& image1 = reconstruction_.Image(image_id1);
    if (!image1.HasPose()) {
      continue;
    }

    const Image& image2 = reconstruction_.Image(image_id2);
    if (!image2.HasPose()) {
      continue;
    }

    // Only perform retriangulation for a maximum number of trials.

    int& num_re_trials = re_num_trials_[image_pair.first];
    if (num_re_trials >= options.re_max_trials) {
      continue;
    }
    num_re_trials += 1;

    const Camera& camera1 = *image1.CameraPtr();
    const Camera& camera2 = *image2.CameraPtr();
    if (HasCameraBogusParams(options, camera1) ||
        HasCameraBogusParams(options, camera2)) {
      continue;
    }

    // Find correspondences and perform retriangulation.

    correspondence_graph_->ExtractMatchesBetweenImages(
        image_id1, image_id2, matches);

    for (const auto& match : matches) {
      const Point2D& point2D1 = image1.Point2D(match.point2D_idx1);
      const Point2D& point2D2 = image2.Point2D(match.point2D_idx2);

      // Two cases are possible here: both points belong to the same 3D point
      // or to different 3D points. In the former case, there is nothing
      // to do. In the latter case, we do not attempt retriangulation,
      // as retriangulated correspondences are very likely bogus and
      // would therefore destroy both 3D points if merged.
      if (point2D1.HasPoint3D() && point2D2.HasPoint3D()) {
        continue;
      }

      CorrData corr_data1;
      corr_data1.image_id = image_id1;
      corr_data1.point2D_idx = match.point2D_idx1;
      corr_data1.image = &image1;
      corr_data1.camera = &camera1;
      corr_data1.point2D = &point2D1;

      CorrData corr_data2;
      corr_data2.image_id = image_id2;
      corr_data2.point2D_idx = match.point2D_idx2;
      corr_data2.image = &image2;
      corr_data2.camera = &camera2;
      corr_data2.point2D = &point2D2;

      if (point2D1.HasPoint3D() && !point2D2.HasPoint3D()) {
        const std::vector<CorrData> corrs_data1 = {corr_data1};
        num_tris += Continue(re_options, corr_data2, corrs_data1);
      } else if (!point2D1.HasPoint3D() && point2D2.HasPoint3D()) {
        const std::vector<CorrData> corrs_data2 = {corr_data2};
        num_tris += Continue(re_options, corr_data1, corrs_data2);
      } else if (!point2D1.HasPoint3D() && !point2D2.HasPoint3D()) {
        const std::vector<CorrData> corrs_data = {corr_data1, corr_data2};
        // Do not use larger triangulation threshold as this causes
        // significant drift when creating points (options vs. re_options).
        num_tris += Create(options, corrs_data);
      }
      // Else both points have a 3D point, but we do not want to
      // merge points in retriangulation.
    }
  }

  return num_tris;
}

void IncrementalTriangulator::AddModifiedPoint3D(const point3D_t point3D_id) {
  modified_point3D_ids_.insert(point3D_id);
}

const FlatHashSet<point3D_t>& IncrementalTriangulator::GetModifiedPoints3D() {
  // First remove any missing 3D points from the set. Collect the ids to remove
  // and erase them by key rather than via an iterator loop:
  // modified_point3D_ids_ is a flat (open-addressing) set whose erase can
  // invalidate other iterators, so an iterator-based erase loop would be
  // unsafe. Erase-by-key is safe.
  std::vector<point3D_t> missing_point3D_ids;
  for (const point3D_t point3D_id : modified_point3D_ids_) {
    if (!reconstruction_.ExistsPoint3D(point3D_id)) {
      missing_point3D_ids.push_back(point3D_id);
    }
  }
  for (const point3D_t point3D_id : missing_point3D_ids) {
    modified_point3D_ids_.erase(point3D_id);
  }
  return modified_point3D_ids_;
}

void IncrementalTriangulator::ClearModifiedPoints3D() {
  modified_point3D_ids_.clear();
}

void IncrementalTriangulator::ClearCaches() {
  camera_has_bogus_params_.clear();
  merge_trials_.clear();
  found_corrs_.clear();
}

size_t IncrementalTriangulator::Find(const Options& options,
                                     const image_t image_id,
                                     const point2D_t point2D_idx,
                                     const size_t transitivity,
                                     std::vector<CorrData>* corrs_data) {
  correspondence_graph_->ExtractTransitiveCorrespondences(
      image_id, point2D_idx, transitivity, &found_corrs_);

  corrs_data->clear();
  corrs_data->reserve(found_corrs_.size());

  size_t num_triangulated = 0;

  for (const auto& corr : found_corrs_) {
    const Image& corr_image = reconstruction_.Image(corr.image_id);
    if (!corr_image.HasPose()) {
      continue;
    }

    const Camera& corr_camera = *corr_image.CameraPtr();
    if (HasCameraBogusParams(options, corr_camera)) {
      continue;
    }

    CorrData corr_data;
    corr_data.image_id = corr.image_id;
    corr_data.point2D_idx = corr.point2D_idx;
    corr_data.image = &corr_image;
    corr_data.camera = &corr_camera;
    corr_data.point2D = &corr_image.Point2D(corr.point2D_idx);

    corrs_data->push_back(corr_data);

    if (corr_data.point2D->HasPoint3D()) {
      num_triangulated += 1;
    }
  }

  return num_triangulated;
}

size_t IncrementalTriangulator::Create(
    const Options& options, const std::vector<CorrData>& corrs_data) {
  // Extract correspondences without an existing triangulated observation.
  std::vector<CorrData> create_corrs_data;
  create_corrs_data.reserve(corrs_data.size());
  for (const CorrData& corr_data : corrs_data) {
    if (!corr_data.point2D->HasPoint3D()) {
      create_corrs_data.push_back(corr_data);
    }
  }

  if (create_corrs_data.size() < 2) {
    // Need at least two observations for triangulation.
    return 0;
  } else if (options.ignore_two_view_tracks && create_corrs_data.size() == 2) {
    const CorrData& corr_data1 = create_corrs_data[0];
    if (correspondence_graph_->IsTwoViewObservation(corr_data1.image_id,
                                                    corr_data1.point2D_idx)) {
      return 0;
    }
  }

  // Setup estimation options.
  EstimateTriangulationOptions tri_options;
  tri_options.min_tri_angle = DegToRad(options.min_angle);
  tri_options.residual_type =
      TriangulationEstimator::ResidualType::ANGULAR_ERROR;
  tri_options.ransac_options.max_error =
      DegToRad(options.create_max_angle_error);
  tri_options.ransac_options.random_seed = options.random_seed;

  // Estimate triangulation.
  Eigen::Vector3d xyz;
  std::vector<char> inlier_mask;
  if (!TriangulateTrack(tri_options, create_corrs_data, inlier_mask, xyz)) {
    return 0;
  }

  // Add inliers to estimated track.
  Track track;
  track.Reserve(create_corrs_data.size());
  for (size_t i = 0; i < inlier_mask.size(); ++i) {
    if (inlier_mask[i]) {
      const CorrData& corr_data = create_corrs_data[i];
      track.AddElement(corr_data.image_id, corr_data.point2D_idx);
    }
  }

  // Add estimated point to reconstruction.
  const size_t track_length = track.Length();
  const point3D_t point3D_id = obs_manager_->AddPoint3D(xyz, track);
  modified_point3D_ids_.insert(point3D_id);

  const size_t kMinRecursiveTrackLength = 3;
  if (create_corrs_data.size() - track_length >= kMinRecursiveTrackLength) {
    return track_length + Create(options, create_corrs_data);
  }

  return track_length;
}

size_t IncrementalTriangulator::Continue(
    const Options& options,
    const CorrData& ref_corr_data,
    const std::vector<CorrData>& corrs_data) {
  // No need to continue, if the reference observation is triangulated.
  if (ref_corr_data.point2D->HasPoint3D()) {
    return 0;
  }

  double best_angle_error = std::numeric_limits<double>::max();
  size_t best_idx = std::numeric_limits<size_t>::max();
  std::optional<Rigid3d> ref_cam_from_world;
  std::optional<Eigen::Vector3d> ref_cam_ray;

  for (size_t idx = 0; idx < corrs_data.size(); ++idx) {
    const CorrData& corr_data = corrs_data[idx];
    if (!corr_data.point2D->HasPoint3D()) {
      continue;
    }

    const Point3D& point3D =
        reconstruction_.Point3D(corr_data.point2D->point3D_id);

    // Cache the reference pose and ray, shared by all candidates. Computed
    // lazily to skip the unprojection when no candidate is triangulated.
    if (!ref_cam_from_world) {
      ref_cam_from_world = ref_corr_data.image->CamFromWorld();
      ref_cam_ray =
          ref_corr_data.camera->CamRayFromImg(ref_corr_data.point2D->xy);
    }

    const double angle_error =
        ref_cam_ray ? CalculateAngularReprojectionError(
                          *ref_cam_ray, point3D.xyz, *ref_cam_from_world)
                    : EIGEN_PI;
    if (angle_error < best_angle_error) {
      best_angle_error = angle_error;
      best_idx = idx;
    }
  }

  const double max_angle_error = DegToRad(options.continue_max_angle_error);
  if (best_angle_error <= max_angle_error &&
      best_idx != std::numeric_limits<size_t>::max()) {
    const CorrData& corr_data = corrs_data[best_idx];
    const TrackElement track_el(ref_corr_data.image_id,
                                ref_corr_data.point2D_idx);
    obs_manager_->AddObservation(corr_data.point2D->point3D_id, track_el);
    modified_point3D_ids_.insert(corr_data.point2D->point3D_id);
    return 1;
  }

  return 0;
}

size_t IncrementalTriangulator::Merge(const Options& options,
                                      const point3D_t point3D_id) {
  if (!reconstruction_.ExistsPoint3D(point3D_id)) {
    return 0;
  }

  const double max_squared_reproj_error =
      options.merge_max_reproj_error * options.merge_max_reproj_error;

  const auto& point3D = reconstruction_.Point3D(point3D_id);

  for (const auto& track_el : point3D.track.Elements()) {
    const auto corr_range = correspondence_graph_->FindCorrespondences(
        track_el.image_id, track_el.point2D_idx);
    for (const auto* corr = corr_range.beg; corr < corr_range.end; ++corr) {
      const auto& image = reconstruction_.Image(corr->image_id);
      if (!image.HasPose()) {
        continue;
      }

      const Point2D& corr_point2D = image.Point2D(corr->point2D_idx);
      if (!corr_point2D.HasPoint3D() || corr_point2D.point3D_id == point3D_id) {
        continue;
      }

      // Canonical (min, max) pair so this merge is keyed identically
      // regardless of which side of the pair we are visiting from.
      const std::pair<point3D_t, point3D_t> merge_trial_key =
          point3D_id < corr_point2D.point3D_id
              ? std::pair{point3D_id, corr_point2D.point3D_id}
              : std::pair{corr_point2D.point3D_id, point3D_id};
      if (!merge_trials_.insert(merge_trial_key).second) {
        continue;
      }

      // Try to merge the two 3D points.

      const Point3D& corr_point3D =
          reconstruction_.Point3D(corr_point2D.point3D_id);

      // Weighted average of point locations, depending on track length.
      const Eigen::Vector3d merged_xyz =
          (point3D.track.Length() * point3D.xyz +
           corr_point3D.track.Length() * corr_point3D.xyz) /
          (point3D.track.Length() + corr_point3D.track.Length());

      // Count number of inlier track elements of the merged track.
      bool merge_success = true;
      for (const Track* track : {&point3D.track, &corr_point3D.track}) {
        for (const auto& test_track_el : track->Elements()) {
          const Image& test_image =
              reconstruction_.Image(test_track_el.image_id);
          const Camera& test_camera = *test_image.CameraPtr();
          const Point2D& test_point2D =
              test_image.Point2D(test_track_el.point2D_idx);
          if (CalculateSquaredReprojectionError(test_point2D.xy,
                                                merged_xyz,
                                                test_image.CamFromWorld(),
                                                test_camera) >
              max_squared_reproj_error) {
            merge_success = false;
            break;
          }
        }
        if (!merge_success) {
          break;
        }
      }

      // Only accept merge if all track elements are inliers.
      if (merge_success) {
        const size_t num_merged =
            point3D.track.Length() + corr_point3D.track.Length();

        const point3D_t merged_point3D_id =
            obs_manager_->MergePoints3D(point3D_id, corr_point2D.point3D_id);

        modified_point3D_ids_.erase(point3D_id);
        modified_point3D_ids_.erase(corr_point2D.point3D_id);
        modified_point3D_ids_.insert(merged_point3D_id);

        // Merge merged 3D point and return, as the original points are
        // deleted.
        const size_t num_merged_recursive = Merge(options, merged_point3D_id);
        if (num_merged_recursive > 0) {
          return num_merged_recursive;
        } else {
          return num_merged;
        }
      }
    }
  }

  return 0;
}

size_t IncrementalTriangulator::Complete(const Options& options,
                                         const point3D_t point3D_id) {
  size_t num_completed = 0;

  if (!reconstruction_.ExistsPoint3D(point3D_id)) {
    return num_completed;
  }

  const double max_squared_reproj_error =
      options.complete_max_reproj_error * options.complete_max_reproj_error;

  const Point3D& point3D = reconstruction_.Point3D(point3D_id);

  // Reuse member-held BFS scratch buffers across Complete() invocations to
  // avoid per-call heap allocations.
  complete_curr_queue_ = point3D.track.Elements();
  complete_next_queue_.clear();
  complete_visited_.clear();

  const int max_transitivity = options.complete_max_transitivity;
  // Seed visited only when transitivity > 1; for single-hop completion all
  // existing track elements already fail point2D.HasPoint3D().
  if (max_transitivity > 1) {
    for (const TrackElement& el : complete_curr_queue_) {
      complete_visited_.insert(std::make_pair(el.image_id, el.point2D_idx));
    }
  }

  for (int transitivity = 1; transitivity <= max_transitivity; ++transitivity) {
    while (!complete_curr_queue_.empty()) {
      const TrackElement queue_elem = complete_curr_queue_.back();
      complete_curr_queue_.pop_back();

      const auto corr_range = correspondence_graph_->FindCorrespondences(
          queue_elem.image_id, queue_elem.point2D_idx);
      for (const auto* corr = corr_range.beg; corr < corr_range.end; ++corr) {
        const Image& image = reconstruction_.Image(corr->image_id);
        if (!image.HasPose()) {
          continue;
        }

        const Point2D& point2D = image.Point2D(corr->point2D_idx);
        if (point2D.HasPoint3D()) {
          continue;
        }

        // Dedupe only un-triangulated candidates before reprojection check.
        if (!complete_visited_
                 .insert(std::make_pair(corr->image_id, corr->point2D_idx))
                 .second) {
          continue;
        }

        const Camera& camera = *image.CameraPtr();
        if (HasCameraBogusParams(options, camera)) {
          continue;
        }

        if (CalculateSquaredReprojectionError(
                point2D.xy, point3D.xyz, image.CamFromWorld(), camera) >
            max_squared_reproj_error) {
          continue;
        }

        // Success, add observation to point track.
        obs_manager_->AddObservation(
            point3D_id, TrackElement(corr->image_id, corr->point2D_idx));
        modified_point3D_ids_.insert(point3D_id);

        // Recursively complete track for this new correspondence.
        if (transitivity < max_transitivity) {
          complete_next_queue_.emplace_back(corr->image_id, corr->point2D_idx);
        }

        num_completed += 1;
      }
    }

    if (complete_next_queue_.empty()) {
      break;
    }

    std::swap(complete_curr_queue_, complete_next_queue_);
  }

  return num_completed;
}

bool IncrementalTriangulator::HasCameraBogusParams(const Options& options,
                                                   const Camera& camera) {
  const auto it = camera_has_bogus_params_.find(camera.camera_id);
  if (it == camera_has_bogus_params_.end()) {
    const bool has_bogus_params =
        camera.HasBogusParams(options.min_focal_length_ratio,
                              options.max_focal_length_ratio,
                              options.max_extra_param);
    camera_has_bogus_params_.emplace(camera.camera_id, has_bogus_params);
    return has_bogus_params;
  } else {
    return it->second;
  }
}

std::ostream& operator<<(std::ostream& stream,
                         const IncrementalTriangulator& triangulator) {
  stream << "IncrementalTriangulator(reconstruction="
         << triangulator.reconstruction_ << ", correspondence_graph=";
  if (triangulator.correspondence_graph_ == nullptr) {
    stream << "null";
  } else {
    stream << *triangulator.correspondence_graph_;
  }
  stream << ")";
  return stream;
}

}  // namespace colmap
