// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/ui/studio_backend.h"

#include "colmap/controllers/global_pipeline.h"
#include "colmap/controllers/incremental_pipeline.h"
#include "colmap/controllers/option_manager.h"
#include "colmap/estimators/bundle_adjustment.h"
#include "colmap/ui/studio_language.h"
#include "colmap/util/threading.h"

#include <QMessageBox>

#include "cumap/runtime/runtime.h"

namespace colmap {
namespace {

constexpr char kMapperStages[] = "ba_local,ba_global,pose";

void ConfigureJob(const OptionManager& options,
                  const bool accelerated,
                  const char* stages) {
  // Leave the upstream runtime untouched unless a previous cuNLS job needs
  // to be deactivated. A fresh strict job must reset errors and counters.
  if (!accelerated && cumap::Settings().mode != "strict") {
    return;
  }
  auto cfg = *options.cumap_options;
  cfg.mode = accelerated ? "strict" : "off";
  cfg.stages = stages;
  cumap::Configure(cfg);
}

}  // namespace

bool StudioBackendAvailable() {
#ifdef CUNLS_ENABLED
  return true;
#else
  return false;
#endif
}

bool StudioBackendEnabled(const OptionManager& options) {
  return StudioBackendAvailable() && options.cumap_options->mode == "strict";
}

bool StudioBundleAdjustmentEnabled(const OptionManager& options) {
  return StudioBackendEnabled(options) ||
         options.bundle_adjustment->backend == BundleAdjustmentBackend::CUNLS;
}

void ApplyStudioBackend(OptionManager& options, const bool accelerated) {
  auto& cfg = *options.cumap_options;
  cfg.mode = accelerated && StudioBackendAvailable() ? "strict" : "off";
  cfg.stages = cfg.mode == "strict" ? kMapperStages : "all";

  // The factory honors an explicit CUNLS enum even in off mode. Remove any
  // such overrides imported from a project and route via strict stages only.
  for (auto* backend :
       {&options.bundle_adjustment->backend,
        &options.mapper->ba_local_backend,
        &options.mapper->ba_global_backend,
        &options.global_mapper->mapper.bundle_adjustment.backend}) {
    if (*backend == BundleAdjustmentBackend::CUNLS) {
      *backend = BundleAdjustmentBackend::CERES;
    }
  }
}

void PrepareStudioMapper(const OptionManager& options, const bool incremental) {
  ConfigureJob(
      options, incremental && StudioBackendEnabled(options), kMapperStages);
}

void PrepareStudioBundleAdjustment(const OptionManager& options) {
  ConfigureJob(options, StudioBundleAdjustmentEnabled(options), "ba_global");
}

bool CheckStudioMapperIdle(QWidget* parent, Thread* mapper) {
  // A paused mapper still owns its reconstruction and its solver session.
  if (!mapper || !mapper->IsStarted() || mapper->IsFinished()) {
    return true;
  }
  QMessageBox::warning(
      parent,
      QStringLiteral("cuMAP"),
      StudioChinese()
          ? QStringLiteral("请先结束当前重建。暂停时仍在使用模型和求解器。")
          : QStringLiteral("Finish the current reconstruction first. A paused "
                           "mapper is still using the model and solver."));
  return false;
}

bool ShowStudioBackendFailure(QWidget* parent) {
  if (!cumap::Failed()) {
    return false;
  }
  QMessageBox::critical(
      parent,
      QStringLiteral("cuMAP"),
      StudioChinese()
          ? QStringLiteral("cuNLS 求解失败。请检查 GPU 与相机模型，或切换到 "
                           "Ceres 后重试。")
          : QStringLiteral("cuNLS failed. Check the GPU and camera model, "
                           "or switch to Ceres and try again."));
  return true;
}

}  // namespace colmap
