// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/ui/bundle_adjustment_widget.h"

#include "colmap/controllers/bundle_adjustment.h"
#include "colmap/estimators/bundle_adjustment.h"
#include "colmap/estimators/bundle_adjustment_caspar.h"
#include "colmap/estimators/bundle_adjustment_ceres.h"
#include "colmap/ui/main_window.h"
#include "colmap/ui/studio_backend.h"
#include "colmap/ui/studio_language.h"
#include "colmap/util/controller_thread.h"

namespace colmap {
namespace {

// Reject unsupported input before Normalize() or observation filtering can
// change the displayed model. Only registered cameras participate in this BA.
QString CuNLSInputError(const BundleAdjustmentOptions& ba,
                        const Reconstruction& model) {
  if (ba.pose_prior.use_position) {
    return StudioChinese() ? QStringLiteral("请切换到 Ceres，或关闭位置先验。")
                           : QStringLiteral(
                                 "Switch to "
                                 "Ceres or disable position priors.");
  }
  for (const auto id : model.RegImageIds()) {
    const auto& camera = model.Camera(model.Image(id).CameraId());
    if (camera.model_id != CameraModelId::kEquirectangular &&
        (camera.model_id < CameraModelId::kSimplePinhole ||
         camera.model_id > CameraModelId::kOpenCV)) {
      return (StudioChinese()
                  ? QStringLiteral("cuNLS 暂不支持 %1 相机。请切换到 Ceres。")
                  : QStringLiteral("cuNLS does not support %1 cameras. "
                                   "Switch to Ceres."))
          .arg(QString::fromStdString(camera.ModelName()));
    }
    if ((ba.refine_focal_length || ba.refine_principal_point ||
         ba.refine_extra_params) &&
        ShouldBoundCameraParams(ba.camera_bounds.mode, camera.model_id)) {
      return StudioChinese() ? QStringLiteral(
                                   "请切换到 "
                                   "Ceres，或关闭范围约束。")
                             : QStringLiteral(
                                   "Switch to "
                                   "Ceres or disable camera bounds.");
    }
  }
  return {};
}

}  // namespace

BundleAdjustmentWidget::BundleAdjustmentWidget(MainWindow* main_window,
                                               OptionManager* options)
    : OptionsWidget(main_window),
      main_window_(main_window),
      options_(options),
      reconstruction_(nullptr),
      thread_control_widget_(new ThreadControlWidget(this)) {
  setWindowFlags(Qt::Dialog);
  setWindowModality(Qt::ApplicationModal);
  setWindowTitle("Bundle adjustment");
  setMinimumWidth(500);

  AddOptionInt(
      &options->bundle_adjustment->ceres->solver_options.max_num_iterations,
      "max_num_iterations");
  AddOptionInt(&options->bundle_adjustment->ceres->solver_options
                    .max_linear_solver_iterations,
               "max_linear_solver_iterations");

  AddOptionDoubleLog(
      &options->bundle_adjustment->ceres->solver_options.function_tolerance,
      "function_tolerance [10eX]",
      -1000,
      1000);
  AddOptionDoubleLog(
      &options->bundle_adjustment->ceres->solver_options.gradient_tolerance,
      "gradient_tolerance [10eX]",
      -1000,
      1000);
  AddOptionDoubleLog(
      &options->bundle_adjustment->ceres->solver_options.parameter_tolerance,
      "parameter_tolerance [10eX]",
      -1000,
      1000);
  AddOptionDoubleLog(&options->bundle_adjustment->ceres->solver_options
                          .max_trust_region_radius,
                     "max_trust_region_radius [10eX]",
                     -1000,
                     1000);

  AddOptionBool(&options->bundle_adjustment->refine_focal_length,
                "refine_focal_length");
  AddOptionBool(&options->bundle_adjustment->refine_principal_point,
                "refine_principal_point");
  AddOptionBool(&options->bundle_adjustment->refine_extra_params,
                "refine_extra_params");
  AddOptionEnum(&options->bundle_adjustment->camera_bounds.mode,
                "bound_camera_params",
                CameraParamBoundsModeStrings());
  AddOptionDouble(&options->bundle_adjustment->camera_prior.extra_params_weight,
                  "extra_params_prior_weight",
                  0.0,
                  1e7,
                  0.1,
                  4);
  AddOptionBool(&options->bundle_adjustment->refine_rig_from_world,
                "refine_rig_from_world");
  AddOptionBool(&options->bundle_adjustment->refine_sensor_from_rig,
                "refine_sensor_from_rig");
  AddOptionBool(&options->bundle_adjustment->refine_points3D,
                "refine_points3D");

  AddSection("Priors");
  AddOptionBool(&options->bundle_adjustment->pose_prior.use_position,
                "use_prior_position");
  AddOptionBool(
      &options->bundle_adjustment->pose_prior.overwrite_position_covariance,
      "overwrite_prior_position_covariance");
  for (int i = 0; i < 3; ++i) {
    AddOptionDouble(&options->bundle_adjustment->pose_prior.position_stddev[i],
                    std::string("prior_position_stddev_") + "xyz"[i] + " [m]",
                    1e-3,
                    1e7,
                    0.01,
                    3);
  }
  prior_position_loss_combo_ = new QComboBox(this);
  for (const std::string_view name : CeresLossFunctionTypeStrings()) {
    prior_position_loss_combo_->addItem(
        QString::fromUtf8(name.data(), name.size()));
  }
  connect(
      prior_position_loss_combo_,
      QOverload<int>::of(&QComboBox::currentIndexChanged),
      [options](int idx) {
        options->bundle_adjustment->ceres->prior_position_loss_function_type =
            static_cast<CeresLossFunctionType>(idx);
      });
  AddWidgetRow("prior_position_loss_function", prior_position_loss_combo_);
  AddOptionDouble(&options->bundle_adjustment->ceres->prior_position_loss_scale,
                  "prior_position_loss_scale",
                  1e-3,
                  1e7,
                  0.01,
                  3);

#ifdef CASPAR_ENABLED
  AddSection("Bundle Adjustment Backend");
  auto* backend_combo = new QComboBox(this);
  backend_combo->addItem("CERES");  // index 0 == BundleAdjustmentBackend::CERES
  backend_combo->addItem(
      "CASPAR");  // index 1 == BundleAdjustmentBackend::CASPAR
  backend_combo->setCurrentIndex(
      static_cast<int>(options->bundle_adjustment->backend));
  connect(backend_combo,
          QOverload<int>::of(&QComboBox::currentIndexChanged),
          [options](int idx) {
            options->bundle_adjustment->backend =
                static_cast<BundleAdjustmentBackend>(idx);
          });
  AddWidgetRow("backend", backend_combo);

  AddSection("Caspar Options");
  AddOptionText(&options->bundle_adjustment->caspar->gpu_index,
                "gpu_index (-1 = auto)");

  const bool caspar_active =
      options->bundle_adjustment->backend == BundleAdjustmentBackend::CASPAR;
  if (!caspar_active) {
    HideOption(&options->bundle_adjustment->caspar->gpu_index);
  }

  connect(backend_combo,
          QOverload<int>::of(&QComboBox::currentIndexChanged),
          [this, options](int idx) {
            const bool is_caspar = static_cast<BundleAdjustmentBackend>(idx) ==
                                   BundleAdjustmentBackend::CASPAR;
            if (is_caspar) {
              ShowOption(&options->bundle_adjustment->caspar->gpu_index);
            } else {
              HideOption(&options->bundle_adjustment->caspar->gpu_index);
            }
          });
#endif

  QPushButton* run_button = new QPushButton(tr("Run"), this);
  run_button->setObjectName("primaryAction");
  backend_label_ = new QLabel(this);
  backend_label_->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
  const int row = grid_layout_->rowCount();
  grid_layout_->addWidget(backend_label_, row, 0);
  grid_layout_->addWidget(run_button, row, 1);
  connect(
      run_button, &QPushButton::released, this, &BundleAdjustmentWidget::Run);

  render_action_ = new QAction(this);
  connect(render_action_,
          &QAction::triggered,
          this,
          &BundleAdjustmentWidget::Render,
          Qt::QueuedConnection);
}

void BundleAdjustmentWidget::Show(
    std::shared_ptr<Reconstruction> reconstruction) {
  reconstruction_ = std::move(reconstruction);
  backend_label_->setText(StudioBundleAdjustmentEnabled(*options_)
                              ? QStringLiteral("Solver · cuNLS")
                              : QStringLiteral("Solver · Ceres"));
  prior_position_loss_combo_->setCurrentIndex(static_cast<int>(
      options_->bundle_adjustment->ceres->prior_position_loss_function_type));
  show();
  raise();
}

void BundleAdjustmentWidget::Run() {
  THROW_CHECK_NOTNULL(reconstruction_);

  WriteOptions();

  if (StudioBundleAdjustmentEnabled(*options_)) {
    if (!CheckStudioMapperIdle(this, main_window_->mapper_controller_.get())) {
      return;
    }
    const auto error =
        CuNLSInputError(*options_->bundle_adjustment, *reconstruction_);
    if (!error.isEmpty()) {
      QMessageBox::warning(this, QStringLiteral("cuMAP"), error);
      return;
    }
  }
  PrepareStudioBundleAdjustment(*options_);
  auto thread = std::make_unique<ControllerThread<BundleAdjustmentController>>(
      std::make_shared<BundleAdjustmentController>(*options_, reconstruction_));
  thread->AddCallback(Thread::FINISHED_CALLBACK,
                      [this]() { render_action_->trigger(); });

  if (!options_->bundle_adjustment->pose_prior.use_position &&
      !reconstruction_->HasMetricScale()) {
    // Normalize scene for numerical stability and
    // to avoid large scale changes in viewer.
    reconstruction_->Normalize();
  }

  thread_control_widget_->StartThread(
      "Bundle adjusting...", true, std::move(thread));
}

void BundleAdjustmentWidget::Render() {
  main_window_->RenderNow();
  if (StudioBundleAdjustmentEnabled(*options_)) {
    ShowStudioBackendFailure(this);
  }
}

}  // namespace colmap
