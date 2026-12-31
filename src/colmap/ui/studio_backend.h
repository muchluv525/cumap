// SPDX-License-Identifier: BSD-3-Clause

#pragma once

class QWidget;

namespace colmap {

class OptionManager;
class Thread;

bool StudioBackendAvailable();
bool StudioBackendEnabled(const OptionManager& options);
bool StudioBundleAdjustmentEnabled(const OptionManager& options);

// Store the user's choice. The runtime is process-wide, so only configure it
// immediately before starting an exclusive job, never from a toggle callback.
void ApplyStudioBackend(OptionManager& options, bool accelerated);
void PrepareStudioMapper(const OptionManager& options, bool incremental);
void PrepareStudioBundleAdjustment(const OptionManager& options);

bool CheckStudioMapperIdle(QWidget* parent, Thread* mapper);
bool ShowStudioBackendFailure(QWidget* parent);

}  // namespace colmap
