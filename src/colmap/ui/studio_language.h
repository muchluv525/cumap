// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <QString>

class QApplication;

namespace colmap {

// Call once on the GUI thread, before creating the first window.
void InstallStudioLanguage(QApplication* app);
bool StudioChinese();
void SetStudioChinese(bool chinese);
QString StudioText(const QString& english);

}  // namespace colmap
