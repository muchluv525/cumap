// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <QIcon>
#include <QObject>
#include <functional>
#include <vector>

class QApplication;
class QComboBox;
class QLabel;
class QSlider;
class QToolButton;
class QWidget;

namespace colmap {

class MainWindow;
QIcon StudioIcon();
void InstallStudioStyle(QApplication* app);

// Presentation only. The application's actions, controller and reconstruction
// manager remain owned by MainWindow.
class StudioShell final : public QObject {
 public:
  explicit StudioShell(MainWindow* owner);
  void Refresh();

 private:
  void AddMenuControls();
  void AddInspector();
  void AddWelcome();
  void RestyleTools();
  void Retranslate();
  void Bind(std::function<void(bool)> update);

  MainWindow* window_;
  QWidget* welcome_ = nullptr;
  QComboBox* solver_ = nullptr;
  QToolButton* language_ = nullptr;
  QLabel* images_ = nullptr;
  QLabel* cameras_ = nullptr;
  QLabel* points_ = nullptr;
  QLabel* point_size_ = nullptr;
  QSlider* size_ = nullptr;
  std::vector<std::function<void(bool)>> translations_;
};
}  // namespace colmap
