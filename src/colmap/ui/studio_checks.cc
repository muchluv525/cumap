// SPDX-License-Identifier: BSD-3-Clause
// Desktop integration checks. Supply an output folder and a read-only sparse
// model with no project.ini. This target does not start a mapper or write a DB.
#include "colmap/ui/main_window.h"
#include "colmap/ui/studio_backend.h"
#include "colmap/ui/studio_language.h"
#include "colmap/ui/studio_shell.h"
#include "colmap/util/oiio_utils.h"

#include <iostream>

namespace {
void Check(bool ok, const char* what) {
  std::cout << (ok ? "PASS " : "FAIL ") << what << std::endl;
  if (!ok) throw std::runtime_error(what);
}
void Pump(int ms) {
  QElapsedTimer t;
  t.start();
  do {
    QApplication::processEvents(QEventLoop::AllEvents, 20);
    QThread::msleep(10);
  } while (t.elapsed() < ms);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  colmap::InitializeGlog(argv);
  colmap::EnsureOpenImageIOInitialized();
  QApplication app(argc, argv);
  app.setQuitOnLastWindowClosed(false);
  QDir output(QString::fromLocal8Bit(argv[1]));
  if (!output.mkpath(".")) return 2;
  QTemporaryDir prefs;
  if (!prefs.isValid()) return 2;
  QSettings::setDefaultFormat(QSettings::IniFormat);
  QSettings::setPath(QSettings::IniFormat, QSettings::UserScope, prefs.path());
  colmap::InstallStudioLanguage(&app);
  colmap::InstallStudioStyle(&app);
  try {
    colmap::MainWindow w{colmap::OptionManager()};
    w.move(-6200, -4200);
    w.resize(1380, 836);
    w.show();
    Pump(650);
    auto snap = [&](QWidget* widget, const QString& name) {
      Pump(160);
      Check(widget->grab().save(output.filePath(name + ".png")),
            "save rendered UI");
    };
    auto* lang = w.findChild<QToolButton*>("studioLanguage");
    auto* selector = w.findChild<QComboBox*>("studioSolver");
    auto* welcome = w.findChild<QWidget*>("studioWelcome");
    auto* gl =
        dynamic_cast<colmap::ModelViewerWidget*>(w.findChild<QOpenGLWidget*>());
    Check(lang && selector && welcome && gl, "window controls");
    Check(selector->currentIndex() == (colmap::StudioBackendAvailable() ? 1 : 0),
          "default solver matches cuNLS availability");
    Check(gl->isValid(), "OpenGL context");
    Check(w.menuBar()->actions().size() == 6, "six original menus");
    Check(w.findChildren<QToolBar*>(QString(), Qt::FindDirectChildrenOnly)
                  .size() == 5,
          "five original toolbars");
    auto menuNames = [&]() {
      QStringList titles;
      for (auto* a : w.menuBar()->actions()) titles << a->text();
      std::cout << titles.join(" | ").toUtf8().constData() << std::endl;
      return titles;
    };
    if (!colmap::StudioChinese()) lang->click();
    Pump(100);
    snap(&w, "welcome-zh");
    Check(menuNames().contains(QStringLiteral("文件")), "Chinese menu");
    const auto count = w.findChildren<QAction*>().size();
    lang->click();
    Pump(100);
    snap(&w, "welcome-en");
    Check(menuNames().contains("File"), "English menu");
    auto* scene = w.findChild<QDockWidget*>("studioScene");
    Check(scene && scene->toggleViewAction()->isChecked(), "scene dock active");
    auto menuItems = [&]() {
      QList<QAction*> items;
      for (auto* top : w.menuBar()->actions()) {
        for (auto* action : top->menu()->actions()) {
          if (!action->isSeparator() && action != scene->toggleViewAction())
            items.append(action);
        }
      }
      return items;
    };
    const auto english = menuItems();
    Check(english.size() == 41, "all 41 original menu commands");
    QStringList names;
    for (auto* action : english) names.append(action->text());
    lang->click();
    Pump(100);
    Check(menuItems() == english, "same menu bindings after translation");
    for (int i = 0; i < english.size(); ++i) {
      if (names[i] == english[i]->text()) {
        std::cerr << "Untranslated " << names[i].toStdString() << std::endl;
        throw std::runtime_error("menu translation");
      }
    }
    lang->click();
    Pump(100);
    QStringList restored;
    for (auto* action : menuItems()) restored.append(action->text());
    Check(names == restored, "all 41 English captions restored");
    Check(!colmap::StudioChinese() &&
              QSettings("cuMAP", "Studio").value("language").toString() == "en",
          "preference persistence");
    if (colmap::StudioBackendAvailable()) {
      Check(selector->count() == 2, "two solver choices");
      for (int idx : {0, 1}) {
        selector->setCurrentIndex(idx);
        QMetaObject::invokeMethod(
            selector, "activated", Qt::DirectConnection, Q_ARG(int, idx));
        Pump(60);
        Check(selector->currentIndex() == idx, "solver selection");
      }
    }
    auto* create = w.findChild<QPushButton*>("studioNew");
    Check(create != nullptr, "project action");
    create->click();
    Pump(100);
    auto* project = QApplication::activeModalWidget();
    Check(project && project->findChildren<QLineEdit*>().size() >= 2,
          "native project dialog");
    auto* field = project->findChildren<QLineEdit*>().front();
    const auto original = field->text();
    field->setText("File");
    lang->click();
    Pump(100);
    Check(field->text() == "File", "editable text preserved");
    field->setText(original);
    snap(project, "project-zh");
    project->close();
    Pump(100);
    auto checkPanel = [&](const QString& title, const QString& file) {
      const int i = names.indexOf(title);
      Check(i >= 0 && english[i]->isEnabled(), "settings action enabled");
      english[i]->trigger();
      Pump(130);
      auto* dialog = QApplication::activeModalWidget();
      Check(dialog && dialog->windowTitle() == colmap::StudioText(title),
            "native settings panel in Chinese");
      snap(dialog, file + "-zh");
      lang->click();
      Pump(100);
      Check(dialog->windowTitle() == title, "native settings panel in English");
      snap(dialog, file + "-en");
      dialog->close();
      lang->click();
      Pump(100);
    };
    checkPanel("Automatic reconstruction", "auto");
    checkPanel("Reconstruction options", "options");
    checkPanel("Render options", "render");
    w.resize(1060, 680);
    snap(&w, "compact-zh");
    w.resize(1380, 836);
    auto* promptAnswer = new QTimer(&w);
    QObject::connect(promptAnswer, &QTimer::timeout, &w, []() {
      if (auto* message =
              qobject_cast<QMessageBox*>(QApplication::activeModalWidget())) {
        std::cout << message->text().toUtf8().constData() << std::endl;
        if (auto* b = message->button(QMessageBox::No))
          b->click();
        else
          message->reject();
      }
    });
    promptAnswer->start(40);
    w.ImportReconstruction(std::filesystem::path(argv[2]));
    QElapsedTimer wait;
    wait.start();
    while (wait.elapsed() < 30000 &&
           (!gl->reconstruction || gl->reg_image_ids.empty() ||
            QApplication::activeModalWidget()))
      Pump(100);
    Pump(1050);
    promptAnswer->stop();
    std::cout << "images=" << gl->reg_image_ids.size()
              << " points=" << gl->points3D.size() << std::endl;
    Check(!welcome->isVisible() && !gl->reg_image_ids.empty() &&
              !gl->points3D.empty(),
          "import native sparse model");
    const auto num_images = gl->reg_image_ids.size();
    const auto num_points = gl->points3D.size();
    snap(&w, "model-zh");
    checkPanel("Bundle adjustment", "ba");
    const auto framebuffer = gl->grabFramebuffer();
    Check(
        !framebuffer.isNull() && framebuffer.pixelColor(0, 0).lightness() > 220,
        "light 3D background");
    bool opaque = true;
    for (int y = 0; y < framebuffer.height(); y += 5)
      for (int x = 0; x < framebuffer.width(); x += 5)
        opaque &= framebuffer.pixelColor(x, y).alpha() == 255;
    Check(opaque, "no compositing artifacts in viewport captures");
    for (const auto& key : {"studioCameras", "studioGrid", "studioPoints"}) {
      auto* box = w.findChild<QCheckBox*>(key);
      Check(box != nullptr, "visibility action");
      box->click();
      Pump(80);
      box->click();
      Pump(80);
    }
    auto* size = w.findChild<QSlider*>("studioPointSize");
    Check(size != nullptr, "point size control");
    size->setValue(6);
    Check(gl->PointSize() == 3.f, "point size applied");
    for (int i : {1, 2, 3, 0}) {
      auto* view = w.findChild<QPushButton*>("studioView" + QString::number(i));
      Check(view != nullptr, "preset action");
      view->click();
      Pump(90);
    }
    lang->click();
    Pump(150);
    snap(&w, "model-en");
    Check(menuNames().contains("Reconstruction") &&
              gl->reg_image_ids.size() == num_images &&
              gl->points3D.size() == num_points,
          "scene preserved across live switch");
    Check(w.findChildren<QAction*>().size() >= count, "actions retained");
    auto* log = w.findChild<QToolButton*>("studioLogToggle");
    Check(log != nullptr, "log control");
    log->click();
    Pump(100);
    Check(w.findChild<QDockWidget*>("studioLog")->isVisible(), "log opens");
    log->click();
    lang->click();
    // Exercise the window's drop handler with temporary PLY fixtures. They
    // remain in memory only for the duration of this desktop test.
    auto dropPly = [&](bool mesh) {
      QFile ply(prefs.filePath(mesh ? "triangle.ply" : "vertices.ply"));
      Check(ply.open(QIODevice::WriteOnly), "open temporary PLY");
      ply.write(
          "ply\nformat ascii 1.0\nelement vertex 3\n"
          "property float x\nproperty float y\nproperty float z\n"
          "property uchar red\nproperty uchar green\nproperty uchar blue\n");
      if (mesh)
        ply.write("element face 1\nproperty list uchar int vertex_indices\n");
      ply.write("end_header\n0 0 0 255 0 0\n0 1 0 0 255 0\n1 0 0 0 0 255\n");
      if (mesh) ply.write("3 0 1 2\n");
      ply.close();
      QMimeData data;
      data.setUrls({QUrl::fromLocalFile(ply.fileName())});
      const QPoint center = w.rect().center();
      QDragEnterEvent enter(
          center, Qt::CopyAction, &data, Qt::LeftButton, Qt::NoModifier);
      QApplication::sendEvent(&w, &enter);
      QDropEvent drop(
          center, Qt::CopyAction, &data, Qt::LeftButton, Qt::NoModifier);
      QApplication::sendEvent(&w, &drop);
      wait.restart();
      while (wait.elapsed() < 5000 && (!(mesh ? gl->surface_mesh.has_value()
                                              : gl->point_cloud.has_value()) ||
                                       QApplication::activeModalWidget()))
        Pump(100);
      if (mesh)
        Check(gl->surface_mesh && gl->surface_mesh->mesh.vertices.size() == 3,
              "drop PLY mesh");
      else
        Check(gl->point_cloud && gl->point_cloud->size() == 3,
              "drop PLY cloud");
    };
    dropPly(false);
    dropPly(true);
    w.hide();
    Pump(60);
    std::cout << "STUDIO_CHECKS_OK" << std::endl;
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << std::endl;
    return 1;
  }
}
