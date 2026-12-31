// SPDX-License-Identifier: BSD-3-Clause
#include "colmap/ui/studio_shell.h"

#include "colmap/ui/main_window.h"
#include "colmap/ui/qt_utils.h"
#include "colmap/ui/studio_backend.h"
#include "colmap/ui/studio_language.h"

#include <QProxyStyle>
#include <cmath>
#include <utility>

namespace colmap {
namespace {

constexpr auto kAccent = "#d51e34";

class StudioStyle final : public QProxyStyle {
 public:
  StudioStyle() : QProxyStyle(QStyleFactory::create("Fusion")) {}

  void drawPrimitive(PrimitiveElement element,
                     const QStyleOption* option,
                     QPainter* painter,
                     const QWidget* widget) const override {
    if (element != PE_IndicatorCheckBox || !option) {
      QProxyStyle::drawPrimitive(element, option, painter, widget);
      return;
    }
    const bool enabled = option->state & State_Enabled;
    const bool mixed = option->state & State_NoChange;
    const bool checked = mixed || (option->state & State_On);
    const bool active = option->state & (State_HasFocus | State_MouseOver);
    const QColor border(!enabled            ? "#cdd2da"
                        : checked || active ? kAccent
                                            : "#aeb8c7");
    painter->save();
    painter->setRenderHint(QPainter::Antialiasing);
    painter->translate(option->rect.topLeft());
    painter->scale(option->rect.width() / 14., option->rect.height() / 14.);
    painter->setPen(QPen(border, 1));
    painter->setBrush(checked ? border : QColor(Qt::white));
    painter->drawRoundedRect(QRectF(.5, .5, 13, 13), 3, 3);
    if (checked) {
      painter->setPen(
          QPen(Qt::white, 1.7, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
      QPainterPath mark;
      mark.moveTo(3.5, 7);
      if (!mixed) mark.lineTo(6.1, 9.6);
      mark.lineTo(10.6, mixed ? 7 : 4.4);
      painter->strokePath(mark, painter->pen());
    }
    painter->restore();
  }
};

QLabel* Label(const QString& text, const char* name) {
  auto* label = new QLabel(text);
  label->setObjectName(name);
  return label;
}

class Terrain final : public QWidget {
 public:
  explicit Terrain(QWidget* parent) : QWidget(parent) {
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    setAttribute(Qt::WA_TransparentForMouseEvents);
    setMinimumHeight(80);
    setMaximumHeight(264);
  }

 protected:
  void paintEvent(QPaintEvent*) override {
    // An illustrative wireframe, deliberately confined to the start screen.
    // No synthetic coordinates enter the reconstruction or viewport.
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    p.translate(width() / 2., height() / 2.);
    const qreal scale = std::min(width() / 570., height() / 234.);
    p.scale(scale, scale);

    const auto position = [](double x, double y) {
      const auto hill = [](double x0, double y0, double h) {
        return h * std::exp(-x0 * x0 - y0 * y0);
      };
      double z = hill((x + .15) * 3.6, (y + .08) * 2.8, 90) +
                 hill((x - .36) * 3.4, (y + .32) * 3.1, 49) +
                 hill((x + .5) * 3., (y - .34) * 3.9, 38);
      z *= 1 + .065 * std::sin(x * 25 + y * 8) + .04 * std::sin(y * 24 - x * 9);
      return QPointF(158 * x - 83 * y, 28 * x + 52 * y + 25 - z);
    };
    for (int i = -30; i <= 30; ++i) {
      for (int j = -44; j <= 44; ++j) {
        const auto pt = position(j / 44., i / 30.);
        const auto c = (i + j) % 6 == 0 ? QColor("#c1182c") : QColor("#e12b40");
        const double attenuation =
            std::min(1., (106. - std::abs(i) - std::abs(j)) / 58.);
        if (i % 3 == 0 && j % 4 == 0) {
          p.setPen(QPen(QColor(220, 38, 59, int(88 * attenuation)), .85));
          if (j < 44) p.drawLine(pt, position((j + 4) / 44., i / 30.));
          if (i < 30) p.drawLine(pt, position(j / 44., (i + 3) / 30.));
          if (i < 30 && j < 44)
            p.drawLine(pt, position((j + 4) / 44., (i + 3) / 30.));
        }
        auto dot = c;
        dot.setAlphaF(attenuation *
                      (.60 + .35 * std::sin(218.2 * i + 64.23 * j)));
        p.setPen(QPen(dot,
                      (i % 3 == 0 && j % 4 == 0) ? 2.8 : 1.7,
                      Qt::SolidLine,
                      Qt::RoundCap));
        p.drawPoint(pt);
      }
    }
    const auto frustum = [&p](double x, double y, double angle, double reach) {
      p.save();
      p.translate(x, y);
      p.rotate(angle);
      p.setPen(QPen(QColor(207, 38, 56, 122), 1, Qt::DashLine));
      p.drawLine(QPointF(0, 22), QPointF(0, reach));
      QPolygonF quad;
      quad << QPointF(-17, 13) << QPointF(11, 10) << QPointF(18, 22)
           << QPointF(-10, 26);
      p.setPen(QPen(QColor("#d41831"), 1.45));
      p.setBrush(QColor(236, 61, 75, 29));
      p.drawPolygon(quad);
      for (auto q : quad) p.drawLine(QPointF(0, 0), q);
      p.setBrush(QColor("#e52740"));
      p.drawEllipse(QPointF(), 2., 2.);
      p.restore();
    };
    frustum(-198, -81, -44, 119);
    frustum(51, -108, 25, 68);
    frustum(189, -28, 58, 95);
  }
};

class Welcome final : public QWidget {
 public:
  explicit Welcome(QWidget* parent) : QWidget(parent) {
    setObjectName("studioWelcome");
  }

 protected:
  void paintEvent(QPaintEvent*) override {
    QPainter p(this);
    p.fillRect(rect(), QColor("#f7f8fa"));
    QRadialGradient g(
        width() * .48, height() * .42, qMax(width(), height()) * .68);
    g.setColorAt(0, QColor("#ffffff"));
    g.setColorAt(1, QColor("#f7f8fa"));
    p.fillRect(rect(), g);
    p.setPen(QColor(109, 121, 138, 35));
    for (int x = width() / 2 % 24; x < width(); x += 24)
      for (int y = height() / 2 % 24; y < height(); y += 24) p.drawPoint(x, y);
  }
};
}  // namespace

QIcon StudioIcon() {
  QPixmap icon(192, 192);
  icon.fill(Qt::transparent);
  QPainter p(&icon);
  p.scale(8, 8);
  p.setRenderHint(QPainter::Antialiasing);
  p.setPen(Qt::NoPen);
  auto face = [&p](QColor c, std::initializer_list<QPointF> pts) {
    QPolygonF poly;
    for (const auto& pt : pts) poly << pt;
    p.setBrush(c);
    p.drawPolygon(poly);
  };
  face(QColor("#ff6873"), {{1, 6.7}, {12, 1}, {23, 6.7}, {12, 12.4}});
  face(QColor("#ee293d"), {{1, 8.5}, {11.1, 13.8}, {11.1, 23.1}, {1, 17.7}});
  face(QColor("#b9142b"),
       {{12.9, 13.8},
        {23, 8.5},
        {23, 12.1},
        {16.3, 15.7},
        {16.3, 18.1},
        {23, 14.6},
        {23, 17.7},
        {12.9, 23.1}});
  p.end();
  return QIcon(icon);
}

void InstallStudioStyle(QApplication* app) {
  app->setStyle(new StudioStyle);
  QFont f = app->font();
  f.setFamilies(
      {"Segoe UI", "Microsoft YaHei UI", "Noto Sans CJK SC", "sans-serif"});
  f.setPointSizeF(10.5);
  app->setFont(f);
  QPalette pal;
  for (auto group :
       {QPalette::Active, QPalette::Inactive, QPalette::Disabled}) {
    const QColor fg(group == QPalette::Disabled ? "#a0a9b6" : "#343d4c");
    for (auto role :
         {QPalette::Text, QPalette::WindowText, QPalette::ButtonText})
      pal.setColor(group, role, fg);
    pal.setColor(group, QPalette::Window, QColor("#ffffff"));
    pal.setColor(group, QPalette::Base, QColor("#ffffff"));
    pal.setColor(group, QPalette::AlternateBase, QColor("#ffffff"));
    pal.setColor(group, QPalette::Button, QColor("#f6f7f9"));
    pal.setColor(group, QPalette::Highlight, QColor("#d82136"));
    pal.setColor(group, QPalette::HighlightedText, QColor("#ffffff"));
    pal.setColor(group, QPalette::Link, QColor(kAccent));
    pal.setColor(group, QPalette::ToolTipBase, QColor("#f6f7f9"));
    pal.setColor(group, QPalette::ToolTipText, QColor("#343d4c"));
    pal.setColor(group, QPalette::PlaceholderText, QColor("#808a98"));
  }
  app->setPalette(pal);
  QFile qss(":/studio.qss");
  if (qss.open(QIODevice::ReadOnly))
    app->setStyleSheet(QString::fromUtf8(qss.readAll()));
}

StudioShell::StudioShell(MainWindow* owner) : QObject(owner), window_(owner) {
  AddMenuControls();
  RestyleTools();
  AddInspector();
  AddWelcome();
  auto* w = window_;
  w->dock_log_widget_->setObjectName("studioLog");
  w->dock_log_widget_->hide();
  auto* log = new QToolButton;
  log->setObjectName("studioLogToggle");
  log->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
  log->setIcon(w->action_log_show_->icon());
  log->setCheckable(true);
  connect(log,
          &QToolButton::toggled,
          w->dock_log_widget_,
          &QDockWidget::setVisible);
  connect(w->dock_log_widget_,
          &QDockWidget::visibilityChanged,
          log,
          &QToolButton::setChecked);
  w->statusBar()->addPermanentWidget(log);
  w->statusBar()->setSizeGripEnabled(false);
  auto* status = w->model_viewer_widget_->statusbar_status_label;
  status->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
  w->statusbar_timer_label_->setAlignment(Qt::AlignLeft | Qt::AlignVCenter);
  Bind([w, log](bool zh) {
    w->dock_log_widget_->setWindowTitle(zh ? "运行日志" : "Log");
    log->setText(zh ? " 日志" : " Log");
  });
  Retranslate();
}

void StudioShell::Bind(std::function<void(bool)> callback) {
  translations_.push_back(std::move(callback));
}

void StudioShell::Retranslate() {
  for (const auto& update : translations_) update(StudioChinese());
  Refresh();
}

void StudioShell::AddMenuControls() {
  auto* w = window_;
  auto* menu = w->menuBar();
  menu->setNativeMenuBar(false);
  auto* brand = new QWidget(menu);
  auto* line = new QHBoxLayout(brand);
  line->setContentsMargins(15, 0, 20, 0);
  line->setSpacing(8);
  auto* symbol = Label("", "studioLogo");
  symbol->setPixmap(StudioIcon().pixmap(26, 26));
  line->addWidget(symbol);
  line->addWidget(Label("cuMAP", "studioBrand"));
  menu->setCornerWidget(brand, Qt::TopLeftCorner);
  auto* box = new QWidget(menu);
  auto* right = new QHBoxLayout(box);
  right->setContentsMargins(6, 4, 14, 4);
  right->setSpacing(10);
  auto* backend = Label("", "studioMuted");
  right->addWidget(backend);
  solver_ = new QComboBox;
  solver_->setObjectName("studioSolver");
  solver_->addItem("Ceres");
  if (StudioBackendAvailable()) solver_->addItem("cuNLS");
  solver_->setMinimumWidth(98);
  right->addWidget(solver_);
  connect(
      solver_, QOverload<int>::of(&QComboBox::activated), this, [this](int i) {
        auto* w = window_;
        if (CheckStudioMapperIdle(w, w->mapper_controller_.get()))
          ApplyStudioBackend(w->options_, i == 1);
        Refresh();
      });
  auto* lang = new QToolButton;
  language_ = lang;
  lang->setObjectName("studioLanguage");
  lang->setMinimumWidth(88);
  right->addWidget(lang);
  menu->setCornerWidget(box, Qt::TopRightCorner);
  Bind([this, backend, lang](bool zh) {
    backend->setText(zh ? "求解器" : "Solver");
    solver_->setToolTip(
        zh ? "cuNLS 加速增量重建和独立光束法平差。其他建图方式沿用原求解器。"
           : "cuNLS accelerates incremental mapping and standalone BA. Other "
             "mappers keep their original solver.");
    lang->setText(zh ? "English" : "简体中文");
    lang->setToolTip(zh ? "切换到英文" : "Switch to simplified Chinese");
  });
  connect(lang, &QToolButton::clicked, this, [this]() {
    SetStudioChinese(!StudioChinese());
    Retranslate();
  });
}

void StudioShell::RestyleTools() {
  auto* w = window_;
  auto* start =
      qobject_cast<QToolButton*>(w->reconstruction_toolbar_->widgetForAction(
          w->action_reconstruction_start_));
  if (start) {
    start->setObjectName("studioRun");
    start->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
  }
  int i = 0;
  for (auto* bar : {w->file_toolbar_,
                    w->preprocessing_toolbar_,
                    w->reconstruction_toolbar_,
                    w->render_toolbar_,
                    w->extras_toolbar_}) {
    bar->setObjectName("tools" + QString::number(++i));
    bar->setIconSize({19, 19});
    bar->setMovable(true);
  }
}

void StudioShell::AddWelcome() {
  auto* w = window_;
  auto* area = new QWidget;
  auto* layer = new QGridLayout(area);
  layer->setContentsMargins(0, 0, 0, 0);
  auto* viewer = w->takeCentralWidget();
  layer->addWidget(viewer, 0, 0);
  auto* welcome = new Welcome(area);
  welcome_ = welcome;
  layer->addWidget(welcome, 0, 0);
  w->setCentralWidget(area);
  auto* v = new QVBoxLayout(welcome);
  v->setContentsMargins(12, 0, 12, 0);
  v->setSpacing(0);
  v->addStretch(3);
  auto* art = new Terrain(welcome);
  v->addWidget(art, 5);
  v->addSpacing(12);
  auto* title = Label("", "studioHero");
  title->setAlignment(Qt::AlignCenter);
  v->addWidget(title);
  v->addSpacing(10);
  auto* caption = Label("", "studioCaption");
  caption->setAlignment(Qt::AlignCenter);
  v->addWidget(caption);
  v->addSpacing(26);
  auto* buttons = new QHBoxLayout;
  buttons->addStretch();
  buttons->setSpacing(12);
  auto add = [&](QAction* action,
                 const char* key,
                 const char* cn,
                 const char* en) {
    auto* button = new QPushButton;
    button->setObjectName(key);
    button->setMinimumHeight(40);
    button->setCursor(Qt::PointingHandCursor);
    if (action != w->action_project_new_) button->setIcon(action->icon());
    connect(button, &QPushButton::clicked, action, &QAction::trigger);
    connect(action, &QAction::changed, button, [button, action]() {
      button->setEnabled(action->isEnabled());
    });
    buttons->addWidget(button);
    Bind([=](bool zh) {
      button->setText(zh ? cn : en);
      button->setToolTip(action->shortcut().toString(QKeySequence::NativeText));
    });
  };
  add(w->action_project_new_, "studioNew", "＋  新建项目", "+  New project");
  add(w->action_project_open_, "studioOpen", " 打开项目", " Open project");
  add(w->action_import_, "studioImport", " 导入模型", " Import model");
  buttons->addStretch();
  v->addLayout(buttons);
  v->addStretch(5);
  Bind([title, caption](bool zh) {
    title->setText(zh ? "开始三维重建" : "Start a reconstruction");
    caption->setText(
        zh ? "从照片新建项目，或将模型文件夹、PLY 文件拖入此处。"
           : "Start from photos or drop a model folder or PLY file here.");
  });
}

void StudioShell::AddInspector() {
  auto* w = window_;
  auto* view = w->model_viewer_widget_;
  auto* dock = new QDockWidget(w);
  dock->setObjectName("studioScene");
  dock->setAllowedAreas(Qt::LeftDockWidgetArea | Qt::RightDockWidgetArea);
  auto* scroll = new QScrollArea;
  scroll->setFrameShape(QFrame::NoFrame);
  scroll->setWidgetResizable(true);
  scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
  auto* panel = new QWidget;
  panel->setObjectName("studioPanel");
  scroll->setWidget(panel);
  scroll->setMinimumWidth(248);
  dock->setWidget(scroll);
  w->addDockWidget(Qt::RightDockWidgetArea, dock);
  w->resizeDocks({dock}, {266}, Qt::Horizontal);
  auto* menus = w->menuBar();
  for (auto* a : menus->actions()) {
    if (a->menu() && a->menu()->actions().contains(w->action_render_options_)) {
      a->menu()->addSeparator();
      a->menu()->addAction(dock->toggleViewAction());
      break;
    }
  }
  auto* rows = new QVBoxLayout(panel);
  rows->setContentsMargins(17, 12, 17, 12);
  rows->setSpacing(6);
  auto header = [&](const char* zh, const char* en) {
    auto* h = Label("", "studioSection");
    Bind([=](bool cn) { h->setText(cn ? zh : en); });
    rows->addWidget(h);
  };
  auto separator = [&]() {
    rows->addSpacing(5);
    auto* line = new QFrame;
    line->setObjectName("studioDivider");
    line->setFixedHeight(1);
    rows->addWidget(line);
    rows->addSpacing(3);
  };
  Bind([dock](bool zh) { dock->setWindowTitle(zh ? "场景" : "Scene"); });
  auto* selector = w->reconstruction_manager_widget_;
  selector->setSizeAdjustPolicy(
      QComboBox::AdjustToMinimumContentsLengthWithIcon);
  selector->setMinimumContentsLength(8);
  selector->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Fixed);
  selector->Update();
  rows->addWidget(selector);
  rows->addSpacing(5);
  auto measure = [&](const char* zh, const char* en) {
    auto* r = new QHBoxLayout;
    auto* key = Label("", "studioMuted");
    auto* val = Label("0", "studioValue");
    val->setTextInteractionFlags(Qt::TextSelectableByMouse);
    r->addWidget(key);
    r->addStretch();
    r->addWidget(val);
    rows->addLayout(r);
    Bind([=](bool cn) { key->setText(cn ? zh : en); });
    return val;
  };
  images_ = measure("已注册图像", "Registered images");
  cameras_ = measure("相机", "Cameras");
  points_ = measure("三维点", "3D points");
  separator();
  header("视角", "View");
  auto* grid = new QGridLayout;
  grid->setSpacing(6);
  for (int i = 0; i < 4; ++i) {
    auto* b = new QPushButton;
    b->setObjectName("studioView" + QString::number(i));
    b->setMinimumHeight(29);
    b->setCursor(Qt::PointingHandCursor);
    grid->addWidget(b, i / 2, i % 2);
    connect(b, &QPushButton::clicked, view, [=]() { view->SetStudioView(i); });
    Bind([b, i](bool zh) {
      const char* cn[] = {"等轴测", "正视", "俯视", "右视"};
      const char* en[] = {"Isometric", "Front", "Top", "Right"};
      b->setText(zh ? cn[i] : en[i]);
    });
  }
  rows->addLayout(grid);
  auto* frame = new QPushButton(w->action_render_reset_view_->icon(), "");
  frame->setObjectName("studioFit");
  connect(
      frame, &QPushButton::clicked, view, &ModelViewerWidget::CenterStudioView);
  rows->addWidget(frame);
  Bind([frame](bool zh) {
    frame->setText(zh ? "  居中显示" : "  Center view");
  });
  separator();
  header("显示", "Display");
  auto visibility =
      [&](const char* id, const char* zh, const char* en, bool value) {
        auto* check = new QCheckBox;
        check->setObjectName(id);
        check->setChecked(value);
        check->setMinimumHeight(23);
        rows->addWidget(check);
        Bind([=](bool cn) { check->setText(cn ? zh : en); });
        return check;
      };
  auto* cams = visibility(
      "studioCameras", "相机视锥", "Camera frustums", view->CamerasVisible());
  auto* cloud =
      visibility("studioPoints", "点云", "Point cloud", view->PointsVisible());
  auto* axes = visibility("studioGrid", "坐标网格", "Coordinate grid", true);
  connect(
      cams, &QCheckBox::toggled, view, &ModelViewerWidget::SetCamerasVisible);
  connect(
      cloud, &QCheckBox::toggled, view, &ModelViewerWidget::SetPointsVisible);
  connect(axes, &QCheckBox::toggled, view, [view](bool on) {
    if (on)
      view->EnableCoordinateGrid();
    else
      view->DisableCoordinateGrid();
  });
  rows->addSpacing(4);
  point_size_ = measure("点大小", "Point size");
  size_ = new QSlider(Qt::Horizontal);
  size_->setObjectName("studioPointSize");
  size_->setRange(1, 32);
  size_->setMinimumHeight(23);
  connect(size_, &QSlider::valueChanged, view, [this, view](int value) {
    view->SetPointSize(value * .5f);
    point_size_->setText(QString::number(value * .5f, 'f', 1) + " px");
  });
  rows->addWidget(size_);
  rows->addStretch();
  auto* advanced = new QPushButton(w->action_render_options_->icon(), "");
  advanced->setObjectName("studioAdvanced");
  Bind([advanced](bool zh) {
    advanced->setText(zh ? "  渲染选项" : "  Render options");
  });
  connect(advanced,
          &QPushButton::clicked,
          w->action_render_options_,
          &QAction::trigger);
  rows->addWidget(advanced);
}

void StudioShell::Refresh() {
  auto* w = window_;
  auto* view = w->model_viewer_widget_;
  // Only inspect the GUI's cached copy. Live mapper data is owned by its
  // worker.
  const bool data = view->reconstruction || view->point_cloud.has_value() ||
                    view->surface_mesh.has_value();
  const bool busy = w->mapper_controller_ &&
                    w->mapper_controller_->IsStarted() &&
                    !w->mapper_controller_->IsFinished();
  const bool project =
      !w->options_.database_path->empty() && !w->options_.image_path->empty();
  welcome_->setVisible(!data && !project && !busy);
  if (!welcome_->isHidden()) welcome_->raise();
  const QLocale fmt(QLocale::English, QLocale::UnitedStates);
  const auto count = [&](size_t n) {
    return fmt.toString(static_cast<qulonglong>(n));
  };
  images_->setText(count(view->reg_image_ids.size()));
  cameras_->setText(count(view->cameras.size()));
  points_->setText(count(view->point_cloud ? view->point_cloud->size()
                                           : view->points3D.size()));
  if (!size_->isSliderDown()) {
    const QSignalBlocker lock(size_);
    size_->setValue(qRound(view->PointSize() * 2.f));
    point_size_->setText(QString::number(view->PointSize(), 'f', 1) + " px");
  }
  solver_->setEnabled(StudioBackendAvailable() && !busy);
  if (!solver_->view()->isVisible())
    solver_->setCurrentIndex(StudioBackendEnabled(w->options_) ? 1 : 0);
}
}  // namespace colmap
