// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/ui/studio_language.h"

#include <QAbstractButton>
#include <QAction>
#include <QActionEvent>
#include <QApplication>
#include <QComboBox>
#include <QGroupBox>
#include <QHash>
#include <QHeaderView>
#include <QLabel>
#include <QPointer>
#include <QPushButton>
#include <QRegularExpression>
#include <QScopedValueRollback>
#include <QSettings>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QStyledItemDelegate>
#include <QTabBar>
#include <QTableWidget>
#include <QToolButton>
#include <QTranslator>
#include <atomic>

namespace colmap {
namespace {

std::atomic<bool> chinese{true};

const QHash<QString, QString>& Dictionary() {
  static const auto words = [] {
    static constexpr struct {
      const char* english;
      const char* chinese;
    } entries[] = {
#include "colmap/ui/studio_zh.inc"
    };
    QHash<QString, QString> result;
    for (const auto& item : entries) {
      result.insert(QString::fromUtf8(item.english),
                    QString::fromUtf8(item.chinese));
    }
    return result;
  }();
  return words;
}

// Match complete UI templates. Never apply word substitutions to arbitrary
// paths, user input, log lines, or the contents of editable tables.
QString Translate(const QString& text) {
  if (text.isEmpty()) return text;
  const auto& words = Dictionary();
  const auto it = words.constFind(text);
  if (it != words.cend()) return it.value();

  const auto params = QStringLiteral("<small>Parameters: ");
  if (text.startsWith(params) && text.endsWith("</small>")) {
    return QStringLiteral("<small>参数：") + text.mid(params.size());
  }
  if (text.startsWith("Default output path: system temporary directory ")) {
    return QStringLiteral("默认输出至系统临时目录 ") +
           text.section("usually: ", 1).chopped(1);
  }
  if (text.startsWith("<small>") &&
      text.contains("</small><br><br>COLMAP is a general-purpose") &&
      text.endsWith("https://colmap.github.io/</a>.")) {
    return text.left(text.indexOf("</small>")) +
           QStringLiteral(
               "</small><br><br>COLMAP 提供通用的运动恢复结构（SfM）"
               "与多视图立体匹配（MVS）流程。<br><br>"
               "COLMAP 由核心维护者和社区贡献者共同开发。文档、"
               "源代码和贡献者名单请见 "
               "<a href=\"https://colmap.github.io/\">"
               "https://colmap.github.io/</a>。");
  }
  const auto overwrite = QStringLiteral(
      " already exist in the selected destination. Do you want to overwrite "
      "them?");
  if (text.startsWith("The files <i>") && text.endsWith(overwrite)) {
    QString names = text.chopped(overwrite.size()).mid(10);
    names.replace("</i>, or <i>", QStringLiteral("</i> 或 <i>"));
    names.replace("</i>, <i>", QStringLiteral("</i>、<i>"));
    return QStringLiteral("目标目录中已存在 %1。确定覆盖吗？").arg(names);
  }
  if (text.size() <= 240) {
    struct Pattern {
      QRegularExpression re;
      QString replacement;
    };
    static const Pattern patterns[] = {
        {QRegularExpression(R"(^Time ([0-9]+:\d\d:\d\d:\d\d)$)"),
         QStringLiteral("用时 \\1")},
        {QRegularExpression(R"(^(\d+) Frames - (\d+) Images - (\d+) Points$)"),
         QStringLiteral("\\1 帧 · \\2 张图像 · \\3 个点")},
        {QRegularExpression(
             R"(^Model (\d+) \((\d+) frames, (\d+) images, (\d+) points\)$)"),
         QStringLiteral("模型 \\1（\\2 帧，\\3 张图像，\\4 个点）")},
        {QRegularExpression(R"(^Images: (\d+)\nFeatures: (\d+)$)"),
         QStringLiteral("图像数：\\1\n特征数：\\2")},
        {QRegularExpression(R"(^Cameras: (\d+)$)"),
         QStringLiteral("相机数：\\1")},
        {QRegularExpression(R"(^Pose Priors: (\d+)$)"),
         QStringLiteral("位姿先验数：\\1")},
        {QRegularExpression(R"(^Matched images: (\d+)$)"),
         QStringLiteral("匹配图像数：\\1")},
        {QRegularExpression(R"(^Matches for image pair (\d+) - (\d+)$)"),
         QStringLiteral("图像对 \\1 - \\2 的匹配")},
        {QRegularExpression(R"(^Matches for image (\d+)$)"),
         QStringLiteral("图像 \\1 的匹配")},
        {QRegularExpression(R"(^Image (\d+)$)"), QStringLiteral("图像 \\1")},
        {QRegularExpression(R"(^Point (\d+)$)"), QStringLiteral("三维点 \\1")},
    };
    for (const auto& pattern : patterns) {
      if (pattern.re.match(text).hasMatch()) {
        return QString(text).replace(pattern.re, pattern.replacement);
      }
    }
  }
  static const struct {
    QString source;
    QString target;
  } prefixes[] = {
      {"Failed to import: ", QStringLiteral("导入失败：")},
      {"Failed to read surface mesh: ", QStringLiteral("无法读取表面网格：")},
      {"Failed to read point cloud: ", QStringLiteral("无法读取点云：")},
      {"Image for ", QStringLiteral("图像 · ")},
      {"Depth map for ", QStringLiteral("深度图 · ")},
      {"Normal map for ", QStringLiteral("法线图 · ")}};
  for (const auto& prefix : prefixes) {
    if (text.startsWith(prefix.source)) {
      return prefix.target + text.mid(prefix.source.size());
    }
  }
  return text;
}

// Native file dialogs receive captions before they have a QWidget. Translate
// these tr() calls at the source, keeping all format selection keys unchanged.
class FileDialogTranslator final : public QTranslator {
 public:
  using QTranslator::QTranslator;
  bool isEmpty() const override { return false; }
  QString translate(const char*,
                    const char* source,
                    const char*,
                    int) const override {
    if (!StudioChinese() || !source) return {};
    const QString key = QString::fromUtf8(source);
    if (key == "Select project file" || key == "Select database file" ||
        key == "Save image" || key.startsWith("Choose ") ||
        (key.startsWith("Select ") && key.endsWith("...")) ||
        key.contains(" (*.")) {
      return Dictionary().value(key);
    }
    return {};
  }
};

// The QInputDialog preset picker compares the returned text with English
// strings. Display translated combo items without rewriting the model.
class ChoiceDelegate final : public QStyledItemDelegate {
 public:
  using QStyledItemDelegate::QStyledItemDelegate;
  void initStyleOption(QStyleOptionViewItem* option,
                       const QModelIndex& index) const override {
    QStyledItemDelegate::initStyleOption(option, index);
    // Keep the full frame, image and point counts in the popup. The scene
    // dock shows these statistics separately under the collapsed selector.
    if (qobject_cast<const QComboBox*>(option->widget) &&
        index.data().toString().startsWith("Model ") && index.row() > 0) {
      option->text = (StudioChinese() ? QStringLiteral("模型 %1")
                                      : QStringLiteral("Model %1"))
                         .arg(index.row());
    }
  }
  QString displayText(const QVariant& value,
                      const QLocale& locale) const override {
    return StudioText(QStyledItemDelegate::displayText(value, locale));
  }
};

void UpdateChoices(QComboBox* combo) {
  if (combo->isEditable() || combo->count() == 0) return;
  if (!combo->property("_cuMapChoiceDisplay").toBool()) {
    // Only known COLMAP option lists. Ignore models populated by the user.
    const QString first = combo->itemText(0);
    if (Translate(first) == first && first != "SIFT" && first != "Poisson") {
      return;
    }
    combo->setProperty("_cuMapChoiceDisplay", true);
    combo->setItemDelegate(new ChoiceDelegate(combo));
#if QT_VERSION >= QT_VERSION_CHECK(6, 9, 0)
    combo->setLabelDrawingMode(QComboBox::LabelDrawingMode::UseDelegate);
#endif
  }
  combo->update();
}

// Save both values per field. If an action changes from Start to Resume or the
// application rewrites a counter, the new English source supersedes the old
// one.
template <typename Write>
void UpdateField(QObject* obj,
                 const QByteArray& key,
                 const QString& current,
                 Write write) {
  if (current.isEmpty()) return;
  const auto saved = obj->property(key.constData()).toStringList();
  const bool known = saved.size() == 2 && saved.at(1) == current;
  const QString source = known ? saved.at(0) : current;
  const QString label = StudioText(source);
  if (label == current) return;
  if (!known) {
    obj->setProperty(key.constData(), QStringList{source, label});
  }
  write(label);
}

bool Custom(const QObject* object) {
  return object->objectName().startsWith("studio", Qt::CaseInsensitive);
}

void UpdateAction(QAction* action) {
  if (!action || Custom(action)) return;
  UpdateField(
      action, "_cuMapLabel", action->text(), [action](const QString& s) {
        action->setText(s);
      });
  UpdateField(
      action, "_cuMapTip", action->toolTip(), [action](const QString& s) {
        action->setToolTip(s);
      });
  UpdateField(
      action, "_cuMapStatus", action->statusTip(), [action](const QString& s) {
        action->setStatusTip(s);
      });
}

void UpdateTable(QTableWidget* table) {
  // The image, point and statistics inspectors store field names in
  // column zero. Never translate editable database cells or filenames.
  const QSignalBlocker blocker(table);
  const auto update = [table](QTableWidgetItem* item, const QByteArray& key) {
    if (!item) return;
    UpdateField(table, key, item->text(), [item](const QString& s) {
      item->setText(s);
    });
  };
  for (int i = 0; i < table->columnCount(); ++i) {
    update(table->horizontalHeaderItem(i), "_cuMapCol" + QByteArray::number(i));
  }
  if (table->columnCount() == 2 && table->horizontalHeader()->isHidden() &&
      table->rowCount() <= 32 && table->item(0, 0)) {
    const QString first = table->item(0, 0)->text();
    if (first != "image_id" && first != "position" && first != "Cameras" &&
        !table->property("_cuMapRow0").isValid()) {
      return;
    }
    for (int i = 0; i < table->rowCount(); ++i) {
      update(table->item(i, 0), "_cuMapRow" + QByteArray::number(i));
    }
  }
}

void UpdateWidget(QWidget* widget) {
  if (Custom(widget)) return;
  if (!widget->windowTitle().isEmpty()) {
    UpdateField(widget,
                "_cuMapTitle",
                widget->windowTitle(),
                [widget](const QString& s) { widget->setWindowTitle(s); });
  }
  if (!widget->toolTip().isEmpty()) {
    UpdateField(
        widget, "_cuMapTip", widget->toolTip(), [widget](const QString& s) {
          widget->setToolTip(s);
        });
  }
  if (auto* label = qobject_cast<QLabel*>(widget)) {
    UpdateField(label, "_cuMapLabel", label->text(), [label](const QString& s) {
      label->setText(s);
    });
  } else if (auto* button = qobject_cast<QAbstractButton*>(widget)) {
    auto* tool = qobject_cast<QToolButton*>(button);
    if (tool && tool->defaultAction()) return;
    UpdateField(
        button, "_cuMapLabel", button->text(), [button](const QString& s) {
          button->setText(s);
        });
  } else if (auto* group = qobject_cast<QGroupBox*>(widget)) {
    UpdateField(
        group, "_cuMapGroup", group->title(), [group](const QString& s) {
          group->setTitle(s);
        });
  } else if (auto* bar = qobject_cast<QTabBar*>(widget)) {
    for (int i = 0; i < bar->count(); ++i) {
      UpdateField(bar,
                  "_cuMapTab" + QByteArray::number(i),
                  bar->tabText(i),
                  [bar, i](const QString& s) { bar->setTabText(i, s); });
    }
  } else if (auto* combo = qobject_cast<QComboBox*>(widget)) {
    UpdateChoices(combo);
  } else if (auto* table = qobject_cast<QTableWidget*>(widget)) {
    UpdateTable(table);
  } else if (auto* spin = qobject_cast<QAbstractSpinBox*>(widget)) {
    UpdateField(spin,
                "_cuMapSpecial",
                spin->specialValueText(),
                [spin](const QString& s) { spin->setSpecialValueText(s); });
  }
}

class LanguageFilter final : public QObject {
 public:
  using QObject::QObject;

  void Refresh() {
    QScopedValueRollback<bool> guard(updating_, true);
    const auto widgets = QApplication::allWidgets();
    for (auto* widget : widgets) {
      const auto actions =
          widget->findChildren<QAction*>(QString(), Qt::FindDirectChildrenOnly);
      for (auto* action : actions) UpdateAction(action);
    }
    for (auto* widget : widgets) UpdateWidget(widget);
  }

 protected:
  bool eventFilter(QObject* object, QEvent* event) override {
    if (updating_ || !StudioChinese()) return false;
    switch (event->type()) {
      case QEvent::ActionAdded:
      case QEvent::ActionChanged: {
        QScopedValueRollback<bool> guard(updating_, true);
        UpdateAction(static_cast<QActionEvent*>(event)->action());
        break;
      }
      case QEvent::Polish:
      case QEvent::Show:
      case QEvent::WindowTitleChange:
      case QEvent::ToolTipChange:
      case QEvent::LayoutRequest: {
        if (!object->isWidgetType()) break;
        QScopedValueRollback<bool> guard(updating_, true);
        auto* widget = static_cast<QWidget*>(object);
        if (event->type() != QEvent::LayoutRequest) {
          UpdateWidget(widget);
        } else {
          // Dynamic status labels and progress dialogs are rewritten by the
          // pipeline. Only inspect their immediate display children here.
          const auto children = widget->children();
          for (auto* child : children) {
            if (qobject_cast<QLabel*>(child) ||
                qobject_cast<QPushButton*>(child)) {
              UpdateWidget(static_cast<QWidget*>(child));
            }
          }
        }
        break;
      }
      default:
        break;
    }
    return false;
  }

 private:
  bool updating_ = false;
};

QPointer<LanguageFilter> filter;

}  // namespace

void InstallStudioLanguage(QApplication* app) {
  if (!app || filter) return;
  chinese =
      QSettings("cuMAP", "Studio").value("language", "zh").toString() != "en";
  app->installTranslator(new FileDialogTranslator(app));
  filter = new LanguageFilter(app);
  app->installEventFilter(filter);
}

bool StudioChinese() { return chinese.load(); }

void SetStudioChinese(bool enabled) {
  chinese = enabled;
  QSettings("cuMAP", "Studio").setValue("language", enabled ? "zh" : "en");
  if (filter) filter->Refresh();
}

QString StudioText(const QString& english) {
  return StudioChinese() ? Translate(english) : english;
}

}  // namespace colmap
