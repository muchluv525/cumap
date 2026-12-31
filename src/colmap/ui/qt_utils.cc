// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/ui/qt_utils.h"

#include <QFileInfo>
#include <QIconEngine>
#include <QPainter>
#include <QPainterPath>
#include <QPixmap>
#include <algorithm>
#include <initializer_list>
#include <utility>

namespace colmap {
namespace {

// Draw on a 24-unit grid, with rounded strokes and a two-unit optical margin.
// Keep the existing resource names so QAction and toolbar code stay identical.
void DrawActionGlyph(QPainter& p, const QString& name, QIcon::Mode mode) {
  const bool disabled = mode == QIcon::Disabled;
  const bool active = mode == QIcon::Active || mode == QIcon::Selected;
  const QColor ink = disabled ? QColor(183, 190, 201)
                     : active ? QColor(179, 19, 40)
                              : QColor(67, 78, 97);
  const QColor accent = disabled ? QColor(195, 200, 209)
                        : active ? QColor(198, 15, 39)
                                 : QColor(220, 38, 59);

  const auto pen = [&](const QColor& color, qreal width = 1.8) {
    p.setBrush(Qt::NoBrush);
    p.setPen(QPen(color, width, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
  };
  const auto fill = [&](const QColor& color) {
    p.setPen(Qt::NoPen);
    p.setBrush(color);
  };
  const auto path = [&](std::initializer_list<QPointF> points) {
    p.drawPolyline(points.begin(), static_cast<int>(points.size()));
  };
  const auto line = [&](qreal x1, qreal y1, qreal x2, qreal y2) {
    p.drawLine(QLineF(x1, y1, x2, y2));
  };
  const auto circle = [&](qreal x, qreal y, qreal r) {
    p.drawEllipse(QPointF(x, y), r, r);
  };
  const auto box = [&](qreal x, qreal y, qreal w, qreal h, qreal r = 2.0) {
    p.drawRoundedRect(QRectF(x, y, w, h), r, r);
  };
  const auto plus = [&](qreal x, qreal y, qreal r) {
    line(x - r, y, x + r, y);
    line(x, y - r, x, y + r);
  };
  const auto rotate = [&](qreal degrees) {
    p.translate(12, 12);
    p.rotate(degrees);
    p.translate(-12, -12);
  };
  const auto corner_arrow = [&]() {
    pen(accent, 2);
    path({{14, 4}, {20, 4}, {20, 10}});
    line(20, 4, 12, 12);
  };

  pen(ink);
  if (name == "project-new") {
    path({{19, 9},
          {19, 21},
          {5, 21},
          {5, 3},
          {13, 3},
          {19, 9},
          {13, 9},
          {13, 3}});
    pen(accent, 2);
    plus(12, 15, 3);
  } else if (name == "project-open") {
    path({{3, 19}, {3, 5}, {9, 5}, {11, 7}, {19, 7}, {19, 10}});
    pen(accent);
    path({{3, 19}, {6, 10.5}, {22, 10.5}, {19, 19}, {3, 19}});
  } else if (name == "project-edit") {
    path({{11, 4}, {4, 4}, {4, 20}, {20, 20}, {20, 13}});
    pen(accent);
    path({{9, 15}, {10, 11}, {18, 3}, {21, 6}, {13, 14}, {9, 15}});
    line(16, 5, 19, 8);
  } else if (name == "project-save" || name == "project-save-as") {
    const bool copy = name == "project-save-as";
    path({{copy ? 11.0 : 20.0, 20},
          {4, 20},
          {4, 4},
          {16, 4},
          {20, 8},
          {20, copy ? 11.0 : 20.0}});
    path({{8, 4}, {8, 10}, {15, 10}, {15, 4}});
    pen(accent);
    if (copy) {
      plus(17.5, 17.5, 3.5);
    } else {
      path({{8, 20}, {8, 15}, {16, 15}, {16, 20}});
    }
  } else if (name == "import" || name == "export") {
    path({{4, 15}, {4, 20}, {20, 20}, {20, 15}});
    pen(accent, 2);
    line(12, 3, 12, 15);
    if (name == "import") {
      path({{7.5, 10.5}, {12, 15}, {16.5, 10.5}});
    } else {
      path({{7.5, 7.5}, {12, 3}, {16.5, 7.5}});
    }
  } else if (name == "import-from") {
    path({{8, 9}, {8, 4}, {20, 4}, {20, 20}, {8, 20}, {8, 15}});
    pen(accent, 2);
    line(2.5, 12, 15, 12);
    path({{11.5, 8.5}, {15, 12}, {11.5, 15.5}});
  } else if (name == "export-all") {
    path({{4, 9}, {4, 21}, {16, 21}});
    path({{10, 5}, {8, 5}, {8, 17}, {20, 17}, {20, 14}});
    corner_arrow();
  } else if (name == "export-as") {
    path({{10, 5}, {4, 5}, {4, 20}, {19, 20}, {19, 14}});
    corner_arrow();
  } else if (name == "export-as-text") {
    box(4, 3, 16, 18);
    pen(accent);
    line(8.5, 8, 15.5, 8);
    line(12, 8, 12, 16);
    line(10, 16, 14, 16);
  } else if (name == "feature-extraction") {
    for (int i = 0; i < 4; ++i) {
      path({{3, 8}, {3, 3}, {8, 3}});
      rotate(90);
    }
    fill(accent);
    circle(8.5, 10.5, 1.8);
    circle(15, 8, 1.5);
    circle(13, 15.5, 1.9);
  } else if (name == "feature-matching") {
    box(2.5, 4, 7, 16, 1.5);
    box(14.5, 4, 7, 16, 1.5);
    pen(accent, 1.5);
    line(6, 9.5, 18, 14.5);
    line(6, 16, 18, 8);
    fill(accent);
    for (const QPointF& q :
         {QPointF(6, 9.5), QPointF(18, 14.5), QPointF(6, 16), QPointF(18, 8)}) {
      circle(q.x(), q.y(), 1.35);
    }
  } else if (name == "database-management") {
    line(4, 6, 4, 18);
    line(20, 6, 20, 18);
    p.drawArc(QRectF(4, 15, 16, 6), 180 * 16, 180 * 16);
    p.drawArc(QRectF(4, 9, 16, 6), 180 * 16, 180 * 16);
    pen(accent);
    p.drawEllipse(QRectF(4, 3, 16, 6));
  } else if (name == "automatic-reconstruction") {
    path({{3, 18}, {14, 7}, {17, 10}, {6, 21}, {3, 18}});
    line(10.5, 10.5, 13.5, 13.5);
    pen(accent, 1.7);
    plus(6, 6, 2.5);
    plus(19, 4, 1.6);
    plus(18, 17, 2.6);
  } else if (name == "reconstruction-start" || name == "reconstruction-step") {
    const bool start = name == "reconstruction-start";
    const qreal left = start ? 6.5 : 4.5;
    QPainterPath triangle;
    triangle.moveTo(left, 4);
    triangle.lineTo(left + 12.5, 12);
    triangle.lineTo(left, 20);
    triangle.closeSubpath();
    pen(start ? accent : ink, 1.5);
    p.setBrush(start && !disabled ? QColor(255, 255, 255) : ink);
    p.drawPath(triangle);
    if (!start) {
      pen(accent, 2.2);
      line(20.5, 4, 20.5, 20);
    }
  } else if (name == "reconstruction-pause") {
    fill(ink);
    box(5.5, 4.5, 4.5, 15, 1.5);
    box(14, 4.5, 4.5, 15, 1.5);
  } else if (name == "reconstruction-reset") {
    p.drawArc(QRectF(4, 4, 16, 16), 184 * 16, 326 * 16);
    pen(accent);
    path({{4, 3}, {4, 9}, {10, 9}});
  } else if (name == "reconstruction-normalize") {
    for (int i = 0; i < 4; ++i) {
      path({{3, 7}, {7, 7}, {7, 3}});
      line(3, 3, 7, 7);
      rotate(90);
    }
    pen(accent);
    circle(12, 12, 2.8);
  } else if (name == "reconstruction-options") {
    for (int i = 0; i < 3; ++i) {
      const qreal y = 5 + 7 * i;
      const qreal x = (i == 1) ? 16 : 8;
      pen(ink, 1.7);
      line(3, y, x - 2.5, y);
      line(x + 2.5, y, 21, y);
      pen(accent, 1.7);
      circle(x, y, 2.35);
    }
  } else if (name == "bundle-adjustment") {
    pen(ink, 1.6);
    path({{12, 6}, {12, 12.5}, {6, 16.5}});
    line(12, 12.5, 18, 16.5);
    circle(12, 4.5, 2.1);
    circle(4.5, 17.5, 2.1);
    circle(19.5, 17.5, 2.1);
    fill(accent);
    circle(12, 12.5, 3);
  } else if (name == "dense-reconstruction") {
    path({{3, 12}, {12, 17}, {21, 12}});
    path({{3, 16}, {12, 21}, {21, 16}});
    pen(accent);
    path({{3, 8}, {12, 3}, {21, 8}, {12, 13}, {3, 8}});
    fill(accent);
    circle(12, 8, 1.4);
  } else if (name == "render-enabled" || name == "render-disabled") {
    QPainterPath eye;
    eye.moveTo(2, 12);
    eye.cubicTo(7, 3, 17, 3, 22, 12);
    eye.cubicTo(17, 21, 7, 21, 2, 12);
    p.drawPath(eye);
    if (name == "render-enabled") {
      pen(accent);
      circle(12, 12, 3);
    } else {
      pen(accent, 2.2);
      line(4, 4, 20, 20);
    }
  } else if (name == "render-reset-view") {
    path({{12, 2.5},
          {20.5, 7.3},
          {20.5, 16.7},
          {12, 21.5},
          {3.5, 16.7},
          {3.5, 7.3},
          {12, 2.5}});
    pen(accent, 1.6);
    path({{3.5, 7.3}, {12, 12}, {20.5, 7.3}});
    line(12, 12, 12, 21.5);
  } else if (name == "render-options") {
    for (int i = 0; i < 8; ++i) {
      line(12, 2, 12, 4.5);
      rotate(45);
    }
    pen(accent);
    circle(12, 12, 4.6);
  } else if (name == "reconstruction-stats") {
    path({{3, 4}, {3, 20}, {21, 20}});
    fill(ink);
    box(6.5, 11, 3.5, 6, 0.9);
    box(12, 5, 3.5, 12, 0.9);
    fill(accent);
    box(17.5, 8, 3.5, 9, 0.9);
  } else if (name == "match-matrix") {
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        fill(r == c ? accent : ink);
        box(3.5 + 6.5 * c, 3.5 + 6.5 * r, 4, 4, 0.8);
      }
    }
  } else if (name == "log") {
    box(2.5, 4, 19, 16, 2.5);
    pen(accent);
    path({{6.5, 9}, {10, 12}, {6.5, 15}});
    line(13, 15, 17.5, 15);
  } else if (name == "grab-image") {
    path({{3, 7.5},
          {7, 7.5},
          {9, 4},
          {15, 4},
          {17, 7.5},
          {21, 7.5},
          {21, 19.5},
          {3, 19.5},
          {3, 7.5}});
    pen(accent);
    circle(12, 13, 3.5);
  } else if (name == "grab-movie") {
    box(2.5, 5.5, 13, 13, 2.5);
    pen(accent);
    path({{15.5, 10}, {21.5, 6.5}, {21.5, 17.5}, {15.5, 14}});
    fill(accent);
    circle(6.5, 9.5, 1.45);
  } else if (name == "undistort") {
    box(3, 3, 18, 18, 2.5);
    pen(accent, 1.5);
    for (int i = 0; i < 4; ++i) {
      QPainterPath curve;
      curve.moveTo(8, 3);
      curve.quadTo(5, 12, 8, 21);
      p.drawPath(curve);
      rotate(90);
    }
  }
}

class ActionIconEngine final : public QIconEngine {
 public:
  explicit ActionIconEngine(QString name) : name_(std::move(name)) {}

  QIconEngine* clone() const override { return new ActionIconEngine(name_); }

  void paint(QPainter* painter,
             const QRect& rect,
             QIcon::Mode mode,
             QIcon::State) override {
    const qreal side = std::min(rect.width(), rect.height());
    if (side <= 0) {
      return;
    }
    painter->save();
    painter->setRenderHint(QPainter::Antialiasing);
    painter->translate(rect.x() + (rect.width() - side) / 2,
                       rect.y() + (rect.height() - side) / 2);
    painter->scale(side / 24, side / 24);
    DrawActionGlyph(*painter, name_, mode);
    painter->restore();
  }

  QPixmap pixmap(const QSize& size,
                 QIcon::Mode mode,
                 QIcon::State state) override {
    QPixmap image(size);
    image.fill(Qt::transparent);
    QPainter painter(&image);
    paint(&painter, image.rect(), mode, state);
    painter.end();
    return image;
  }

#if QT_VERSION >= QT_VERSION_CHECK(6, 8, 0)
  QPixmap scaledPixmap(const QSize& size,
                       QIcon::Mode mode,
                       QIcon::State state,
                       qreal scale) override {
    QPixmap image = pixmap(size * scale, mode, state);
    image.setDevicePixelRatio(scale);
    return image;
  }
#endif

 private:
  const QString name_;
};

}  // namespace

QIcon ThemedIcon(const QString& resource_path) {
  if (!resource_path.startsWith(":/media/") ||
      !resource_path.endsWith(".svg") ||
      resource_path.endsWith("colmap-logo.svg")) {
    return QIcon(resource_path);
  }
  return QIcon(
      new ActionIconEngine(QFileInfo(resource_path).completeBaseName()));
}

Eigen::Matrix4f QMatrixToEigen(const QMatrix4x4& matrix) {
  Eigen::Matrix4f eigen;
  for (size_t r = 0; r < 4; ++r) {
    for (size_t c = 0; c < 4; ++c) {
      eigen(r, c) = matrix(r, c);
    }
  }
  return eigen;
}

QMatrix4x4 EigenToQMatrix(const Eigen::Matrix4f& matrix) {
  QMatrix4x4 qt;
  for (size_t r = 0; r < 4; ++r) {
    for (size_t c = 0; c < 4; ++c) {
      qt(r, c) = matrix(r, c);
    }
  }
  return qt;
}

QImage BitmapToQImageRGB(const Bitmap& bitmap) {
  QImage image(bitmap.Width(), bitmap.Height(), QImage::Format_RGB32);
  for (int y = 0; y < image.height(); ++y) {
    QRgb* image_line = reinterpret_cast<QRgb*>(image.scanLine(y));
    for (int x = 0; x < image.width(); ++x) {
      if (const auto color = bitmap.GetPixel(x, y)) {
        image_line[x] = qRgba(color->r, color->g, color->b, 255);
      }
    }
  }
  return image;
}

QPixmap ShowImagesSideBySide(const QPixmap& image1, const QPixmap& image2) {
  QPixmap image = QPixmap(QSize(image1.width() + image2.width(),
                                std::max(image1.height(), image2.height())));

  image.fill(Qt::black);

  QPainter painter(&image);
  painter.drawImage(0, 0, image1.toImage());
  painter.drawImage(image1.width(), 0, image2.toImage());

  return image;
}

void DrawKeypoints(QPixmap* pixmap,
                   const FeatureKeypoints& points,
                   const QColor& color) {
  if (pixmap->isNull()) {
    return;
  }

  const int pen_width = std::max(pixmap->width(), pixmap->height()) / 2048 + 1;
  const int radius = 3 * pen_width + (3 * pen_width) % 2;
  const float radius2 = radius / 2.0f;

  QPainter painter(pixmap);
  painter.setRenderHint(QPainter::Antialiasing);

  QPen pen;
  pen.setWidth(pen_width);
  pen.setColor(color);
  painter.setPen(pen);

  for (const auto& point : points) {
    painter.drawEllipse(point.x - radius2, point.y - radius2, radius, radius);
  }
}

QPixmap DrawMatches(const QPixmap& image1,
                    const QPixmap& image2,
                    const FeatureKeypoints& points1,
                    const FeatureKeypoints& points2,
                    const FeatureMatches& matches,
                    const QColor& keypoints_color) {
  QPixmap image = ShowImagesSideBySide(image1, image2);

  QPainter painter(&image);
  painter.setRenderHint(QPainter::Antialiasing);

  // Draw keypoints

  const int pen_width = std::max(image.width(), image.height()) / 2048 + 1;
  const int radius = 3 * pen_width + (3 * pen_width) % 2;
  const float radius2 = radius / 2.0f;

  QPen pen;
  pen.setWidth(pen_width);
  pen.setColor(keypoints_color);
  painter.setPen(pen);

  for (const auto& point : points1) {
    painter.drawEllipse(point.x - radius2, point.y - radius2, radius, radius);
  }
  for (const auto& point : points2) {
    painter.drawEllipse(
        image1.width() + point.x - radius2, point.y - radius2, radius, radius);
  }

  // Draw matches

  pen.setWidth(std::max(pen_width / 2, 1));

  for (const auto& match : matches) {
    const point2D_t idx1 = match.point2D_idx1;
    const point2D_t idx2 = match.point2D_idx2;
    pen.setColor(QColor(0, 255, 0));
    painter.setPen(pen);
    painter.drawLine(QPoint(points1[idx1].x, points1[idx1].y),
                     QPoint(image1.width() + points2[idx2].x, points2[idx2].y));
  }

  return image;
}

}  // namespace colmap
