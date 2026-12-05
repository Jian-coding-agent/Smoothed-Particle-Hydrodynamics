#pragma once

#include "case.h"

#include <QColor>
#include <QIcon>
#include <QPixmap>
#include <QString>

class QApplication;

namespace theme {

extern const QColor Bg;
extern const QColor Panel;
extern const QColor Card;
extern const QColor Border;
extern const QColor Text;
extern const QColor Muted;
extern const QColor Accent;
extern const QColor Fluid;
extern const QColor Elastic;
extern const QColor Rigid;

QString styleSheet();
void apply(QApplication &app);
QIcon icon(const QString &name, const QColor &color = QColor("#a9bfd3"),
           int size = 18);
QIcon roleDot(Role role, int size = 10);
QPixmap logo(int size = 40);

} // namespace theme
