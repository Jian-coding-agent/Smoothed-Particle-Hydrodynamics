#include "theme.h"

#include <QApplication>
#include <QFontDatabase>
#include <QPainter>
#include <QPalette>
#include <QPainterPath>
#include <QPen>
#include <QPolygonF>

namespace theme {

const QColor Bg("#0b131e");
const QColor Panel("#101a27");
const QColor Card("#111c2a");
const QColor Border("#203044");
const QColor Text("#d7e2ee");
const QColor Muted("#849cb3");
const QColor Accent("#22b8e6");
const QColor Fluid("#38bdf8");
const QColor Elastic("#f59e0b");
const QColor Rigid("#94a3b8");

namespace {

void linePen(QPainter &p, const QColor &c, double width = 1.5)
{
    p.setPen(QPen(c, width, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p.setBrush(Qt::NoBrush);
}

} // namespace

QString styleSheet()
{
    return QStringLiteral(R"QSS(
* { outline: none; }
QMainWindow, QDialog { background: #0b131e; color: #d7e2ee; }
QWidget { color: #d7e2ee; }
QWidget#centralRoot { background: #0b131e; }
QFrame#appHeader { background: #0d1724; border-bottom: 1px solid #1a293b; }
QFrame#centerHeader { background: #0f1926; border-bottom: 1px solid #1a293b; }
QFrame#bottomBar { background: #0c1521; border-top: 1px solid #1a293b; }
QFrame#logPanel { background: #0a121d; border-top: 1px solid #1a293b; }
QFrame[card="true"] { background: #111c2a; border: 1px solid #1a293b; border-radius: 9px; }
QFrame#divider { background: #1a293b; max-height: 1px; min-height: 1px; border: none; }
QLabel { background: transparent; color: #d7e2ee; }
QLabel[role="title"] { color: #f1f7fd; font-size: 15pt; font-weight: 600; }
QLabel[role="subtitle"] { color: #849cb3; font-size: 8.5pt; }
QLabel[role="section"] { color: #a9bdce; font-size: 9pt; font-weight: 600; }
QLabel[role="overline"] { color: #5f7a91; font-size: 7.5pt; font-weight: 600; }
QLabel[role="dim"] { color: #849cb3; font-size: 8.5pt; }
QLabel[role="tiny"] { color: #5d748a; font-size: 8pt; }
QLabel[role="value"] { color: #e3edf7; font-size: 12pt; font-weight: 600; }
QLabel[role="warn"] { color: #fbbf24; font-size: 8pt; }
QLabel[role="error"] { color: #f87171; font-size: 8pt; }
QLabel[role="ok"] { color: #4ade80; font-size: 8pt; }
QLabel#fileChip { color: #b9cadb; background: #111f2e; border: 1px solid #203044;
    border-radius: 12px; padding: 5px 12px; font-size: 8.5pt; }
QLabel#modifiedDot { color: #fbbf24; font-size: 14pt; }
QLabel#badge { color: #8ed8ef; background: #0c2b38; border: 1px solid #14506a;
    border-radius: 8px; padding: 2px 7px; font-size: 7.5pt; }
QLabel#pillOk { color: #4ade80; background: #0e2b1c; border: 1px solid #1c5836;
    border-radius: 9px; padding: 3px 9px; font-size: 8pt; }
QLabel#pillWarn { color: #fbbf24; background: #2c220c; border: 1px solid #5a4512;
    border-radius: 9px; padding: 3px 9px; font-size: 8pt; }
QLabel#pillError { color: #f87171; background: #2d1416; border: 1px solid #5c2327;
    border-radius: 9px; padding: 3px 9px; font-size: 8pt; }
QPushButton { background: #172538; border: 1px solid #2a3e56; border-radius: 6px;
    color: #d5e2ee; padding: 6px 12px; font-size: 9pt; }
QPushButton:hover { background: #1e3048; border-color: #3a5674; }
QPushButton:pressed { background: #142234; }
QPushButton:disabled { color: #5a6d80; background: #111b27; border-color: #1d2a3a; }
QPushButton[role="primary"] { background: #0ea5e9; border: 1px solid #38bdf8;
    color: #06151d; font-weight: 600; padding: 7px 16px; }
QPushButton[role="primary"]:hover { background: #38c8f5; }
QPushButton[role="primary"]:pressed { background: #0795d3; }
QPushButton[role="primary"]:disabled { background: #163a4b; border-color: #1c4d62;
    color: #6b91a0; }
QPushButton[role="ghost"] { background: transparent; border: 1px solid transparent;
    color: #849cb3; padding: 5px 8px; }
QPushButton[role="ghost"]:hover { background: #172538; color: #d7e2ee; }
QPushButton[role="danger"] { color: #fca5a5; background: #261419; border: 1px solid #4a2027; }
QPushButton[role="danger"]:hover { background: #341a20; border-color: #6f2d37; }
QPushButton[role="mini"] { padding: 3px 7px; font-size: 8pt; border-radius: 5px;
    color: #aec2d4; background: #121f2e; border: 1px solid #22344a; }
QPushButton[role="mini"]:hover { background: #1b2d42; border-color: #34506d; }
QToolButton { background: transparent; border: 1px solid transparent; border-radius: 6px;
    color: #849cb3; padding: 5px; }
QToolButton:hover { background: #192a3e; color: #d7e2ee; }
QToolButton[role="view"] { color: #849cb3; padding: 4px 9px; font-size: 8.5pt;
    border: 1px solid transparent; border-radius: 5px; }
QToolButton[role="view"]:hover { background: #172538; color: #d7e2ee; }
QToolButton[role="view"]:checked { background: #123447; border-color: #1d5c78;
    color: #7dd3f0; }
QToolButton[role="icon"] { padding: 4px; border-radius: 5px; }
QToolButton[role="icon"]:checked { background: #123447; border-color: #1d5c78; }
QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox {
    background: #0a1521; border: 1px solid #24374c; border-radius: 5px;
    color: #d8e6f2; padding: 4px 7px; min-height: 21px;
    selection-background-color: #0e7490; selection-color: #eafaff; }
QLineEdit:hover, QDoubleSpinBox:hover, QSpinBox:hover, QComboBox:hover { border-color: #35526e; }
QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus {
    border: 1px solid #22b8e6; background: #0b1825; }
QLineEdit:disabled, QDoubleSpinBox:disabled, QSpinBox:disabled, QComboBox:disabled {
    color: #5f7285; background: #0d1620; border-color: #1c2938; }
QComboBox QAbstractItemView { background: #111e2c; border: 1px solid #2a3e54;
    selection-background-color: #163b4e; selection-color: #dff8ff; outline: none; }
QCheckBox { color: #b7c9da; spacing: 7px; }
QCheckBox::indicator { width: 14px; height: 14px; border-radius: 3px;
    border: 1px solid #37516b; background: #0b1622; }
QCheckBox::indicator:hover { border-color: #4b7594; }
QCheckBox::indicator:checked { background: #22b8e6; border-color: #67d8f7; }
QTreeWidget { background: transparent; border: none; color: #bdcddd; font-size: 9pt;
    show-decoration-selected: 1; outline: none; }
QTreeWidget::item { height: 30px; border-radius: 5px; padding-left: 2px; }
QTreeWidget::item:hover { background: #142333; }
QTreeWidget::item:selected { background: #123447; color: #e7f9ff;
    border: 1px solid #1c536c; }
QTreeWidget::indicator { width: 13px; height: 13px; border-radius: 3px;
    border: 1px solid #38516a; background: #0a1420; }
QTreeWidget::indicator:checked { background: #1fa3c8; border-color: #57d4f2; }
QHeaderView::section { background: #0d1824; color: #849cb3; border: none;
    border-bottom: 1px solid #203044; padding: 5px 4px; font-size: 8pt; }
QTableWidget { background: #0b1521; alternate-background-color: #0d1825;
    border: 1px solid #223449; border-radius: 5px; gridline-color: #182737;
    color: #c2d3e2; selection-background-color: #14394d; selection-color: #ecfaff;
    font-size: 8.5pt; }
QTableWidget::item { padding: 2px 4px; }
QTableWidget QLineEdit { border: none; border-radius: 0; padding: 2px 4px; }
QScrollArea { border: none; background: transparent; }
QScrollArea > QWidget > QWidget { background: transparent; }
QScrollBar:vertical { background: transparent; width: 9px; margin: 2px 1px; }
QScrollBar::handle:vertical { background: #294058; border-radius: 4px; min-height: 28px; }
QScrollBar::handle:vertical:hover { background: #385a78; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QScrollBar:horizontal { background: transparent; height: 9px; }
QScrollBar::handle:horizontal { background: #294058; border-radius: 4px; min-width: 30px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QSplitter::handle { background: #1a2838; }
QSplitter::handle:horizontal { width: 1px; }
QTabWidget::pane { border: none; background: transparent; }
QTabWidget::tab-bar { left: 0px; }
QTabBar { background: transparent; }
QTabBar::tab { background: transparent; color: #8299ad; padding: 7px 19px;
    margin-right: 3px; border-bottom: 2px solid transparent; font-size: 9pt; }
QTabBar::tab:hover { color: #d7e2ee; background: #122030; }
QTabBar::tab:selected { color: #e8f7ff; background: #0f1d2b;
    border-bottom-color: #22b8e6; }
QSlider::groove:horizontal { height: 4px; background: #1a2b3d; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #1f8fb3; border-radius: 2px; }
QSlider::handle:horizontal { width: 12px; height: 12px; margin: -4px 0;
    border-radius: 6px; background: #67d8f7; border: 1px solid #b7f1ff; }
QSlider::handle:horizontal:hover { background: #9be9ff; }
QFrame#postFooter { background: #0c1926; border: 1px solid #1d3042;
    border-radius: 6px; }
QMenuBar { background: #0a131e; color: #aabdd0; border-bottom: 1px solid #162435;
    padding: 1px 8px; font-size: 9pt; }
QMenuBar::item { background: transparent; padding: 5px 10px; border-radius: 4px; }
QMenuBar::item:selected { background: #162839; color: #e4f2fc; }
QMenu { background: #101c2a; border: 1px solid #2a3e54; color: #c8d8e7;
    padding: 5px; font-size: 9pt; }
QMenu::item { padding: 6px 30px 6px 24px; border-radius: 4px; }
QMenu::item:selected { background: #16384c; color: #eafaff; }
QMenu::item:disabled { color: #5a6e82; }
QMenu::separator { height: 1px; background: #223346; margin: 5px 8px; }
QPlainTextEdit, QTextEdit { background: #08111b; color: #a8c1d6; border: none;
    font-family: "Cascadia Mono", "Consolas"; font-size: 8.5pt;
    selection-background-color: #164e63; }
QToolTip { background: #152334; color: #dbe9f5; border: 1px solid #2f4a63;
    padding: 4px 7px; font-size: 8.5pt; }
QMessageBox { background: #101a27; }
QMessageBox QLabel { color: #d2dfeb; min-width: 280px; }
QProgressBar { background: #0a1521; border: 1px solid #24384d; border-radius: 6px;
    text-align: center; color: #a9c8da; font-size: 8pt; min-height: 18px; }
QProgressBar::chunk { background: #0ea5e9; border-radius: 5px; }
)QSS");
}

void apply(QApplication &app)
{
    app.setStyle(QStringLiteral("Fusion"));
    QPalette pal;
    pal.setColor(QPalette::Window, Bg);
    pal.setColor(QPalette::WindowText, Text);
    pal.setColor(QPalette::Base, QColor("#0a1521"));
    pal.setColor(QPalette::AlternateBase, QColor("#0d1723"));
    pal.setColor(QPalette::ToolTipBase, QColor("#152334"));
    pal.setColor(QPalette::ToolTipText, QColor("#dbe9f5"));
    pal.setColor(QPalette::Text, Text);
    pal.setColor(QPalette::Button, QColor("#172538"));
    pal.setColor(QPalette::ButtonText, Text);
    pal.setColor(QPalette::BrightText, Qt::white);
    pal.setColor(QPalette::Link, Accent);
    pal.setColor(QPalette::Highlight, QColor("#0e7490"));
    pal.setColor(QPalette::HighlightedText, QColor("#f0fbff"));
    pal.setColor(QPalette::PlaceholderText, QColor("#5d748a"));
    for (auto role : {QPalette::Text, QPalette::WindowText, QPalette::ButtonText})
        pal.setColor(QPalette::Disabled, role, QColor("#5a6d80"));
    app.setPalette(pal);

    QFont font(QStringLiteral("Microsoft YaHei UI"), 9);
    const QStringList families = QFontDatabase::families();
    if (!families.contains(font.family())) {
        if (families.contains(QStringLiteral("Microsoft YaHei")))
            font.setFamily(QStringLiteral("Microsoft YaHei"));
        else if (families.contains(QStringLiteral("Segoe UI")))
            font.setFamily(QStringLiteral("Segoe UI"));
    }
    app.setFont(font);
    app.setStyleSheet(styleSheet());
}

QIcon icon(const QString &name, const QColor &color, int size)
{
    const int s = size;
    QPixmap pm(s * 2, s * 2);
    pm.fill(Qt::transparent);
    pm.setDevicePixelRatio(2.0);
    QPainter p(&pm);
    p.setRenderHint(QPainter::Antialiasing, true);
    linePen(p, color, 1.5);
    const double u = s;
    if (name == "cube") {
        p.drawPolygon(QPolygonF({QPointF(u*.22,u*.35), QPointF(u*.50,u*.21),
                                 QPointF(u*.78,u*.35), QPointF(u*.50,u*.50)}));
        p.drawLine(QPointF(u*.22,u*.35), QPointF(u*.22,u*.66));
        p.drawLine(QPointF(u*.78,u*.35), QPointF(u*.78,u*.66));
        p.drawLine(QPointF(u*.50,u*.50), QPointF(u*.50,u*.82));
        p.drawLine(QPointF(u*.22,u*.66), QPointF(u*.50,u*.82));
        p.drawLine(QPointF(u*.78,u*.66), QPointF(u*.50,u*.82));
    } else if (name == "boxes") {
        linePen(p, color, 1.3);
        p.drawRoundedRect(QRectF(u*.18,u*.30,u*.40,u*.32), 1.5, 1.5);
        p.drawRoundedRect(QRectF(u*.44,u*.46,u*.40,u*.32), 1.5, 1.5);
    } else if (name == "stl") {
        p.drawPolygon(QPolygonF({QPointF(u*.18,u*.78), QPointF(u*.50,u*.16),
                                 QPointF(u*.82,u*.72)}));
        p.drawLine(QPointF(u*.35,u*.49), QPointF(u*.67,u*.49));
        p.drawLine(QPointF(u*.35,u*.49), QPointF(u*.50,u*.16));
        p.drawLine(QPointF(u*.67,u*.49), QPointF(u*.50,u*.16));
    } else if (name == "plus") {
        p.drawLine(QPointF(u*.50,u*.22), QPointF(u*.50,u*.78));
        p.drawLine(QPointF(u*.22,u*.50), QPointF(u*.78,u*.50));
    } else if (name == "minus") {
        p.drawLine(QPointF(u*.22,u*.50), QPointF(u*.78,u*.50));
    } else if (name == "copy") {
        p.drawRoundedRect(QRectF(u*.20,u*.26,u*.42,u*.48), 2, 2);
        p.drawRoundedRect(QRectF(u*.38,u*.16,u*.42,u*.48), 2, 2);
    } else if (name == "trash") {
        p.drawLine(QPointF(u*.24,u*.30), QPointF(u*.76,u*.30));
        p.drawLine(QPointF(u*.40,u*.21), QPointF(u*.60,u*.21));
        p.drawRoundedRect(QRectF(u*.29,u*.30,u*.42,u*.50), 2, 2);
        p.drawLine(QPointF(u*.43,u*.40), QPointF(u*.43,u*.68));
        p.drawLine(QPointF(u*.57,u*.40), QPointF(u*.57,u*.68));
    } else if (name == "up" || name == "down") {
        const int sign = name == "up" ? -1 : 1;
        p.drawPolyline(QPolygonF({QPointF(u*.28,u*(.48-sign*.12)),
                                  QPointF(u*.50,u*(.36-sign*.12)),
                                  QPointF(u*.72,u*(.48-sign*.12))}));
    } else if (name == "fit") {
        const double pts[4][4] = {{.20,.20,1,1},{.80,.20,-1,1},{.20,.80,1,-1},{.80,.80,-1,-1}};
        for (auto &a : pts) {
            p.drawLine(QPointF(u*a[0],u*a[1]), QPointF(u*(a[0]+.16*a[2]),u*a[1]));
            p.drawLine(QPointF(u*a[0],u*a[1]), QPointF(u*a[0],u*(a[1]+.16*a[3])));
        }
        p.drawRoundedRect(QRectF(u*.34,u*.34,u*.32,u*.32),2,2);
    } else if (name == "grid") {
        for (int i=1;i<=3;++i) {
            p.drawLine(QPointF(u*.18,u*i*.22), QPointF(u*.82,u*i*.22));
            p.drawLine(QPointF(u*i*.22,u*.18), QPointF(u*i*.22,u*.82));
        }
    } else if (name == "dots") {
        p.setBrush(color); p.setPen(Qt::NoPen);
        for (int i=0;i<3;++i) for (int j=0;j<3;++j)
            p.drawEllipse(QPointF(u*(.28+i*.22),u*(.28+j*.22)), u*.035,u*.035);
    } else if (name == "edges") {
        p.drawPolygon(QPolygonF({QPointF(u*.22,u*.34),QPointF(u*.50,u*.20),
                                 QPointF(u*.78,u*.34),QPointF(u*.50,u*.48)}));
        p.drawLine(QPointF(u*.22,u*.34),QPointF(u*.22,u*.66));
        p.drawLine(QPointF(u*.78,u*.34),QPointF(u*.78,u*.66));
        p.drawLine(QPointF(u*.50,u*.48),QPointF(u*.50,u*.82));
        p.drawLine(QPointF(u*.22,u*.66),QPointF(u*.50,u*.82));
        p.drawLine(QPointF(u*.78,u*.66),QPointF(u*.50,u*.82));
    } else if (name == "save") {
        p.drawRoundedRect(QRectF(u*.22,u*.20,u*.56,u*.60),2,2);
        p.drawRect(QRectF(u*.34,u*.20,u*.32,u*.20));
        p.drawRoundedRect(QRectF(u*.32,u*.54,u*.36,u*.26),1,1);
    } else if (name == "folder") {
        QPainterPath path;
        path.moveTo(u*.18,u*.34); path.lineTo(u*.42,u*.34);
        path.lineTo(u*.48,u*.26); path.lineTo(u*.82,u*.26);
        path.lineTo(u*.82,u*.74); path.lineTo(u*.18,u*.74); path.closeSubpath();
        p.drawPath(path);
    } else if (name == "file") {
        QPainterPath path;
        path.moveTo(u*.28,u*.18); path.lineTo(u*.62,u*.18);
        path.lineTo(u*.76,u*.34); path.lineTo(u*.76,u*.82);
        path.lineTo(u*.28,u*.82); path.closeSubpath();
        p.drawPath(path);
        p.drawLine(QPointF(u*.62,u*.18),QPointF(u*.62,u*.34));
        p.drawLine(QPointF(u*.62,u*.34),QPointF(u*.76,u*.34));
    } else if (name == "play") {
        p.setBrush(color); p.setPen(Qt::NoPen);
        p.drawPolygon(QPolygonF({QPointF(u*.34,u*.22),QPointF(u*.80,u*.50),
                                 QPointF(u*.34,u*.78)}));
    } else if (name == "log") {
        p.drawRoundedRect(QRectF(u*.18,u*.20,u*.64,u*.60),2,2);
        p.drawLine(QPointF(u*.30,u*.38),QPointF(u*.70,u*.38));
        p.drawLine(QPointF(u*.30,u*.52),QPointF(u*.62,u*.52));
        p.drawLine(QPointF(u*.30,u*.66),QPointF(u*.54,u*.66));
    } else if (name == "camera") {
        p.drawRoundedRect(QRectF(u*.18,u*.32,u*.64,u*.46),3,3);
        p.drawEllipse(QPointF(u*.50,u*.55), u*.13,u*.13);
        p.drawLine(QPointF(u*.35,u*.32),QPointF(u*.40,u*.22));
        p.drawLine(QPointF(u*.40,u*.22),QPointF(u*.60,u*.22));
        p.drawLine(QPointF(u*.60,u*.22),QPointF(u*.65,u*.32));
    } else if (name == "close") {
        p.drawLine(QPointF(u*.28,u*.28),QPointF(u*.72,u*.72));
        p.drawLine(QPointF(u*.72,u*.28),QPointF(u*.28,u*.72));
    } else if (name == "warning") {
        p.setBrush(color); p.setPen(Qt::NoPen);
        p.drawPolygon(QPolygonF({QPointF(u*.50,u*.16),QPointF(u*.86,u*.80),
                                 QPointF(u*.14,u*.80)}));
        p.setPen(QPen(QColor("#0b131e"),1.4));
        p.drawLine(QPointF(u*.50,u*.38),QPointF(u*.50,u*.58));
        p.drawEllipse(QPointF(u*.50,u*.69),u*.025,u*.025);
    } else if (name == "check") {
        p.drawPolyline(QPolygonF({QPointF(u*.22,u*.52),QPointF(u*.43,u*.72),
                                  QPointF(u*.80,u*.30)}));
    }
    p.end();
    return QIcon(pm);
}

QIcon roleDot(Role role, int size)
{
    QPixmap pm(size * 2, size * 2);
    pm.fill(Qt::transparent);
    pm.setDevicePixelRatio(2.0);
    QPainter p(&pm);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setPen(Qt::NoPen);
    p.setBrush(roleColor(role));
    p.drawEllipse(QRectF(1, 1, size - 2, size - 2));
    p.end();
    return QIcon(pm);
}

QPixmap logo(int size)
{
    QPixmap pm(size * 2, size * 2);
    pm.fill(Qt::transparent);
    pm.setDevicePixelRatio(2.0);
    QPainter p(&pm);
    p.setRenderHint(QPainter::Antialiasing, true);
    QRectF r(1, 1, size - 2, size - 2);
    QPainterPath path;
    path.addRoundedRect(r, size * .24, size * .24);
    p.fillPath(path, QColor("#0d3b52"));
    p.setPen(QPen(QColor("#1f7fa3"), 1.0));
    p.drawPath(path);
    p.setPen(Qt::NoPen);
    p.setBrush(QColor("#4cc9f0"));
    const double dots[8][3] = {{.29,.29,.045},{.50,.23,.035},{.71,.33,.05},
                               {.35,.52,.04},{.58,.48,.045},{.76,.58,.035},
                               {.28,.73,.035},{.53,.72,.05}};
    for (auto &d : dots)
        p.drawEllipse(QPointF(size*d[0], size*d[1]), size*d[2], size*d[2]);
    p.setBrush(QColor("#22b8e6"));
    p.drawEllipse(QPointF(size*.48,size*.47), size*.10, size*.10);
    p.end();
    return pm;
}

} // namespace theme
