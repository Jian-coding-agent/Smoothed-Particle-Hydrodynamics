#include "postview.h"

#include <QFontMetrics>
#include <QKeyEvent>
#include <QLinearGradient>
#include <QMouseEvent>
#include <QPainter>
#include <QPaintEvent>
#include <QPolygonF>
#include <QSizePolicy>
#include <QWheelEvent>

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace {
constexpr double kPi = 3.14159265358979323846;

QString number(double v, int digits = 5)
{
    if (!std::isfinite(v))
        return QStringLiteral("—");
    return QString::number(v, 'g', digits);
}
} // namespace

ResultView::ResultView(QWidget *parent)
    : QWidget(parent)
{
    setMinimumSize(360, 280);
    setFocusPolicy(Qt::StrongFocus);
    setMouseTracking(false);
    setCursor(Qt::OpenHandCursor);
}

void ResultView::setFrame(const ResultFrame &frame)
{
    m_positions = frame.positions;
    m_values.clear();
    m_hasData = !m_positions.isEmpty();
    if (m_hasData) {
        m_lo = frame.lo;
        m_hi = frame.hi;
    } else {
        m_lo = m_hi = Vec3();
        m_center = Vec3();
        m_distance = 4.0;
    }
    update();
}

void ResultView::setScalar(const QVector<float> &values, const QString &field,
                           double vmin, double vmax, ResultColorMap map, bool invert)
{
    m_field = field;
    m_map = map;
    m_invert = invert;
    if (values.size() == m_positions.size())
        m_values = values;
    else
        m_values.clear();
    setRange(vmin, vmax);
}

void ResultView::setRange(double vmin, double vmax)
{
    if (!std::isfinite(vmin) || !std::isfinite(vmax)) {
        vmin = 0.0;
        vmax = 1.0;
    }
    if (vmax <= vmin) {
        const double c = (vmin + vmax) * 0.5;
        const double half = std::max(0.5, std::abs(c) * 0.01);
        vmin = c - half;
        vmax = c + half;
    }
    m_vmin = vmin;
    m_vmax = vmax;
    update();
}

void ResultView::setColorMap(ResultColorMap map, bool invert)
{
    m_map = map;
    m_invert = invert;
    update();
}

void ResultView::setPointSize(double px)
{
    m_pointSize = std::clamp(px, 0.8, 12.0);
    update();
}

void ResultView::clear()
{
    m_positions.clear();
    m_values.clear();
    m_hasData = false;
    m_field.clear();
    m_center = Vec3();
    m_distance = 4.0;
    m_yaw = 0.72;
    m_pitch = 0.42;
    update();
}

void ResultView::fitView()
{
    if (!m_hasData) {
        m_center = Vec3();
        m_distance = 4.0;
        update();
        return;
    }
    const Vec3 size = m_hi - m_lo;
    double radius = length(size) * 0.5;
    if (!(radius > 1e-12))
        radius = 1.0;
    m_center = (m_lo + m_hi) * 0.5;
    m_distance = std::max(0.35, radius * 3.0);
    update();
}

ResultView::Basis ResultView::basis() const
{
    Basis b;
    b.w = std::max(1, width());
    b.h = std::max(1, height());
    const double cp = std::cos(m_pitch);
    const Vec3 offset(cp * std::sin(m_yaw), cp * std::cos(m_yaw), std::sin(m_pitch));
    b.eye = m_center + offset * m_distance;
    b.forward = normalized(m_center - b.eye);
    Vec3 right = cross(b.forward, Vec3(0, 0, 1));
    if (length2(right) < 1e-12)
        right = Vec3(1, 0, 0);
    b.right = normalized(right);
    b.up = normalized(cross(b.right, b.forward));
    b.focal = b.h / (2.0 * std::tan(45.0 * kPi / 360.0));
    return b;
}

bool ResultView::project(const Vec3 &p, const Basis &b, QPointF *screen, double *depth) const
{
    const Vec3 v = p - b.eye;
    const double z = dot(v, b.forward);
    if (z <= 1e-8)
        return false;
    const double x = dot(v, b.right);
    const double y = dot(v, b.up);
    if (screen)
        *screen = QPointF(b.w * 0.5 + x * b.focal / z, b.h * 0.5 - y * b.focal / z);
    if (depth)
        *depth = z;
    return true;
}

void ResultView::paintEvent(QPaintEvent *)
{
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    QLinearGradient bg(0, 0, 0, height());
    bg.setColorAt(0.0, QColor("#08111d"));
    bg.setColorAt(0.55, QColor("#102338"));
    bg.setColorAt(1.0, QColor("#091523"));
    p.fillRect(rect(), bg);

    if (!m_hasData) {
        p.setPen(QColor("#b8d0e0"));
        QFont f = font();
        f.setPointSizeF(12.0);
        p.setFont(f);
        p.drawText(rect().adjusted(30, 30, -30, -30), Qt::AlignCenter,
                   QStringLiteral("打开一个结果目录\nresult*.sphbin 或 result*.dat"));
        p.setPen(QColor("#5d7990"));
        f.setPointSizeF(8.5);
        p.setFont(f);
        p.drawText(rect().adjusted(30, 30, -30, -70), Qt::AlignHCenter | Qt::AlignBottom,
                   QStringLiteral("支持 CUDA 二进制结果和 4/14 列文本结果"));
        return;
    }

    const Basis b = basis();
    m_basisRight = b.right;
    m_basisUp = b.up;
    drawBox(p, b);

    constexpr int kBins = 64;
    std::array<QPolygonF, kBins> bins;
    std::array<double, kBins> depthSum{};
    std::array<int, kBins> counts{};
    const double span = (m_vmax > m_vmin) ? (m_vmax - m_vmin) : 1.0;
    const bool hasValues = m_values.size() == m_positions.size();
    for (int i = 0; i < m_positions.size(); ++i) {
        double t = hasValues ? (double(m_values[i]) - m_vmin) / span : 0.0;
        if (!std::isfinite(t))
            continue;
        t = std::clamp(t, 0.0, 1.0);
        const int bin = std::min(kBins - 1, int(t * kBins));
        QPointF s;
        double z = 0;
        if (!project(m_positions[i], b, &s, &z))
            continue;
        if (s.x() < -80 || s.x() > b.w + 80 || s.y() < -80 || s.y() > b.h + 80)
            continue;
        bins[bin] << s;
        depthSum[bin] += z;
        ++counts[bin];
    }

    std::array<int, kBins> order;
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int c) {
        const double da = counts[a] ? depthSum[a] / counts[a] : -1;
        const double dc = counts[c] ? depthSum[c] / counts[c] : -1;
        return da > dc;
    });

    p.setRenderHint(QPainter::Antialiasing, false);
    for (int bin : order) {
        if (counts[bin] == 0)
            continue;
        QColor color = resultColorMapColor((bin + 0.5) / kBins, m_map, m_invert);
        color.setAlpha(225);
        p.setPen(QPen(color, m_pointSize, Qt::SolidLine, Qt::RoundCap));
        p.drawPoints(bins[bin]);
    }
    p.setRenderHint(QPainter::Antialiasing, true);

    drawAxes(p, b);
    p.setPen(QColor("#8ba8bd"));
    QFont f = font();
    f.setPointSizeF(8.0);
    p.setFont(f);
    p.drawText(QRect(12, 10, width() - 24, 20), Qt::AlignLeft | Qt::AlignVCenter,
               QStringLiteral("%1  ·  %2 点").arg(m_field, QString::number(m_positions.size())));
}

void ResultView::drawBox(QPainter &p, const Basis &b)
{
    Vec3 lo = m_lo;
    Vec3 hi = m_hi;
    Vec3 size = hi - lo;
    for (int i = 0; i < 3; ++i) {
        if (size[i] < 1e-9) {
            lo[i] -= 0.5;
            hi[i] += 0.5;
        }
    }
    const Vec3 c[8] = {
        {lo.x, lo.y, lo.z}, {hi.x, lo.y, lo.z}, {hi.x, hi.y, lo.z}, {lo.x, hi.y, lo.z},
        {lo.x, lo.y, hi.z}, {hi.x, lo.y, hi.z}, {hi.x, hi.y, hi.z}, {lo.x, hi.y, hi.z}};
    static const int edges[12][2] = {
        {0,1},{1,2},{2,3},{3,0}, {4,5},{5,6},{6,7},{7,4}, {0,4},{1,5},{2,6},{3,7}};
    p.setPen(QPen(QColor(70, 112, 142, 170), 1.0));
    for (const auto &e : edges) {
        QPointF a, d;
        if (project(c[e[0]], b, &a, nullptr) && project(c[e[1]], b, &d, nullptr))
            p.drawLine(a, d);
    }

    if (size.x > 1e-9 && size.y > 1e-9) {
        p.setPen(QPen(QColor(58, 96, 124, 70), 1.0));
        for (int i = 1; i < 8; ++i) {
            const double fx = i / 8.0;
            const Vec3 a(lo.x + size.x * fx, lo.y, lo.z);
            const Vec3 d(lo.x + size.x * fx, hi.y, lo.z);
            QPointF pa, pd;
            if (project(a, b, &pa, nullptr) && project(d, b, &pd, nullptr))
                p.drawLine(pa, pd);
            const Vec3 e(lo.x, lo.y + size.y * fx, lo.z);
            const Vec3 f(hi.x, lo.y + size.y * fx, lo.z);
            if (project(e, b, &pa, nullptr) && project(f, b, &pd, nullptr))
                p.drawLine(pa, pd);
        }
    }
}

void ResultView::drawAxes(QPainter &p, const Basis &b)
{
    const QPointF origin(42, height() - 38);
    const double len = 23.0;
    struct Axis { Vec3 dir; QColor color; const char *label; };
    const Axis axes[3] = {
        {Vec3(1, 0, 0), QColor("#ff7676"), "X"},
        {Vec3(0, 1, 0), QColor("#66e3a4"), "Y"},
        {Vec3(0, 0, 1), QColor("#69b4ff"), "Z"}};
    QFont f = font();
    f.setPointSizeF(7.5);
    p.setFont(f);
    for (const Axis &a : axes) {
        const double dx = dot(a.dir, b.right);
        const double dy = dot(a.dir, b.up);
        const double n = std::hypot(dx, dy);
        if (n < 1e-9)
            continue;
        const QPointF end(origin.x() + dx / n * len, origin.y() - dy / n * len);
        p.setPen(QPen(a.color, 1.6, Qt::SolidLine, Qt::RoundCap));
        p.drawLine(origin, end);
        p.setPen(a.color);
        p.drawText(end + QPointF(3, 3), QString::fromLatin1(a.label));
    }
    p.setPen(QColor(108, 144, 169));
    p.drawText(QPointF(12, height() - 10), QStringLiteral("左键旋转 · 右键平移 · 滚轮缩放 · F 复位"));
}

void ResultView::mousePressEvent(QMouseEvent *event)
{
    m_last = event->pos();
    if (event->button() == Qt::LeftButton)
        m_leftDown = true;
    if (event->button() == Qt::RightButton)
        m_rightDown = true;
    setCursor(Qt::ClosedHandCursor);
    event->accept();
}

void ResultView::mouseMoveEvent(QMouseEvent *event)
{
    if (!m_leftDown && !m_rightDown) {
        event->ignore();
        return;
    }
    const QPoint delta = event->pos() - m_last;
    m_last = event->pos();
    if (m_leftDown) {
        m_yaw -= delta.x() * 0.008;
        m_pitch = std::clamp(m_pitch - delta.y() * 0.008, -1.45, 1.45);
    } else {
        const double scale = m_distance / (std::max(1, height()) * 0.85);
        m_center = m_center - m_basisRight * (delta.x() * scale) +
                   m_basisUp * (delta.y() * scale);
    }
    update();
    event->accept();
}

void ResultView::mouseReleaseEvent(QMouseEvent *event)
{
    if (event->button() == Qt::LeftButton)
        m_leftDown = false;
    if (event->button() == Qt::RightButton)
        m_rightDown = false;
    setCursor(Qt::OpenHandCursor);
    event->accept();
}

void ResultView::mouseDoubleClickEvent(QMouseEvent *event)
{
    fitView();
    event->accept();
}

void ResultView::wheelEvent(QWheelEvent *event)
{
    const double steps = event->angleDelta().y() / 120.0;
    m_distance *= std::exp(-steps * 0.13);
    m_distance = std::clamp(m_distance, 0.02, 1e9);
    update();
    event->accept();
}

void ResultView::keyPressEvent(QKeyEvent *event)
{
    if (event->key() == Qt::Key_F || event->key() == Qt::Key_0) {
        fitView();
        event->accept();
        return;
    }
    QWidget::keyPressEvent(event);
}

ColorBar::ColorBar(QWidget *parent)
    : QWidget(parent)
{
    setMinimumHeight(42);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
}

void ColorBar::setRange(double vmin, double vmax)
{
    m_vmin = vmin;
    m_vmax = vmax;
    m_hasRange = true;
    update();
}

void ColorBar::setColorMap(ResultColorMap map, bool invert)
{
    m_map = map;
    m_invert = invert;
    update();
}

void ColorBar::setField(const QString &field, const QString &unit)
{
    m_field = field;
    m_unit = unit;
    update();
}

void ColorBar::clear()
{
    m_hasRange = false;
    update();
}

void ColorBar::paintEvent(QPaintEvent *)
{
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    if (!m_hasRange) {
        p.setPen(QColor("#58748a"));
        p.drawText(rect(), Qt::AlignCenter, QStringLiteral("无数据"));
        return;
    }
    const QRectF bar(10, 6, std::max(10, width() - 20), 12);
    QLinearGradient g(bar.left(), 0, bar.right(), 0);
    for (int i = 0; i <= 64; ++i) {
        const double t = i / 64.0;
        g.setColorAt(t, resultColorMapColor(t, m_map, m_invert));
    }
    p.setPen(QPen(QColor("#2f4b61"), 1.0));
    p.setBrush(g);
    p.drawRoundedRect(bar, 2, 2);
    p.setBrush(Qt::NoBrush);

    QFont f = font();
    f.setPointSizeF(7.5);
    p.setFont(f);
    p.setPen(QColor("#a8c2d5"));
    p.drawText(QRectF(10, 21, 150, 16), Qt::AlignLeft | Qt::AlignVCenter,
               number(m_vmin));
    p.drawText(QRectF(width() - 160, 21, 150, 16), Qt::AlignRight | Qt::AlignVCenter,
               number(m_vmax));
    const QString label = m_unit.isEmpty() ? m_field
                                           : QStringLiteral("%1  [%2]").arg(m_field, m_unit);
    p.setPen(QColor("#6f8ca2"));
    p.drawText(QRectF(150, 21, width() - 310, 16), Qt::AlignCenter, label);
}
