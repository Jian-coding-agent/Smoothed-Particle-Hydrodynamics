#include "preview3d.h"

#include "theme.h"

#include <QFileInfo>
#include <QFontMetrics>
#include <QKeyEvent>
#include <QLinearGradient>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPolygonF>
#include <QRadialGradient>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kMaxStlFaces = 28000;

const int kBoxEdges[12][2] = {
    {0,1},{0,2},{0,4},{1,3},{1,5},{2,3},{2,6},{3,7},
    {4,5},{4,6},{5,7},{6,7},
};

QVector<QPair<Vec3, Vec3>> boxEdges(const Box &b)
{
    QVector<Vec3> c;
    for (int i = 0; i < 8; ++i)
        c.append(Vec3((i & 1) ? b.hi.x : b.lo.x,
                      (i & 2) ? b.hi.y : b.lo.y,
                      (i & 4) ? b.hi.z : b.lo.z));
    QVector<QPair<Vec3, Vec3>> out;
    for (const auto &e : kBoxEdges)
        out.append(qMakePair(c[e[0]], c[e[1]]));
    return out;
}

double niceStep(double span, int target = 12)
{
    span = std::max(span, 1e-12);
    const double raw = span / std::max(1, target);
    const double mag = std::pow(10.0, std::floor(std::log10(raw)));
    const double norm = raw / mag;
    double st = 10.0;
    if (norm <= 1.0) st = 1.0;
    else if (norm <= 2.0) st = 2.0;
    else if (norm <= 5.0) st = 5.0;
    return st * mag;
}

QColor withAlpha(QColor c, int a)
{
    c.setAlpha(std::clamp(a, 0, 255));
    return c;
}

QColor lighten(QColor c, double f)
{
    return QColor(std::min(255, int(c.red() * f)),
                  std::min(255, int(c.green() * f)),
                  std::min(255, int(c.blue() * f)), c.alpha());
}

} // namespace

Preview3D::Preview3D(QWidget *parent) : QWidget(parent)
{
    setObjectName(QStringLiteral("preview3D"));
    setMouseTracking(true);
    setFocusPolicy(Qt::StrongFocus);
    setMinimumSize(420, 300);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    setAttribute(Qt::WA_OpaquePaintEvent, true);
}

void Preview3D::setCase(const CaseModel &model, bool fit, int selected)
{
    m_model = model;
    m_hasCase = true;
    m_selected = selected;
    if (m_selected < 0 || m_selected >= m_model.parts.size())
        m_selected = -1;
    buildScene();
    if (fit || m_fitPending) {
        fitView();
        m_fitPending = false;
    }
    update();
}

void Preview3D::setPartVisible(int index, bool visible)
{
    if (index >= 0 && index < m_model.parts.size()) {
        m_model.parts[index].visible = visible;
        update();
    }
}

void Preview3D::selectPart(int index)
{
    if (index != m_selected) {
        m_selected = index;
        update();
    }
}

void Preview3D::setShowGrid(bool on) { m_showGrid = on; update(); }
void Preview3D::setShowEdges(bool on) { m_showEdges = on; update(); }
void Preview3D::setShowPoints(bool on) { m_showPoints = on; update(); }

bool Preview3D::hasGeometry() const
{
    for (const Surface &s : m_surfaces)
        if (!s.tris.isEmpty())
            return true;
    return false;
}

QVector<QPair<int, QString>> Preview3D::sceneErrors() const
{
    QVector<QPair<int, QString>> out;
    for (const Surface &s : m_surfaces)
        if (!s.error.isEmpty())
            out.append(qMakePair(s.index, s.error));
    return out;
}

QVector<Preview3D::Surface> Preview3D::readSurfaces()
{
    QVector<Surface> out;
    out.reserve(m_model.parts.size());
    for (int i = 0; i < m_model.parts.size(); ++i) {
        const Part &part = m_model.parts[i];
        Surface s;
        s.index = i;
        s.role = part.role;
        s.edgeColor = withAlpha(lighten(part.color(), 1.25), 135);
        QVector<Triangle> tris;
        QString error;
        if (part.geom == GeomType::Box || part.geom == GeomType::Boxes) {
            for (const Box &b : part.boxes) {
                tris += boxTriangles(b);
                s.edges += boxEdges(b);
            }
            if (tris.isEmpty())
                error = QStringLiteral("没有有效的 box 几何");
            if (part.role == Role::Fluid && m_model.spacing > 0) {
                int totalCells = 0;
                for (const Box &b : part.boxes)
                    totalCells += static_cast<int>(std::min<qint64>(
                        m_model.boxIndexCount(b), 2000000));
                const int stride = std::max(1, static_cast<int>(
                    std::ceil(std::cbrt(std::max(1, totalCells) / 1200.0))));
                for (const Box &b : part.boxes) {
                    const auto dims = m_model.latticeDims();
                    int lo[3], hi[3];
                    bool ok = true;
                    for (int a = 0; a < 3; ++a) {
                        lo[a] = int(std::nearbyint((b.lo[a] - m_model.domainMin[a]) /
                                                   m_model.spacing));
                        hi[a] = int(std::nearbyint((b.hi[a] - m_model.domainMin[a]) /
                                                   m_model.spacing));
                        lo[a] = std::max(lo[a], 0);
                        hi[a] = std::min(hi[a], dims[a] - 1);
                        ok = ok && lo[a] <= hi[a];
                    }
                    if (!ok)
                        continue;
                    for (int k = lo[2]; k <= hi[2]; k += stride)
                        for (int j = lo[1]; j <= hi[1]; j += stride)
                            for (int i2 = lo[0]; i2 <= hi[0]; i2 += stride)
                                s.points.append(Vec3(m_model.domainMin.x + i2 * m_model.spacing,
                                                     m_model.domainMin.y + j * m_model.spacing,
                                                     m_model.domainMin.z + k * m_model.spacing));
                }
            }
        } else if (part.geom == GeomType::Stl) {
            const QString path = m_model.absoluteStlPath(part);
            const QFileInfo info(path);
            const QString key = path + QStringLiteral("|") +
                QString::number(info.lastModified().toMSecsSinceEpoch()) + "|" +
                QString::number(info.size());
            if (!m_stlCache.contains(key)) {
                QVector<Triangle> raw;
                if (!readStl(path, &raw, &error)) {
                    s.error = error;
                } else {
                    if (m_stlCache.size() > 6)
                        m_stlCache.clear();
                    m_stlCache.insert(key, raw);
                }
            }
            if (s.error.isEmpty()) {
                const QVector<Triangle> raw = m_stlCache.value(key);
                tris = transformedStl(raw, part, &error);
                if (!error.isEmpty())
                    s.error = error;
            }
        } else {
            error = QStringLiteral("未知的几何类型");
        }
        if (!error.isEmpty()) {
            s.error = error;
            out.append(s);
            continue;
        }
        if (tris.size() > kMaxStlFaces) {
            QVector<Triangle> sampled;
            sampled.reserve(kMaxStlFaces);
            for (int n = 0; n < kMaxStlFaces; ++n) {
                const int idx = int(std::floor(double(n) * (tris.size() - 1) /
                                               std::max(1, kMaxStlFaces - 1)));
                sampled.append(tris[idx]);
            }
            tris = sampled;
            s.simplified = true;
            m_simplified = true;
        }
        s.tris = tris;
        if (!tris.isEmpty()) {
            Vec3 lo = tris[0].a, hi = tris[0].a;
            for (const Triangle &t : tris) {
                for (const Vec3 &v : {t.a, t.b, t.c}) {
                    lo.x = std::min(lo.x, v.x); hi.x = std::max(hi.x, v.x);
                    lo.y = std::min(lo.y, v.y); hi.y = std::max(hi.y, v.y);
                    lo.z = std::min(lo.z, v.z); hi.z = std::max(hi.z, v.z);
                }
            }
            s.hasBbox = true;
            s.bboxMin = lo;
            s.bboxMax = hi;
            const Vec3 light = normalized(Vec3(-0.4, -0.55, 0.9));
            const QColor base = part.color();
            const int alpha = part.role == Role::Fluid ? 44
                : part.role == Role::Elastic ? 232 : 70;
            s.colors.reserve(tris.size());
            for (const Triangle &t : tris) {
                const Vec3 n = cross(t.b - t.a, t.c - t.a);
                const Vec3 nn = normalized(n);
                const double lum = 0.64 + 0.48 * std::abs(dot(nn, light));
                s.colors.append(QColor(std::min(255, int(base.red() * lum)),
                                       std::min(255, int(base.green() * lum)),
                                       std::min(255, int(base.blue() * lum)),
                                       alpha));
            }
        }
        out.append(s);
    }
    return out;
}

void Preview3D::buildScene()
{
    m_simplified = false;
    m_surfaces = readSurfaces();
}

Preview3D::Bounds Preview3D::sceneBounds() const
{
    Bounds b;
    if (!m_hasCase)
        return b;
    b.lo = m_model.domainMin;
    b.hi = m_model.domainMax;
    b.valid = true;
    for (const Surface &s : m_surfaces) {
        if (!s.hasBbox)
            continue;
        b.lo.x = std::min(b.lo.x, s.bboxMin.x); b.lo.y = std::min(b.lo.y, s.bboxMin.y);
        b.lo.z = std::min(b.lo.z, s.bboxMin.z);
        b.hi.x = std::max(b.hi.x, s.bboxMax.x); b.hi.y = std::max(b.hi.y, s.bboxMax.y);
        b.hi.z = std::max(b.hi.z, s.bboxMax.z);
    }
    return b;
}

Preview3D::Bounds Preview3D::visibleBounds() const
{
    Bounds b;
    if (!m_hasCase)
        return b;
    b.lo = m_model.domainMin;
    b.hi = m_model.domainMax;
    b.valid = true;
    for (const Surface &s : m_surfaces) {
        if (!s.hasBbox || s.index >= m_model.parts.size() ||
            !m_model.parts[s.index].visible)
            continue;
        b.lo.x = std::min(b.lo.x, s.bboxMin.x); b.lo.y = std::min(b.lo.y, s.bboxMin.y);
        b.lo.z = std::min(b.lo.z, s.bboxMin.z);
        b.hi.x = std::max(b.hi.x, s.bboxMax.x); b.hi.y = std::max(b.hi.y, s.bboxMax.y);
        b.hi.z = std::max(b.hi.z, s.bboxMax.z);
    }
    return b;
}

Preview3D::Basis Preview3D::basis() const
{
    Basis b;
    const double cp = std::cos(m_pitch), sp = std::sin(m_pitch);
    b.d = Vec3(cp * std::cos(m_yaw), cp * std::sin(m_yaw), sp);
    b.forward = b.d * -1.0;
    Vec3 right = cross(b.forward, Vec3(0, 0, 1));
    if (length(right) < 1e-8)
        right = Vec3(1, 0, 0);
    b.right = normalized(right);
    b.up = normalized(cross(b.right, b.forward));
    return b;
}

Preview3D::Projected Preview3D::project(const Vec3 &v, const Basis &b) const
{
    const Vec3 q = v - m_target;
    Projected out;
    out.p = QPointF(width() * 0.5 + m_pan.x() + dot(q, b.right) * m_scale,
                    height() * 0.5 + m_pan.y() - dot(q, b.up) * m_scale);
    out.depth = dot(q, b.forward);
    return out;
}

void Preview3D::fitView()
{
    const Bounds b = visibleBounds();
    if (!b.valid || width() < 40 || height() < 40)
        return;
    m_target = (b.lo + b.hi) * 0.5;
    m_pan = QPointF(0, 0);
    const Basis bs = basis();
    double minR = 1e300, maxR = -1e300, minU = 1e300, maxU = -1e300;
    for (int n = 0; n < 8; ++n) {
        const Vec3 c((n & 1) ? b.hi.x : b.lo.x,
                     (n & 2) ? b.hi.y : b.lo.y,
                     (n & 4) ? b.hi.z : b.lo.z);
        const Vec3 q = c - m_target;
        const double r = dot(q, bs.right), u = dot(q, bs.up);
        minR = std::min(minR, r); maxR = std::max(maxR, r);
        minU = std::min(minU, u); maxU = std::max(maxU, u);
    }
    const double er = std::max(1e-9, maxR - minR);
    const double eu = std::max(1e-9, maxU - minU);
    m_scale = std::min(width() * 0.76 / er, height() * 0.76 / eu);
    m_scale = std::clamp(m_scale, 2.0, 2.0e5);
    update();
    emit cameraChanged();
}

void Preview3D::focusPart(int index)
{
    if (index < 0 || index >= m_surfaces.size())
        return;
    const Surface &s = m_surfaces[index];
    if (!s.hasBbox)
        return;
    m_target = (s.bboxMin + s.bboxMax) * 0.5;
    m_pan = QPointF(0, 0);
    const Basis bs = basis();
    double minR = 1e300, maxR = -1e300, minU = 1e300, maxU = -1e300;
    for (int n = 0; n < 8; ++n) {
        const Vec3 c((n & 1) ? s.bboxMax.x : s.bboxMin.x,
                     (n & 2) ? s.bboxMax.y : s.bboxMin.y,
                     (n & 4) ? s.bboxMax.z : s.bboxMin.z);
        const Vec3 q = c - m_target;
        const double r = dot(q, bs.right), u = dot(q, bs.up);
        minR = std::min(minR, r); maxR = std::max(maxR, r);
        minU = std::min(minU, u); maxU = std::max(maxU, u);
    }
    const double er = std::max(1e-9, maxR - minR);
    const double eu = std::max(1e-9, maxU - minU);
    m_scale = std::min(width() * 0.62 / er, height() * 0.62 / eu);
    m_scale = std::clamp(m_scale, 2.0, 2.0e5);
    update();
    emit cameraChanged();
}

void Preview3D::setView(const QString &preset)
{
    if (preset == "iso") { m_yaw = -55 * kPi / 180; m_pitch = 27 * kPi / 180; }
    else if (preset == "front") { m_yaw = -90 * kPi / 180; m_pitch = 0; }
    else if (preset == "side") { m_yaw = 180 * kPi / 180; m_pitch = 0; }
    else if (preset == "top") { m_yaw = -90 * kPi / 180; m_pitch = 88.5 * kPi / 180; }
    fitView();
    emit cameraChanged();
}

void Preview3D::drawBackground(QPainter &p)
{
    QLinearGradient g(0, 0, 0, height());
    g.setColorAt(0.0, QColor("#0b1320"));
    g.setColorAt(0.55, QColor("#0e1827"));
    g.setColorAt(1.0, QColor("#0a111c"));
    p.fillRect(rect(), g);
    p.setPen(QPen(QColor(120, 160, 200, 15), 1.0));
    for (int x = 24; x < width(); x += 44)
        for (int y = 20; y < height(); y += 44)
            p.drawPoint(x, y);
    QRadialGradient rg(width() * 0.54, height() * 0.46,
                       std::max(120, int(width() * 0.47)));
    rg.setColorAt(0.0, QColor(36, 110, 160, 22));
    rg.setColorAt(1.0, QColor(0, 0, 0, 0));
    p.fillRect(rect(), rg);
}

void Preview3D::drawGrid(QPainter &p, const Basis &b)
{
    if (!m_showGrid || !m_hasCase)
        return;
    const double z = std::min(m_model.domainMin.z,
                              m_surfaces.isEmpty() ? m_model.domainMin.z
                                                   : sceneBounds().lo.z);
    const double span = std::max(m_model.domainMax.x - m_model.domainMin.x,
                                 m_model.domainMax.y - m_model.domainMin.y);
    const double step = niceStep(span);
    const double x0 = std::floor(m_model.domainMin.x / step) * step;
    const double y0 = std::floor(m_model.domainMin.y / step) * step;
    auto line = [&](const Vec3 &a, const Vec3 &c, const QColor &col) {
        p.setPen(QPen(col, 0.8));
        const Projected pa = project(a, b), pc = project(c, b);
        p.drawLine(pa.p, pc.p);
    };
    int n = 0;
    for (double x = x0; x <= m_model.domainMax.x + step * 0.5; x += step, ++n) {
        const int alpha = (n % 5) ? 46 : 74;
        line(Vec3(x, m_model.domainMin.y, z), Vec3(x, m_model.domainMax.y, z),
             QColor(74, 105, 136, alpha));
    }
    n = 0;
    for (double y = y0; y <= m_model.domainMax.y + step * 0.5; y += step, ++n) {
        const int alpha = (n % 5) ? 46 : 74;
        line(Vec3(m_model.domainMin.x, y, z), Vec3(m_model.domainMax.x, y, z),
             QColor(74, 105, 136, alpha));
    }
    if (m_model.domainMin.x <= 0 && m_model.domainMax.x >= 0)
        line(Vec3(0, m_model.domainMin.y, z), Vec3(0, m_model.domainMax.y, z),
             QColor(64, 160, 180, 105));
    if (m_model.domainMin.y <= 0 && m_model.domainMax.y >= 0)
        line(Vec3(m_model.domainMin.x, 0, z), Vec3(m_model.domainMax.x, 0, z),
             QColor(64, 160, 180, 105));
}

void Preview3D::drawDomain(QPainter &p, const Basis &b)
{
    if (!m_hasCase)
        return;
    QPen pen(QColor(92, 123, 155, 140), 1.0, Qt::DashLine);
    pen.setDashPattern({5.0, 5.0});
    p.setPen(pen);
    const auto drawBox = [&](const Vec3 &lo, const Vec3 &hi) {
        const QVector<QPair<Vec3, Vec3>> edges = boxEdges(Box{lo, hi});
        for (const auto &e : edges) {
            const Projected a = project(e.first, b), c = project(e.second, b);
            p.drawLine(a.p, c.p);
        }
    };
    drawBox(m_model.domainMin, m_model.domainMax);
    p.setPen(QPen(QColor(112, 146, 178, 190), 1.0));
    const Vec3 lo = m_model.domainMin, hi = m_model.domainMax;
    const QPair<Vec3, Vec3> marks[3] = {
        {Vec3(hi.x, lo.y, lo.z), Vec3(lo.x, lo.y, lo.z)},
        {Vec3(hi.x, hi.y, lo.z), Vec3(hi.x, lo.y, lo.z)},
        {Vec3(lo.x, lo.y, hi.z), Vec3(lo.x, lo.y, lo.z)}};
    for (const auto &m : marks) {
        const Projected a = project(m.first, b), c = project(m.second, b);
        p.drawLine(a.p, c.p);
        p.drawEllipse(a.p, 2.0, 2.0);
    }
}

void Preview3D::drawBoundaries(QPainter &p, const Basis &b)
{
    if (!m_hasCase || !m_model.boundaries.hasOpen())
        return;
    const Vec3 lo = m_model.domainMin;
    const Vec3 hi = m_model.domainMax;
    const double span = length(hi - lo);
    p.save();
    for (int face = 0; face < 6; ++face) {
        const FaceBoundary &bc = m_model.boundaries.faces[face];
        if (bc.type == DomainBcType::Wall)
            continue;
        const QColor color = bc.type == DomainBcType::Inlet
            ? QColor(34, 197, 94) : QColor(249, 115, 22);
        const Vec3 normal = DomainBoundaries::faceNormal(face);
        QVector<Vec3> corners;
        switch (face) {
        case 0: corners = {Vec3(lo.x, lo.y, lo.z), Vec3(lo.x, hi.y, lo.z),
                           Vec3(lo.x, hi.y, hi.z), Vec3(lo.x, lo.y, hi.z)}; break;
        case 1: corners = {Vec3(hi.x, lo.y, lo.z), Vec3(hi.x, hi.y, lo.z),
                           Vec3(hi.x, hi.y, hi.z), Vec3(hi.x, lo.y, hi.z)}; break;
        case 2: corners = {Vec3(lo.x, lo.y, lo.z), Vec3(hi.x, lo.y, lo.z),
                           Vec3(hi.x, lo.y, hi.z), Vec3(lo.x, lo.y, hi.z)}; break;
        case 3: corners = {Vec3(lo.x, hi.y, lo.z), Vec3(hi.x, hi.y, lo.z),
                           Vec3(hi.x, hi.y, hi.z), Vec3(lo.x, hi.y, hi.z)}; break;
        case 4: corners = {Vec3(lo.x, lo.y, lo.z), Vec3(hi.x, lo.y, lo.z),
                           Vec3(hi.x, hi.y, lo.z), Vec3(lo.x, hi.y, lo.z)}; break;
        default: corners = {Vec3(lo.x, lo.y, hi.z), Vec3(hi.x, lo.y, hi.z),
                            Vec3(hi.x, hi.y, hi.z), Vec3(lo.x, hi.y, hi.z)}; break;
        }
        QPolygonF poly;
        Vec3 center;
        for (const Vec3 &c : corners) {
            poly << project(c, b).p;
            center += c * 0.25;
        }
        p.setPen(QPen(color, 2.0));
        p.setBrush(QColor(color.red(), color.green(), color.blue(), 30));
        p.drawPolygon(poly);

        const Projected c = project(center, b);
        const Projected tip = project(center + normal * (span * 0.10), b);
        QPen arrowPen(color, 2.2);
        p.setPen(arrowPen);
        p.setBrush(Qt::NoBrush);
        p.drawLine(c.p, tip.p);
        const double ang = std::atan2(tip.p.y() - c.p.y(), tip.p.x() - c.p.x());
        const double a = 0.45;
        const double r = 7.0;
        p.drawLine(tip.p, tip.p + QPointF(r * std::cos(ang + a), r * std::sin(ang + a)));
        p.drawLine(tip.p, tip.p + QPointF(r * std::cos(ang - a), r * std::sin(ang - a)));

        QFont font = p.font();
        font.setPointSize(8);
        font.setBold(true);
        p.setFont(font);
        p.setPen(color);
        p.drawText(c.p + QPointF(6, -6),
                   bc.type == DomainBcType::Inlet ? QStringLiteral("IN") : QStringLiteral("OUT"));
    }
    p.restore();
}

void Preview3D::drawFaces(QPainter &p, const Basis &b)
{
    struct Face {
        double depth;
        QPolygonF poly;
        QColor color;
    };
    QVector<Face> faces;
    for (const Surface &s : m_surfaces) {
        if (s.index >= m_model.parts.size() || !m_model.parts[s.index].visible ||
            s.tris.isEmpty())
            continue;
        for (int i = 0; i < s.tris.size(); ++i) {
            const Triangle &t = s.tris[i];
            const Projected a = project(t.a, b), c = project(t.b, b), d = project(t.c, b);
            QPolygonF poly;
            poly << a.p << c.p << d.p;
            if (!poly.boundingRect().intersects(QRectF(0, 0, width(), height())))
                continue;
            faces.append(Face{(a.depth + c.depth + d.depth) / 3.0, poly, s.colors.value(i)});
        }
    }
    std::sort(faces.begin(), faces.end(), [](const Face &a, const Face &b) {
        return a.depth > b.depth;
    });
    p.setPen(Qt::NoPen);
    for (const Face &f : faces) {
        p.setBrush(f.color);
        p.drawPolygon(f.poly);
    }
}

void Preview3D::drawPoints(QPainter &p, const Basis &b)
{
    if (!m_showPoints)
        return;
    p.setPen(QPen(QColor(102, 222, 255, 150), 1.8, Qt::SolidLine, Qt::RoundCap));
    for (const Surface &s : m_surfaces) {
        if (s.index >= m_model.parts.size() || !m_model.parts[s.index].visible ||
            s.points.isEmpty())
            continue;
        QPolygonF pts;
        for (const Vec3 &v : s.points) {
            const Projected q = project(v, b);
            pts << q.p;
        }
        p.drawPoints(pts);
    }
}

void Preview3D::drawEdges(QPainter &p, const Basis &b)
{
    if (!m_showEdges)
        return;
    for (const Surface &s : m_surfaces) {
        if (s.index >= m_model.parts.size() || !m_model.parts[s.index].visible)
            continue;
        const bool selected = s.index == m_selected;
        if (selected)
            p.setPen(QPen(QColor("#fbbf24"), 2.0));
        else
            p.setPen(QPen(s.edgeColor, 1.0));
        for (const auto &e : s.edges) {
            const Projected a = project(e.first, b), c = project(e.second, b);
            p.drawLine(a.p, c.p);
        }
        if (selected && s.edges.isEmpty() && s.hasBbox) {
            QPen pen(QColor("#fbbf24"), 1.6, Qt::DashLine);
            p.setPen(pen);
            for (const auto &e : boxEdges(Box{s.bboxMin, s.bboxMax})) {
                const Projected a = project(e.first, b), c = project(e.second, b);
                p.drawLine(a.p, c.p);
            }
        }
    }
}

void Preview3D::drawTriad(QPainter &p, const Basis &b)
{
    const QPointF origin(48, height() - 48);
    const QVector<QPair<QString, QPair<Vec3, QColor>>> axes = {
        {"x", {Vec3(1,0,0), QColor("#f87171")}},
        {"y", {Vec3(0,1,0), QColor("#4ade80")}},
        {"z", {Vec3(0,0,1), QColor("#60a5fa")}}};
    p.setFont(QFont(QStringLiteral("Segoe UI"), 8));
    for (const auto &ax : axes) {
        const double dx = dot(ax.second.first, b.right) * 31.0;
        const double dy = -dot(ax.second.first, b.up) * 31.0;
        const QPointF end(origin.x() + dx, origin.y() + dy);
        p.setPen(QPen(ax.second.second, 1.8, Qt::SolidLine, Qt::RoundCap));
        p.drawLine(origin, end);
        p.setBrush(ax.second.second);
        p.setPen(Qt::NoPen);
        p.drawEllipse(end, 2.6, 2.6);
        p.setPen(ax.second.second);
        p.drawText(QRectF(end.x() + 4, end.y() - 8, 16, 16),
                   Qt::AlignLeft | Qt::AlignVCenter, ax.first);
    }
    p.setBrush(QColor("#233247"));
    p.setPen(QPen(QColor("#50647c"), 1.0));
    p.drawEllipse(origin, 3.2, 3.2);
}

void Preview3D::drawHud(QPainter &p)
{
    if (!m_hasCase)
        return;
    const Vec3 d = m_model.domainMax - m_model.domainMin;
    const QString text = QStringLiteral("计算域  %1 × %2 × %3 m")
        .arg(d.x, 0, 'f', 3).arg(d.y, 0, 'f', 3).arg(d.z, 0, 'f', 3);
    p.setFont(QFont(QStringLiteral("Microsoft YaHei UI"), 9));
    const QFontMetrics fm(p.font());
    const double w = fm.horizontalAdvance(text) + 26;
    QRectF r(22, 20, w, 28);
    QPainterPath path;
    path.addRoundedRect(r, 8, 8);
    p.fillPath(path, QColor(10, 18, 29, 190));
    p.setPen(QPen(QColor(73, 99, 126, 120), 1.0));
    p.drawPath(path);
    p.setPen(QColor("#9fb4c9"));
    p.drawText(r.adjusted(13, 0, -8, 0), Qt::AlignVCenter, text);

    const QString hint = QStringLiteral("左键旋转  ·  右键平移  ·  滚轮缩放  ·  双击聚焦");
    p.setFont(QFont(QStringLiteral("Microsoft YaHei UI"), 8));
    const QFontMetrics fm2(p.font());
    p.setPen(QColor(130, 154, 178, 155));
    p.drawText(QRectF(width() - fm2.horizontalAdvance(hint) - 24,
                      height() - 34, fm2.horizontalAdvance(hint), 20),
               Qt::AlignRight | Qt::AlignVCenter, hint);

    if (m_selected >= 0 && m_selected < m_model.parts.size()) {
        const Part &part = m_model.parts[m_selected];
        const QString label = part.name + QStringLiteral("  ·  ") + roleLabel(part.role);
        p.setFont(QFont(QStringLiteral("Microsoft YaHei UI"), 9));
        const QFontMetrics fm3(p.font());
        const double tw = std::min(fm3.horizontalAdvance(label), 250);
        QRectF rr(width() - tw - 44, 20, tw + 24, 28);
        QPainterPath path2;
        path2.addRoundedRect(rr, 8, 8);
        p.fillPath(path2, QColor(26, 28, 22, 210));
        p.setPen(QPen(QColor(186, 150, 50, 170), 1.0));
        p.drawPath(path2);
        p.setPen(QColor("#f5c451"));
        p.drawText(rr.adjusted(12, 0, -8, 0), Qt::AlignVCenter, label);
    }
    const auto errors = sceneErrors();
    if (!errors.isEmpty()) {
        const QString msg = QStringLiteral("几何读取失败：") + errors.first().second;
        p.setFont(QFont(QStringLiteral("Microsoft YaHei UI"), 8));
        const QFontMetrics fm4(p.font());
        const double w2 = std::min(fm4.horizontalAdvance(msg) + 30, width() - 80);
        QRectF rr(22, height() - 76, w2, 26);
        QPainterPath path3;
        path3.addRoundedRect(rr, 7, 7);
        p.fillPath(path3, QColor(72, 24, 26, 220));
        p.setPen(QPen(QColor(190, 70, 70, 150), 1.0));
        p.drawPath(path3);
        p.setPen(QColor("#fca5a5"));
        p.drawText(rr.adjusted(12, 0, -8, 0), Qt::AlignVCenter, msg);
    }
}

void Preview3D::drawEmpty(QPainter &p)
{
    p.setPen(QColor("#5f748b"));
    p.setFont(QFont(QStringLiteral("Microsoft YaHei UI"), 12));
    p.drawText(rect(), Qt::AlignCenter,
               QStringLiteral("暂无可预览的几何\n在左侧添加长方体或导入 STL 部件"));
}

void Preview3D::paintEvent(QPaintEvent *)
{
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setRenderHint(QPainter::TextAntialiasing, true);
    drawBackground(p);
    if (!m_hasCase || m_surfaces.isEmpty()) {
        drawEmpty(p);
        return;
    }
    const Basis b = basis();
    drawGrid(p, b);
    drawDomain(p, b);
    drawBoundaries(p, b);
    drawFaces(p, b);
    drawPoints(p, b);
    drawEdges(p, b);
    drawTriad(p, b);
    drawHud(p);
}

int Preview3D::pick(const QPointF &pos) const
{
    if (!m_hasCase)
        return -1;
    const Basis b = basis();
    bool haveSolid = false, haveFluid = false;
    double solidDepth = 0, fluidDepth = 0;
    int solid = -1, fluid = -1;
    for (const Surface &s : m_surfaces) {
        if (s.index >= m_model.parts.size() || !m_model.parts[s.index].visible ||
            s.tris.isEmpty())
            continue;
        for (const Triangle &t : s.tris) {
            const Projected a = project(t.a, b), c = project(t.b, b), d = project(t.c, b);
            QPolygonF poly;
            poly << a.p << c.p << d.p;
            if (!poly.boundingRect().adjusted(-1, -1, 1, 1).contains(pos))
                continue;
            if (!poly.containsPoint(pos, Qt::WindingFill))
                continue;
            const double depth = (a.depth + c.depth + d.depth) / 3.0;
            if (s.role == Role::Fluid) {
                if (!haveFluid || depth < fluidDepth) {
                    haveFluid = true; fluidDepth = depth; fluid = s.index;
                }
            } else {
                if (!haveSolid || depth < solidDepth) {
                    haveSolid = true; solidDepth = depth; solid = s.index;
                }
            }
        }
    }
    return haveSolid ? solid : (haveFluid ? fluid : -1);
}

void Preview3D::mousePressEvent(QMouseEvent *event)
{
    setFocus();
    if (event->button() == Qt::LeftButton || event->button() == Qt::RightButton ||
        event->button() == Qt::MiddleButton) {
        m_dragButton = event->button();
        m_press = event->position();
        m_last = event->position();
        m_dragged = false;
        if (event->button() == Qt::LeftButton)
            setCursor(Qt::ClosedHandCursor);
        else if (event->button() == Qt::RightButton)
            setCursor(Qt::SizeAllCursor);
    }
    QWidget::mousePressEvent(event);
}

void Preview3D::mouseMoveEvent(QMouseEvent *event)
{
    if (m_dragButton == Qt::NoButton)
        return;
    const QPointF pos = event->position();
    const double dx = pos.x() - m_last.x();
    const double dy = pos.y() - m_last.y();
    if (std::abs(pos.x() - m_press.x()) > 3 || std::abs(pos.y() - m_press.y()) > 3)
        m_dragged = true;
    m_last = pos;
    if (m_dragButton == Qt::LeftButton) {
        m_yaw -= dx * 0.008;
        m_pitch = std::clamp(m_pitch + dy * 0.008, -1.48, 1.48);
        emit cameraChanged();
        update();
    } else if (m_dragButton == Qt::RightButton || m_dragButton == Qt::MiddleButton) {
        m_pan += QPointF(dx, dy);
        emit cameraChanged();
        update();
    }
    QWidget::mouseMoveEvent(event);
}

void Preview3D::mouseReleaseEvent(QMouseEvent *event)
{
    if (m_dragButton == Qt::LeftButton && !m_dragged) {
        const int idx = pick(event->position());
        if (idx >= 0) {
            m_selected = idx;
            emit partClicked(idx);
            update();
        }
    }
    m_dragButton = Qt::NoButton;
    unsetCursor();
    QWidget::mouseReleaseEvent(event);
}

void Preview3D::mouseDoubleClickEvent(QMouseEvent *event)
{
    if (event->button() == Qt::LeftButton) {
        const int idx = pick(event->position());
        if (idx >= 0) {
            focusPart(idx);
            emit partClicked(idx);
        }
    }
    QWidget::mouseDoubleClickEvent(event);
}

void Preview3D::wheelEvent(QWheelEvent *event)
{
    const int delta = event->angleDelta().y();
    if (delta == 0)
        return;
    const double factor = std::pow(1.0018, delta);
    const QPointF c = event->position();
    const QPointF base(width() * 0.5, height() * 0.5);
    m_pan = QPointF(c.x() - base.x() - (c.x() - base.x() - m_pan.x()) * factor,
                    c.y() - base.y() - (c.y() - base.y() - m_pan.y()) * factor);
    m_scale = std::clamp(m_scale * factor, 2.0, 2.0e5);
    emit cameraChanged();
    update();
    event->accept();
}

void Preview3D::resizeEvent(QResizeEvent *event)
{
    if (m_fitPending && width() > 40) {
        fitView();
        m_fitPending = false;
    }
    QWidget::resizeEvent(event);
}

void Preview3D::keyPressEvent(QKeyEvent *event)
{
    if (event->key() == Qt::Key_F) {
        if (m_selected >= 0) focusPart(m_selected);
        else fitView();
    } else if (event->key() == Qt::Key_0 || event->key() == Qt::Key_Home) {
        fitView();
    } else {
        QWidget::keyPressEvent(event);
    }
}

