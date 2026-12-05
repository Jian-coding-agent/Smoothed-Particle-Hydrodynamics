#include "case.h"

#include <QFileInfo>
#include <QJsonArray>
#include <QJsonObject>
#include <QStringList>
#include <algorithm>
#include <cmath>

namespace {

QString typeKey(DomainBcType type)
{
    switch (type) {
    case DomainBcType::Inlet: return QStringLiteral("inlet");
    case DomainBcType::Outlet: return QStringLiteral("outlet");
    default: return QStringLiteral("wall");
    }
}

DomainBcType typeFromKey(const QString &key)
{
    if (key == QStringLiteral("inlet"))
        return DomainBcType::Inlet;
    if (key == QStringLiteral("outlet"))
        return DomainBcType::Outlet;
    return DomainBcType::Wall;
}

QString modeKey(InletMode mode)
{
    return mode == InletMode::FlowRate ? QStringLiteral("flow_rate")
                                       : QStringLiteral("velocity");
}

InletMode modeFromKey(const QString &key)
{
    return key == QStringLiteral("flow_rate") ? InletMode::FlowRate
                                               : InletMode::Velocity;
}

QString profileKey(InletProfile profile)
{
    return profile == InletProfile::Parabolic ? QStringLiteral("parabolic")
                                               : QStringLiteral("uniform");
}

InletProfile profileFromKey(const QString &key)
{
    return key == QStringLiteral("parabolic") ? InletProfile::Parabolic
                                               : InletProfile::Uniform;
}

QJsonArray vecToArray(const Vec3 &v)
{
    return QJsonArray{v.x, v.y, v.z};
}

} // namespace

QJsonObject FaceBoundary::toJson() const
{
    QJsonObject o;
    o.insert(QStringLiteral("type"), typeKey(type));
    if (type == DomainBcType::Inlet) {
        o.insert(QStringLiteral("mode"), modeKey(inletMode));
        o.insert(QStringLiteral("value"), inletValue);
        o.insert(QStringLiteral("profile"), profileKey(profile));
        o.insert(QStringLiteral("fluid_depth"), fluidDepth);
        o.insert(QStringLiteral("density"), density);
    } else if (type == DomainBcType::Outlet) {
        o.insert(QStringLiteral("pressure"), pressure);
        o.insert(QStringLiteral("fluid_depth"), fluidDepth);
    }
    return o;
}

FaceBoundary FaceBoundary::fromJson(const QJsonObject &o)
{
    FaceBoundary f;
    f.type = typeFromKey(o.value(QStringLiteral("type")).toString());
    f.inletMode = modeFromKey(o.value(QStringLiteral("mode")).toString());
    f.inletValue = o.value(QStringLiteral("value")).toDouble(0.0);
    f.profile = profileFromKey(o.value(QStringLiteral("profile")).toString());
    f.fluidDepth = o.value(QStringLiteral("fluid_depth")).toDouble(0.0);
    f.density = o.value(QStringLiteral("density")).toDouble(1000.0);
    f.pressure = o.value(QStringLiteral("pressure")).toDouble(0.0);
    return f;
}

bool DomainBoundaries::hasOpen() const
{
    for (const FaceBoundary &f : faces)
        if (f.type != DomainBcType::Wall)
            return true;
    return false;
}

int DomainBoundaries::inletFace() const
{
    for (int i = 0; i < 6; ++i)
        if (faces[i].type == DomainBcType::Inlet)
            return i;
    return -1;
}

int DomainBoundaries::outletFace() const
{
    for (int i = 0; i < 6; ++i)
        if (faces[i].type == DomainBcType::Outlet)
            return i;
    return -1;
}

QString DomainBoundaries::faceKey(int face)
{
    static const char *keys[6] = {"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"};
    return face >= 0 && face < 6 ? QString::fromLatin1(keys[face]) : QStringLiteral("wall");
}

QString DomainBoundaries::faceLabel(int face)
{
    static const char *labels[6] = {"x−", "x+", "y−", "y+", "z−", "z+"};
    return face >= 0 && face < 6 ? QString::fromUtf8(labels[face]) : QStringLiteral("—");
}

Vec3 DomainBoundaries::faceNormal(int face)
{
    switch (face) {
    case static_cast<int>(DomainFace::XMin): return Vec3(1, 0, 0);
    case static_cast<int>(DomainFace::XMax): return Vec3(-1, 0, 0);
    case static_cast<int>(DomainFace::YMin): return Vec3(0, 1, 0);
    case static_cast<int>(DomainFace::YMax): return Vec3(0, -1, 0);
    case static_cast<int>(DomainFace::ZMin): return Vec3(0, 0, 1);
    case static_cast<int>(DomainFace::ZMax): return Vec3(0, 0, -1);
    default: return Vec3();
    }
}

int DomainBoundaries::opposite(int face)
{
    return face >= 0 && face < 6 ? (face ^ 1) : -1;
}

int DomainBoundaries::axis(int face)
{
    return face >= 0 && face < 6 ? face / 2 : -1;
}

double DomainBoundaries::wetArea(int face, const Vec3 &min, const Vec3 &max) const
{
    if (face < 0 || face >= 6)
        return 0.0;
    const double sx = max.x - min.x;
    const double sy = max.y - min.y;
    const double sz = max.z - min.z;
    if (sx <= 0.0 || sy <= 0.0 || sz <= 0.0)
        return 0.0;
    const double wetZ = faces[face].fluidDepth > 0.0
        ? std::min(faces[face].fluidDepth, sz)
        : sz;
    if (wetZ <= 0.0)
        return 0.0;
    switch (axis(face)) {
    case 0: return sy * wetZ;
    case 1: return sx * wetZ;
    default: return sx * sy;
    }
}

double DomainBoundaries::meanVelocity(int face, const Vec3 &min, const Vec3 &max) const
{
    if (face < 0 || face >= 6)
        return 0.0;
    const FaceBoundary &f = faces[face];
    const double area = wetArea(face, min, max);
    if (f.inletMode == InletMode::FlowRate)
        return area > 0.0 ? f.inletValue / area : 0.0;
    return f.inletValue;
}

double DomainBoundaries::flowRate(int face, const Vec3 &min, const Vec3 &max) const
{
    if (face < 0 || face >= 6)
        return 0.0;
    const FaceBoundary &f = faces[face];
    if (f.inletMode == InletMode::FlowRate)
        return f.inletValue;
    return f.inletValue * wetArea(face, min, max);
}

QString DomainBoundaries::summary() const
{
    const int in = inletFace();
    const int out = outletFace();
    if (in < 0 && out < 0)
        return QStringLiteral("四周刚壁");
    if (in < 0 || out < 0)
        return QStringLiteral("开放边界不完整");
    const FaceBoundary &f = faces[in];
    const QString value = f.inletMode == InletMode::FlowRate
        ? QStringLiteral("%1 m³/s").arg(f.inletValue, 0, 'g', 3)
        : QStringLiteral("%1 m/s").arg(f.inletValue, 0, 'g', 3);
    return QStringLiteral("%1 入流 %2 → %3 出流")
        .arg(faceLabel(in), value, faceLabel(out));
}

QVector<Issue> DomainBoundaries::validate(const Vec3 &min, const Vec3 &max, double spacing) const
{
    QVector<Issue> out;
    const auto add = [&out](Issue::Level level, const QString &text) {
        out.append(Issue{level, text, -1});
    };
    const double sx = max.x - min.x;
    const double sy = max.y - min.y;
    const double sz = max.z - min.z;
    if (sx <= 0.0 || sy <= 0.0 || sz <= 0.0) {
        add(Issue::Level::Error, QStringLiteral("计算域无效，无法定义入流/出流边界"));
        return out;
    }
    Q_UNUSED(spacing);

    int inCount = 0, outCount = 0, inFace = -1, outFace = -1;
    for (int i = 0; i < 6; ++i) {
        const FaceBoundary &f = faces[i];
        if (f.type == DomainBcType::Inlet) {
            ++inCount;
            inFace = i;
        } else if (f.type == DomainBcType::Outlet) {
            ++outCount;
            outFace = i;
        }
    }
    if (inCount == 0 && outCount == 0)
        return out;

    if (inCount != 1 || outCount != 1) {
        add(Issue::Level::Error,
            QStringLiteral("开放边界必须恰好一个 inlet 和一个 outlet（当前 %1 / %2）")
                .arg(inCount).arg(outCount));
        return out;
    }
    if (opposite(inFace) != outFace) {
        add(Issue::Level::Error,
            QStringLiteral("inlet（%1）和 outlet（%2）必须在相对的两个面上")
                .arg(faceLabel(inFace), faceLabel(outFace)));
    }

    const FaceBoundary &in = faces[inFace];
    if (in.fluidDepth < 0.0 || in.fluidDepth > sz + 1e-9) {
        add(Issue::Level::Error,
            QStringLiteral("入口 fluid_depth 必须在 0..%1 m（0 表示全断面）").arg(sz, 0, 'g', 6));
    }
    if (!(in.inletValue > 0.0) || !std::isfinite(in.inletValue)) {
        add(Issue::Level::Error, QStringLiteral("入口速度/流量必须是大于 0 的有限值"));
    }
    if (!(in.density > 0.0) || !std::isfinite(in.density)) {
        add(Issue::Level::Error, QStringLiteral("入口密度必须是大于 0 的有限值"));
    }
    if (wetArea(inFace, min, max) <= 0.0) {
        add(Issue::Level::Error, QStringLiteral("入口湿面积必须大于 0"));
    }

    const FaceBoundary &outB = faces[outFace];
    if (outB.fluidDepth < 0.0 || outB.fluidDepth > sz + 1e-9) {
        add(Issue::Level::Error,
            QStringLiteral("出口 fluid_depth 必须在 0..%1 m（0 表示全断面）").arg(sz, 0, 'g', 6));
    }
    if (!std::isfinite(outB.pressure)) {
        add(Issue::Level::Error, QStringLiteral("出口压力必须是有限值"));
    }
    if (hasOpen()) {
        add(Issue::Level::Warning,
            QStringLiteral("开放边界要求对应面上没有 wall 粒子；请删除该面的 wall 部件，"
                           "否则入口会被堵住、出口不会真正打开"));
        add(Issue::Level::Warning,
            QStringLiteral("外部求解器需要读取 deck 同目录的 .bc.json；前处理只负责建模和导出"));
    }
    return out;
}

QJsonObject DomainBoundaries::toJson() const
{
    QJsonObject facesObj;
    for (int i = 0; i < 6; ++i)
        facesObj.insert(faceKey(i), faces[i].toJson());
    QJsonObject root;
    root.insert(QStringLiteral("version"), 1);
    root.insert(QStringLiteral("faces"), facesObj);
    return root;
}

DomainBoundaries DomainBoundaries::fromJson(const QJsonObject &root)
{
    DomainBoundaries b;
    const QJsonObject facesObj = root.value(QStringLiteral("faces")).toObject();
    for (int i = 0; i < 6; ++i)
        b.faces[i] = FaceBoundary::fromJson(facesObj.value(faceKey(i)).toObject());
    return b;
}

QJsonObject DomainBoundaries::sidecar(const QString &deckPath, qint64 particles,
                                      double spacing, const Vec3 &min, const Vec3 &max,
                                      const QString &sha256) const
{
    QJsonObject deck;
    deck.insert(QStringLiteral("file"), QFileInfo(deckPath).fileName());
    deck.insert(QStringLiteral("particles"), particles);
    deck.insert(QStringLiteral("spacing"), spacing);
    deck.insert(QStringLiteral("sha256"), sha256);

    QJsonObject domain;
    domain.insert(QStringLiteral("min"), vecToArray(min));
    domain.insert(QStringLiteral("max"), vecToArray(max));

    QJsonObject facesObj;
    for (int i = 0; i < 6; ++i) {
        const FaceBoundary &f = faces[i];
        QJsonObject o = f.toJson();
        o.insert(QStringLiteral("normal"), vecToArray(faceNormal(i)));
        if (f.type == DomainBcType::Inlet) {
            const double area = wetArea(i, min, max);
            const double mean = meanVelocity(i, min, max);
            const double q = flowRate(i, min, max);
            const double depth = f.fluidDepth > 0.0 ? f.fluidDepth : (max.z - min.z);
            o.insert(QStringLiteral("wet_area"), area);
            o.insert(QStringLiteral("wet_depth"), depth);
            o.insert(QStringLiteral("velocity"), mean);
            o.insert(QStringLiteral("flow_rate"), q);
            o.insert(QStringLiteral("profile_center_velocity"),
                     f.profile == InletProfile::Parabolic ? mean * 1.5 : mean);
        } else if (f.type == DomainBcType::Outlet) {
            o.insert(QStringLiteral("open_to_atmosphere"), std::abs(f.pressure) < 1e-12);
        }
        facesObj.insert(faceKey(i), o);
    }

    QJsonObject inletOut;
    inletOut.insert(QStringLiteral("inlet"), inletFace() >= 0 ? faceKey(inletFace()) : QJsonValue());
    inletOut.insert(QStringLiteral("outlet"), outletFace() >= 0 ? faceKey(outletFace()) : QJsonValue());

    QJsonObject root;
    root.insert(QStringLiteral("format"), QStringLiteral("sph-open-boundaries"));
    root.insert(QStringLiteral("version"), 1);
    root.insert(QStringLiteral("open"), hasOpen());
    root.insert(QStringLiteral("deck"), deck);
    root.insert(QStringLiteral("domain"), domain);
    root.insert(QStringLiteral("inlet_outlet"), inletOut);
    root.insert(QStringLiteral("faces"), facesObj);
    root.insert(QStringLiteral("contract"),
                QStringLiteral("inlet: inject on face along +normal with velocity/profile; "
                               "outlet: delete particles crossing face; pressure is gauge Pa; "
                               "fluid_depth=0 means full span"));
    return root;
}
