#include "stl.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>
#include <QtEndian>

#include <cstring>

namespace {

const int kBoxTri[12][3][3] = {
    {{0, 0, 0}, {0, 1, 0}, {0, 1, 1}},
    {{0, 0, 0}, {0, 1, 1}, {0, 0, 1}},
    {{1, 0, 0}, {1, 1, 1}, {1, 1, 0}},
    {{1, 0, 0}, {1, 0, 1}, {1, 1, 1}},
    {{0, 0, 0}, {0, 0, 1}, {1, 0, 1}},
    {{0, 0, 0}, {1, 0, 1}, {1, 0, 0}},
    {{0, 1, 0}, {1, 1, 0}, {1, 1, 1}},
    {{0, 1, 0}, {1, 1, 1}, {0, 1, 1}},
    {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}},
    {{0, 0, 0}, {1, 1, 0}, {0, 1, 0}},
    {{0, 0, 1}, {0, 1, 1}, {1, 1, 1}},
    {{0, 0, 1}, {1, 1, 1}, {1, 0, 1}},
};

} // namespace

QVector<Triangle> boxTriangles(const Box &box)
{
    QVector<Triangle> out;
    out.reserve(12);
    for (const auto &t : kBoxTri) {
        Vec3 v[3];
        for (int i = 0; i < 3; ++i) {
            v[i] = Vec3(box.lo.x + (box.hi.x - box.lo.x) * t[i][0],
                        box.lo.y + (box.hi.y - box.lo.y) * t[i][1],
                        box.lo.z + (box.hi.z - box.lo.z) * t[i][2]);
        }
        out.append(Triangle{v[0], v[1], v[2]});
    }
    return out;
}

bool readStl(const QString &path, QVector<Triangle> *tris, QString *error)
{
    tris->clear();
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) {
        if (error) *error = QStringLiteral("无法打开 STL：%1").arg(f.errorString());
        return false;
    }
    const QByteArray data = f.readAll();
    f.close();
    if (data.size() < 15) {
        if (error) *error = QStringLiteral("STL 文件太短");
        return false;
    }
    bool binary = false;
    quint32 n = 0;
    if (data.size() >= 84) {
        n = qFromLittleEndian<quint32>(reinterpret_cast<const uchar *>(data.constData() + 80));
        if (n > 0 && static_cast<quint64>(84) + static_cast<quint64>(n) * 50 ==
                         static_cast<quint64>(data.size())) {
            binary = true;
        }
    }
    if (binary) {
        tris->reserve(static_cast<int>(n));
        const char *base = data.constData() + 84;
        for (quint32 i = 0; i < n; ++i) {
            const char *rec = base + static_cast<qint64>(i) * 50;
            float v[9];
            std::memcpy(v, rec + 12, sizeof(v));
            tris->append(Triangle{Vec3(v[0], v[1], v[2]),
                                  Vec3(v[3], v[4], v[5]),
                                  Vec3(v[6], v[7], v[8])});
        }
        if (error) error->clear();
        return true;
    }

    const QString text = QString::fromLatin1(data);
    if (!text.contains(QStringLiteral("facet"))) {
        if (error) *error = QStringLiteral("不是有效的 STL（无二进制计数，也无 ASCII facet）");
        return false;
    }
    static const QRegularExpression re(
        QStringLiteral("vertex\\s+(\\S+)\\s+(\\S+)\\s+(\\S+)"));
    QVector<Vec3> verts;
    auto it = re.globalMatch(text);
    while (it.hasNext()) {
        const QRegularExpressionMatch m = it.next();
        bool ok1 = false, ok2 = false, ok3 = false;
        const double x = m.captured(1).toDouble(&ok1);
        const double y = m.captured(2).toDouble(&ok2);
        const double z = m.captured(3).toDouble(&ok3);
        if (!ok1 || !ok2 || !ok3) {
            if (error) *error = QStringLiteral("ASCII STL 顶点解析失败");
            return false;
        }
        verts.append(Vec3(x, y, z));
    }
    if (verts.isEmpty() || verts.size() % 3 != 0) {
        if (error) *error = QStringLiteral("ASCII STL 顶点数不是 3 的倍数");
        return false;
    }
    tris->reserve(verts.size() / 3);
    for (int i = 0; i + 2 < verts.size(); i += 3)
        tris->append(Triangle{verts[i], verts[i + 1], verts[i + 2]});
    if (error) error->clear();
    return true;
}

QVector<Triangle> transformedStl(const QVector<Triangle> &tris, const Part &part,
                                 QString *error)
{
    QVector<Triangle> out = tris;
    const double s = part.stlScale;
    if (s != 1.0) {
        for (Triangle &t : out) {
            t.a = t.a * s;
            t.b = t.b * s;
            t.c = t.c * s;
        }
    }
    if (part.hasRotate && std::abs(part.rotate.angleDeg) > 1e-15) {
        Vec3 axis = part.rotate.axis;
        const double ln = length(axis);
        if (ln <= 1e-15) {
            if (error) *error = QStringLiteral("STL 旋转轴不能为零向量");
            return {};
        }
        axis = axis / ln;
        const double rad = part.rotate.angleDeg * 3.14159265358979323846 / 180.0;
        const double c = std::cos(rad), sn = std::sin(rad);
        const Vec3 ax = axis;
        auto rot = [&](const Vec3 &v) {
            return Vec3(v.x * (c + ax.x * ax.x * (1 - c)) +
                            v.y * (ax.x * ax.y * (1 - c) - ax.z * sn) +
                            v.z * (ax.x * ax.z * (1 - c) + ax.y * sn),
                        v.x * (ax.y * ax.x * (1 - c) + ax.z * sn) +
                            v.y * (c + ax.y * ax.y * (1 - c)) +
                            v.z * (ax.y * ax.z * (1 - c) - ax.x * sn),
                        v.x * (ax.z * ax.x * (1 - c) - ax.y * sn) +
                            v.y * (ax.z * ax.y * (1 - c) + ax.x * sn) +
                            v.z * (c + ax.z * ax.z * (1 - c)));
        };
        for (Triangle &t : out) {
            t.a = rot(t.a);
            t.b = rot(t.b);
            t.c = rot(t.c);
        }
    }
    if (!(part.translate.x == 0 && part.translate.y == 0 && part.translate.z == 0)) {
        for (Triangle &t : out) {
            t.a += part.translate;
            t.b += part.translate;
            t.c += part.translate;
        }
    }
    if (error) error->clear();
    return out;
}

QVector<Triangle> partTriangles(const Part &part, const QString &baseDir,
                                QString *error)
{
    if (part.geom == GeomType::Box || part.geom == GeomType::Boxes) {
        QVector<Triangle> out;
        for (const Box &b : part.boxes)
            out += boxTriangles(b);
        if (error) error->clear();
        return out;
    }
    if (part.geom != GeomType::Stl) {
        if (error) *error = QStringLiteral("没有可预览的几何");
        return {};
    }
    QFileInfo info(part.stlFile);
    const QString abs = info.isAbsolute()
        ? info.absoluteFilePath()
        : QDir(baseDir).absoluteFilePath(part.stlFile);
    QVector<Triangle> raw;
    if (!readStl(abs, &raw, error))
        return {};
    return transformedStl(raw, part, error);
}

double meshVolume(const QVector<Triangle> &tris)
{
    long double sum = 0.0;
    for (const Triangle &t : tris)
        sum += static_cast<long double>(dot(t.a, cross(t.b, t.c)));
    return static_cast<double>(std::abs(sum) / 6.0L);
}
