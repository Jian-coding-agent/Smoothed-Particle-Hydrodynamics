#include "case.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonParseError>
#include <QLocale>
#include <QSaveFile>
#include <QtMath>

#include <algorithm>
#include <cmath>

namespace {

QString trimNumber(double v, int digits = 6)
{
    return QString::number(v, 'g', digits);
}

bool readVec3(const QJsonValue &v, Vec3 *out)
{
    if (!v.isArray())
        return false;
    const QJsonArray a = v.toArray();
    if (a.size() != 3)
        return false;
    for (int i = 0; i < 3; ++i) {
        if (!a[i].isDouble())
            return false;
    }
    *out = Vec3(a[0].toDouble(), a[1].toDouble(), a[2].toDouble());
    return true;
}

QJsonArray toArray(const Vec3 &v)
{
    return QJsonArray{v.x, v.y, v.z};
}

QJsonArray toArray(const Box &b)
{
    return QJsonArray{b.lo.x, b.lo.y, b.lo.z, b.hi.x, b.hi.y, b.hi.z};
}

bool boxFromValue(const QJsonValue &v, Box *box)
{
    if (v.isObject()) {
        const QJsonObject o = v.toObject();
        Vec3 lo, hi;
        if (!readVec3(o.value("min"), &lo) || !readVec3(o.value("max"), &hi))
            return false;
        *box = {lo, hi};
        return true;
    }
    if (v.isArray()) {
        const QJsonArray a = v.toArray();
        if (a.size() != 6)
            return false;
        for (const auto &e : a) {
            if (!e.isDouble())
                return false;
        }
        box->lo = Vec3(a[0].toDouble(), a[1].toDouble(), a[2].toDouble());
        box->hi = Vec3(a[3].toDouble(), a[4].toDouble(), a[5].toDouble());
        return true;
    }
    return false;
}

bool isZero(const Vec3 &v)
{
    return std::abs(v.x) < 1e-15 && std::abs(v.y) < 1e-15 && std::abs(v.z) < 1e-15;
}

QJsonObject partExtra(const QJsonObject &src)
{
    QJsonObject out = src;
    for (const char *key : {"name", "role", "geom", "layers", "itype", "rho", "velocity"})
        out.remove(QLatin1String(key));
    return out;
}

} // namespace

QString roleKey(Role role)
{
    switch (role) {
    case Role::Fluid: return QStringLiteral("fluid");
    case Role::Elastic: return QStringLiteral("elastic");
    case Role::Rigid: return QStringLiteral("rigid");
    default: return QStringLiteral("fluid");
    }
}

QString roleLabel(Role role)
{
    switch (role) {
    case Role::Fluid: return QStringLiteral("流体");
    case Role::Elastic: return QStringLiteral("弹性体");
    case Role::Rigid: return QStringLiteral("刚性壁");
    default: return QStringLiteral("未知");
    }
}

QColor roleColor(Role role)
{
    switch (role) {
    case Role::Fluid: return QColor("#38bdf8");
    case Role::Elastic: return QColor("#f59e0b");
    case Role::Rigid: return QColor("#94a3b8");
    default: return QColor("#ef4444");
    }
}

double roleItype(Role role)
{
    switch (role) {
    case Role::Fluid: return 2.0;
    case Role::Elastic: return -20.0;
    case Role::Rigid: return -2.0;
    default: return 0.0;
    }
}

QString geomLabel(GeomType type)
{
    switch (type) {
    case GeomType::Box: return QStringLiteral("长方体");
    case GeomType::Boxes: return QStringLiteral("长方体组");
    case GeomType::Stl: return QStringLiteral("STL 曲面");
    default: return QStringLiteral("未知几何");
    }
}

double Part::effectiveItype() const
{
    return hasItype ? itype : roleItype(role);
}

CaseModel::CaseModel() : baseDir(QDir::currentPath()) {}

CaseModel CaseModel::createDefault()
{
    CaseModel m;
    m.spacing = 0.01;
    m.domainMin = Vec3(-0.03, -0.03, -0.03);
    m.domainMax = Vec3(1.20, 1.00, 0.80);
    Part p;
    p.name = QStringLiteral("water");
    p.role = Role::Fluid;
    p.geom = GeomType::Box;
    p.boxes = {Box{Vec3(0.05, 0.05, 0.05), Vec3(0.45, 0.95, 0.55)}};
    m.parts.append(p);
    m.modified = false;
    m.path.clear();
    return m;
}

CaseModel CaseModel::load(const QString &fileName, QString *error)
{
    auto fail = [error](const QString &msg) {
        if (error)
            *error = msg;
        return CaseModel();
    };
    QFile f(fileName);
    if (!f.open(QIODevice::ReadOnly))
        return fail(QStringLiteral("无法打开算例：%1").arg(f.errorString()));
    QJsonParseError parseError{};
    const QJsonDocument doc = QJsonDocument::fromJson(f.readAll(), &parseError);
    f.close();
    if (doc.isNull())
        return fail(QStringLiteral("JSON 解析失败：%1").arg(parseError.errorString()));
    if (!doc.isObject())
        return fail(QStringLiteral("算例文件的根节点必须是 JSON 对象"));
    const QJsonObject root = doc.object();
    for (const char *key : {"spacing", "domain", "parts"}) {
        if (!root.contains(QLatin1String(key)))
            return fail(QStringLiteral("算例缺少必需字段 \"%1\"").arg(QLatin1String(key)));
    }
    const QJsonObject domain = root.value("domain").toObject();
    if (domain.isEmpty())
        return fail(QStringLiteral("domain 必须是对象"));

    CaseModel m;
    m.path = QFileInfo(fileName).absoluteFilePath();
    m.baseDir = QFileInfo(m.path).absolutePath();
    m.spacing = root.value("spacing").toDouble(0.01);
    if (!readVec3(domain.value("min"), &m.domainMin)) {
        m.domainMin = Vec3(-0.03, -0.03, -0.03);
    }
    if (!readVec3(domain.value("max"), &m.domainMax)) {
        m.domainMax = Vec3(1.0, 1.0, 1.0);
    }
    const QJsonArray parts = root.value("parts").toArray();
    if (!root.value("parts").isArray())
        return fail(QStringLiteral("parts 必须是数组"));
    for (int i = 0; i < parts.size(); ++i) {
        if (!parts[i].isObject())
            return fail(QStringLiteral("第 %1 个部件不是对象").arg(i + 1));
        const QJsonObject src = parts[i].toObject();
        Part p;
        p.name = src.value("name").toString(QStringLiteral("part%1").arg(i + 1));
        const QString role = src.value("role").toString(QStringLiteral("fluid"));
        if (role == "fluid") p.role = Role::Fluid;
        else if (role == "elastic") p.role = Role::Elastic;
        else if (role == "rigid") p.role = Role::Rigid;
        else p.role = Role::Unknown;
        const QJsonObject geom = src.value("geom").toObject();
        const QString type = geom.value("type").toString();
        if (type == "box") {
            p.geom = GeomType::Box;
            Box b;
            if (boxFromValue(geom, &b)) p.boxes = {b};
        } else if (type == "boxes") {
            p.geom = GeomType::Boxes;
            const QJsonArray boxes = geom.value("boxes").toArray();
            for (const auto &v : boxes) {
                Box b;
                if (boxFromValue(v, &b))
                    p.boxes.append(b);
            }
        } else if (type == "stl") {
            p.geom = GeomType::Stl;
            p.stlFile = geom.value("file").toString();
            p.stlScale = geom.value("scale").toDouble(1.0);
            p.seal = geom.value("seal").toInt(0);
            if (geom.value("translate").isArray())
                readVec3(geom.value("translate"), &p.translate);
            if (geom.value("rotate").isObject()) {
                const QJsonObject r = geom.value("rotate").toObject();
                p.hasRotate = true;
                if (r.value("axis").isArray())
                    readVec3(r.value("axis"), &p.rotate.axis);
                p.rotate.angleDeg = r.value("angle_deg").toDouble(0.0);
            }
        } else {
            p.geom = GeomType::Unknown;
        }
        p.layers = std::max(0, src.value("layers").toInt(0));
        if (src.contains("itype")) {
            p.hasItype = true;
            p.itype = src.value("itype").toDouble(roleItype(p.role));
        }
        p.rho = src.value("rho").toDouble(1000.0);
        if (src.value("velocity").isArray())
            readVec3(src.value("velocity"), &p.velocity);
        p.extra = partExtra(src);
        m.parts.append(p);
    }
    m.boundaries = DomainBoundaries::fromJson(
        root.value(QStringLiteral("domain_boundaries")).toObject());
    for (auto it = root.begin(); it != root.end(); ++it) {
        if (it.key() != "spacing" && it.key() != "domain" && it.key() != "parts" &&
            it.key() != "domain_boundaries")
            m.extra.insert(it.key(), it.value());
    }
    m.modified = false;
    if (error)
        error->clear();
    return m;
}

QJsonObject CaseModel::toJson() const
{
    QJsonObject root = extra;
    root.insert("spacing", spacing);
    QJsonObject domain;
    domain.insert("min", toArray(domainMin));
    domain.insert("max", toArray(domainMax));
    root.insert("domain", domain);
    if (boundaries.hasOpen())
        root.insert(QStringLiteral("domain_boundaries"), boundaries.toJson());
    else
        root.remove(QStringLiteral("domain_boundaries"));
    QJsonArray arr;
    for (const Part &p : parts) {
        QJsonObject o = p.extra;
        o.insert("name", p.name);
        o.insert("role", roleKey(p.role));
        QJsonObject g;
        if (p.geom == GeomType::Box || p.geom == GeomType::Boxes) {
            g.insert("type", p.geom == GeomType::Box ? "box" : "boxes");
            if (p.geom == GeomType::Box) {
                const Box b = p.boxes.isEmpty() ? Box{} : p.boxes.first();
                g.insert("min", toArray(b.lo));
                g.insert("max", toArray(b.hi));
            } else {
                QJsonArray boxes;
                for (const Box &b : p.boxes)
                    boxes.append(toArray(b));
                g.insert("boxes", boxes);
            }
        } else {
            g.insert("type", "stl");
            g.insert("file", p.stlFile);
            g.insert("scale", p.stlScale);
            if (p.hasRotate) {
                QJsonObject r;
                r.insert("axis", toArray(p.rotate.axis));
                r.insert("angle_deg", p.rotate.angleDeg);
                g.insert("rotate", r);
            }
            if (!isZero(p.translate))
                g.insert("translate", toArray(p.translate));
            if (p.seal != 0)
                g.insert("seal", p.seal);
        }
        o.insert("geom", g);
        if (p.layers > 0)
            o.insert("layers", p.layers);
        else
            o.remove("layers");
        if (p.hasItype)
            o.insert("itype", p.itype);
        else
            o.remove("itype");
        if (std::abs(p.rho - 1000.0) > 1e-12)
            o.insert("rho", p.rho);
        else
            o.remove("rho");
        if (!isZero(p.velocity))
            o.insert("velocity", toArray(p.velocity));
        else
            o.remove("velocity");
        arr.append(o);
    }
    root.insert("parts", arr);
    return root;
}

bool CaseModel::save(const QString &fileName, QString *error)
{
    QFileInfo info(fileName);
    const QString target = info.absoluteFilePath();
    const QString newBase = info.absolutePath();
    if (target.isEmpty()) {
        if (error) *error = QStringLiteral("保存路径为空");
        return false;
    }
    if (!QDir().mkpath(newBase)) {
        if (error) *error = QStringLiteral("无法创建目录：%1").arg(newBase);
        return false;
    }
    if (QDir(newBase).absolutePath() != QDir(baseDir).absolutePath())
        rebaseAssets(newBase);
    QSaveFile f(target);
    if (!f.open(QIODevice::WriteOnly)) {
        if (error) *error = QStringLiteral("无法写文件：%1").arg(f.errorString());
        return false;
    }
    const QByteArray data = QJsonDocument(toJson()).toJson(QJsonDocument::Indented);
    if (f.write(data) != data.size()) {
        if (error) *error = QStringLiteral("写入失败：%1").arg(f.errorString());
        f.cancelWriting();
        return false;
    }
    if (!f.commit()) {
        if (error) *error = QStringLiteral("提交文件失败：%1").arg(f.errorString());
        return false;
    }
    path = target;
    baseDir = newBase;
    modified = false;
    if (error) error->clear();
    return true;
}

void CaseModel::rebaseAssets(const QString &newBase)
{
    const QDir oldDir(baseDir);
    const QDir newDir(newBase);
    for (Part &p : parts) {
        if (p.geom != GeomType::Stl || p.stlFile.isEmpty())
            continue;
        if (QFileInfo(p.stlFile).isAbsolute())
            continue;
        const QString abs = QDir::cleanPath(oldDir.absoluteFilePath(p.stlFile));
        QString rel = newDir.relativeFilePath(abs);
        if (!rel.startsWith(".."))
            p.stlFile = QDir::fromNativeSeparators(rel);
        else
            p.stlFile = QDir::fromNativeSeparators(abs);
    }
    baseDir = newBase;
}

QString CaseModel::displayName() const
{
    return path.isEmpty() ? QStringLiteral("未命名算例.json") : QFileInfo(path).fileName();
}

QString CaseModel::displayDir() const
{
    return path.isEmpty() ? baseDir : QFileInfo(path).absolutePath();
}

QString CaseModel::absoluteStlPath(const Part &part) const
{
    if (part.stlFile.isEmpty())
        return {};
    QFileInfo f(part.stlFile);
    return f.isAbsolute() ? f.absoluteFilePath()
                          : QDir(baseDir).absoluteFilePath(part.stlFile);
}

std::array<int, 3> CaseModel::latticeDims() const
{
    std::array<int, 3> dims{1, 1, 1};
    if (!(spacing > 0.0))
        return dims;
    for (int a = 0; a < 3; ++a) {
        const double span = domainMax[a] - domainMin[a];
        dims[a] = std::max(1, static_cast<int>(std::nearbyint(span / spacing)) + 1);
    }
    return dims;
}

std::array<double, 3> CaseModel::latticeError() const
{
    const auto dims = latticeDims();
    std::array<double, 3> out{};
    for (int a = 0; a < 3; ++a) {
        const double span = domainMax[a] - domainMin[a];
        out[a] = std::abs((dims[a] - 1) * spacing - span);
    }
    return out;
}

qint64 CaseModel::latticeCells() const
{
    const auto d = latticeDims();
    return static_cast<qint64>(d[0]) * d[1] * d[2];
}

qint64 CaseModel::boxIndexCount(const Box &box) const
{
    if (!(spacing > 0.0))
        return 0;
    const auto dims = latticeDims();
    std::array<int, 3> lo{}, hi{};
    for (int a = 0; a < 3; ++a) {
        const double p0 = (box.lo[a] - domainMin[a]) / spacing;
        const double p1 = (box.hi[a] - domainMin[a]) / spacing;
        int i0 = static_cast<int>(std::nearbyint(p0));
        int i1 = static_cast<int>(std::nearbyint(p1));
        i0 = std::max(i0, 0);
        i1 = std::min(i1, dims[a] - 1);
        if (i1 < i0)
            return 0;
        lo[a] = i0;
        hi[a] = i1;
    }
    return static_cast<qint64>(hi[0] - lo[0] + 1) *
           (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1);
}

qint64 CaseModel::partEstimate(const Part &part, bool *known) const
{
    if (part.geom == GeomType::Stl) {
        if (known) *known = false;
        return 0;
    }
    if (known) *known = true;
    qint64 n = 0;
    for (const Box &b : part.boxes)
        n += boxIndexCount(b);
    return n;
}

CaseStats CaseModel::stats() const
{
    CaseStats st;
    st.latticeCells = latticeCells();
    st.perPart.resize(parts.size());
    for (int i = 0; i < parts.size(); ++i) {
        bool known = false;
        const qint64 n = partEstimate(parts[i], &known);
        st.perPart[i] = known ? n : -1;
        if (!known) {
            st.hasUnknown = true;
            continue;
        }
        st.total += n;
        switch (parts[i].role) {
        case Role::Fluid: st.fluid += n; break;
        case Role::Elastic: st.elastic += n; break;
        case Role::Rigid: st.rigid += n; break;
        default: break;
        }
    }
    st.waterLiters = st.fluid * spacing * spacing * spacing * 1000.0;
    return st;
}

QVector<Issue> CaseModel::validation() const
{
    QVector<Issue> out;
    auto add = [&out](Issue::Level lv, const QString &msg, int part = -1) {
        out.append(Issue{lv, msg, part});
    };
    const double dx = spacing;
    if (!(dx > 0.0))
        add(Issue::Level::Error, QStringLiteral("粒子间距必须大于 0"));
    else if (std::abs(dx - 0.01) > 1e-12)
        add(Issue::Level::Warning,
            QStringLiteral("间距 %1 m 与求解器编译期 SPH_HSML=0.01 m 不一致；"
                           "需要重新编译求解器").arg(trimNumber(dx)));
    std::array<double, 3> span{domainMax.x - domainMin.x,
                               domainMax.y - domainMin.y,
                               domainMax.z - domainMin.z};
    if (span[0] <= 0 || span[1] <= 0 || span[2] <= 0)
        add(Issue::Level::Error, QStringLiteral("计算域 max 必须大于 min"));
    if (dx > 0 && span[0] > 0 && span[1] > 0 && span[2] > 0) {
        if (span[0] < dx || span[1] < dx || span[2] < dx)
            add(Issue::Level::Error, QStringLiteral("计算域每个方向至少要有 2 个格点"));
        const auto err = latticeError();
        const double maxErr = std::max({err[0], err[1], err[2]});
        if (maxErr > 1e-9)
            add(Issue::Level::Warning,
                QStringLiteral("计算域边长不是间距的整数倍，生成时会吸附到最近格点"
                               "（最大 %1 m）").arg(trimNumber(maxErr, 4)));
        const qint64 cells = latticeCells();
        if (cells > 500000000LL)
            add(Issue::Level::Error,
                QStringLiteral("格点规模 %1 过大（> 500 M）").arg(formatCount(cells)));
        else if (cells > 80000000LL)
            add(Issue::Level::Warning,
                QStringLiteral("格点规模 %1 较大，体素化可能占用数 GiB 内存")
                    .arg(formatCount(cells)));
    }
    if (parts.isEmpty())
        add(Issue::Level::Error, QStringLiteral("算例至少需要一个部件"));
    bool hasFluid = false, hasSolid = false;
    for (const Part &p : parts) {
        if (p.role == Role::Fluid) hasFluid = true;
        if (p.role == Role::Elastic || p.role == Role::Rigid) hasSolid = true;
    }
    for (const Issue &issue : boundaries.validate(domainMin, domainMax, spacing))
        out.append(issue);
    if (!hasFluid)
        add(Issue::Level::Error, QStringLiteral(
            "没有 fluid 部件：生成的 deck 会有 ntotal=0，求解器没有流体可算；"
            "请添加初始流体区域"));
    if (!hasSolid)
        add(Issue::Level::Warning, QStringLiteral("没有固体或壁面部件，流体将没有容器"));

    QSet<QString> names;
    for (int i = 0; i < parts.size(); ++i) {
        const Part &p = parts[i];
        const QString key = p.name.trimmed().toLower();
        if (key.isEmpty())
            add(Issue::Level::Error, QStringLiteral("部件名称不能为空"), i);
        else if (names.contains(key))
            add(Issue::Level::Error, QStringLiteral("部件名 %1 重复").arg(p.name), i);
        else
            names.insert(key);
        if (p.role == Role::Unknown)
            add(Issue::Level::Error, QStringLiteral("未知角色，应为 fluid/elastic/rigid"), i);
        if (p.geom == GeomType::Unknown)
            add(Issue::Level::Error, QStringLiteral("未知几何类型"), i);
        if (!(p.rho > 0.0))
            add(Issue::Level::Error,
                QStringLiteral("密度必须为正数（当前 %1）").arg(trimNumber(p.rho)), i);
        if (p.layers > 0 && p.role != Role::Rigid)
            add(Issue::Level::Warning,
                QStringLiteral("layers 只对刚性壁有效，当前角色会忽略它"), i);
        if (p.hasItype) {
            const double it = p.itype;
            if (p.role == Role::Fluid && !(it > 0))
                add(Issue::Level::Error,
                    QStringLiteral("流体 itype 必须 > 0（当前 %1）").arg(trimNumber(it)), i);
            else if (p.role == Role::Elastic && !(it < -10))
                add(Issue::Level::Error,
                    QStringLiteral("弹性体 itype 必须 < -10（当前 %1）").arg(trimNumber(it)), i);
            else if (p.role == Role::Rigid && (it < -10 || it > 0))
                add(Issue::Level::Error,
                    QStringLiteral("刚性壁 itype 必须在 [-10,0]（当前 %1）").arg(trimNumber(it)), i);
        }
        if (p.geom == GeomType::Box || p.geom == GeomType::Boxes) {
            if (p.boxes.isEmpty())
                add(Issue::Level::Error, QStringLiteral("部件没有有效的 box 几何"), i);
            for (int bi = 0; bi < p.boxes.size(); ++bi) {
                const Box &b = p.boxes[bi];
                const QString label = p.geom == GeomType::Box
                    ? QStringLiteral("box") : QStringLiteral("第 %1 个 box").arg(bi + 1);
                bool bad = false;
                for (int a = 0; a < 3; ++a)
                    bad = bad || !(b.lo[a] < b.hi[a]);
                if (bad)
                    add(Issue::Level::Error,
                        QStringLiteral("%1 的 min 必须小于 max").arg(label), i);
                bool outside = false;
                for (int a = 0; a < 3; ++a)
                    outside = outside || b.lo[a] >= domainMax[a] || b.hi[a] <= domainMin[a];
                if (outside)
                    add(Issue::Level::Warning,
                        QStringLiteral("%1 与计算域不相交，不会产生粒子").arg(label), i);
                if (dx > 0) {
                    double off = 0.0;
                    for (int a = 0; a < 3; ++a) {
                        auto f = [dx, this](double v, int axis) {
                            const double q = (v - domainMin[axis]) / dx;
                            return std::abs(q - std::nearbyint(q));
                        };
                        off = std::max({off, f(b.lo[a], a), f(b.hi[a], a)});
                    }
                    if (off > 1e-6)
                        add(Issue::Level::Warning,
                            QStringLiteral("%1 边界不在粒子上（偏差 %2 格），生成时会吸附")
                                .arg(label).arg(trimNumber(off, 3)), i);
                }
            }
        } else if (p.geom == GeomType::Stl) {
            if (p.stlFile.trimmed().isEmpty()) {
                add(Issue::Level::Error, QStringLiteral("STL 部件缺少文件路径"), i);
            } else if (!QFileInfo::exists(absoluteStlPath(p))) {
                add(Issue::Level::Error,
                    QStringLiteral("STL 文件不存在：%1").arg(absoluteStlPath(p)), i);
            } else {
                if (!(p.stlScale > 0.0))
                    add(Issue::Level::Error, QStringLiteral("STL 缩放必须大于 0"), i);
                if (p.hasRotate && std::abs(p.rotate.angleDeg) > 1e-12 &&
                    length(p.rotate.axis) < 1e-15)
                    add(Issue::Level::Error, QStringLiteral("STL 旋转轴不能为零向量"), i);
                if (p.seal < 0)
                    add(Issue::Level::Warning, QStringLiteral("STL 封洞层数不能为负"), i);
            }
        }
    }
    bool hasError = false;
    for (const Issue &x : out)
        hasError = hasError || x.isError();
    if (dx > 0 && !hasError) {
        const CaseStats st = stats();
        if (st.hasUnknown)
            add(Issue::Level::Info,
                QStringLiteral("含 STL 部件：生成前只能给出 box 部件的格点上限，"
                               "精确粒子数在生成时统计"));
        else if (st.total == 0)
            add(Issue::Level::Error, QStringLiteral("所有部件都不在计算域格点上"));
    }
    return out;
}

bool CaseModel::hasErrors() const
{
    for (const Issue &x : validation())
        if (x.isError())
            return true;
    return false;
}

QVector<Issue> CaseModel::partIssues(int index) const
{
    QVector<Issue> out;
    for (const Issue &x : validation())
        if (x.part == index)
            out.append(x);
    return out;
}

QString CaseModel::uniqueName(const QString &base) const
{
    QSet<QString> names;
    for (const Part &p : parts)
        names.insert(p.name);
    if (!names.contains(base))
        return base;
    for (int i = 2; i < 10000; ++i) {
        const QString n = QStringLiteral("%1_%2").arg(base).arg(i);
        if (!names.contains(n))
            return n;
    }
    return base;
}

Part &CaseModel::addBox(Role role)
{
    const Vec3 span = domainMax - domainMin;
    const double largest = std::max({span.x, span.y, span.z});
    Vec3 lo = domainMin + Vec3(span.x * 0.20, span.y * 0.20, span.z * 0.20);
    Vec3 size = Vec3(std::max(0.04, span.x * 0.30),
                     std::max(0.04, span.y * 0.30),
                     std::max(0.04, span.z * 0.30));
    const int n = parts.size();
    lo += Vec3(0.06 * largest * (n % 4), 0.06 * largest * (n % 4), 0.0);
    Vec3 hi = lo + size;
    for (int a = 0; a < 3; ++a) {
        if (hi[a] > domainMax[a]) {
            hi[a] = domainMax[a];
            lo[a] = std::max(domainMin[a], hi[a] - size[a]);
        }
    }
    Part p;
    p.role = role;
    const QString prefix = role == Role::Fluid ? "water"
        : role == Role::Elastic ? "solid" : "wall";
    p.name = uniqueName(prefix);
    p.geom = GeomType::Box;
    p.boxes = {Box{lo, hi}};
    parts.append(p);
    modified = true;
    return parts.last();
}

Part &CaseModel::addBoxes(Role role)
{
    Part &p = addBox(role);
    p.name = uniqueName(QStringLiteral("boxes"));
    const Box b = p.boxes.first();
    p.geom = GeomType::Boxes;
    p.boxes = {b};
    modified = true;
    return p;
}

bool CaseModel::addStl(const QString &file, Role role, QString *error)
{
    QFileInfo info(file);
    if (!info.exists()) {
        if (error) *error = QStringLiteral("文件不存在：%1").arg(file);
        return false;
    }
    Part p;
    p.role = role;
    p.geom = GeomType::Stl;
    QString stored = info.absoluteFilePath();
    const QString rel = QDir(baseDir).relativeFilePath(stored);
    if (!rel.startsWith(".."))
        stored = QDir::fromNativeSeparators(rel);
    p.stlFile = stored;
    p.name = uniqueName(info.completeBaseName().isEmpty()
                            ? QStringLiteral("cad_part") : info.completeBaseName());
    parts.append(p);
    modified = true;
    if (error) error->clear();
    return true;
}

Part &CaseModel::duplicatePart(int index)
{
    Part copy = parts[index];
    copy.name = uniqueName(parts[index].name + QStringLiteral("_copy"));
    if (copy.origin == PartOrigin::Geometry)
        copy.geometryKey.clear();
    parts.insert(index + 1, copy);
    modified = true;
    return parts[index + 1];
}

void CaseModel::removePart(int index)
{
    if (index >= 0 && index < parts.size()) {
        parts.removeAt(index);
        modified = true;
    }
}

int CaseModel::movePart(int index, int delta)
{
    const int j = index + delta;
    if (index < 0 || index >= parts.size() || j < 0 || j >= parts.size())
        return index;
    parts.swapItemsAt(index, j);
    modified = true;
    return j;
}

QString CaseModel::formatCount(qint64 n)
{
    return QLocale(QLocale::English).toString(n);
}

QString CaseModel::formatBytes(qint64 n)
{
    double v = static_cast<double>(n);
    const char *units[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    int u = 0;
    while (v >= 1024.0 && u < 4) {
        v /= 1024.0;
        ++u;
    }
    return u == 0 ? QStringLiteral("%1 B").arg(static_cast<qint64>(v))
                  : QStringLiteral("%1 %2").arg(v, 0, 'f', 1).arg(units[u]);
}
