#include "geometryai.h"

#include "stl.h"

#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonParseError>

#include <algorithm>
#include <cmath>

namespace {

bool readVec3(const QJsonValue &v, Vec3 *out)
{
    if (!v.isArray())
        return false;
    const QJsonArray a = v.toArray();
    if (a.size() != 3)
        return false;
    for (const auto &x : a)
        if (!x.isDouble() || !std::isfinite(x.toDouble()))
            return false;
    *out = Vec3(a[0].toDouble(), a[1].toDouble(), a[2].toDouble());
    return true;
}

QJsonArray vec3Json(const Vec3 &v)
{
    return QJsonArray{v.x, v.y, v.z};
}

QString fmt(double v)
{
    return QString::number(v, 'g', 8);
}

QJsonArray boxJson(const Box &b)
{
    return QJsonArray{b.lo.x, b.lo.y, b.lo.z, b.hi.x, b.hi.y, b.hi.z};
}

bool boxBounds(const Part &p, Vec3 *lo, Vec3 *hi)
{
    if (p.boxes.isEmpty())
        return false;
    *lo = p.boxes.first().lo;
    *hi = p.boxes.first().hi;
    for (const Box &b : p.boxes) {
        for (int i = 0; i < 3; ++i) {
            (*lo)[i] = std::min((*lo)[i], b.lo[i]);
            (*hi)[i] = std::max((*hi)[i], b.hi[i]);
        }
    }
    return true;
}

bool meshBounds(const CaseModel &model, const Part &part, Vec3 *lo, Vec3 *hi,
                QString *error)
{
    const QVector<Triangle> tris = partTriangles(part, model.baseDir, error);
    if (tris.isEmpty())
        return false;
    *lo = tris.first().a;
    *hi = tris.first().a;
    for (const Triangle &t : tris) {
        for (const Vec3 &v : {t.a, t.b, t.c}) {
            for (int i = 0; i < 3; ++i) {
                (*lo)[i] = std::min((*lo)[i], v[i]);
                (*hi)[i] = std::max((*hi)[i], v[i]);
            }
        }
    }
    return true;
}

QJsonObject bboxJson(const Vec3 &lo, const Vec3 &hi)
{
    QJsonObject o;
    o.insert("min", vec3Json(lo));
    o.insert("max", vec3Json(hi));
    return o;
}

bool clampBox(Box *b, const CaseModel &model, QStringList *warnings)
{
    for (int i = 0; i < 3; ++i) {
        if (b->hi[i] < b->lo[i])
            std::swap(b->lo[i], b->hi[i]);
        b->lo[i] = std::max(b->lo[i], model.domainMin[i]);
        b->hi[i] = std::min(b->hi[i], model.domainMax[i]);
        if (b->hi[i] <= b->lo[i]) {
            const double span = model.domainMax[i] - model.domainMin[i];
            if (span <= model.spacing)
                b->lo[i] = b->hi[i] = model.domainMin[i];
            else {
                const double c = std::clamp((b->lo[i] + b->hi[i]) * 0.5,
                                            model.domainMin[i] + model.spacing * 0.5,
                                            model.domainMax[i] - model.spacing * 0.5);
                b->lo[i] = c - model.spacing * 0.5;
                b->hi[i] = c + model.spacing * 0.5;
            }
            if (warnings)
                *warnings << QStringLiteral("一个盒体完全在计算域外，已移到最近边界");
        }
    }
    return true;
}

} // namespace

QString GeometryAi::systemPrompt()
{
    return QStringLiteral(R"(你是一个 SPH 前处理器的“几何修改 skill”。你只修改用户当前选中的部件几何，不修改角色、材料、密度、速度、itype 或其他部件。

坐标单位是米。计算域和粒子间距在用户上下文里给出。几何必须满足：
- box/boxes 的 lo 每个分量 < hi；
- 尽量在计算域内；
- 坐标最好落在 spacing 格点上；
- 只返回 JSON，不要 Markdown、解释文字或代码块。

返回格式：
{
  "summary": "一句中文摘要",
  "operations": [
    {"op": "translate", "delta": [dx, dy, dz]},
    {"op": "set_box", "index": 0, "lo": [x,y,z], "hi": [x,y,z]},
    {"op": "set_stl_translate", "value": [x,y,z]},
    {"op": "set_stl_scale", "value": 1.0},
    {"op": "snap_to_grid"},
    {"op": "clamp_to_domain"}
  ]
}

可用操作：
- translate：平移当前部件（box/boxes 对所有盒体，STL 对 translate）。
- set_box：设置当前部件第 index 个盒体的 lo/hi；单 box 的 index 为 0。
- set_stl_translate：设置 STL translate。
- set_stl_scale：设置正数 STL scale。
- snap_to_grid：把 box/boxes 的面吸附到最近格点；STL 不支持。
- clamp_to_domain：把 box/boxes 或 STL 包围盒收进计算域。
- 如果用户要求无法安全完成，返回空 operations，并在 summary 说明原因。

只能使用上述 op；不要输出 shell、代码或其他字段。当前部件和其他部件的信息都在 JSON 上下文中；其他部件是只读的。)");
}

QJsonObject GeometryAi::contextJson(const CaseModel &model, const Part &part)
{
    QJsonObject root;
    root.insert("units", QStringLiteral("m"));
    QJsonObject domain;
    domain.insert("min", vec3Json(model.domainMin));
    domain.insert("max", vec3Json(model.domainMax));
    root.insert("domain", domain);
    root.insert("spacing", model.spacing);
    if (model.spacing > 0) {
        QJsonObject lattice;
        lattice.insert("nx", int(std::round((model.domainMax.x - model.domainMin.x) /
                                            model.spacing)) + 1);
        lattice.insert("ny", int(std::round((model.domainMax.y - model.domainMin.y) /
                                            model.spacing)) + 1);
        lattice.insert("nz", int(std::round((model.domainMax.z - model.domainMin.z) /
                                            model.spacing)) + 1);
        root.insert("lattice", lattice);
    }

    QJsonObject p;
    p.insert("name", part.name);
    p.insert("role", roleKey(part.role));
    p.insert("origin", part.origin == PartOrigin::InitialCondition
                           ? QStringLiteral("initial_condition") : QStringLiteral("geometry"));
    if (part.geom == GeomType::Box)
        p.insert("type", QStringLiteral("box"));
    else if (part.geom == GeomType::Boxes)
        p.insert("type", QStringLiteral("boxes"));
    else if (part.geom == GeomType::Stl)
        p.insert("type", QStringLiteral("stl"));
    else
        p.insert("type", QStringLiteral("unknown"));

    if (part.geom == GeomType::Box || part.geom == GeomType::Boxes) {
        QJsonArray boxes;
        for (const Box &b : part.boxes)
            boxes.append(boxJson(b));
        p.insert("boxes", boxes);
        Vec3 lo, hi;
        if (boxBounds(part, &lo, &hi))
            p.insert("bbox", bboxJson(lo, hi));
    } else if (part.geom == GeomType::Stl) {
        p.insert("file", QFileInfo(part.stlFile).fileName());
        p.insert("scale", part.stlScale);
        p.insert("translate", vec3Json(part.translate));
        p.insert("seal", part.seal);
        if (part.hasRotate) {
            QJsonObject r;
            r.insert("axis", vec3Json(part.rotate.axis));
            r.insert("angle_deg", part.rotate.angleDeg);
            p.insert("rotate", r);
        }
        Vec3 lo, hi;
        QString meshError;
        if (meshBounds(model, part, &lo, &hi, &meshError))
            p.insert("bbox", bboxJson(lo, hi));
        else
            p.insert("bbox_error", meshError);
    }
    root.insert("selected_part", p);

    QJsonArray others;
    for (const Part &o : model.parts) {
        if (&o == &part || o.name == part.name)
            continue;
        QJsonObject q;
        q.insert("name", o.name);
        q.insert("role", roleKey(o.role));
        if (o.geom == GeomType::Box || o.geom == GeomType::Boxes) {
            q.insert("type", o.geom == GeomType::Box ? QStringLiteral("box")
                                                      : QStringLiteral("boxes"));
            Vec3 lo, hi;
            if (boxBounds(o, &lo, &hi))
                q.insert("bbox", bboxJson(lo, hi));
        } else if (o.geom == GeomType::Stl) {
            q.insert("type", QStringLiteral("stl"));
            q.insert("file", QFileInfo(o.stlFile).fileName());
        }
        others.append(q);
    }
    root.insert("other_parts", others);
    return root;
}

QString GeometryAi::contextText(const CaseModel &model, const Part &part)
{
    return QString::fromUtf8(
        QJsonDocument(contextJson(model, part)).toJson(QJsonDocument::Indented));
}

QString GeometryAi::userPrompt(const CaseModel &model, const Part &part,
                               const QString &instruction)
{
    return QStringLiteral("用户要求：%1\n\n当前上下文（JSON）：\n%2\n\n"
                          "只返回操作 JSON。")
        .arg(instruction.trimmed(), contextText(model, part));
}

bool GeometryAi::applyOperation(const QJsonObject &op, Part *part,
                                const CaseModel &model, QString *error)
{
    const QString name = op.value("op").toString();
    auto fail = [error](const QString &msg) {
        if (error) *error = msg;
        return false;
    };
    if (name == QStringLiteral("translate")) {
        Vec3 delta;
        if (!readVec3(op.value("delta"), &delta))
            return fail(QStringLiteral("translate 缺少合法的 delta"));
        if (part->geom == GeomType::Stl) {
            part->translate += delta;
            return true;
        }
        if (part->geom != GeomType::Box && part->geom != GeomType::Boxes)
            return fail(QStringLiteral("translate 不支持该几何类型"));
        for (Box &b : part->boxes) {
            b.lo += delta;
            b.hi += delta;
        }
        return true;
    }
    if (name == QStringLiteral("set_box")) {
        if (part->geom != GeomType::Box && part->geom != GeomType::Boxes)
            return fail(QStringLiteral("set_box 只适用于 box/boxes"));
        const int idx = op.value("index").toInt(0);
        if (idx < 0 || idx >= part->boxes.size())
            return fail(QStringLiteral("set_box index 越界：%1").arg(idx));
        Vec3 lo, hi;
        if (!readVec3(op.value("lo"), &lo) || !readVec3(op.value("hi"), &hi))
            return fail(QStringLiteral("set_box 缺少合法的 lo/hi"));
        for (int i = 0; i < 3; ++i) {
            if (hi[i] < lo[i])
                std::swap(lo[i], hi[i]);
        }
        part->boxes[idx] = Box{lo, hi};
        return true;
    }
    if (name == QStringLiteral("set_stl_translate")) {
        if (part->geom != GeomType::Stl)
            return fail(QStringLiteral("set_stl_translate 只适用于 STL"));
        Vec3 v;
        if (!readVec3(op.value("value"), &v))
            return fail(QStringLiteral("set_stl_translate 缺少合法的 value"));
        part->translate = v;
        return true;
    }
    if (name == QStringLiteral("set_stl_scale")) {
        if (part->geom != GeomType::Stl)
            return fail(QStringLiteral("set_stl_scale 只适用于 STL"));
        const double s = op.value("value").toDouble();
        if (!(s > 0) || !std::isfinite(s))
            return fail(QStringLiteral("set_stl_scale 必须是正数"));
        part->stlScale = s;
        return true;
    }
    if (name == QStringLiteral("snap_to_grid")) {
        if (part->geom != GeomType::Box && part->geom != GeomType::Boxes)
            return fail(QStringLiteral("snap_to_grid 只适用于 box/boxes"));
        if (!(model.spacing > 0))
            return fail(QStringLiteral("spacing 无效，无法吸附格点"));
        for (Box &b : part->boxes) {
            for (int i = 0; i < 3; ++i) {
                b.lo[i] = model.domainMin[i] +
                    std::round((b.lo[i] - model.domainMin[i]) / model.spacing) * model.spacing;
                b.hi[i] = model.domainMin[i] +
                    std::round((b.hi[i] - model.domainMin[i]) / model.spacing) * model.spacing;
                if (b.hi[i] < b.lo[i])
                    std::swap(b.lo[i], b.hi[i]);
            }
        }
        return true;
    }
    if (name == QStringLiteral("clamp_to_domain")) {
        if (part->geom == GeomType::Box || part->geom == GeomType::Boxes) {
            for (Box &b : part->boxes)
                clampBox(&b, model, nullptr);
            return true;
        }
        if (part->geom == GeomType::Stl) {
            Vec3 lo, hi;
            QString meshError;
            if (!meshBounds(model, *part, &lo, &hi, &meshError))
                return fail(QStringLiteral("无法读取 STL 包围盒：%1").arg(meshError));
            for (int i = 0; i < 3; ++i) {
                const double span = hi[i] - lo[i];
                const double dspan = model.domainMax[i] - model.domainMin[i];
                double delta = 0;
                if (span > dspan + 1e-9)
                    delta = (model.domainMin[i] + model.domainMax[i]) * 0.5 -
                            (lo[i] + hi[i]) * 0.5;
                else {
                    if (lo[i] < model.domainMin[i])
                        delta += model.domainMin[i] - lo[i];
                    if (hi[i] > model.domainMax[i])
                        delta += model.domainMax[i] - hi[i];
                }
                part->translate[i] += delta;
            }
            return true;
        }
        return fail(QStringLiteral("clamp_to_domain 不支持该几何类型"));
    }
    return fail(QStringLiteral("未知操作：%1").arg(name));
}

bool GeometryAi::parseResponse(const QString &content, const CaseModel &model,
                               const Part &part, GeometryProposal *proposal,
                               QString *error)
{
    auto fail = [error](const QString &msg) {
        if (error) *error = msg;
        return false;
    };
    if (!proposal)
        return fail(QStringLiteral("内部错误：proposal 为空"));
    QString text = content.trimmed();
    const int first = text.indexOf(QLatin1Char('{'));
    const int last = text.lastIndexOf(QLatin1Char('}'));
    if (first < 0 || last <= first)
        return fail(QStringLiteral("模型没有返回 JSON 对象"));
    text = text.mid(first, last - first + 1);
    QJsonParseError pe{};
    const QJsonDocument doc = QJsonDocument::fromJson(text.toUtf8(), &pe);
    if (doc.isNull() || !doc.isObject())
        return fail(QStringLiteral("模型 JSON 解析失败：%1").arg(pe.errorString()));
    const QJsonObject root = doc.object();
    const QJsonArray ops = root.value("operations").toArray();
    if (ops.size() > 32)
        return fail(QStringLiteral("模型返回的操作过多（最多 32 个）"));

    GeometryProposal out;
    out.part = part;
    out.summary = root.value("summary").toString(QStringLiteral("模型未提供摘要"));
    for (const auto &v : ops) {
        if (!v.isObject())
            return fail(QStringLiteral("operations 中包含非对象元素"));
        const QJsonObject op = v.toObject();
        const QString name = op.value("op").toString();
        QString e;
        if (!applyOperation(op, &out.part, model, &e))
            return fail(e);
        if (name == QStringLiteral("translate")) {
            out.operations << QStringLiteral("平移 [%1, %2, %3] m")
                .arg(fmt(op.value("delta").toArray().at(0).toDouble()))
                .arg(fmt(op.value("delta").toArray().at(1).toDouble()))
                .arg(fmt(op.value("delta").toArray().at(2).toDouble()));
        } else if (name == QStringLiteral("set_box")) {
            const QJsonArray lo = op.value("lo").toArray();
            const QJsonArray hi = op.value("hi").toArray();
            out.operations << QStringLiteral("设置盒体 #%1 lo=[%2, %3, %4] hi=[%5, %6, %7]")
                .arg(op.value("index").toInt(0))
                .arg(fmt(lo.at(0).toDouble())).arg(fmt(lo.at(1).toDouble()))
                .arg(fmt(lo.at(2).toDouble())).arg(fmt(hi.at(0).toDouble()))
                .arg(fmt(hi.at(1).toDouble())).arg(fmt(hi.at(2).toDouble()));
        } else if (name == QStringLiteral("set_stl_translate")) {
            const QJsonArray v = op.value("value").toArray();
            out.operations << QStringLiteral("设置 STL translate [%1, %2, %3]")
                .arg(fmt(v.at(0).toDouble())).arg(fmt(v.at(1).toDouble()))
                .arg(fmt(v.at(2).toDouble()));
        } else if (name == QStringLiteral("set_stl_scale")) {
            out.operations << QStringLiteral("设置 STL scale = %1")
                .arg(fmt(op.value("value").toDouble()));
        } else if (name == QStringLiteral("snap_to_grid")) {
            out.operations << QStringLiteral("吸附到粒子格点");
        } else if (name == QStringLiteral("clamp_to_domain")) {
            out.operations << QStringLiteral("收进计算域");
        }
    }

    if (out.part.geom == GeomType::Stl) {
        if (!(out.part.stlScale > 0) || !std::isfinite(out.part.stlScale))
            return fail(QStringLiteral("STL scale 不是正数"));
        if (out.part.stlFile.isEmpty())
            return fail(QStringLiteral("STL 文件为空"));
    } else if (out.part.geom == GeomType::Box || out.part.geom == GeomType::Boxes) {
        if (out.part.boxes.isEmpty())
            return fail(QStringLiteral("盒体为空"));
        for (int bi = 0; bi < out.part.boxes.size(); ++bi) {
            Box &b = out.part.boxes[bi];
            bool outside = false;
            for (int i = 0; i < 3; ++i) {
                if (!std::isfinite(b.lo[i]) || !std::isfinite(b.hi[i]))
                    return fail(QStringLiteral("盒体 %1 含非有限坐标").arg(bi));
                if (b.hi[i] < b.lo[i])
                    return fail(QStringLiteral("盒体 %1 的 lo/hi 仍然反向").arg(bi));
                if (b.lo[i] < model.domainMin[i] - 1e-9 ||
                    b.hi[i] > model.domainMax[i] + 1e-9)
                    outside = true;
                if (b.hi[i] - b.lo[i] < model.spacing - 1e-9)
                    out.warnings << QStringLiteral("盒体 %1 厚度小于 spacing").arg(bi);
            }
            if (outside)
                out.warnings << QStringLiteral("盒体 %1 超出计算域").arg(bi);
        }
    } else {
        return fail(QStringLiteral("不支持的几何类型"));
    }
    out.valid = true;
    *proposal = out;
    if (error) error->clear();
    return true;
}
