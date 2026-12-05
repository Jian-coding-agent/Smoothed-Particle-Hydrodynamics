#include "workspace.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonParseError>
#include <QRegularExpression>
#include <QSaveFile>
#include <QSet>

#include <algorithm>

namespace {

bool readVec3(const QJsonValue &v, Vec3 *out)
{
    if (!v.isArray())
        return false;
    const QJsonArray a = v.toArray();
    if (a.size() != 3)
        return false;
    for (const auto &x : a)
        if (!x.isDouble())
            return false;
    *out = Vec3(a[0].toDouble(), a[1].toDouble(), a[2].toDouble());
    return true;
}

QJsonArray vec3Json(const Vec3 &v)
{
    return QJsonArray{v.x, v.y, v.z};
}

bool isZero(const Vec3 &v)
{
    return std::abs(v.x) < 1e-15 && std::abs(v.y) < 1e-15 && std::abs(v.z) < 1e-15;
}

QJsonObject geomJson(const Part &p)
{
    QJsonObject g;
    if (p.geom == GeomType::Box || p.geom == GeomType::Boxes) {
        g.insert("type", p.geom == GeomType::Box ? QStringLiteral("box")
                                                  : QStringLiteral("boxes"));
        if (p.geom == GeomType::Box) {
            const Box b = p.boxes.isEmpty() ? Box{} : p.boxes.first();
            g.insert("min", vec3Json(b.lo));
            g.insert("max", vec3Json(b.hi));
        } else {
            QJsonArray boxes;
            for (const Box &b : p.boxes) {
                boxes.append(QJsonArray{b.lo.x, b.lo.y, b.lo.z,
                                        b.hi.x, b.hi.y, b.hi.z});
            }
            g.insert("boxes", boxes);
        }
    } else {
        g.insert("type", QStringLiteral("stl"));
        g.insert("file", p.stlFile);
        g.insert("scale", p.stlScale);
        if (p.hasRotate) {
            QJsonObject r;
            r.insert("axis", vec3Json(p.rotate.axis));
            r.insert("angle_deg", p.rotate.angleDeg);
            g.insert("rotate", r);
        }
        if (!isZero(p.translate))
            g.insert("translate", vec3Json(p.translate));
        if (p.seal != 0)
            g.insert("seal", p.seal);
    }
    return g;
}

bool parseGeom(const QJsonObject &g, Part *p, QString *error)
{
    const QString type = g.value("type").toString();
    if (type == "box") {
        p->geom = GeomType::Box;
        Box b;
        if (!readVec3(g.value("min"), &b.lo) || !readVec3(g.value("max"), &b.hi)) {
            if (error) *error = QStringLiteral("box 的 min/max 无效");
            return false;
        }
        p->boxes = {b};
    } else if (type == "boxes") {
        p->geom = GeomType::Boxes;
        const QJsonArray boxes = g.value("boxes").toArray();
        for (const auto &v : boxes) {
            Box b;
            if (v.isArray() && v.toArray().size() == 6) {
                const QJsonArray a = v.toArray();
                b.lo = Vec3(a[0].toDouble(), a[1].toDouble(), a[2].toDouble());
                b.hi = Vec3(a[3].toDouble(), a[4].toDouble(), a[5].toDouble());
            } else if (v.isObject()) {
                const QJsonObject o = v.toObject();
                if (!readVec3(o.value("min"), &b.lo) ||
                    !readVec3(o.value("max"), &b.hi)) {
                    if (error) *error = QStringLiteral("boxes 元素无效");
                    return false;
                }
            } else {
                if (error) *error = QStringLiteral("boxes 元素无效");
                return false;
            }
            p->boxes.append(b);
        }
    } else if (type == "stl") {
        p->geom = GeomType::Stl;
        p->stlFile = g.value("file").toString();
        p->stlScale = g.value("scale").toDouble(1.0);
        p->seal = g.value("seal").toInt(0);
        if (g.value("translate").isArray())
            readVec3(g.value("translate"), &p->translate);
        if (g.value("rotate").isObject()) {
            const QJsonObject r = g.value("rotate").toObject();
            p->hasRotate = true;
            if (r.value("axis").isArray())
                readVec3(r.value("axis"), &p->rotate.axis);
            p->rotate.angleDeg = r.value("angle_deg").toDouble(0.0);
        }
    } else {
        if (error) *error = QStringLiteral("未知 geom type: %1").arg(type);
        return false;
    }
    return true;
}

bool readJson(const QString &path, QJsonObject *obj, QString *error)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) {
        if (error) *error = QStringLiteral("无法读取 %1：%2").arg(path, f.errorString());
        return false;
    }
    QJsonParseError pe{};
    const QJsonDocument doc = QJsonDocument::fromJson(f.readAll(), &pe);
    f.close();
    if (doc.isNull() || !doc.isObject()) {
        if (error) *error = QStringLiteral("%1: JSON 解析失败：%2").arg(path, pe.errorString());
        return false;
    }
    *obj = doc.object();
    if (error) error->clear();
    return true;
}

bool writeJson(const QString &path, const QJsonObject &obj, QString *error)
{
    QDir().mkpath(QFileInfo(path).absolutePath());
    QSaveFile f(path);
    if (!f.open(QIODevice::WriteOnly)) {
        if (error) *error = QStringLiteral("无法写 %1：%2").arg(path, f.errorString());
        return false;
    }
    const QByteArray data = QJsonDocument(obj).toJson(QJsonDocument::Indented);
    if (f.write(data) != data.size() || !f.commit()) {
        if (error) *error = QStringLiteral("写入 %1 失败：%2").arg(path, f.errorString());
        return false;
    }
    return true;
}

QString cleanNameError(const QString &name)
{
    if (name.trimmed().isEmpty())
        return QStringLiteral("名称不能为空");
    if (name == "." || name == "..")
        return QStringLiteral("名称不能是 . 或 ..");
    static const QString invalid = QStringLiteral("<>:\"/\\|?*");
    for (QChar c : name) {
        if (c.unicode() < 32 || invalid.contains(c))
            return QStringLiteral("名称包含 Windows 不允许的字符");
    }
    if (name.endsWith(' ') || name.endsWith('.'))
        return QStringLiteral("名称不能以空格或点结尾");
    return {};
}

QJsonObject conditionJson(const PartCondition &c)
{
    QJsonObject o = c.extra;
    o.insert("role", roleKey(c.role));
    if (c.layers > 0)
        o.insert("layers", c.layers);
    else
        o.remove("layers");
    if (c.hasItype)
        o.insert("itype", c.itype);
    else
        o.remove("itype");
    if (std::abs(c.rho - 1000.0) > 1e-12)
        o.insert("rho", c.rho);
    else
        o.remove("rho");
    if (!isZero(c.velocity))
        o.insert("velocity", vec3Json(c.velocity));
    else
        o.remove("velocity");
    return o;
}

bool conditionFromJson(const QJsonObject &o, PartCondition *c)
{
    const QString r = o.value("role").toString(QStringLiteral("rigid"));
    if (r == "fluid") c->role = Role::Fluid;
    else if (r == "elastic") c->role = Role::Elastic;
    else if (r == "rigid") c->role = Role::Rigid;
    else return false;
    c->layers = std::max(0, o.value("layers").toInt(0));
    if (o.contains("itype")) {
        c->hasItype = true;
        c->itype = o.value("itype").toDouble(roleItype(c->role));
    }
    c->rho = o.value("rho").toDouble(1000.0);
    if (o.value("velocity").isArray())
        readVec3(o.value("velocity"), &c->velocity);
    c->extra = o;
    for (const char *key : {"role", "layers", "itype", "rho", "velocity"})
        c->extra.remove(QLatin1String(key));
    return true;
}

QJsonObject initialFluidJson(const Part &p)
{
    QJsonObject o = p.extra;
    o.insert("name", p.name);
    o.insert("geom", geomJson(p));
    if (std::abs(p.rho - 1000.0) > 1e-12)
        o.insert("rho", p.rho);
    else
        o.remove("rho");
    if (!isZero(p.velocity))
        o.insert("velocity", vec3Json(p.velocity));
    else
        o.remove("velocity");
    if (p.hasItype)
        o.insert("itype", p.itype);
    else
        o.remove("itype");
    for (const char *key : {"role", "layers"})
        o.remove(QLatin1String(key));
    return o;
}

bool initialFluidFromJson(const QJsonObject &o, Part *p, QString *error)
{
    p->name = o.value("name").toString(QStringLiteral("fluid"));
    p->origin = PartOrigin::InitialCondition;
    p->role = Role::Fluid;
    p->layers = 0;
    if (!parseGeom(o.value("geom").toObject(), p, error))
        return false;
    p->rho = o.value("rho").toDouble(1000.0);
    if (o.value("velocity").isArray())
        readVec3(o.value("velocity"), &p->velocity);
    if (o.contains("itype")) {
        p->hasItype = true;
        p->itype = o.value("itype").toDouble(2.0);
    }
    p->extra = o;
    for (const char *key : {"name", "geom", "rho", "velocity", "itype", "role", "layers"})
        p->extra.remove(QLatin1String(key));
    return true;
}

QJsonObject geometryPartJson(const Part &p)
{
    QJsonObject o = p.extra;
    o.insert("name", p.name);
    o.insert("geom", geomJson(p));
    for (const char *key : {"role", "layers", "rho", "velocity", "itype"})
        o.remove(QLatin1String(key));
    return o;
}

bool geometryPartFromJson(const QJsonObject &o, Part *p, QString *error)
{
    p->name = o.value("name").toString();
    p->origin = PartOrigin::Geometry;
    p->geometryKey = p->name;
    p->role = Role::Rigid;
    if (p->name.trimmed().isEmpty()) {
        if (error) *error = QStringLiteral("geometry 部件缺少 name");
        return false;
    }
    if (!parseGeom(o.value("geom").toObject(), p, error))
        return false;
    p->extra = o;
    for (const char *key : {"name", "geom"})
        p->extra.remove(QLatin1String(key));
    return true;
}

bool validSimulationName(const QString &name, QString *message = nullptr)
{
    const QString e = cleanNameError(name);
    if (!e.isEmpty()) {
        if (message) *message = e;
        return false;
    }
    return true;
}

} // namespace

QJsonObject ServerInfo::toJson() const
{
    QJsonObject o = extra;
    o.insert("name", name);
    o.insert("mode", mode);
    o.insert("host", host);
    o.insert("port", port);
    o.insert("user", user);
    if (!sshKey.isEmpty())
        o.insert("ssh_key", sshKey);
    else
        o.remove("ssh_key");
    o.insert("workdir", workdir);
    o.insert("local_solver", localSolver);
    o.insert("solver", solver);
    o.insert("solver_args", solverArgs);
    o.insert("launcher", launcher);
    o.insert("partition", partition);
    o.insert("account", account);
    o.insert("submit_args", submitArgs);
    o.insert("env", env);
    o.insert("notes", notes);
    return o;
}

ServerInfo ServerInfo::fromJson(const QJsonObject &o)
{
    ServerInfo s;
    s.name = o.value("name").toString(QStringLiteral("local"));
    s.mode = o.value("mode").toString(QStringLiteral("local"));
    s.host = o.value("host").toString();
    s.port = o.value("port").toInt(22);
    s.user = o.value("user").toString();
    s.sshKey = o.value("ssh_key").toString();
    s.workdir = o.value("workdir").toString();
    s.localSolver = o.value("local_solver").toString();
    s.solver = o.value("solver").toString();
    s.solverArgs = o.value("solver_args").toString();
    s.launcher = o.value("launcher").toString(QStringLiteral("direct"));
    s.partition = o.value("partition").toString();
    s.account = o.value("account").toString();
    s.submitArgs = o.value("submit_args").toString();
    s.env = o.value("env").toObject();
    s.notes = o.value("notes").toString();
    s.extra = o;
    for (const char *key : {"format", "version", "name", "mode", "host", "port",
                            "user", "ssh_key", "workdir", "local_solver", "solver",
                            "solver_args", "launcher", "partition", "account",
                            "submit_args", "env", "notes"})
        s.extra.remove(QLatin1String(key));
    return s;
}

QString ServerInfo::summary() const
{
    if (mode == QStringLiteral("ssh")) {
        const QString target = user.isEmpty() ? host : user + QStringLiteral("@") + host;
        return QStringLiteral("%1:%2 · %3").arg(target).arg(port).arg(launcher);
    }
    if (solver.isEmpty())
        return QStringLiteral("本地 · solver 未设置");
    return QStringLiteral("本地 · %1").arg(QFileInfo(solver).fileName());
}

QString ServerInfo::tooltip() const
{
    QStringList lines;
    lines << summary();
    if (!workdir.isEmpty())
        lines << QStringLiteral("workdir: %1").arg(workdir);
    if (!solver.isEmpty()) {
        QString cmd = solver;
        if (!solverArgs.isEmpty())
            cmd += QLatin1Char(' ') + solverArgs;
        lines << QStringLiteral("solver: %1").arg(cmd);
    }
    if (launcher != QStringLiteral("direct")) {
        QString q = QStringLiteral("launcher: %1").arg(launcher);
        if (!partition.isEmpty())
            q += QStringLiteral(" · partition %1").arg(partition);
        if (!account.isEmpty())
            q += QStringLiteral(" · account %1").arg(account);
        lines << q;
    }
    if (!env.isEmpty())
        lines << QStringLiteral("env: %1 项").arg(env.size());
    if (!notes.isEmpty())
        lines << notes;
    return lines.join(QLatin1Char('\n'));
}

bool ServerInfo::validate(QString *error) const
{
    auto set = [error](const QString &msg) {
        if (error) *error = msg;
        return false;
    };
    if (name.trimmed().isEmpty())
        return set(QStringLiteral("server 名称不能为空"));
    if (mode != QStringLiteral("local") && mode != QStringLiteral("ssh"))
        return set(QStringLiteral("server mode 必须是 local 或 ssh"));
    if (mode == QStringLiteral("ssh")) {
        if (host.trimmed().isEmpty())
            return set(QStringLiteral("SSH server 缺少 host"));
        if (user.trimmed().isEmpty())
            return set(QStringLiteral("SSH server 缺少 user"));
        if (host.contains(QRegularExpression(QStringLiteral("\\s"))))
            return set(QStringLiteral("SSH host 不能包含空白"));
        if (port < 1 || port > 65535)
            return set(QStringLiteral("SSH port 必须在 1..65535"));
    }
    if (launcher != QStringLiteral("direct") && launcher != QStringLiteral("slurm") &&
        launcher != QStringLiteral("pbs") && launcher != QStringLiteral("custom"))
        return set(QStringLiteral("未知 launcher: %1").arg(launcher));
    for (auto it = env.begin(); it != env.end(); ++it) {
        if (it.key().trimmed().isEmpty())
            return set(QStringLiteral("环境变量名不能为空"));
    }
    return true;
}

QString Workspace::geometryDir() const
{
    return QDir(root).filePath(QStringLiteral("geometry"));
}

QString Workspace::simulationDir(int index) const
{
    if (index < 0 || index >= simulations.size())
        return {};
    return QDir(root).filePath(QStringLiteral("simulations/%1").arg(simulations[index].name));
}

QString Workspace::simulationFilePath(int index) const
{
    const QString d = simulationDir(index);
    return d.isEmpty() ? QString() : QDir(d).filePath(QStringLiteral("simulation.json"));
}

QString Workspace::serverFilePath(int index) const
{
    const QString d = simulationDir(index);
    return d.isEmpty() ? QString() : QDir(d).filePath(QStringLiteral("server.json"));
}

QString Workspace::simulationDeckPath(int index) const
{
    const QString d = simulationDir(index);
    return d.isEmpty() ? QString() : QDir(d).filePath(QStringLiteral("input.sphbin"));
}

int Workspace::simulationIndex(const QString &simName) const
{
    for (int i = 0; i < simulations.size(); ++i)
        if (simulations[i].name == simName)
            return i;
    return -1;
}

int Workspace::currentIndexOrDefault() const
{
    const int i = simulationIndex(defaultSimulation);
    return i >= 0 ? i : (simulations.isEmpty() ? -1 : 0);
}

QString Workspace::uniqueSimulationName(const QString &base) const
{
    const QString safe = base.trimmed().isEmpty() ? QStringLiteral("simulation") : base.trimmed();
    QSet<QString> names;
    for (const Simulation &s : simulations)
        names.insert(s.name);
    if (!names.contains(safe))
        return safe;
    for (int i = 2; i < 10000; ++i) {
        const QString n = QStringLiteral("%1_%2").arg(safe).arg(i);
        if (!names.contains(n))
            return n;
    }
    return safe;
}

void Workspace::ensureConditions()
{
    for (Simulation &sim : simulations) {
        QHash<QString, PartCondition> next;
        for (const Part &p : geometry.parts) {
            if (sim.conditions.contains(p.geometryKey))
                next.insert(p.geometryKey, sim.conditions.value(p.geometryKey));
            else
                next.insert(p.geometryKey, PartCondition{});
        }
        sim.conditions = next;
    }
    if (simulations.isEmpty())
        defaultSimulation.clear();
    else if (simulationIndex(defaultSimulation) < 0)
        defaultSimulation = simulations.first().name;
}

QVector<QString> Workspace::validation() const
{
    QVector<QString> out;
    if (name.trimmed().isEmpty())
        out << QStringLiteral("workspace 名称为空");
    if (geometry.parts.isEmpty())
        out << QStringLiteral("geometry 中还没有任何三维部件");
    QSet<QString> names;
    for (const Part &p : geometry.parts) {
        if (p.name.trimmed().isEmpty())
            out << QStringLiteral("geometry 部件名不能为空");
        if (names.contains(p.name))
            out << QStringLiteral("geometry 部件名重复：%1").arg(p.name);
        names.insert(p.name);
    }
    if (simulations.isEmpty())
        out << QStringLiteral("workspace 至少需要一个 simulation");
    QSet<QString> simNames;
    for (const Simulation &s : simulations) {
        QString msg;
        if (!validSimulationName(s.name, &msg))
            out << QStringLiteral("simulation 名无效：%1").arg(msg);
        if (simNames.contains(s.name))
            out << QStringLiteral("simulation 名重复：%1").arg(s.name);
        simNames.insert(s.name);
        QString serverError;
        if (!s.server.validate(&serverError))
            out << QStringLiteral("simulation %1 的 server：%2").arg(s.name, serverError);
        QSet<QString> fluidNames;
        for (const Part &p : s.initialFluids) {
            if (p.name.trimmed().isEmpty())
                out << QStringLiteral("simulation %1 的初始流体名不能为空").arg(s.name);
            if (names.contains(p.name))
                out << QStringLiteral("初始流体名与 geometry 部件重名：%1").arg(p.name);
            if (fluidNames.contains(p.name))
                out << QStringLiteral("初始流体名重复：%1").arg(p.name);
            fluidNames.insert(p.name);
        }
    }
    if (!defaultSimulation.isEmpty() && simulationIndex(defaultSimulation) < 0)
        out << QStringLiteral("default_simulation 指向不存在的 simulation");
    return out;
}

Workspace Workspace::create(const QString &rootPath, const QString &wsName, QString *error)
{
    Workspace w;
    w.root = QFileInfo(rootPath).absoluteFilePath();
    w.name = wsName.trimmed().isEmpty() ? QFileInfo(rootPath).fileName() : wsName.trimmed();
    if (w.name.isEmpty())
        w.name = QStringLiteral("workspace");
    if (QFileInfo::exists(QDir(w.root).filePath(QStringLiteral("workspace.json")))) {
        if (error) *error = QStringLiteral("该目录已经是一个 workspace");
        return {};
    }
    w.geometry.spacing = 0.01;
    w.geometry.domainMin = Vec3(-0.03, -0.03, -0.03);
    w.geometry.domainMax = Vec3(1.20, 1.00, 0.80);
    Simulation s;
    s.name = QStringLiteral("baseline");
    s.hsml = w.geometry.spacing;
    s.dt = 1e-5;
    s.server.solver = QStringLiteral("cuda/build/sph_cuda.exe");
    s.server.solverArgs = QStringLiteral("--fp32");
    Part water;
    water.name = QStringLiteral("water");
    water.origin = PartOrigin::InitialCondition;
    water.role = Role::Fluid;
    water.geom = GeomType::Box;
    water.boxes = {Box{Vec3(0.05, 0.05, 0.05), Vec3(0.45, 0.95, 0.55)}};
    s.initialFluids = {water};
    w.simulations = {s};
    w.defaultSimulation = s.name;
    w.modified = true;
    if (!w.save(error))
        return {};
    w.modified = false;
    return w;
}

Workspace Workspace::load(const QString &path, QString *error)
{
    auto fail = [error](const QString &msg) {
        if (error) *error = msg;
        return Workspace();
    };
    QFileInfo info(path);
    QString root;
    if (info.isDir()) {
        root = info.absoluteFilePath();
    } else if (info.fileName() == QStringLiteral("workspace.json")) {
        root = info.absolutePath();
    } else {
        return fail(QStringLiteral("请选择 workspace 目录或 workspace.json"));
    }
    const QString wf = QDir(root).filePath(QStringLiteral("workspace.json"));
    QJsonObject wo;
    if (!readJson(wf, &wo, error))
        return fail(error ? *error : QStringLiteral("无法读取 workspace.json"));

    Workspace w;
    w.root = root;
    w.name = wo.value("name").toString(QFileInfo(root).fileName());
    w.defaultSimulation = wo.value("default_simulation").toString();
    for (auto it = wo.begin(); it != wo.end(); ++it)
        if (it.key() != "name" && it.key() != "default_simulation" &&
            it.key() != "simulations")
            w.extra.insert(it.key(), it.value());

    QJsonObject go;
    if (!readJson(QDir(w.geometryDir()).filePath(QStringLiteral("geometry.json")), &go, error))
        return fail(error ? *error : QStringLiteral("无法读取 geometry/geometry.json"));
    w.geometry.spacing = go.value("spacing").toDouble(0.01);
    const QJsonObject dom = go.value("domain").toObject();
    readVec3(dom.value("min"), &w.geometry.domainMin);
    readVec3(dom.value("max"), &w.geometry.domainMax);
    for (auto it = go.begin(); it != go.end(); ++it)
        if (it.key() != "spacing" && it.key() != "domain" && it.key() != "parts")
            w.geometry.extra.insert(it.key(), it.value());
    const QJsonArray gp = go.value("parts").toArray();
    QSet<QString> geometryNames;
    for (const auto &v : gp) {
        if (!v.isObject())
            return fail(QStringLiteral("geometry.parts 必须是对象数组"));
        Part p;
        QString ge;
        if (!geometryPartFromJson(v.toObject(), &p, &ge))
            return fail(QStringLiteral("geometry 部件错误：%1").arg(ge));
        if (geometryNames.contains(p.name))
            return fail(QStringLiteral("geometry 部件名重复：%1").arg(p.name));
        geometryNames.insert(p.name);
        w.geometry.parts.append(p);
    }

    QStringList simNames;
    const QJsonArray listed = wo.value("simulations").toArray();
    for (const auto &v : listed)
        if (v.isString())
            simNames << v.toString();
    if (simNames.isEmpty()) {
        const QDir sd(QDir(root).filePath(QStringLiteral("simulations")));
        for (const QString &d : sd.entryList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name))
            if (QFileInfo::exists(sd.filePath(d + QStringLiteral("/simulation.json"))))
                simNames << d;
    }
    if (simNames.isEmpty())
        return fail(QStringLiteral("workspace 的 simulations/ 下没有 simulation"));

    QSet<QString> seenSimNames;
    for (const QString &simName : simNames) {
        QString se;
        if (!validSimulationName(simName, &se))
            return fail(QStringLiteral("simulation 名无效：%1").arg(se));
        if (seenSimNames.contains(simName))
            return fail(QStringLiteral("simulation 名重复：%1").arg(simName));
        seenSimNames.insert(simName);
        const QString simDir = QDir(root).filePath(
            QStringLiteral("simulations/%1").arg(simName));
        const QString sf = QDir(simDir).filePath(QStringLiteral("simulation.json"));
        QJsonObject so;
        if (!readJson(sf, &so, &se))
            return fail(se);
        Simulation s;
        s.name = simName;
        s.hsml = so.value("deck").toObject().value("hsml").toDouble(w.geometry.spacing);
        s.dt = so.value("deck").toObject().value("dt").toDouble(1e-5);
        s.extra = so;
        s.extra.remove(QStringLiteral("deck"));
        s.extra.remove(QStringLiteral("boundary_conditions"));
        s.extra.remove(QStringLiteral("initial_conditions"));
        s.extra.remove(QStringLiteral("domain_boundaries"));
        s.boundaries = DomainBoundaries::fromJson(
            so.value(QStringLiteral("domain_boundaries")).toObject());
        const QJsonObject bc = so.value("boundary_conditions").toObject();
        for (auto it = bc.begin(); it != bc.end(); ++it) {
            const int gi = [&] {
                for (int i = 0; i < w.geometry.parts.size(); ++i)
                    if (w.geometry.parts[i].name == it.key())
                        return i;
                return -1;
            }();
            if (gi < 0)
                return fail(QStringLiteral("simulation %1 的 boundary_conditions 引用了未知部件 %2")
                                .arg(simName, it.key()));
            PartCondition c;
            if (!conditionFromJson(it.value().toObject(), &c))
                return fail(QStringLiteral("simulation %1 的部件 %2 角色无效")
                                .arg(simName, it.key()));
            s.conditions.insert(w.geometry.parts[gi].geometryKey, c);
        }
        QJsonArray fluids;
        const QJsonValue ic = so.value("initial_conditions");
        if (ic.isObject())
            fluids = ic.toObject().value("fluid_regions").toArray();
        else if (ic.isArray())
            fluids = ic.toArray();
        QSet<QString> fluidNames;
        for (const auto &v : fluids) {
            if (!v.isObject())
                return fail(QStringLiteral("simulation %1 的 fluid_regions 元素无效").arg(simName));
            Part p;
            QString fe;
            if (!initialFluidFromJson(v.toObject(), &p, &fe))
                return fail(QStringLiteral("simulation %1 初始流体错误：%2").arg(simName, fe));
            if (p.name.trimmed().isEmpty())
                return fail(QStringLiteral("simulation %1 的初始流体 name 为空").arg(simName));
            if (geometryNames.contains(p.name) || fluidNames.contains(p.name))
                return fail(QStringLiteral("simulation %1 的部件名重复：%2")
                                .arg(simName, p.name));
            fluidNames.insert(p.name);
            s.initialFluids.append(p);
        }
        const QString svf = QDir(simDir).filePath(QStringLiteral("server.json"));
        if (QFileInfo::exists(svf)) {
            QJsonObject svo;
            QString sve;
            if (!readJson(svf, &svo, &sve))
                return fail(sve);
            s.server = ServerInfo::fromJson(svo);
        }
        w.simulations.append(s);
    }
    w.ensureConditions();
    if (w.simulationIndex(w.defaultSimulation) < 0)
        w.defaultSimulation = w.simulations.first().name;
    w.modified = false;
    if (error) error->clear();
    return w;
}

bool Workspace::save(QString *error)
{
    if (simulations.isEmpty()) {
        if (error) *error = QStringLiteral("workspace 至少需要一个 simulation");
        return false;
    }
    ensureConditions();
    if (simulationIndex(defaultSimulation) < 0)
        defaultSimulation = simulations.first().name;

    QDir().mkpath(geometryDir());
    QDir().mkpath(QDir(root).filePath(QStringLiteral("simulations")));
    QJsonObject wo = extra;
    wo.insert("format", QStringLiteral("sph-workspace"));
    wo.insert("version", 1);
    wo.insert("name", name);
    wo.insert("default_simulation", defaultSimulation);
    QJsonArray simNames;
    for (const Simulation &s : simulations)
        simNames.append(s.name);
    wo.insert("simulations", simNames);
    if (!writeJson(QDir(root).filePath(QStringLiteral("workspace.json")), wo, error))
        return false;

    QJsonObject go = geometry.extra;
    go.insert("format", QStringLiteral("sph-geometry"));
    go.insert("version", 1);
    go.insert("spacing", geometry.spacing);
    QJsonObject dom;
    dom.insert("min", vec3Json(geometry.domainMin));
    dom.insert("max", vec3Json(geometry.domainMax));
    go.insert("domain", dom);
    QJsonArray parts;
    for (const Part &p : geometry.parts)
        parts.append(geometryPartJson(p));
    go.insert("parts", parts);
    if (!writeJson(QDir(geometryDir()).filePath(QStringLiteral("geometry.json")), go, error))
        return false;

    for (int i = 0; i < simulations.size(); ++i) {
        const Simulation &s = simulations[i];
        QJsonObject so = s.extra;
        so.insert("format", QStringLiteral("sph-simulation"));
        so.insert("version", 1);
        so.insert("name", s.name);
        QJsonObject deck;
        deck.insert("hsml", s.hsml);
        deck.insert("dt", s.dt);
        so.insert("deck", deck);
        QJsonObject bc;
        for (const Part &p : geometry.parts)
            bc.insert(p.name, conditionJson(s.conditions.value(p.geometryKey, PartCondition{})));
        so.insert("boundary_conditions", bc);
        QJsonArray fluids;
        for (const Part &p : s.initialFluids)
            fluids.append(initialFluidJson(p));
        QJsonObject ic;
        ic.insert("fluid_regions", fluids);
        so.insert("initial_conditions", ic);
        if (s.boundaries.hasOpen())
            so.insert(QStringLiteral("domain_boundaries"), s.boundaries.toJson());
        else
            so.remove(QStringLiteral("domain_boundaries"));
        if (!writeJson(simulationFilePath(i), so, error))
            return false;
        QJsonObject server = s.server.toJson();
        server.insert("format", QStringLiteral("sph-server"));
        server.insert("version", 1);
        if (!writeJson(serverFilePath(i), server, error))
            return false;
    }
    modified = false;
    if (error) error->clear();
    return true;
}

CaseModel Workspace::resolve(int index, QString *error) const
{
    if (index < 0 || index >= simulations.size()) {
        if (error) *error = QStringLiteral("simulation index 越界");
        return {};
    }
    const Simulation &s = simulations[index];
    CaseModel m;
    m.spacing = geometry.spacing;
    m.domainMin = geometry.domainMin;
    m.domainMax = geometry.domainMax;
    m.boundaries = s.boundaries;
    m.baseDir = geometryDir();
    m.path.clear();
    m.extra = QJsonObject();
    m.modified = false;
    for (const Part &g : geometry.parts) {
        Part p = g;
        p.origin = PartOrigin::Geometry;
        p.geometryKey = g.geometryKey;
        p.visible = true;
        const PartCondition c = s.conditions.value(g.geometryKey, PartCondition{});
        p.role = c.role;
        p.layers = c.layers;
        p.hasItype = c.hasItype;
        p.itype = c.hasItype ? c.itype : roleItype(c.role);
        p.rho = c.rho;
        p.velocity = c.velocity;
        p.extra = QJsonObject();
        m.parts.append(p);
    }
    for (const Part &f : s.initialFluids) {
        Part p = f;
        p.origin = PartOrigin::InitialCondition;
        p.geometryKey.clear();
        p.role = Role::Fluid;
        p.layers = 0;
        if (!p.hasItype)
            p.itype = 2.0;
        if (p.geom == GeomType::Stl && !p.stlFile.isEmpty()) {
            QFileInfo fi(p.stlFile);
            if (!fi.isAbsolute())
                p.stlFile = QDir(simulationDir(index)).absoluteFilePath(p.stlFile);
        }
        p.visible = true;
        p.extra = QJsonObject();
        m.parts.append(p);
    }
    if (error) error->clear();
    return m;
}

bool Workspace::syncFromCase(const CaseModel &model, int index, QString *error)
{
    if (index < 0 || index >= simulations.size()) {
        if (error) *error = QStringLiteral("simulation index 越界");
        return false;
    }
    Simulation &sim = simulations[index];
    sim.boundaries = model.boundaries;
    QHash<QString, Part> oldByKey;
    QHash<QString, Part> oldByName;
    for (const Part &p : geometry.parts) {
        oldByKey.insert(p.geometryKey, p);
        oldByName.insert(p.name, p);
    }
    QSet<QString> usedKeys;
    for (const Part &p : geometry.parts)
        usedKeys.insert(p.geometryKey);

    auto newKeyFor = [&](const QString &name) {
        QString base = name.trimmed().isEmpty() ? QStringLiteral("part") : name.trimmed();
        if (!usedKeys.contains(base)) {
            usedKeys.insert(base);
            return base;
        }
        for (int i = 2; i < 10000; ++i) {
            const QString k = QStringLiteral("%1_%2").arg(base).arg(i);
            if (!usedKeys.contains(k)) {
                usedKeys.insert(k);
                return k;
            }
        }
        const QString k = base + QStringLiteral("_x");
        usedKeys.insert(k);
        return k;
    };

    QVector<Part> newGeometry;
    QVector<Part> newFluids;
    QHash<QString, PartCondition> newConditions;
    QSet<QString> geometryNames;
    QSet<QString> geometryKeys;

    for (const Part &rp : model.parts) {
        if (rp.origin == PartOrigin::InitialCondition) {
            Part f = rp;
            f.origin = PartOrigin::InitialCondition;
            f.role = Role::Fluid;
            f.layers = 0;
            f.geometryKey.clear();
            if (f.geom == GeomType::Stl && !f.stlFile.isEmpty()) {
                const QFileInfo fi(f.stlFile);
                if (fi.isAbsolute()) {
                    const QString rel = QDir(simulationDir(index)).relativeFilePath(f.stlFile);
                    if (!rel.startsWith(".."))
                        f.stlFile = QDir::fromNativeSeparators(rel);
                }
            }
            newFluids.append(f);
            continue;
        }
        QString key = rp.geometryKey;
        if (key.isEmpty() || !oldByKey.contains(key)) {
            if (oldByName.contains(rp.name))
                key = oldByName.value(rp.name).geometryKey;
            else
                key = newKeyFor(rp.name);
        }
        QString name = rp.name.trimmed().isEmpty() ? key : rp.name;
        if (geometryNames.contains(name)) {
            if (error) *error = QStringLiteral("geometry 部件名重复：%1").arg(name);
            return false;
        }
        if (geometryKeys.contains(key)) {
            if (error) *error = QStringLiteral("geometry 内部 key 重复：%1").arg(key);
            return false;
        }
        Part g;
        if (oldByKey.contains(key)) {
            g = oldByKey.value(key);
        } else {
            g.extra = QJsonObject();
        }
        g.name = name;
        g.geometryKey = key;
        g.origin = PartOrigin::Geometry;
        g.geom = rp.geom;
        g.boxes = rp.boxes;
        g.stlFile = rp.stlFile;
        g.stlScale = rp.stlScale;
        g.hasRotate = rp.hasRotate;
        g.rotate = rp.rotate;
        g.translate = rp.translate;
        g.seal = rp.seal;
        if (g.geom == GeomType::Stl && !g.stlFile.isEmpty()) {
            const QFileInfo fi(g.stlFile);
            if (fi.isAbsolute()) {
                const QString rel = QDir(geometryDir()).relativeFilePath(g.stlFile);
                if (!rel.startsWith(".."))
                    g.stlFile = QDir::fromNativeSeparators(rel);
            }
        }
        newGeometry.append(g);
        geometryNames.insert(name);
        geometryKeys.insert(key);

        PartCondition c;
        if (sim.conditions.contains(key))
            c = sim.conditions.value(key);
        c.role = rp.role;
        c.layers = rp.layers;
        c.hasItype = rp.hasItype;
        c.itype = rp.hasItype ? rp.itype : roleItype(rp.role);
        c.rho = rp.rho;
        c.velocity = rp.velocity;
        newConditions.insert(key, c);
    }

    // IC names must not collide with shared geometry.
    QSet<QString> fluidNames;
    for (const Part &f : newFluids) {
        if (f.name.trimmed().isEmpty()) {
            if (error) *error = QStringLiteral("初始流体名称不能为空");
            return false;
        }
        if (geometryNames.contains(f.name) || fluidNames.contains(f.name)) {
            if (error) *error = QStringLiteral("部件名重复：%1").arg(f.name);
            return false;
        }
        fluidNames.insert(f.name);
    }

    geometry.spacing = model.spacing;
    geometry.domainMin = model.domainMin;
    geometry.domainMax = model.domainMax;
    geometry.parts = newGeometry;
    sim.conditions = newConditions;
    sim.initialFluids = newFluids;

    QSet<QString> validKeys;
    for (const Part &p : newGeometry)
        validKeys.insert(p.geometryKey);
    for (Simulation &s : simulations) {
        for (auto it = s.conditions.begin(); it != s.conditions.end();) {
            if (!validKeys.contains(it.key()))
                it = s.conditions.erase(it);
            else
                ++it;
        }
        for (const Part &p : newGeometry)
            if (!s.conditions.contains(p.geometryKey))
                s.conditions.insert(p.geometryKey, PartCondition{});
    }
    sim.conditions = newConditions;
    modified = true;
    if (error) error->clear();
    return true;
}

bool Workspace::addSimulation(const QString &simName, QString *error)
{
    QString msg;
    if (!validSimulationName(simName, &msg)) {
        if (error) *error = msg;
        return false;
    }
    if (simulationIndex(simName) >= 0) {
        if (error) *error = QStringLiteral("simulation 已存在：%1").arg(simName);
        return false;
    }
    Simulation s;
    s.name = simName;
    s.hsml = geometry.spacing;
    s.dt = 1e-5;
    s.server.solver = QStringLiteral("cuda/build/sph_cuda.exe");
    s.server.solverArgs = QStringLiteral("--fp32");
    for (const Part &p : geometry.parts)
        s.conditions.insert(p.geometryKey, PartCondition{});
    simulations.append(s);
    modified = true;
    if (error) error->clear();
    return true;
}

bool Workspace::cloneSimulation(int index, const QString &simName, QString *error)
{
    if (index < 0 || index >= simulations.size()) {
        if (error) *error = QStringLiteral("simulation index 越界");
        return false;
    }
    QString msg;
    if (!validSimulationName(simName, &msg)) {
        if (error) *error = msg;
        return false;
    }
    if (simulationIndex(simName) >= 0) {
        if (error) *error = QStringLiteral("simulation 已存在：%1").arg(simName);
        return false;
    }
    Simulation s = simulations[index];
    s.name = simName;
    for (Part &p : s.initialFluids) {
        if (p.geom == GeomType::Stl && !p.stlFile.isEmpty()) {
            const QFileInfo fi(p.stlFile);
            if (!fi.isAbsolute())
                p.stlFile = QDir(simulationDir(index)).absoluteFilePath(p.stlFile);
        }
    }
    simulations.append(s);
    modified = true;
    if (error) error->clear();
    return true;
}

bool Workspace::removeSimulation(int index, QString *error)
{
    if (index < 0 || index >= simulations.size()) {
        if (error) *error = QStringLiteral("simulation index 越界");
        return false;
    }
    if (simulations.size() <= 1) {
        if (error) *error = QStringLiteral("至少需要保留一个 simulation");
        return false;
    }
    const QString dir = simulationDir(index);
    const QString removed = simulations[index].name;
    simulations.removeAt(index);
    if (!dir.isEmpty())
        QDir(dir).removeRecursively();
    if (defaultSimulation == removed)
        defaultSimulation = simulations.first().name;
    modified = true;
    if (error) error->clear();
    return true;
}

