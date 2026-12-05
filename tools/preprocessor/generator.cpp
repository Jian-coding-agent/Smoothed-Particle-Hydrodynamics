#include "generator.h"

#include "stl.h"

#include <QCryptographicHash>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QQueue>

#include <algorithm>
#include <array>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

namespace {

struct IndexBox {
    int i0 = 0, i1 = -1, j0 = 0, j1 = -1, k0 = 0, k1 = -1;
    bool valid() const { return i0 <= i1 && j0 <= j1 && k0 <= k1; }
    qint64 cells() const {
        return valid() ? static_cast<qint64>(i1 - i0 + 1) * (j1 - j0 + 1) *
                             (k1 - k0 + 1)
                       : 0;
    }
};

class Grid {
public:
    Vec3 x0;
    double dx = 0.01;
    int nx = 1, ny = 1, nz = 1;

    qint64 size() const { return static_cast<qint64>(nx) * ny * nz; }
    qint64 index(int i, int j, int k) const {
        return i + static_cast<qint64>(nx) * (j + static_cast<qint64>(ny) * k);
    }
    Vec3 point(int i, int j, int k) const {
        return Vec3(x0.x + i * dx, x0.y + j * dx, x0.z + k * dx);
    }
    std::optional<IndexBox> clipSpan(const Vec3 &lo, const Vec3 &hi) const {
        IndexBox b;
        const int n[3] = {nx, ny, nz};
        for (int a = 0; a < 3; ++a) {
            const double u = (lo[a] - x0[a]) / dx;
            const double v = (hi[a] - x0[a]) / dx;
            int i0 = std::max(static_cast<int>(std::floor(u)) - 1, 0);
            int i1 = std::min(static_cast<int>(std::ceil(v)) + 1, n[a] - 1);
            if (i0 > i1)
                return std::nullopt;
            if (a == 0) { b.i0 = i0; b.i1 = i1; }
            if (a == 1) { b.j0 = i0; b.j1 = i1; }
            if (a == 2) { b.k0 = i0; b.k1 = i1; }
        }
        return b;
    }
    std::optional<IndexBox> indexRange(const Box &box) const {
        IndexBox b;
        const int n[3] = {nx, ny, nz};
        for (int a = 0; a < 3; ++a) {
            const double u = (box.lo[a] - x0[a]) / dx;
            const double v = (box.hi[a] - x0[a]) / dx;
            int i0 = static_cast<int>(std::nearbyint(u));
            int i1 = static_cast<int>(std::nearbyint(v));
            i0 = std::max(i0, 0);
            i1 = std::min(i1, n[a] - 1);
            if (i0 > i1)
                return std::nullopt;
            if (a == 0) { b.i0 = i0; b.i1 = i1; }
            if (a == 1) { b.j0 = i0; b.j1 = i1; }
            if (a == 2) { b.k0 = i0; b.k1 = i1; }
        }
        return b;
    }
};

double pointTriangleDist2(const Vec3 &P, const Vec3 &A, const Vec3 &B, const Vec3 &C)
{
    const Vec3 AB = B - A;
    const Vec3 AC = C - A;
    const Vec3 AP = P - A;
    const double d1 = dot(AP, AB);
    const double d2 = dot(AP, AC);
    const Vec3 BP = P - B;
    const double d3 = dot(BP, AB);
    const double d4 = dot(BP, AC);
    const Vec3 CP = P - C;
    const double d5 = dot(CP, AB);
    const double d6 = dot(CP, AC);
    const double va = d3 * d6 - d5 * d4;
    const double vb = d5 * d2 - d1 * d6;
    const double vc = d1 * d4 - d3 * d2;
    double den = va + vb + vc;
    if (std::abs(den) < 1e-300)
        den = 1e-300;
    Vec3 closest = A + AB * (vb / den) + AC * (vc / den);
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        const double delta = d1 - d3;
        const double t = d1 / (std::abs(delta) < 1e-300 ? 1e-300 : delta);
        closest = A + AB * t;
    }
    if (vb <= 0 && d2 >= 0 && d6 <= 0) {
        const double delta = d2 - d6;
        const double t = d2 / (std::abs(delta) < 1e-300 ? 1e-300 : delta);
        closest = A + AC * t;
    }
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        const double denom = (d4 - d3) + (d5 - d6);
        const double u = (d4 - d3) / (std::abs(denom) < 1e-300 ? 1e-300 : denom);
        closest = B + (C - B) * u;
    }
    if (d1 <= 0 && d2 <= 0)
        closest = A;
    if (d3 >= 0 && d4 <= d3)
        closest = B;
    if (d6 >= 0 && d5 <= d6)
        closest = C;
    const Vec3 d = P - closest;
    return dot(d, d);
}

std::optional<IndexBox> bboxOf(const std::vector<quint8> &mask, const Grid &grid)
{
    int i0 = grid.nx, i1 = -1, j0 = grid.ny, j1 = -1, k0 = grid.nz, k1 = -1;
    for (int k = 0; k < grid.nz; ++k)
        for (int j = 0; j < grid.ny; ++j)
            for (int i = 0; i < grid.nx; ++i) {
                if (!mask[grid.index(i, j, k)])
                    continue;
                i0 = std::min(i0, i); i1 = std::max(i1, i);
                j0 = std::min(j0, j); j1 = std::max(j1, j);
                k0 = std::min(k0, k); k1 = std::max(k1, k);
            }
    if (i1 < 0)
        return std::nullopt;
    return IndexBox{i0, i1, j0, j1, k0, k1};
}

std::vector<quint8> dilate6(const std::vector<quint8> &m, const Grid &g)
{
    std::vector<quint8> out = m;
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) {
                const qint64 t = g.index(i, j, k);
                if (i + 1 < g.nx) out[t] |= m[t + 1];
                if (i > 0) out[t] |= m[t - 1];
                if (j + 1 < g.ny) out[t] |= m[t + g.nx];
                if (j > 0) out[t] |= m[t - g.nx];
                if (k + 1 < g.nz) out[t] |= m[t + static_cast<qint64>(g.nx) * g.ny];
                if (k > 0) out[t] |= m[t - static_cast<qint64>(g.nx) * g.ny];
            }
    return out;
}

std::vector<quint8> floodOutside(const std::vector<quint8> &surf, const IndexBox &win,
                                 int seal, const Grid &g)
{
    std::vector<quint8> blocked = surf;
    for (int s = 0; s < seal; ++s)
        blocked = dilate6(blocked, g);

    const int nx = win.i1 - win.i0 + 1;
    const int ny = win.j1 - win.j0 + 1;
    const int nz = win.k1 - win.k0 + 1;
    const qint64 count = static_cast<qint64>(nx) * ny * nz;
    auto localIndex = [nx, ny](int i, int j, int k) {
        return i + static_cast<qint64>(nx) * (j + static_cast<qint64>(ny) * k);
    };
    std::vector<quint8> freeCell(static_cast<size_t>(count), 0);
    std::vector<quint8> reach(static_cast<size_t>(count), 0);
    QQueue<qint64> queue;
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const qint64 gi = g.index(win.i0 + i, win.j0 + j, win.k0 + k);
                const qint64 li = localIndex(i, j, k);
                const bool isFree = !blocked[gi];
                freeCell[li] = isFree ? 1 : 0;
                if (isFree && (i == 0 || i == nx - 1 || j == 0 || j == ny - 1 ||
                               k == 0 || k == nz - 1)) {
                    reach[li] = 1;
                    queue.enqueue(li);
                }
            }
    while (!queue.isEmpty()) {
        const qint64 li = queue.dequeue();
        const int i = static_cast<int>(li % nx);
        const int j = static_cast<int>((li / nx) % ny);
        const int k = static_cast<int>(li / (static_cast<qint64>(nx) * ny));
        auto tryNeighbor = [&](int di, int dj, int dk) {
            const int ii = i + di, jj = j + dj, kk = k + dk;
            if (ii < 0 || ii >= nx || jj < 0 || jj >= ny || kk < 0 || kk >= nz)
                return;
            const qint64 nli = localIndex(ii, jj, kk);
            if (!reach[nli] && freeCell[nli]) {
                reach[nli] = 1;
                queue.enqueue(nli);
            }
        };
        tryNeighbor(1, 0, 0); tryNeighbor(-1, 0, 0);
        tryNeighbor(0, 1, 0); tryNeighbor(0, -1, 0);
        tryNeighbor(0, 0, 1); tryNeighbor(0, 0, -1);
    }
    std::vector<quint8> inside(static_cast<size_t>(count), 1);
    for (qint64 i = 0; i < count; ++i)
        inside[static_cast<size_t>(i)] = reach[static_cast<size_t>(i)] ? 0 : 1;
    return inside;
}

struct SurfaceMasks {
    std::vector<quint8> surf;
    std::vector<quint8> surfIn;
};

SurfaceMasks rasteriseSurface(const Grid &g, const QVector<Triangle> &tris,
                              const GenerationCallbacks &cb)
{
    const qint64 n = g.size();
    std::vector<float> best(static_cast<size_t>(n),
                            std::numeric_limits<float>::infinity());
    std::vector<quint8> side(static_cast<size_t>(n), 0);
    const double thresh = std::pow(0.5 * g.dx * (1.0 + 1e-9), 2);
    int counter = 0;
    for (const Triangle &t : tris) {
        if ((++counter & 1023) == 0 && cb.cancelled && cb.cancelled())
            return {};
        const Vec3 nrm = cross(t.b - t.a, t.c - t.a);
        if (!(dot(nrm, nrm) > 0))
            continue;
        const Vec3 lo(std::min({t.a.x, t.b.x, t.c.x}) - 0.5 * g.dx,
                      std::min({t.a.y, t.b.y, t.c.y}) - 0.5 * g.dx,
                      std::min({t.a.z, t.b.z, t.c.z}) - 0.5 * g.dx);
        const Vec3 hi(std::max({t.a.x, t.b.x, t.c.x}) + 0.5 * g.dx,
                      std::max({t.a.y, t.b.y, t.c.y}) + 0.5 * g.dx,
                      std::max({t.a.z, t.b.z, t.c.z}) + 0.5 * g.dx);
        const auto box = g.clipSpan(lo, hi);
        if (!box)
            continue;
        const double nlen = std::sqrt(dot(nrm, nrm));
        for (int k = box->k0; k <= box->k1; ++k) {
            const double pz = g.x0.z + k * g.dx;
            for (int j = box->j0; j <= box->j1; ++j) {
                const double py = g.x0.y + j * g.dx;
                for (int i = box->i0; i <= box->i1; ++i) {
                    const Vec3 p(g.x0.x + i * g.dx, py, pz);
                    const double d2 = pointTriangleDist2(p, t.a, t.b, t.c);
                    const qint64 idx = g.index(i, j, k);
                    if (d2 <= thresh && d2 < static_cast<double>(best[idx])) {
                        best[idx] = static_cast<float>(d2);
                        const bool inside = nlen > 0
                            ? (dot(p - t.a, nrm) >= -1e-9 * g.dx * nlen)
                            : true;
                        side[idx] = inside ? 1 : 0;
                    }
                }
            }
        }
    }
    SurfaceMasks out;
    out.surf.assign(static_cast<size_t>(n), 0);
    out.surfIn.assign(static_cast<size_t>(n), 0);
    for (qint64 i = 0; i < n; ++i) {
        if (static_cast<double>(best[static_cast<size_t>(i)]) <= thresh) {
            out.surf[static_cast<size_t>(i)] = 1;
            out.surfIn[static_cast<size_t>(i)] = side[static_cast<size_t>(i)];
        }
    }
    return out;
}

QString humanBytes(qint64 n)
{
    return CaseModel::formatBytes(n);
}

struct BuiltPart {
    const Part *part = nullptr;
    std::vector<quint8> mask;
    qint64 raw = 0;
    int triangles = 0;
    double volumeRatio = 0.0;
    bool volumeWarning = false;
    bool dropped = false;
};

bool writeAll(QFile &file, const char *data, qint64 size, QString *error)
{
    if (size <= 0)
        return true;
    if (file.write(data, size) != size) {
        if (error) *error = QStringLiteral("写文件失败：%1").arg(file.errorString());
        return false;
    }
    return true;
}

class TextSink {
public:
    TextSink(QFile &file) : m_file(file) { m_buffer.reserve(8 * 1024 * 1024); }
    ~TextSink() = default;
    bool appendLine(const char *line, int len, QString *error) {
        m_buffer.append(line, len);
        if (m_buffer.size() >= 8 * 1024 * 1024)
            return flush(error);
        return true;
    }
    bool flush(QString *error) {
        if (m_buffer.isEmpty())
            return true;
        if (!writeAll(m_file, m_buffer.constData(), m_buffer.size(), error))
            return false;
        m_buffer.clear();
        return true;
    }
private:
    QFile &m_file;
    QByteArray m_buffer;
};

class BinarySink {
public:
    BinarySink(QFile &file) : m_file(file) { m_buffer.reserve(1 << 20); }
    bool append(const double *row, int n, QString *error) {
        m_buffer.insert(m_buffer.end(), row, row + n);
        if (m_buffer.size() >= (1u << 20))
            return flush(error);
        return true;
    }
    bool flush(QString *error) {
        if (m_buffer.empty())
            return true;
        const qint64 bytes = static_cast<qint64>(m_buffer.size() * sizeof(double));
        if (!writeAll(m_file, reinterpret_cast<const char *>(m_buffer.data()), bytes, error))
            return false;
        m_buffer.clear();
        return true;
    }
private:
    QFile &m_file;
    std::vector<double> m_buffer;
};

void putU32(QByteArray &h, int offset, quint32 v)
{
    qToLittleEndian<quint32>(v, reinterpret_cast<uchar *>(h.data() + offset));
}

void putDouble(QByteArray &h, int offset, double v)
{
    std::memcpy(h.data() + offset, &v, sizeof(double));
}

bool makeHeader(quint32 total, quint32 fluid, quint32 solid, double hsml, double dt,
                const Vec3 &bbMin, const Vec3 &bbMax, QByteArray *header)
{
    header->fill('\0', 128);
    std::memcpy(header->data(), "SPHBIN\0\0", 8);
    putU32(*header, 8, 1);
    putU32(*header, 12, 128);
    putU32(*header, 16, total);
    putU32(*header, 20, fluid);
    putU32(*header, 24, solid);
    putU32(*header, 28, 14);
    putU32(*header, 32, 0);
    putU32(*header, 36, 1);
    putDouble(*header, 40, hsml);
    putDouble(*header, 48, dt);
    const double g[6] = {bbMin.x - 0.05, bbMin.y - 0.05, bbMin.z - 0.05,
                         bbMax.x + 0.05, bbMax.y + 0.05, bbMax.z + 0.05};
    for (int i = 0; i < 6; ++i)
        putDouble(*header, 56 + 8 * i, g[i]);
    return true;
}

QString fmtNumber(double v)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", v);
    return QString::fromLatin1(buf);
}

} // namespace

bool generateDeck(const CaseModel &model, const GenerationOptions &options,
                  const GenerationCallbacks &cb, GenerationResult *result,
                  QString *error)
{
    std::setlocale(LC_NUMERIC, "C");
    auto fail = [error](const QString &msg) {
        if (error) *error = msg;
        return false;
    };
    auto log = [&cb](const QString &msg) {
        if (cb.log) cb.log(msg);
    };
    auto warn = [&cb](const QString &msg) {
        if (cb.warning) cb.warning(msg);
    };
    auto progress = [&cb](int pct, const QString &stage) {
        if (cb.progress) cb.progress(pct, stage);
    };
    auto cancelled = [&cb]() {
        return cb.cancelled && cb.cancelled();
    };
    if (result)
        *result = GenerationResult();
    if (!(model.spacing > 0.0))
        return fail(QStringLiteral("粒子间距必须大于 0"));
    if (!(options.hsml > 0.0) || !(options.dt > 0.0))
        return fail(QStringLiteral("hsml 和 dt 必须大于 0"));
    if (options.output.trimmed().isEmpty())
        return fail(QStringLiteral("输出路径为空"));
    if (model.parts.size() > 65534)
        return fail(QStringLiteral("部件数量过多（最多 65534 个）"));

    Grid grid;
    grid.x0 = model.domainMin;
    grid.dx = model.spacing;
    for (int a = 0; a < 3; ++a) {
        const double span = model.domainMax[a] - model.domainMin[a];
        if (!(span > 0))
            return fail(QStringLiteral("计算域 max 必须大于 min"));
        const int n = static_cast<int>(std::nearbyint(span / grid.dx)) + 1;
        if (n < 2)
            return fail(QStringLiteral("计算域每个方向至少要有 2 个格点"));
        if (a == 0) grid.nx = n;
        if (a == 1) grid.ny = n;
        if (a == 2) grid.nz = n;
    }
    const qint64 cellCount = grid.size();
    log(QStringLiteral("lattice %1 x %2 x %3 = %4 cells (spacing %5 m)")
            .arg(grid.nx).arg(grid.ny).arg(grid.nz)
            .arg(CaseModel::formatCount(cellCount))
            .arg(fmtNumber(grid.dx)));

    progress(3, QStringLiteral("准备格点"));
    QElapsedTimer timer;
    timer.start();
    std::vector<BuiltPart> built;
    built.reserve(static_cast<size_t>(model.parts.size()));
    const int nParts = model.parts.size();

    for (int pi = 0; pi < nParts; ++pi) {
        if (cancelled())
            return fail(QStringLiteral("cancelled"));
        const Part &part = model.parts[pi];
        BuiltPart bp;
        bp.part = &part;
        bp.mask.assign(static_cast<size_t>(cellCount), 0);
        QElapsedTimer partTimer;
        partTimer.start();
        if (part.geom == GeomType::Box || part.geom == GeomType::Boxes) {
            for (const Box &b : part.boxes) {
                const auto box = grid.indexRange(b);
                if (!box)
                    continue;
                for (int k = box->k0; k <= box->k1; ++k)
                    for (int j = box->j0; j <= box->j1; ++j) {
                        const qint64 base = grid.index(box->i0, j, k);
                        std::fill(bp.mask.begin() + base,
                                  bp.mask.begin() + base + (box->i1 - box->i0 + 1), 1);
                    }
            }
            bp.raw = std::count(bp.mask.begin(), bp.mask.end(), quint8(1));
            log(QStringLiteral("    %1 box x%2          -> %3 cells  (%4 s)")
                    .arg(part.name, -16).arg(part.boxes.size()).arg(bp.raw, 12)
                    .arg(partTimer.elapsed() / 1000.0, 0, 'f', 2));
        } else if (part.geom == GeomType::Stl) {
            progress(8 + (62 * pi) / std::max(1, nParts),
                     QStringLiteral("体素化部件 %1 / %2").arg(pi + 1).arg(nParts));
            QVector<Triangle> tris;
            QString stlError;
            const QString abs = model.absoluteStlPath(part);
            if (!readStl(abs, &tris, &stlError))
                return fail(QStringLiteral("part %1: %2").arg(part.name, stlError));
            if (tris.isEmpty())
                return fail(QStringLiteral("part %1: geometry has no triangles").arg(part.name));
            bp.triangles = tris.size();
            const QVector<Triangle> tm = transformedStl(tris, part, &stlError);
            if (tm.isEmpty())
                return fail(QStringLiteral("part %1: %2").arg(part.name, stlError));
            const SurfaceMasks sm = rasteriseSurface(grid, tm, cb);
            if (cancelled())
                return fail(QStringLiteral("cancelled"));
            const auto surfBox = bboxOf(sm.surf, grid);
            if (!surfBox) {
                bp.raw = 0;
                log(QStringLiteral("    %1 stl %2   -> %3 cells  (off the domain)")
                        .arg(part.name, -16).arg(tm.size()).arg(0));
            } else {
                IndexBox win;
                win.i0 = std::max(surfBox->i0 - 1, 0);
                win.i1 = std::min(surfBox->i1 + 1, grid.nx - 1);
                win.j0 = std::max(surfBox->j0 - 1, 0);
                win.j1 = std::min(surfBox->j1 + 1, grid.ny - 1);
                win.k0 = std::max(surfBox->k0 - 1, 0);
                win.k1 = std::min(surfBox->k1 + 1, grid.nz - 1);
                const auto inside = floodOutside(sm.surf, win, part.seal, grid);
                const int wnx = win.i1 - win.i0 + 1;
                const int wny = win.j1 - win.j0 + 1;
                const int wnz = win.k1 - win.k0 + 1;
                for (int k = 0; k < wnz; ++k)
                    for (int j = 0; j < wny; ++j)
                        for (int i = 0; i < wnx; ++i) {
                            const qint64 gi = grid.index(win.i0 + i, win.j0 + j, win.k0 + k);
                            const qint64 li = i + static_cast<qint64>(wnx) *
                                                  (j + static_cast<qint64>(wny) * k);
                            const bool isSurf = sm.surf[static_cast<size_t>(gi)] != 0;
                            const bool in = sm.surfIn[static_cast<size_t>(gi)] != 0;
                            if (in || (!isSurf && inside[static_cast<size_t>(li)]))
                                bp.mask[static_cast<size_t>(gi)] = 1;
                        }
                bp.raw = std::count(bp.mask.begin(), bp.mask.end(), quint8(1));
                const double vol = meshVolume(tm);
                const double vox = static_cast<double>(bp.raw) * grid.dx * grid.dx * grid.dx;
                bp.volumeRatio = vol > 0 ? vox / vol : 0.0;
                if (vol > 0 && bp.volumeRatio < 0.9) {
                    bp.volumeWarning = true;
                    warn(QStringLiteral("part %1: the lattice body is %2% of the mesh "
                                        "volume -- the surface is probably open "
                                        "(try \"seal\": 1) or thinner than one spacing")
                             .arg(part.name)
                             .arg(static_cast<int>(bp.volumeRatio * 100)));
                }
                log(QStringLiteral("    %1 stl %2   -> %3 cells  vol x%4  (%5 s)")
                        .arg(part.name, -16).arg(tm.size())
                        .arg(bp.raw, 12).arg(bp.volumeRatio, 0, 'f', 2)
                        .arg(partTimer.elapsed() / 1000.0, 0, 'f', 1));
            }
        } else {
            bp.raw = 0;
        }
        if (bp.raw == 0)
            warn(QStringLiteral("part %1 produced no cells -- is it outside the domain?")
                     .arg(part.name));
        progress(8 + (62 * (pi + 1)) / std::max(1, nParts),
                 QStringLiteral("体素化部件 %1 / %2").arg(pi + 1).arg(nParts));
        built.push_back(std::move(bp));
    }
    if (cancelled())
        return fail(QStringLiteral("cancelled"));

    // Rigid walls only need the lattice layers that touch a deformable cell.
    std::vector<quint8> deform(static_cast<size_t>(cellCount), 0);
    for (const BuiltPart &bp : built) {
        if (!bp.part)
            continue;
        if (bp.part->role == Role::Fluid || bp.part->role == Role::Elastic) {
            for (qint64 i = 0; i < cellCount; ++i)
                deform[static_cast<size_t>(i)] |= bp.mask[static_cast<size_t>(i)];
        }
    }
    for (BuiltPart &bp : built) {
        if (!bp.part || bp.part->role != Role::Rigid || bp.part->layers <= 0)
            continue;
        std::vector<quint8> keep(static_cast<size_t>(cellCount), 0);
        const std::vector<quint8> near = dilate6(deform, grid);
        qint64 before = 0, after = 0;
        for (qint64 i = 0; i < cellCount; ++i) {
            keep[static_cast<size_t>(i)] = bp.mask[static_cast<size_t>(i)] &
                                           near[static_cast<size_t>(i)];
            before += bp.mask[static_cast<size_t>(i)] != 0;
            after += keep[static_cast<size_t>(i)] != 0;
        }
        for (int layer = 1; layer < bp.part->layers; ++layer) {
            const std::vector<quint8> grown = dilate6(keep, grid);
            after = 0;
            for (qint64 i = 0; i < cellCount; ++i) {
                keep[static_cast<size_t>(i)] |=
                    grown[static_cast<size_t>(i)] & bp.mask[static_cast<size_t>(i)];
                after += keep[static_cast<size_t>(i)] != 0;
            }
        }
        if (after != before)
            log(QStringLiteral("    %1 rigid shell, %2 layers: %3 -> %4 cells")
                    .arg(bp.part->name, -16).arg(bp.part->layers)
                    .arg(CaseModel::formatCount(before), CaseModel::formatCount(after)));
        if (after == 0) {
            log(QStringLiteral("    %1 rigid shell: no layer touches a fluid or elastic "
                               "cell, dropped").arg(bp.part->name));
            bp.dropped = true;
        }
        bp.mask = std::move(keep);
        bp.raw = after;
    }
    progress(74, QStringLiteral("分配 itype 与粒子顺序"));

    // Solids own their cells first, then walls, then the fluid gets the rest.
    std::vector<quint8> claimed(static_cast<size_t>(cellCount), 0);
    for (Role role : {Role::Elastic, Role::Rigid, Role::Fluid}) {
        for (BuiltPart &bp : built) {
            if (!bp.part || bp.part->role != role || bp.dropped)
                continue;
            const qint64 before = std::count(bp.mask.begin(), bp.mask.end(), quint8(1));
            qint64 kept = 0;
            for (qint64 i = 0; i < cellCount; ++i) {
                const size_t u = static_cast<size_t>(i);
                bp.mask[u] = bp.mask[u] && !claimed[u];
                claimed[u] |= bp.mask[u];
                kept += bp.mask[u] != 0;
            }
            bp.raw = kept;
            if (before != kept)
                log(QStringLiteral("    %1 %2: %3 cells hidden by a solid body")
                        .arg(bp.part->name, -16).arg(roleKey(role))
                        .arg(CaseModel::formatCount(before - kept)));
        }
    }

    std::vector<quint16> pid(static_cast<size_t>(cellCount), 0);
    for (size_t i = 0; i < built.size(); ++i)
        for (qint64 c = 0; c < cellCount; ++c)
            if (built[i].mask[static_cast<size_t>(c)])
                pid[static_cast<size_t>(c)] = static_cast<quint16>(i + 1);

    qint64 nFluid = 0, nElastic = 0, nRigid = 0;
    int minI = grid.nx, maxI = -1, minJ = grid.ny, maxJ = -1,
        minK = grid.nz, maxK = -1;
    for (qint64 c = 0; c < cellCount; ++c) {
        const quint16 p = pid[static_cast<size_t>(c)];
        if (!p)
            continue;
        const int i = static_cast<int>(c % grid.nx);
        const int j = static_cast<int>((c / grid.nx) % grid.ny);
        const int k = static_cast<int>(c / (static_cast<qint64>(grid.nx) * grid.ny));
        minI = std::min(minI, i); maxI = std::max(maxI, i);
        minJ = std::min(minJ, j); maxJ = std::max(maxJ, j);
        minK = std::min(minK, k); maxK = std::max(maxK, k);
        switch (built[p - 1].part->role) {
        case Role::Fluid: ++nFluid; break;
        case Role::Elastic: ++nElastic; break;
        case Role::Rigid: ++nRigid; break;
        default: break;
        }
        built[p - 1].raw = built[p - 1].raw; // counts are recomputed below
    }
    const qint64 total = nFluid + nElastic + nRigid;
    if (nFluid == 0)
        return fail(QStringLiteral("deck 中没有 fluid 粒子（ntotal=0）；"
                                   "请给当前 simulation 添加初始流体区域"));
    if (total == 0)
        return fail(QStringLiteral("no particle ended up in the deck"));
    if (result) {
        result->grid = {grid.nx, grid.ny, grid.nz};
        result->fluid = nFluid;
        result->elastic = nElastic;
        result->rigid = nRigid;
        result->total = total;
    }

    // Final per-part counts.
    QVector<GeneratedPart> reports;
    reports.reserve(built.size());
    for (const BuiltPart &bp : built) {
        GeneratedPart r;
        r.name = bp.part->name;
        r.role = bp.part->role;
        r.rawCells = bp.raw;
        r.finalCells = 0;
        r.triangles = bp.triangles;
        r.volumeRatio = bp.volumeRatio;
        r.volumeWarning = bp.volumeWarning;
        r.dropped = bp.dropped;
        reports.append(r);
    }
    for (qint64 c = 0; c < cellCount; ++c) {
        const quint16 p = pid[static_cast<size_t>(c)];
        if (p)
            ++reports[p - 1].finalCells;
    }

    // bbox of the actual particles
    const Vec3 bbMin = grid.point(minI, minJ, minK);
    const Vec3 bbMax = grid.point(maxI, maxJ, maxK);
    if (options.binary && (total > 0xFFFFFFFFLL || nFluid > 0xFFFFFFFFLL ||
                           nElastic > 0xFFFFFFFFLL))
        return fail(QStringLiteral("粒子数超出 .sphbin 的 32 位头部范围"));

    const QString outPath = QFileInfo(options.output).absoluteFilePath();
    QDir().mkpath(QFileInfo(outPath).absolutePath());
    QFile::remove(outPath + QStringLiteral(".bc.json"));
    QFile out(outPath);
    if (!out.open(QIODevice::WriteOnly)) {
        return fail(QStringLiteral("无法写输出：%1").arg(out.errorString()));
    }
    progress(86, QStringLiteral("写出 deck"));
    const double dx = grid.dx;
    const double massFactor = dx * dx * dx;
    std::vector<const Part *> partByPid(built.size() + 1, nullptr);
    for (size_t i = 0; i < built.size(); ++i)
        partByPid[i + 1] = built[i].part;

    qint64 written = 0;
    QString writeError;
    if (options.binary) {
        QByteArray header;
        makeHeader(static_cast<quint32>(total), static_cast<quint32>(nFluid),
                   static_cast<quint32>(nElastic), options.hsml, options.dt,
                   bbMin, bbMax, &header);
        if (!writeAll(out, header.constData(), header.size(), &writeError)) {
            out.close();
            out.remove();
            return fail(writeError);
        }
        BinarySink sink(out);
        for (Role role : {Role::Fluid, Role::Elastic, Role::Rigid}) {
            for (qint64 c = 0; c < cellCount; ++c) {
                const quint16 p = pid[static_cast<size_t>(c)];
                if (!p)
                    continue;
                const Part *part = partByPid[static_cast<size_t>(p)];
                if (!part || part->role != role)
                    continue;
                const int i = static_cast<int>(c % grid.nx);
                const int j = static_cast<int>((c / grid.nx) % grid.ny);
                const int k = static_cast<int>(c / (static_cast<qint64>(grid.nx) * grid.ny));
                const double x = grid.x0.x + i * dx;
                const double y = grid.x0.y + j * dx;
                const double z = grid.x0.z + k * dx;
                const double rho = part->rho;
                const double row[14] = {
                    x, y, z, 0.0, part->velocity.x, part->velocity.y, part->velocity.z,
                    rho, rho * massFactor, part->effectiveItype(), x, y, z, rho};
                if (!sink.append(row, 14, &writeError)) {
                    out.close();
                    out.remove();
                    return fail(writeError);
                }
                ++written;
                if ((written & 0xFFFFF) == 0) {
                    progress(86 + static_cast<int>(12.0 * written / total),
                             QStringLiteral("写出 deck"));
                    if (cancelled()) {
                        out.close();
                        out.remove();
                        return fail(QStringLiteral("cancelled"));
                    }
                }
            }
        }
        if (!sink.flush(&writeError)) {
            out.close();
            out.remove();
            return fail(writeError);
        }
    } else {
        TextSink sink(out);
        for (Role role : {Role::Fluid, Role::Elastic, Role::Rigid}) {
            for (qint64 c = 0; c < cellCount; ++c) {
                const quint16 p = pid[static_cast<size_t>(c)];
                if (!p)
                    continue;
                const Part *part = partByPid[static_cast<size_t>(p)];
                if (!part || part->role != role)
                    continue;
                const int i = static_cast<int>(c % grid.nx);
                const int j = static_cast<int>((c / grid.nx) % grid.ny);
                const int k = static_cast<int>(c / (static_cast<qint64>(grid.nx) * grid.ny));
                const double x = grid.x0.x + i * dx;
                const double y = grid.x0.y + j * dx;
                const double z = grid.x0.z + k * dx;
                const double rho = part->rho;
                const double itype = part->effectiveItype();
                char line[512];
                const int len = std::snprintf(
                    line, sizeof(line),
                    "%.6g\t%.6g\t%.6g\t%.6g\t%.6g\t%.6g\t%.6g\t%.6g\t%.6g\t%.6g\t"
                    "%.6g\t%.6g\t%.6g\t%.6g\r\n",
                    x, y, z, 0.0, part->velocity.x, part->velocity.y,
                    part->velocity.z, rho, rho * massFactor, itype, x, y, z, rho);
                if (len <= 0 || !sink.appendLine(line, len, &writeError)) {
                    out.close();
                    out.remove();
                    return fail(writeError.isEmpty() ? QStringLiteral("格式化文本 deck 失败")
                                                     : writeError);
                }
                ++written;
                if ((written & 0xFFFFF) == 0) {
                    progress(86 + static_cast<int>(12.0 * written / total),
                             QStringLiteral("写出 deck"));
                    if (cancelled()) {
                        out.close();
                        out.remove();
                        return fail(QStringLiteral("cancelled"));
                    }
                }
            }
        }
        if (!sink.flush(&writeError)) {
            out.close();
            out.remove();
            return fail(writeError);
        }
    }
    out.close();
    if (out.error() != QFileDevice::NoError)
        return fail(QStringLiteral("关闭输出文件失败：%1").arg(out.errorString()));

    const QString bcPath = outPath + QStringLiteral(".bc.json");
    if (model.boundaries.hasOpen()) {
        QCryptographicHash hash(QCryptographicHash::Sha256);
        QFile hf(outPath);
        if (!hf.open(QIODevice::ReadOnly)) {
            QFile::remove(outPath);
            return fail(QStringLiteral("无法读取 deck 计算边界文件哈希：%1").arg(hf.errorString()));
        }
        while (!hf.atEnd())
            hash.addData(hf.read(1 << 20));
        hf.close();
        const QJsonObject bc = model.boundaries.sidecar(
            outPath, total, grid.dx, model.domainMin, model.domainMax,
            QString::fromLatin1(hash.result().toHex()));
        QFile bf(bcPath);
        if (!bf.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
            QFile::remove(outPath);
            return fail(QStringLiteral("无法写开放边界文件 %1：%2")
                            .arg(bcPath, bf.errorString()));
        }
        const QByteArray payload = QJsonDocument(bc).toJson(QJsonDocument::Indented);
        if (bf.write(payload) != payload.size() || !bf.flush()) {
            bf.close();
            QFile::remove(bcPath);
            QFile::remove(outPath);
            return fail(QStringLiteral("写开放边界文件失败：%1").arg(bf.errorString()));
        }
        bf.close();
        log(QStringLiteral("wrote open-boundary contract %1").arg(bcPath));
    } else {
        QFile::remove(bcPath);
    }
    progress(100, QStringLiteral("完成"));
    if (result) {
        *result = GenerationResult();
        result->path = outPath;
        result->total = total;
        result->fluid = nFluid;
        result->elastic = nElastic;
        result->rigid = nRigid;
        result->bytes = QFileInfo(outPath).size();
        result->elapsedMs = timer.elapsed();
        result->grid = {grid.nx, grid.ny, grid.nz};
        result->parts = reports;
        result->binary = options.binary;
    }
    log(QStringLiteral("wrote %1 (%2, %3 rows, %4 s)")
            .arg(outPath, humanBytes(QFileInfo(outPath).size()))
            .arg(CaseModel::formatCount(total))
            .arg(timer.elapsed() / 1000.0, 0, 'f', 1));
    if (error)
        error->clear();
    return true;
}
