#include "resultdata.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>
#include <QtEndian>

#include <algorithm>
#include <cctype>
#include <clocale>
#include <cstring>
#include <cstdlib>

namespace {

struct SphHeader {
    quint32 version = 0;
    quint32 headerSize = 0;
    quint32 num = 0;
    quint32 ntotal = 0;
    quint32 solnum = 0;
    quint32 nfields = 0;
    quint32 step = 0;
    quint32 flags = 0;
};

bool readSphHeader(const QString &path, SphHeader *h, QString *error)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) {
        if (error) *error = QStringLiteral("无法读取 %1：%2").arg(path, f.errorString());
        return false;
    }
    const QByteArray head = f.read(128);
    if (head.size() != 128 || std::memcmp(head.constData(), "SPHBIN\0\0", 8) != 0) {
        if (error) *error = QStringLiteral("%1 不是 SPHBIN 文件").arg(QFileInfo(path).fileName());
        return false;
    }
    const uchar *b = reinterpret_cast<const uchar *>(head.constData());
    h->version = qFromLittleEndian<quint32>(b + 8);
    h->headerSize = qFromLittleEndian<quint32>(b + 12);
    h->num = qFromLittleEndian<quint32>(b + 16);
    h->ntotal = qFromLittleEndian<quint32>(b + 20);
    h->solnum = qFromLittleEndian<quint32>(b + 24);
    h->nfields = qFromLittleEndian<quint32>(b + 28);
    h->step = qFromLittleEndian<quint32>(b + 32);
    h->flags = qFromLittleEndian<quint32>(b + 36);
    if (h->version != 1 || h->headerSize != 128) {
        if (error) *error = QStringLiteral("%1：不支持的 SPHBIN 版本/头长度").arg(path);
        return false;
    }
    if (h->nfields != 4) {
        if (error) *error = QStringLiteral("%1：结果文件应为 4 个字段，实际 %2")
                                .arg(QFileInfo(path).fileName()).arg(h->nfields);
        return false;
    }
    if (h->num == 0) {
        if (error) *error = QStringLiteral("%1：粒子数为 0").arg(QFileInfo(path).fileName());
        return false;
    }
    return true;
}

qint64 countLines(const QString &path, QString *error)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) {
        if (error) *error = QStringLiteral("无法读取 %1：%2").arg(path, f.errorString());
        return -1;
    }
    qint64 lines = 0;
    bool lastNewline = true;
    char buf[1 << 20];
    while (true) {
        const qint64 n = f.read(buf, sizeof buf);
        if (n < 0) {
            if (error) *error = QStringLiteral("读取 %1 失败：%2").arg(path, f.errorString());
            return -1;
        }
        if (n == 0)
            break;
        for (qint64 i = 0; i < n; ++i)
            if (buf[i] == '\n')
                ++lines;
        lastNewline = buf[n - 1] == '\n';
    }
    if (!lastNewline)
        ++lines;
    return lines;
}

int firstLineColumns(const QString &path, QString *error)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) {
        if (error) *error = QStringLiteral("无法读取 %1：%2").arg(path, f.errorString());
        return -1;
    }
    for (int attempts = 0; attempts < 8; ++attempts) {
        const QByteArray line = f.readLine(1 << 20).trimmed();
        if (line.isEmpty())
            continue;
        const QList<QByteArray> parts = line.simplified().split(' ');
        return parts.size();
    }
    if (error) *error = QStringLiteral("%1 中没有数据行").arg(path);
    return -1;
}

void appendBounds(Vec3 v, bool *first, Vec3 *lo, Vec3 *hi)
{
    if (*first) {
        *lo = v;
        *hi = v;
        *first = false;
        return;
    }
    lo->x = std::min(lo->x, v.x);
    lo->y = std::min(lo->y, v.y);
    lo->z = std::min(lo->z, v.z);
    hi->x = std::max(hi->x, v.x);
    hi->y = std::max(hi->y, v.y);
    hi->z = std::max(hi->z, v.z);
}

bool isSpaceChar(char c)
{
    return std::isspace(static_cast<unsigned char>(c)) != 0;
}

} // namespace

QString resultFieldLabel(ResultField field)
{
    switch (field) {
    case ResultField::Pressure: return QStringLiteral("压力 p");
    case ResultField::Vx: return QStringLiteral("速度 vx");
    case ResultField::Vy: return QStringLiteral("速度 vy");
    case ResultField::Vz: return QStringLiteral("速度 vz");
    case ResultField::Speed: return QStringLiteral("速度 |v|");
    case ResultField::Rho: return QStringLiteral("密度 ρ");
    case ResultField::Itype: return QStringLiteral("itype");
    }
    return QStringLiteral("标量");
}

QString resultFieldUnit(ResultField field)
{
    switch (field) {
    case ResultField::Pressure: return QStringLiteral("Pa");
    case ResultField::Vx:
    case ResultField::Vy:
    case ResultField::Vz:
    case ResultField::Speed: return QStringLiteral("m/s");
    case ResultField::Rho: return QStringLiteral("kg/m³");
    case ResultField::Itype: return {};
    }
    return {};
}

void ResultSet::clear()
{
    m_dir.clear();
    m_frames.clear();
    m_fields.clear();
    m_points = 0;
    m_columns = 4;
    m_format = ResultFormat::Sphbin;
}

bool ResultSet::scan(const QString &path, QString *error)
{
    clear();
    QFileInfo fi(path);
    QString dirPath;
    if (fi.isDir())
        dirPath = fi.absoluteFilePath();
    else if (fi.isFile())
        dirPath = fi.absolutePath();
    else {
        if (error) *error = QStringLiteral("路径不存在：%1").arg(path);
        return false;
    }

    const QRegularExpression re(QStringLiteral("^result(\\d+)\\.(sphbin|dat)$"),
                                QRegularExpression::CaseInsensitiveOption);
    struct Hit { int number; QString ext; QString path; };
    QVector<Hit> hits;
    bool hasSphbin = false, hasText = false;
    const QDir dir(dirPath);
    for (const QFileInfo &entry : dir.entryInfoList(QDir::Files, QDir::Name)) {
        const QRegularExpressionMatch m = re.match(entry.fileName());
        if (!m.hasMatch())
            continue;
        const QString ext = m.captured(2).toLower();
        hasSphbin = hasSphbin || ext == QStringLiteral("sphbin");
        hasText = hasText || ext == QStringLiteral("dat");
        hits.append(Hit{m.captured(1).toInt(), ext, entry.absoluteFilePath()});
    }
    if (hits.isEmpty()) {
        if (error) *error = QStringLiteral("目录中没有 result<N>.sphbin 或 result<N>.dat");
        return false;
    }
    if (hasSphbin && hasText) {
        if (error) *error = QStringLiteral("目录同时包含 result*.sphbin 和 result*.dat，请只保留一种");
        return false;
    }
    std::sort(hits.begin(), hits.end(), [](const Hit &a, const Hit &b) {
        return a.number < b.number;
    });
    for (int i = 1; i < hits.size(); ++i) {
        if (hits[i].number == hits[i - 1].number) {
            if (error) *error = QStringLiteral("result 帧号重复：%1").arg(hits[i].number);
            return false;
        }
    }

    m_dir = dirPath;
    m_format = hasSphbin ? ResultFormat::Sphbin : ResultFormat::Text;
    int textColumns = 0;
    qint64 textCount = 0;
    for (const Hit &hit : hits) {
        ResultFrameInfo info;
        info.number = hit.number;
        info.path = hit.path;
        if (m_format == ResultFormat::Sphbin) {
            SphHeader h;
            QString e;
            if (!readSphHeader(hit.path, &h, &e)) {
                if (error) *error = e;
                return false;
            }
            info.count = h.num;
            info.step = int(h.step);
            info.columns = 4;
        } else {
            QString e;
            if (textColumns == 0) {
                textColumns = firstLineColumns(hit.path, &e);
                if (textColumns < 0) {
                    if (error) *error = e;
                    return false;
                }
                if (textColumns < 4) {
                    if (error) *error = QStringLiteral("%1 少于 4 列").arg(QFileInfo(hit.path).fileName());
                    return false;
                }
                m_columns = textColumns;
                // Result frames normally have the same particle count.  Count
                // the first one once; counting every 50-100 MB text frame would
                // make opening a long animation unnecessarily slow.
                textCount = countLines(hit.path, &e);
                if (textCount < 0) {
                    if (error) *error = e;
                    return false;
                }
            }
            info.count = textCount > 0 ? textCount : 1;
            info.columns = m_columns;
        }
        if (info.count <= 0) {
            if (error) *error = QStringLiteral("%1 没有数据").arg(QFileInfo(hit.path).fileName());
            return false;
        }
        m_points = std::max(m_points, info.count);
        m_frames.append(info);
    }

    m_fields = {ResultField::Pressure};
    if (m_format == ResultFormat::Text && m_columns >= 7) {
        m_fields << ResultField::Vx << ResultField::Vy << ResultField::Vz
                 << ResultField::Speed << ResultField::Rho;
        if (m_columns >= 10)
            m_fields << ResultField::Itype;
    }
    if (error) error->clear();
    return true;
}

QString ResultSet::displayName() const
{
    const QString name = QDir(m_dir).dirName();
    return name.isEmpty() ? QStringLiteral("结果集") : name;
}

QString ResultSet::formatLabel() const
{
    if (m_format == ResultFormat::Sphbin)
        return QStringLiteral("CUDA 二进制 · 4 场");
    return QStringLiteral("文本 · %1 列").arg(m_columns);
}

bool ResultSet::loadFrame(int index, int targetSamples, ResultFrame *frame,
                          QString *error) const
{
    if (index < 0 || index >= m_frames.size()) {
        if (error) *error = QStringLiteral("帧号越界");
        return false;
    }
    if (!frame) {
        if (error) *error = QStringLiteral("内部错误：frame 为空");
        return false;
    }
    *frame = ResultFrame();
    frame->number = m_frames[index].number;
    frame->step = m_frames[index].step;
    frame->total = m_frames[index].count;
    frame->columns = m_frames[index].columns;
    if (m_format == ResultFormat::Sphbin)
        return loadSphbin(index, targetSamples, frame, error);
    return loadText(index, targetSamples, frame, error);
}

bool ResultSet::loadSphbin(int index, int targetSamples, ResultFrame *frame,
                           QString *error) const
{
    const ResultFrameInfo &info = m_frames[index];
    SphHeader h;
    if (!readSphHeader(info.path, &h, error))
        return false;
    const int bpe = (h.flags & 4) ? 4 : 8;
    const qint64 need = qint64(h.num) * 4 * bpe;
    QFile f(info.path);
    if (!f.open(QIODevice::ReadOnly)) {
        if (error) *error = QStringLiteral("无法读取 %1：%2").arg(info.path, f.errorString());
        return false;
    }
    if (!f.seek(128)) {
        if (error) *error = QStringLiteral("无法定位 %1 的数据区").arg(info.path);
        return false;
    }
    const QByteArray data = f.readAll();
    if (data.size() < need) {
        if (error) *error = QStringLiteral("%1 数据不完整（需要 %2 字节，实际 %3）")
                                .arg(QFileInfo(info.path).fileName()).arg(need).arg(data.size());
        return false;
    }

    int stride = 1;
    if (targetSamples > 0 && h.num > quint32(targetSamples))
        stride = int((qint64(h.num) + targetSamples - 1) / targetSamples);
    const int expected = int((qint64(h.num) + stride - 1) / stride);
    frame->positions.reserve(expected);
    frame->pressure.reserve(expected);
    frame->stride = stride;
    frame->columns = 4;
    bool first = true;

    auto readValue = [&](qint64 row, int field) -> double {
        const char *p = data.constData() + (row * 4 + field) * bpe;
        if (bpe == 4) {
            quint32 u = 0;
            std::memcpy(&u, p, 4);
            u = qFromLittleEndian(u);
            float v = 0;
            std::memcpy(&v, &u, 4);
            return double(v);
        }
        quint64 u = 0;
        std::memcpy(&u, p, 8);
        u = qFromLittleEndian(u);
        double v = 0;
        std::memcpy(&v, &u, 8);
        return v;
    };

    for (quint32 row = 0; row < h.num; row += quint32(stride)) {
        const Vec3 pos(readValue(row, 0), readValue(row, 1), readValue(row, 2));
        frame->positions.append(pos);
        frame->pressure.append(float(readValue(row, 3)));
        appendBounds(pos, &first, &frame->lo, &frame->hi);
    }
    frame->hasVelocity = false;
    frame->hasRho = false;
    frame->hasItype = false;
    if (frame->positions.isEmpty()) {
        if (error) *error = QStringLiteral("%1 没有采样到粒子").arg(QFileInfo(info.path).fileName());
        return false;
    }
    if (error) error->clear();
    return true;
}

bool ResultSet::loadText(int index, int targetSamples, ResultFrame *frame,
                         QString *error) const
{
    std::setlocale(LC_NUMERIC, "C");
    const ResultFrameInfo &info = m_frames[index];
    QFile f(info.path);
    if (!f.open(QIODevice::ReadOnly)) {
        if (error) *error = QStringLiteral("无法读取 %1：%2").arg(info.path, f.errorString());
        return false;
    }
    const QByteArray data = f.readAll();
    if (data.isEmpty()) {
        if (error) *error = QStringLiteral("%1 为空").arg(QFileInfo(info.path).fileName());
        return false;
    }

    int stride = 1;
    if (targetSamples > 0 && info.count > targetSamples)
        stride = int((info.count + targetSamples - 1) / targetSamples);
    const int expected = int((info.count + stride - 1) / stride);
    frame->positions.reserve(expected);
    frame->pressure.reserve(expected);
    frame->stride = stride;
    frame->columns = m_columns;

    const char *p = data.constData();
    const char *end = p + data.size();
    qint64 lineNo = 0;
    bool first = true;
    while (p < end) {
        const char *eol = static_cast<const char *>(std::memchr(p, '\n', size_t(end - p)));
        const char *lineEnd = eol ? eol : end;
        const char *trimEnd = lineEnd;
        if (trimEnd > p && trimEnd[-1] == '\r')
            --trimEnd;
        if (lineNo % stride == 0) {
            double v[10];
            int n = 0;
            const char *q = p;
            while (q < trimEnd && n < 10) {
                while (q < trimEnd && isSpaceChar(*q))
                    ++q;
                if (q >= trimEnd)
                    break;
                char *next = nullptr;
                const double d = std::strtod(q, &next);
                if (next == q)
                    break;
                v[n++] = d;
                q = next;
            }
            if (n >= 4) {
                const Vec3 pos(v[0], v[1], v[2]);
                frame->positions.append(pos);
                frame->pressure.append(float(v[3]));
                if (n >= 7) {
                    frame->vx.append(float(v[4]));
                    frame->vy.append(float(v[5]));
                    frame->vz.append(float(v[6]));
                    frame->hasVelocity = true;
                }
                if (n >= 8) {
                    frame->rho.append(float(v[7]));
                    frame->hasRho = true;
                }
                if (n >= 10) {
                    frame->itype.append(float(v[9]));
                    frame->hasItype = true;
                }
                appendBounds(pos, &first, &frame->lo, &frame->hi);
            }
        }
        ++lineNo;
        p = eol ? eol + 1 : end;
    }
    frame->total = lineNo;
    const int npos = frame->positions.size();
    if (frame->vx.size() != npos || frame->vy.size() != npos || frame->vz.size() != npos) {
        frame->vx.clear();
        frame->vy.clear();
        frame->vz.clear();
        frame->hasVelocity = false;
    }
    if (frame->rho.size() != npos) {
        frame->rho.clear();
        frame->hasRho = false;
    }
    if (frame->itype.size() != npos) {
        frame->itype.clear();
        frame->hasItype = false;
    }
    if (frame->positions.isEmpty()) {
        if (error) *error = QStringLiteral("%1 没有解析到有效粒子").arg(QFileInfo(info.path).fileName());
        return false;
    }
    if (error) error->clear();
    return true;
}
