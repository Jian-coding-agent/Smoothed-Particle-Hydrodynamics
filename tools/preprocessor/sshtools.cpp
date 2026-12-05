#include "sshtools.h"

#include <QDir>
#include <QFileInfo>
#include <QRegularExpression>
#include <QStandardPaths>

namespace sshtools {

QString findTool(const QString &name)
{
    const QString exe = QStandardPaths::findExecutable(name);
    if (!exe.isEmpty())
        return exe;
#ifdef Q_OS_WIN
    const QString winDir = qEnvironmentVariable("WINDIR", QStringLiteral("C:\\Windows"));
    const QString candidate = QDir(winDir).filePath(QStringLiteral("System32/OpenSSH/") + name + QStringLiteral(".exe"));
    if (QFileInfo::exists(candidate))
        return candidate;
#endif
    return {};
}

QStringList connectionArgs(const ServerInfo &server, bool scp)
{
    QStringList args;
    args << (scp ? QStringLiteral("-P") : QStringLiteral("-p"))
         << QString::number(server.port > 0 ? server.port : 22);
    if (!server.sshKey.trimmed().isEmpty())
        args << QStringLiteral("-i") << server.sshKey.trimmed();
    args << QStringLiteral("-o") << QStringLiteral("BatchMode=yes")
         << QStringLiteral("-o") << QStringLiteral("StrictHostKeyChecking=accept-new")
         << QStringLiteral("-o") << QStringLiteral("ConnectTimeout=15");
    return args;
}

QString target(const ServerInfo &server, const QString &remotePath)
{
    return QStringLiteral("%1@%2:%3").arg(server.user, server.host, remotePath);
}

QString shellQuote(QString text)
{
    return QStringLiteral("'") + text.replace(QLatin1Char('\''), QStringLiteral("'\\''"))
           + QStringLiteral("'");
}

QString remoteJoin(const QString &dir, const QString &name)
{
    if (dir.isEmpty())
        return name;
    if (dir.endsWith(QLatin1Char('/')))
        return dir + name;
    return dir + QLatin1Char('/') + name;
}

QString remoteParent(const QString &dir)
{
    QString d = dir.trimmed();
    while (d.size() > 1 && d.endsWith(QLatin1Char('/')))
        d.chop(1);
    if (d.isEmpty() || d == QStringLiteral("/"))
        return QStringLiteral("/");
    if (d == QStringLiteral("."))
        return QStringLiteral("..");
    const int slash = d.lastIndexOf(QLatin1Char('/'));
    if (slash < 0)
        return QStringLiteral(".");
    if (slash == 0)
        return QStringLiteral("/");
    return d.left(slash);
}

bool validFileName(const QString &name)
{
    static const QRegularExpression re(QStringLiteral("^[A-Za-z0-9._-]+$"));
    return !name.isEmpty() && name != QStringLiteral(".") && name != QStringLiteral("..") &&
           re.match(name).hasMatch();
}

} // namespace sshtools
