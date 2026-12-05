#pragma once

#include "workspace.h"

#include <QString>
#include <QStringList>

namespace sshtools {

QString findTool(const QString &name);
QStringList connectionArgs(const ServerInfo &server, bool scp);
QString target(const ServerInfo &server, const QString &remotePath);
QString shellQuote(QString text);
QString remoteJoin(const QString &dir, const QString &name);
QString remoteParent(const QString &dir);
bool validFileName(const QString &name);

} // namespace sshtools
