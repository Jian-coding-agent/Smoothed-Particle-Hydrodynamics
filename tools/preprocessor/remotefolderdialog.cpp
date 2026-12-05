#include "remotefolderdialog.h"

#include "sshtools.h"
#include "theme.h"
#include "uihelpers.h"

#include <QApplication>
#include <QDialogButtonBox>
#include <QDir>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QProcess>
#include <QPushButton>
#include <QVBoxLayout>

namespace {

QString remoteCd(const QString &raw)
{
    const QString path = raw.trimmed().isEmpty() ? QStringLiteral(".") : raw.trimmed();
    if (path == QStringLiteral("~"))
        return QStringLiteral("cd \"$HOME\"");
    if (path.startsWith(QStringLiteral("~/"))) {
        QString rest = path.mid(2);
        rest.replace(QLatin1Char('"'), QStringLiteral("\\\""));
        rest.replace(QLatin1Char('$'), QStringLiteral("\\$"));
        rest.replace(QLatin1Char('`'), QStringLiteral("\\`"));
        return QStringLiteral("cd \"$HOME/%1\"").arg(rest);
    }
    return QStringLiteral("cd ") + sshtools::shellQuote(path);
}

} // namespace

RemoteFolderDialog::RemoteFolderDialog(const ServerInfo &server,
                                       const QString &startPath, QWidget *parent)
    : QDialog(parent)
    , m_server(server)
{
    setWindowTitle(QStringLiteral("选择远程文件夹"));
    setModal(true);
    resize(650, 560);

    auto *root = new QVBoxLayout(this);
    root->setContentsMargins(16, 14, 16, 14);
    root->setSpacing(9);
    root->addWidget(ui::label(QStringLiteral("远程文件夹"), QStringLiteral("section")));
    root->addWidget(ui::label(
        QStringLiteral("%1@%2:%3 · 使用 OpenSSH BatchMode/key，不会弹出密码输入")
            .arg(server.user, server.host).arg(server.port),
        QStringLiteral("tiny")));

    auto *pathRow = new QHBoxLayout;
    pathRow->setContentsMargins(0, 0, 0, 0);
    pathRow->setSpacing(6);
    m_path = new QLineEdit(startPath.trimmed().isEmpty() ? QStringLiteral(".")
                                                         : startPath.trimmed());
    m_path->setPlaceholderText(QStringLiteral("/data/sph 或 ~/sph"));
    pathRow->addWidget(m_path, 1);
    m_refreshButton = new QPushButton(QStringLiteral("刷新"));
    m_refreshButton->setProperty("role", "mini");
    pathRow->addWidget(m_refreshButton);
    m_upButton = new QPushButton(QStringLiteral("上级"));
    m_upButton->setProperty("role", "mini");
    pathRow->addWidget(m_upButton);
    root->addLayout(pathRow);

    m_list = new QListWidget;
    m_list->setAlternatingRowColors(false);
    root->addWidget(m_list, 1);
    m_status = ui::label(QStringLiteral("正在读取远程目录…"), QStringLiteral("tiny"));
    m_status->setWordWrap(true);
    root->addWidget(m_status);

    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Cancel);
    m_useButton = buttons->addButton(QStringLiteral("使用此目录"),
                                     QDialogButtonBox::AcceptRole);
    m_useButton->setProperty("role", "primary");
    buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("取消"));
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    connect(m_useButton, &QPushButton::clicked, this, &RemoteFolderDialog::useCurrent);
    root->addWidget(buttons);

    connect(m_refreshButton, &QPushButton::clicked, this, &RemoteFolderDialog::refresh);
    connect(m_upButton, &QPushButton::clicked, this, &RemoteFolderDialog::goUp);
    connect(m_path, &QLineEdit::returnPressed, this, &RemoteFolderDialog::refresh);
    connect(m_list, &QListWidget::itemDoubleClicked, this,
            [this](QListWidgetItem *) { enterItem(); });

    refresh();
}

void RemoteFolderDialog::refresh()
{
    const QString ssh = sshtools::findTool(QStringLiteral("ssh"));
    if (ssh.isEmpty()) {
        m_status->setText(QStringLiteral("找不到 ssh.exe。请安装 Windows OpenSSH Client。"));
        return;
    }
    if (m_server.host.isEmpty() || m_server.user.isEmpty()) {
        m_status->setText(QStringLiteral("server 缺少 host/user，请先编辑 server。"));
        return;
    }
    QApplication::setOverrideCursor(Qt::WaitCursor);
    const QString cmd = remoteCd(m_path->text()) +
        QStringLiteral(" && pwd && LC_ALL=C ls -1p");
    QProcess proc;
    proc.setProgram(ssh);
    proc.setArguments(sshtools::connectionArgs(m_server, false)
                      + QStringList{QStringLiteral("%1@%2").arg(m_server.user, m_server.host),
                                    cmd});
    proc.start();
    if (!proc.waitForStarted(5000)) {
        QApplication::restoreOverrideCursor();
        m_status->setText(QStringLiteral("无法启动 ssh：%1").arg(proc.errorString()));
        return;
    }
    if (!proc.waitForFinished(20000)) {
        proc.kill();
        proc.waitForFinished(1000);
        QApplication::restoreOverrideCursor();
        m_status->setText(QStringLiteral("ssh 连接超时。检查 host/port/key/网络。"));
        return;
    }
    QApplication::restoreOverrideCursor();
    const QString out = QString::fromUtf8(proc.readAllStandardOutput());
    const QString err = QString::fromUtf8(proc.readAllStandardError()).trimmed();
    if (proc.exitStatus() != QProcess::NormalExit || proc.exitCode() != 0) {
        m_status->setText(QStringLiteral("读取失败：%1").arg(
            err.isEmpty() ? QStringLiteral("ssh exit %1").arg(proc.exitCode()) : err));
        return;
    }
    QStringList lines = out.split(QLatin1Char('\n'), Qt::SkipEmptyParts);
    if (lines.isEmpty()) {
        m_status->setText(QStringLiteral("远程目录没有输出。"));
        return;
    }
    const QString pwd = lines.takeFirst().trimmed();
    m_path->setText(pwd);
    m_list->clear();
    const QString parent = sshtools::remoteParent(pwd);
    if (parent != pwd) {
        auto *up = new QListWidgetItem(QStringLiteral("../"));
        up->setData(Qt::UserRole, parent);
        m_list->addItem(up);
    }
    int dirs = 0;
    for (QString line : lines) {
        line = line.trimmed();
        if (line.isEmpty() || line == QStringLiteral("./") || line == QStringLiteral("../") ||
            !line.endsWith(QLatin1Char('/')))
            continue;
        const QString name = line.chopped(1);
        if (name.isEmpty() || name == QStringLiteral("."))
            continue;
        auto *item = new QListWidgetItem(
            theme::icon(QStringLiteral("folder"), QColor("#7cc7e8"), 14), name);
        item->setData(Qt::UserRole, sshtools::remoteJoin(pwd, name));
        m_list->addItem(item);
        ++dirs;
    }
    m_status->setText(QStringLiteral("当前：%1（%2 个子目录）").arg(pwd).arg(dirs));
}

void RemoteFolderDialog::enterItem()
{
    auto *item = m_list->currentItem();
    if (!item)
        return;
    const QString path = item->data(Qt::UserRole).toString();
    if (path.isEmpty())
        return;
    m_path->setText(path);
    refresh();
}

void RemoteFolderDialog::goUp()
{
    m_path->setText(sshtools::remoteParent(m_path->text()));
    refresh();
}

void RemoteFolderDialog::useCurrent()
{
    const QString path = m_path->text().trimmed();
    if (path.isEmpty() || path == QStringLiteral(".")) {
        QMessageBox::warning(this, QStringLiteral("选择远程目录"),
                             QStringLiteral("请进入一个具体的远程目录。"));
        return;
    }
    m_selected = path;
    QDialog::accept();
}
