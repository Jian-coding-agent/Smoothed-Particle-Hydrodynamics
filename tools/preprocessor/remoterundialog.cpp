#include "remoterundialog.h"

#include "remotefolderdialog.h"
#include "sshtools.h"
#include "theme.h"
#include "uihelpers.h"

#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QRegularExpression>
#include <QVBoxLayout>
#include <QtEndian>

namespace {

bool deckHasFluid(const QString &path, QString *error)
{
    if (!path.endsWith(QStringLiteral(".sphbin"), Qt::CaseInsensitive))
        return true;
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly) || file.size() < 40)
        return true; // the generator/scp will report the real file error
    const QByteArray header = file.read(40);
    if (!header.startsWith("SPHBIN"))
        return true;
    const quint32 fluid = qFromLittleEndian<quint32>(
        reinterpret_cast<const uchar *>(header.constData() + 20));
    if (fluid == 0) {
        if (error)
            *error = QStringLiteral("这个 .sphbin 的 ntotal=0，没有流体粒子；"
                                    "请先重新生成 deck，不要上传空 deck。");
        return false;
    }
    return true;
}

} // namespace

RemoteRunDialog::RemoteRunDialog(const ServerInfo &server, const QString &deckPath,
                                 QWidget *parent)
    : QDialog(parent)
    , m_server(server)
    , m_deckPath(deckPath)
    , m_remoteDir(server.workdir)
    , m_remoteSolver(server.solver)
    , m_localSolver(server.localSolver)
{
    if (!m_localSolver.isEmpty())
        m_remoteSolver = QFileInfo(m_localSolver).fileName();
    if (m_remoteSolver.isEmpty())
        m_remoteSolver = QStringLiteral("sph_cuda");
    if (m_deckPath.isEmpty() && !server.workdir.isEmpty())
        m_deckPath.clear();

    m_proc.setProcessChannelMode(QProcess::MergedChannels);
    connect(&m_proc, &QProcess::readyRead, this, &RemoteRunDialog::onProcessOutput);
    connect(&m_proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this, &RemoteRunDialog::onProcessFinished);

    buildUi();
}

RemoteRunDialog::~RemoteRunDialog()
{
    if (m_proc.state() != QProcess::NotRunning)
        m_proc.kill();
    if (!m_scriptPath.isEmpty())
        QFile::remove(m_scriptPath);
}

QString RemoteRunDialog::remotePath(const QString &name) const
{
    return sshtools::remoteJoin(m_remoteDir, name);
}

void RemoteRunDialog::buildUi()
{
    setWindowTitle(QStringLiteral("远程运行"));
    setModal(true);
    resize(820, 800);

    auto *root = new QVBoxLayout(this);
    root->setContentsMargins(16, 14, 16, 14);
    root->setSpacing(9);
    root->addWidget(ui::label(QStringLiteral("远程运行"), QStringLiteral("section")));
    m_serverLabel = ui::label({}, QStringLiteral("tiny"));
    m_serverLabel->setWordWrap(true);
    root->addWidget(m_serverLabel);
    m_serverLabel->setText(QStringLiteral("%1@%2:%3 · launcher %4 · 使用 OpenSSH key/agent")
                               .arg(m_server.user, m_server.host)
                               .arg(m_server.port)
                               .arg(m_server.launcher));

    auto *remote = new ui::Card(QStringLiteral("远程目录"));
    auto *remoteRow = new QHBoxLayout;
    remoteRow->setContentsMargins(0, 0, 0, 0);
    remoteRow->setSpacing(6);
    m_remoteDirEdit = new QLineEdit(m_remoteDir);
    m_remoteDirEdit->setPlaceholderText(QStringLiteral("先点“浏览远程…”选择 /data/sph/run"));
    remoteRow->addWidget(m_remoteDirEdit, 1);
    m_remoteBrowse = new QPushButton(QStringLiteral("浏览远程…"));
    m_remoteBrowse->setProperty("role", "mini");
    remoteRow->addWidget(m_remoteBrowse);
    remote->addLayout(remoteRow);
    remote->add(ui::label(
        QStringLiteral("先在这里选远程文件夹；上传的 deck/solver 会放到该目录，run_sph.sh 也在那里生成。"),
        QStringLiteral("tiny")));
    root->addWidget(remote);

    auto *files = new ui::Card(QStringLiteral("要上传的文件"));
    auto *deckRow = new QHBoxLayout;
    deckRow->setContentsMargins(0, 0, 0, 0);
    deckRow->setSpacing(6);
    m_deckEdit = new QLineEdit(m_deckPath);
    m_deckEdit->setPlaceholderText(QStringLiteral("input.sphbin"));
    deckRow->addWidget(m_deckEdit, 1);
    m_deckBrowse = new QPushButton(QStringLiteral("浏览…"));
    m_deckBrowse->setProperty("role", "mini");
    deckRow->addWidget(m_deckBrowse);
    auto *deckWidget = new QWidget;
    deckWidget->setLayout(deckRow);
    files->add(ui::labelled(QStringLiteral("二进制 deck"), deckWidget));
    auto *solverRow = new QHBoxLayout;
    solverRow->setContentsMargins(0, 0, 0, 0);
    solverRow->setSpacing(6);
    m_localSolverEdit = new QLineEdit(m_localSolver);
    m_localSolverEdit->setPlaceholderText(
        QStringLiteral("留空则使用服务器上已有的远程 solver"));
    solverRow->addWidget(m_localSolverEdit, 1);
    m_solverBrowse = new QPushButton(QStringLiteral("浏览…"));
    m_solverBrowse->setProperty("role", "mini");
    solverRow->addWidget(m_solverBrowse);
    auto *solverWidget = new QWidget;
    solverWidget->setLayout(solverRow);
    files->add(ui::labelled(QStringLiteral("本地 solver"), solverWidget));
    root->addWidget(files);

    auto *run = new ui::Card(QStringLiteral("运行参数"));
    m_remoteSolverEdit = new QLineEdit(m_remoteSolver);
    m_remoteSolverEdit->setPlaceholderText(QStringLiteral("sph_cuda 或 /opt/sph/bin/sph_cuda"));
    m_argsEdit = new QLineEdit(m_server.solverArgs);
    m_argsEdit->setPlaceholderText(QStringLiteral("--fp32"));
    run->add(ui::labelled(QStringLiteral("远程 solver"), m_remoteSolverEdit));
    run->add(ui::labelled(QStringLiteral("solver 参数"), m_argsEdit));
    m_status = ui::label(QStringLiteral("等待开始"), QStringLiteral("tiny"));
    m_status->setWordWrap(true);
    run->add(m_status);
    root->addWidget(run);

    auto *logCard = new ui::Card(QStringLiteral("上传 / 运行日志"));
    m_log = new QPlainTextEdit;
    m_log->setReadOnly(true);
    m_log->setMinimumHeight(170);
    logCard->add(m_log);
    root->addWidget(logCard, 1);

    auto *buttons = new QHBoxLayout;
    buttons->setContentsMargins(0, 0, 0, 0);
    buttons->setSpacing(8);
    m_runButton = new QPushButton(QStringLiteral("上传并运行"));
    m_runButton->setProperty("role", "primary");
    m_runButton->setMinimumWidth(130);
    m_closeButton = new QPushButton(QStringLiteral("关闭"));
    m_closeButton->setProperty("role", "mini");
    buttons->addWidget(m_runButton);
    buttons->addWidget(m_closeButton);
    buttons->addStretch(1);
    root->addLayout(buttons);

    connect(m_remoteBrowse, &QPushButton::clicked, this, &RemoteRunDialog::browseRemote);
    connect(m_deckBrowse, &QPushButton::clicked, this, &RemoteRunDialog::browseDeck);
    connect(m_solverBrowse, &QPushButton::clicked, this, &RemoteRunDialog::browseSolver);
    connect(m_runButton, &QPushButton::clicked, this, &RemoteRunDialog::startRun);
    connect(m_closeButton, &QPushButton::clicked, this, [this] {
        if (m_running) {
            if (QMessageBox::question(this, QStringLiteral("停止远程运行"),
                                      QStringLiteral("远程进程/上传还在进行，确定停止本地 SSH 会话吗？\n"
                                                     "远程作业可能继续运行。"),
                                      QMessageBox::Yes | QMessageBox::No, QMessageBox::No)
                == QMessageBox::Yes) {
                m_proc.kill();
                m_running = false;
            } else {
                return;
            }
        }
        accept();
    });
}

void RemoteRunDialog::browseRemote()
{
    ServerInfo s = m_server;
    s.workdir = m_remoteDirEdit->text().trimmed();
    RemoteFolderDialog dlg(s, s.workdir, this);
    if (dlg.exec() == QDialog::Accepted) {
        m_remoteDirEdit->setText(dlg.selectedPath());
        m_status->setText(QStringLiteral("已选择远程目录：%1").arg(dlg.selectedPath()));
    }
}

void RemoteRunDialog::browseDeck()
{
    const QString fn = QFileDialog::getOpenFileName(
        this, QStringLiteral("选择二进制 deck"), m_deckEdit->text(),
        QStringLiteral("SPHBIN (*.sphbin);;所有文件 (*)"));
    if (!fn.isEmpty())
        m_deckEdit->setText(fn);
}

void RemoteRunDialog::browseSolver()
{
    const QString fn = QFileDialog::getOpenFileName(
        this, QStringLiteral("选择要上传的 solver"), m_localSolverEdit->text(),
        QStringLiteral("可执行文件 (*.exe *.bin *);;所有文件 (*)"));
    if (fn.isEmpty())
        return;
    m_localSolverEdit->setText(fn);
    m_remoteSolverEdit->setText(QFileInfo(fn).fileName());
}

void RemoteRunDialog::syncServer()
{
    m_server.workdir = m_remoteDirEdit->text().trimmed();
    m_server.localSolver = m_localSolverEdit->text().trimmed();
    m_server.solver = m_remoteSolverEdit->text().trimmed();
    m_server.solverArgs = m_argsEdit->text().trimmed();
}

void RemoteRunDialog::setRunning(bool running)
{
    m_running = running;
    for (QWidget *w : {static_cast<QWidget *>(m_remoteDirEdit),
                       static_cast<QWidget *>(m_deckEdit),
                       static_cast<QWidget *>(m_localSolverEdit),
                       static_cast<QWidget *>(m_remoteSolverEdit),
                       static_cast<QWidget *>(m_argsEdit),
                       static_cast<QWidget *>(m_remoteBrowse),
                       static_cast<QWidget *>(m_deckBrowse),
                       static_cast<QWidget *>(m_solverBrowse)})
        w->setEnabled(!running);
    m_runButton->setEnabled(!running);
    m_runButton->setText(running ? QStringLiteral("运行中…") : QStringLiteral("上传并运行"));
    m_closeButton->setText(running ? QStringLiteral("取消") : QStringLiteral("关闭"));
}

void RemoteRunDialog::startRun()
{
    syncServer();
    QString error;
    if (m_server.mode != QStringLiteral("ssh")) {
        fail(QStringLiteral("当前 server 不是 SSH 模式，先编辑 server 并切到 SSH。"));
        return;
    }
    if (m_server.host.isEmpty() || m_server.user.isEmpty()) {
        fail(QStringLiteral("server 缺少 host/user。"));
        return;
    }
    if (m_server.port < 1 || m_server.port > 65535) {
        fail(QStringLiteral("server port 无效。"));
        return;
    }
    m_remoteDir = m_remoteDirEdit->text().trimmed();
    if (!m_remoteDir.startsWith(QLatin1Char('/'))) {
        fail(QStringLiteral("远程目录请使用绝对路径（/...）。可以先点“浏览远程…”选择。"));
        return;
    }
    m_deckPath = m_deckEdit->text().trimmed();
    m_boundaryPath = m_deckPath + QStringLiteral(".bc.json");
    if (!QFileInfo::exists(m_boundaryPath))
        m_boundaryPath.clear();
    if (!QFileInfo::exists(m_deckPath)) {
        fail(QStringLiteral("deck 不存在：%1\n先在“生成 deck”里生成 .sphbin。").arg(m_deckPath));
        return;
    }
    QString deckError;
    if (!deckHasFluid(m_deckPath, &deckError)) {
        fail(deckError);
        return;
    }
    m_localSolver = m_localSolverEdit->text().trimmed();
    if (!m_localSolver.isEmpty() && !QFileInfo::exists(m_localSolver)) {
        fail(QStringLiteral("本地 solver 不存在：%1").arg(m_localSolver));
        return;
    }
    m_remoteSolver = m_remoteSolverEdit->text().trimmed();
    if (m_remoteSolver.isEmpty()) {
        fail(QStringLiteral("远程 solver 不能为空。"));
        return;
    }
    if (!m_localSolver.isEmpty() && !sshtools::validFileName(m_remoteSolver)) {
        fail(QStringLiteral("上传 solver 时，远程 solver 必须是文件名（不能带 /）。"));
        return;
    }
    if (!sshtools::validFileName(QFileInfo(m_deckPath).fileName())) {
        fail(QStringLiteral("deck 文件名只能包含字母、数字、点、下划线和短横线。"));
        return;
    }
    if (sshtools::findTool(QStringLiteral("ssh")).isEmpty() ||
        sshtools::findTool(QStringLiteral("scp")).isEmpty()) {
        fail(QStringLiteral("找不到 ssh/scp。请安装 Windows OpenSSH Client，并确保在 PATH 中。"));
        return;
    }
    const QString script = buildScript(&error);
    if (!error.isEmpty()) {
        fail(error);
        return;
    }
    m_scriptPath = QDir::temp().filePath(
        QStringLiteral("sph_remote_run_%1.sh").arg(QCoreApplication::applicationPid()));
    QFile f(m_scriptPath);
    if (!f.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        fail(QStringLiteral("无法创建本地运行脚本：%1").arg(f.errorString()));
        return;
    }
    f.write(script.toUtf8());
    f.close();

    m_log->clear();
    appendLog(QStringLiteral("server: %1@%2:%3").arg(m_server.user, m_server.host)
                  .arg(m_server.port));
    appendLog(QStringLiteral("remote: %1").arg(m_remoteDir));
    appendLog(QStringLiteral("deck: %1").arg(m_deckPath));
    appendLog(m_boundaryPath.isEmpty()
                  ? QStringLiteral("boundaries: none")
                  : QStringLiteral("boundaries: %1").arg(m_boundaryPath));
    appendLog(QStringLiteral("solver: %1").arg(
        m_localSolver.isEmpty() ? m_remoteSolver
                                : QStringLiteral("%1 → %2").arg(m_localSolver, m_remoteSolver)));
    setRunning(true);
    startStep(Step::Mkdir);
}

void RemoteRunDialog::startStep(Step step)
{
    m_step = step;
    const QString ssh = sshtools::findTool(QStringLiteral("ssh"));
    const QString scp = sshtools::findTool(QStringLiteral("scp"));
    QString program;
    QStringList args;
    const QString userHost = QStringLiteral("%1@%2").arg(m_server.user, m_server.host);
    const QString deckName = QFileInfo(m_deckPath).fileName();

    if (step == Step::Mkdir) {
        program = ssh;
        args = sshtools::connectionArgs(m_server, false) << userHost
             << (QStringLiteral("mkdir -p ") + sshtools::shellQuote(m_remoteDir));
        appendLog(QStringLiteral("mkdir %1").arg(m_remoteDir));
    } else if (step == Step::Deck) {
        program = scp;
        args = sshtools::connectionArgs(m_server, true)
             << m_deckPath << sshtools::target(m_server, remotePath(deckName));
        appendLog(QStringLiteral("upload deck %1").arg(deckName));
    } else if (step == Step::Boundary) {
        program = scp;
        const QString bcName = deckName + QStringLiteral(".bc.json");
        args = sshtools::connectionArgs(m_server, true)
             << m_boundaryPath << sshtools::target(m_server, remotePath(bcName));
        appendLog(QStringLiteral("upload boundaries %1").arg(bcName));
    } else if (step == Step::Solver) {
        program = scp;
        args = sshtools::connectionArgs(m_server, true)
             << m_localSolver << sshtools::target(m_server, remotePath(m_remoteSolver));
        appendLog(QStringLiteral("upload solver %1").arg(m_remoteSolver));
    } else if (step == Step::Script) {
        program = scp;
        args = sshtools::connectionArgs(m_server, true)
             << m_scriptPath << sshtools::target(m_server, remotePath(QStringLiteral("run_sph.sh")));
        appendLog(QStringLiteral("upload run_sph.sh"));
    } else if (step == Step::Run) {
        program = ssh;
        args = sshtools::connectionArgs(m_server, false) << userHost << runCommand();
        appendLog(QStringLiteral("run: %1").arg(runCommand()));
    } else {
        return;
    }

    m_proc.setProgram(program);
    m_proc.setArguments(args);
    m_proc.start();
    if (!m_proc.waitForStarted(5000)) {
        fail(QStringLiteral("无法启动 %1：%2").arg(program, m_proc.errorString()));
    }
}

void RemoteRunDialog::onProcessOutput()
{
    const QByteArray data = m_proc.readAll();
    if (!data.isEmpty())
        appendLog(QString::fromUtf8(data).trimmed());
}

void RemoteRunDialog::onProcessFinished(int exitCode, QProcess::ExitStatus status)
{
    onProcessOutput();
    if (status != QProcess::NormalExit || exitCode != 0) {
        fail(QStringLiteral("步骤失败（exit %1）：%2")
                 .arg(exitCode)
                 .arg(m_proc.errorString().isEmpty() ? QStringLiteral("ssh/scp 返回非零")
                                                     : m_proc.errorString()));
        return;
    }
    nextStep(m_step);
}

void RemoteRunDialog::nextStep(Step justFinished)
{
    switch (justFinished) {
    case Step::Mkdir:
        startStep(Step::Deck);
        break;
    case Step::Deck:
        if (!m_boundaryPath.isEmpty())
            startStep(Step::Boundary);
        else if (!m_localSolver.isEmpty())
            startStep(Step::Solver);
        else
            startStep(Step::Script);
        break;
    case Step::Boundary:
        if (!m_localSolver.isEmpty())
            startStep(Step::Solver);
        else
            startStep(Step::Script);
        break;
    case Step::Solver:
        startStep(Step::Script);
        break;
    case Step::Script:
        startStep(Step::Run);
        break;
    case Step::Run:
        setRunning(false);
        if (m_server.launcher == QStringLiteral("direct") ||
            m_server.launcher == QStringLiteral("custom")) {
            m_status->setText(QStringLiteral("远程计算结束（exit %1）。").arg(m_proc.exitCode()));
        } else {
            m_status->setText(QStringLiteral("作业已提交，见上方调度器输出。"));
        }
        appendLog(QStringLiteral("done."));
        break;
    default:
        break;
    }
}

void RemoteRunDialog::fail(const QString &message)
{
    setRunning(false);
    m_status->setText(message);
    appendLog(QStringLiteral("ERROR: ") + message);
    m_proc.kill();
}

void RemoteRunDialog::appendLog(const QString &text)
{
    if (text.trimmed().isEmpty())
        return;
    m_log->appendPlainText(QStringLiteral("[%1] %2")
                               .arg(QDateTime::currentDateTime().toString(QStringLiteral("HH:mm:ss")),
                                    text));
}

QString RemoteRunDialog::buildScript(QString *error) const
{
    const QString deckName = QFileInfo(m_deckPath).fileName();
    const QString solver = m_localSolver.isEmpty()
        ? m_remoteSolver
        : QStringLiteral("./") + m_remoteSolver;
    QStringList lines;
    lines << QStringLiteral("#!/bin/sh");
    lines << QStringLiteral("set -e");
    lines << QStringLiteral("if [ -n \"${SLURM_SUBMIT_DIR:-}\" ]; then cd \"$SLURM_SUBMIT_DIR\"; fi");
    lines << QStringLiteral("if [ -n \"${PBS_O_WORKDIR:-}\" ]; then cd \"$PBS_O_WORKDIR\"; fi");
    lines << QStringLiteral("if [ -z \"${SLURM_SUBMIT_DIR:-}\" ] && [ -z \"${PBS_O_WORKDIR:-}\" ]; then cd \"$(dirname \"$0\")\"; fi");
    for (auto it = m_server.env.begin(); it != m_server.env.end(); ++it) {
        static const QRegularExpression keyRe(QStringLiteral("^[A-Za-z_][A-Za-z0-9_]*$"));
        if (!keyRe.match(it.key()).hasMatch()) {
            if (error) *error = QStringLiteral("环境变量名无效：%1").arg(it.key());
            return {};
        }
        lines << QStringLiteral("export %1=%2")
                     .arg(it.key(), sshtools::shellQuote(it.value().toString()));
    }
    if (!m_localSolver.isEmpty())
        lines << QStringLiteral("chmod +x %1 2>/dev/null || true").arg(sshtools::shellQuote(solver));
    QString cmd = sshtools::shellQuote(solver) + QLatin1Char(' ') + sshtools::shellQuote(deckName);
    if (!m_server.solverArgs.trimmed().isEmpty())
        cmd += QLatin1Char(' ') + m_server.solverArgs.trimmed();
    lines << QStringLiteral("exec ") + cmd;
    return lines.join(QLatin1Char('\n')) + QLatin1Char('\n');
}

QString RemoteRunDialog::runCommand() const
{
    QString cd = QStringLiteral("cd ") + sshtools::shellQuote(m_remoteDir);
    const QString script = QStringLiteral("./run_sph.sh");
    if (m_server.launcher == QStringLiteral("slurm")) {
        QString cmd = QStringLiteral("sbatch");
        if (!m_server.partition.trimmed().isEmpty())
            cmd += QStringLiteral(" --partition=") + sshtools::shellQuote(m_server.partition.trimmed());
        if (!m_server.account.trimmed().isEmpty())
            cmd += QStringLiteral(" --account=") + sshtools::shellQuote(m_server.account.trimmed());
        if (!m_server.submitArgs.trimmed().isEmpty())
            cmd += QLatin1Char(' ') + m_server.submitArgs.trimmed();
        cmd += QLatin1Char(' ') + script;
        return cd + QStringLiteral(" && ") + cmd;
    }
    if (m_server.launcher == QStringLiteral("pbs")) {
        QString cmd = QStringLiteral("qsub");
        if (!m_server.partition.trimmed().isEmpty())
            cmd += QStringLiteral(" -q ") + sshtools::shellQuote(m_server.partition.trimmed());
        if (!m_server.account.trimmed().isEmpty())
            cmd += QStringLiteral(" -A ") + sshtools::shellQuote(m_server.account.trimmed());
        if (!m_server.submitArgs.trimmed().isEmpty())
            cmd += QLatin1Char(' ') + m_server.submitArgs.trimmed();
        cmd += QLatin1Char(' ') + script;
        return cd + QStringLiteral(" && ") + cmd;
    }
    return cd + QStringLiteral(" && sh ") + script;
}

void RemoteRunDialog::accept()
{
    if (m_running) {
        QMessageBox::warning(this, QStringLiteral("远程运行中"),
                             QStringLiteral("请先等待结束，或点“取消”停止本地 SSH 会话。"));
        return;
    }
    syncServer();
    QDialog::accept();
}

void RemoteRunDialog::reject()
{
    if (m_running) {
        if (QMessageBox::question(this, QStringLiteral("停止远程运行"),
                                  QStringLiteral("确定停止本地 SSH 会话吗？远程作业可能继续运行。"),
                                  QMessageBox::Yes | QMessageBox::No, QMessageBox::No)
            != QMessageBox::Yes)
            return;
        m_proc.kill();
    }
    QDialog::reject();
}
