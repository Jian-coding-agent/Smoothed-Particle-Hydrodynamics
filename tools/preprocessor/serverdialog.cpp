#include "serverdialog.h"

#include "theme.h"
#include "uihelpers.h"

#include <QComboBox>
#include <QDialogButtonBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QFrame>
#include <QHBoxLayout>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QRegularExpression>
#include <QScrollArea>
#include <QSpinBox>
#include <QVBoxLayout>
#include <QWidget>

#include <algorithm>

ServerDialog::ServerDialog(const ServerInfo &server, QWidget *parent)
    : QDialog(parent)
    , m_result(server)
{
    setWindowTitle(QStringLiteral("计算服务器"));
    setModal(true);
    resize(700, 780);

    auto *outer = new QVBoxLayout(this);
    outer->setContentsMargins(16, 14, 16, 14);
    outer->setSpacing(8);
    auto *scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    scroll->setStyleSheet(QStringLiteral(
        "QScrollArea { background: transparent; }"
        "QScrollArea > QWidget > QWidget { background: transparent; }"));
    auto *content = new QWidget;
    auto *root = new QVBoxLayout(content);
    root->setContentsMargins(0, 0, 6, 0);
    root->setSpacing(10);
    scroll->setWidget(content);
    outer->addWidget(scroll, 1);

    auto *heading = ui::label(QStringLiteral("计算服务器"), QStringLiteral("section"));
    root->addWidget(heading);
    auto *subtitle = ui::label(
        QStringLiteral("每个 simulation 记录自己的计算目标；密码不会写入 JSON。"),
        QStringLiteral("tiny"));
    subtitle->setWordWrap(true);
    root->addWidget(subtitle);

    auto *connection = new ui::Card(QStringLiteral("连接"));
    auto *cf = new QFormLayout;
    cf->setContentsMargins(0, 0, 0, 0);
    cf->setHorizontalSpacing(12);
    cf->setVerticalSpacing(7);
    cf->setLabelAlignment(Qt::AlignLeft | Qt::AlignVCenter);
    cf->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);

    m_name = new QLineEdit(server.name);
    m_name->setPlaceholderText(QStringLiteral("local / gpu-4090 / cluster-a"));
    m_mode = new QComboBox;
    m_mode->addItem(QStringLiteral("本地"), QStringLiteral("local"));
    m_mode->addItem(QStringLiteral("SSH"), QStringLiteral("ssh"));
    m_host = new QLineEdit(server.host);
    m_host->setPlaceholderText(QStringLiteral("gpu01.example.com"));
    m_port = new QSpinBox;
    m_port->setRange(1, 65535);
    m_port->setValue(server.port > 0 ? server.port : 22);
    m_port->setAlignment(Qt::AlignRight);
    m_user = new QLineEdit(server.user);
    m_user->setPlaceholderText(QStringLiteral("登录用户名"));
    m_key = new QLineEdit(server.sshKey);
    m_key->setPlaceholderText(QStringLiteral("可选：私钥路径；留空使用 ssh agent"));
    auto *keyRowWidget = new QWidget;
    auto *keyRow = new QHBoxLayout(keyRowWidget);
    keyRow->setContentsMargins(0, 0, 0, 0);
    keyRow->setSpacing(6);
    keyRow->addWidget(m_key, 1);
    m_keyBrowse = new QPushButton(QStringLiteral("浏览…"));
    m_keyBrowse->setProperty("role", "mini");
    keyRow->addWidget(m_keyBrowse);
    m_workdir = new QLineEdit(server.workdir);
    m_workdir->setPlaceholderText(QStringLiteral("/data/sph/cases/8hole_gate/baseline"));

    auto addRow = [cf](const QString &text, QWidget *w) {
        auto *l = ui::label(text, QStringLiteral("dim"));
        l->setMinimumWidth(78);
        cf->addRow(l, w);
    };
    addRow(QStringLiteral("名称"), m_name);
    addRow(QStringLiteral("模式"), m_mode);
    addRow(QStringLiteral("Host"), m_host);
    addRow(QStringLiteral("Port"), m_port);
    addRow(QStringLiteral("User"), m_user);
    addRow(QStringLiteral("私钥"), keyRowWidget);
    addRow(QStringLiteral("工作目录"), m_workdir);
    connection->addLayout(cf);
    root->addWidget(connection);

    auto *job = new ui::Card(QStringLiteral("求解器与提交"));
    auto *jf = new QFormLayout;
    jf->setContentsMargins(0, 0, 0, 0);
    jf->setHorizontalSpacing(12);
    jf->setVerticalSpacing(7);
    jf->setLabelAlignment(Qt::AlignLeft | Qt::AlignVCenter);
    jf->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);

    m_localSolver = new QLineEdit(server.localSolver);
    m_localSolver->setPlaceholderText(QStringLiteral("要上传的本地 solver，例如 build/sph_cuda_linux"));
    m_solver = new QLineEdit(server.solver);
    m_solver->setPlaceholderText(QStringLiteral("远程 solver 路径/文件名，例如 ./sph_cuda 或 /opt/sph/bin/sph_cuda"));
    m_solverArgs = new QLineEdit(server.solverArgs);
    m_solverArgs->setPlaceholderText(QStringLiteral("--fp32"));
    m_launcher = new QComboBox;
    m_launcher->addItem(QStringLiteral("直接运行"), QStringLiteral("direct"));
    m_launcher->addItem(QStringLiteral("Slurm"), QStringLiteral("slurm"));
    m_launcher->addItem(QStringLiteral("PBS"), QStringLiteral("pbs"));
    m_launcher->addItem(QStringLiteral("自定义"), QStringLiteral("custom"));
    m_partition = new QLineEdit(server.partition);
    m_partition->setPlaceholderText(QStringLiteral("gpu / batch"));
    m_account = new QLineEdit(server.account);
    m_account->setPlaceholderText(QStringLiteral("项目 account（可选）"));
    m_submitArgs = new QLineEdit(server.submitArgs);
    m_submitArgs->setPlaceholderText(QStringLiteral("--gres=gpu:1 --time=01:00:00"));
    m_env = new QPlainTextEdit;
    m_env->setPlaceholderText(QStringLiteral("SPH_PRECISION=fp32\nCUDA_VISIBLE_DEVICES=0"));
    m_env->setTabChangesFocus(true);
    m_env->setFixedHeight(66);
    m_notes = new QPlainTextEdit(server.notes);
    m_notes->setPlaceholderText(QStringLiteral("备注：队列、GPU 型号、数据盘等"));
    m_notes->setTabChangesFocus(true);
    m_notes->setFixedHeight(48);

    auto addJobRow = [jf](const QString &text, QWidget *w) {
        auto *l = ui::label(text, QStringLiteral("dim"));
        l->setMinimumWidth(78);
        jf->addRow(l, w);
    };
    auto *localSolverRow = new QWidget;
    auto *localSolverLay = new QHBoxLayout(localSolverRow);
    localSolverLay->setContentsMargins(0, 0, 0, 0);
    localSolverLay->setSpacing(6);
    localSolverLay->addWidget(m_localSolver, 1);
    auto *localSolverBrowse = new QPushButton(QStringLiteral("浏览…"));
    localSolverBrowse->setProperty("role", "mini");
    localSolverLay->addWidget(localSolverBrowse);
    addJobRow(QStringLiteral("本地 solver"), localSolverRow);
    addJobRow(QStringLiteral("远程 solver"), m_solver);
    addJobRow(QStringLiteral("参数"), m_solverArgs);
    addJobRow(QStringLiteral("Launcher"), m_launcher);
    addJobRow(QStringLiteral("Partition"), m_partition);
    addJobRow(QStringLiteral("Account"), m_account);
    addJobRow(QStringLiteral("提交参数"), m_submitArgs);
    addJobRow(QStringLiteral("环境变量"), m_env);
    addJobRow(QStringLiteral("备注"), m_notes);
    job->addLayout(jf);
    root->addWidget(job);

    auto *hint = ui::label(
        QStringLiteral("SSH 使用系统 ssh agent 或私钥路径；这里不保存密码。"
                       "当前版本只记录服务器信息，不会自动提交远程任务。"),
        QStringLiteral("tiny"));
    hint->setWordWrap(true);
    root->addWidget(hint);

    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Save | QDialogButtonBox::Cancel);
    buttons->button(QDialogButtonBox::Save)->setText(QStringLiteral("保存"));
    buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("取消"));
    connect(buttons, &QDialogButtonBox::accepted, this, &ServerDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    outer->addWidget(buttons);

    m_mode->setCurrentIndex(std::max(0, m_mode->findData(server.mode)));
    m_launcher->setCurrentIndex(std::max(0, m_launcher->findData(server.launcher)));

    QStringList envLines;
    for (auto it = server.env.begin(); it != server.env.end(); ++it)
        envLines << QStringLiteral("%1=%2").arg(it.key(), it.value().toString());
    m_env->setPlainText(envLines.join(QLatin1Char('\n')));

    connect(m_mode, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this] { updateMode(); });
    connect(m_launcher, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this] { updateLauncher(); });
    connect(m_keyBrowse, &QPushButton::clicked, this, &ServerDialog::browseKey);
    connect(localSolverBrowse, &QPushButton::clicked, this, [this] {
        const QString fn = QFileDialog::getOpenFileName(
            this, QStringLiteral("选择要上传的 solver"), m_localSolver->text(),
            QStringLiteral("可执行文件 (*.exe *.bin *);;所有文件 (*)"));
        if (!fn.isEmpty())
            m_localSolver->setText(fn);
    });

    updateMode();
    updateLauncher();
}

void ServerDialog::updateMode()
{
    const bool ssh = m_mode->currentData().toString() == QStringLiteral("ssh");
    for (QWidget *w : {static_cast<QWidget *>(m_host), static_cast<QWidget *>(m_port),
                       static_cast<QWidget *>(m_user), static_cast<QWidget *>(m_key),
                       static_cast<QWidget *>(m_keyBrowse)})
        w->setEnabled(ssh);
    m_host->setPlaceholderText(ssh ? QStringLiteral("gpu01.example.com")
                                   : QStringLiteral("仅 SSH 模式使用"));
    m_key->setPlaceholderText(ssh ? QStringLiteral("可选：私钥路径；留空使用 ssh agent")
                                  : QStringLiteral("仅 SSH 模式使用"));
}

void ServerDialog::updateLauncher()
{
    const bool scheduler = m_launcher->currentData().toString() != QStringLiteral("direct");
    m_partition->setEnabled(scheduler);
    m_account->setEnabled(scheduler);
    m_submitArgs->setEnabled(scheduler);
    m_partition->setPlaceholderText(scheduler ? QStringLiteral("gpu / batch")
                                              : QStringLiteral("仅调度器模式使用"));
    m_submitArgs->setPlaceholderText(
        scheduler ? QStringLiteral("--gres=gpu:1 --time=01:00:00")
                  : QStringLiteral("仅调度器模式使用"));
}

void ServerDialog::browseKey()
{
    const QString fn = QFileDialog::getOpenFileName(
        this, QStringLiteral("选择 SSH 私钥"), m_key->text(),
        QStringLiteral("所有文件 (*)"));
    if (!fn.isEmpty())
        m_key->setText(fn);
}

void ServerDialog::accept()
{
    ServerInfo s = m_result;
    s.name = m_name->text().trimmed();
    s.mode = m_mode->currentData().toString();
    s.host = m_host->text().trimmed();
    s.port = m_port->value();
    s.user = m_user->text().trimmed();
    s.sshKey = m_key->text().trimmed();
    s.workdir = m_workdir->text().trimmed();
    s.localSolver = m_localSolver->text().trimmed();
    s.solver = m_solver->text().trimmed();
    s.solverArgs = m_solverArgs->text().trimmed();
    s.launcher = m_launcher->currentData().toString();
    s.partition = m_partition->text().trimmed();
    s.account = m_account->text().trimmed();
    s.submitArgs = m_submitArgs->text().trimmed();
    s.notes = m_notes->toPlainText().trimmed();

    QJsonObject env;
    const QStringList lines = m_env->toPlainText().split(QLatin1Char('\n'));
    for (int i = 0; i < lines.size(); ++i) {
        const QString line = lines[i].trimmed();
        if (line.isEmpty() || line.startsWith(QLatin1Char('#')))
            continue;
        const int eq = line.indexOf(QLatin1Char('='));
        if (eq <= 0) {
            QMessageBox::warning(this, QStringLiteral("环境变量格式错误"),
                                 QStringLiteral("第 %1 行应为 KEY=VALUE：%2").arg(i + 1).arg(line));
            return;
        }
        const QString key = line.left(eq).trimmed();
        if (key.contains(QRegularExpression(QStringLiteral("\\s")))) {
            QMessageBox::warning(this, QStringLiteral("环境变量格式错误"),
                                 QStringLiteral("变量名不能包含空白：%1").arg(key));
            return;
        }
        env.insert(key, line.mid(eq + 1).trimmed());
    }
    s.env = env;

    QString error;
    if (!s.validate(&error)) {
        QMessageBox::warning(this, QStringLiteral("服务器信息不完整"), error);
        return;
    }
    m_result = s;
    QDialog::accept();
}
