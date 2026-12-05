#include "generatedialog.h"

#include "theme.h"
#include "uihelpers.h"

#include <QCloseEvent>
#include <QComboBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QProgressBar>
#include <QPushButton>
#include <QScrollBar>
#include <QSettings>
#include <QTextEdit>
#include <QToolButton>
#include <QUrl>
#include <QVBoxLayout>
#include <QDesktopServices>

#include <algorithm>
#include <cmath>

namespace {
QString escape(const QString &s) { return s.toHtmlEscaped(); }
}

DeckWorker::DeckWorker(const CaseModel &model, const GenerationOptions &options,
                       QObject *parent)
    : QObject(parent), m_model(model), m_options(options)
{
}

void DeckWorker::run()
{
    GenerationCallbacks cb;
    cb.log = [this](const QString &s) { emit logLine(s); };
    cb.warning = [this](const QString &s) { emit warningLine(s); };
    cb.progress = [this](int p, const QString &s) { emit progressChanged(p, s); };
    cb.cancelled = [this]() { return m_cancel.load(); };
    GenerationResult result;
    QString error;
    const bool ok = generateDeck(m_model, m_options, cb, &result, &error);
    if (ok) {
        emit finished(result);
    } else if (error == QStringLiteral("cancelled")) {
        emit cancelled();
    } else {
        emit failed(error);
    }
}

GenerateDialog::GenerateDialog(const CaseModel &model, QWidget *parent)
    : QDialog(parent), m_model(model)
{
    qRegisterMetaType<GenerationResult>("GenerationResult");
    setWindowTitle(QStringLiteral("生成粒子 deck"));
    setModal(true);
    resize(820, 700);
    setMinimumSize(700, 620);

    auto *root = new QVBoxLayout(this);
    root->setContentsMargins(18, 16, 18, 14);
    root->setSpacing(11);

    auto *head = new QHBoxLayout;
    head->setSpacing(11);
    auto *icon = new QLabel;
    icon->setPixmap(theme::icon(QStringLiteral("play"), QColor("#22b8e6"), 26).pixmap(26, 26));
    head->addWidget(icon);
    auto *titles = new QVBoxLayout;
    titles->setSpacing(1);
    titles->addWidget(ui::label(QStringLiteral("生成粒子 deck"), QStringLiteral("title")));
    titles->addWidget(ui::label(QStringLiteral("将几何体素化为 SPH 粒子，并写出求解器输入"),
                                QStringLiteral("dim")));
    head->addLayout(titles, 1);
    auto *close = ui::iconButton(QStringLiteral("close"), QStringLiteral("关闭"), 15);
    connect(close, &QToolButton::clicked, this, &GenerateDialog::cancelOrClose);
    head->addWidget(close);
    root->addLayout(head);

    auto *summaryCard = new ui::Card;
    m_summary = ui::label({}, QStringLiteral("dim"));
    m_summary->setTextFormat(Qt::RichText);
    m_summary->setWordWrap(true);
    summaryCard->add(m_summary);
    m_warn = ui::label({}, QStringLiteral("warn"));
    m_warn->setTextFormat(Qt::RichText);
    m_warn->setWordWrap(true);
    summaryCard->add(m_warn);
    root->addWidget(summaryCard);

    auto *form = new ui::Card(QStringLiteral("输出"));
    m_format = new QComboBox;
    m_format->addItem(QStringLiteral("SPH 二进制  ·  .sphbin（CUDA）"), QStringLiteral("sphbin"));
    m_format->addItem(QStringLiteral("文本 14 列  ·  .dat（CPU 参考实现）"), QStringLiteral("dat"));
    connect(m_format, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &GenerateDialog::formatChanged);
    form->add(ui::labelled(QStringLiteral("格式"), m_format));

    auto *pathRow = new QHBoxLayout;
    pathRow->setContentsMargins(0, 0, 0, 0);
    pathRow->setSpacing(6);
    m_path = new QLineEdit;
    m_path->setObjectName(QStringLiteral("outputPath"));
    pathRow->addWidget(m_path, 1);
    auto *browse = new QPushButton(QStringLiteral("浏览…"));
    connect(browse, &QPushButton::clicked, this, &GenerateDialog::browseOutput);
    pathRow->addWidget(browse);
    form->add(ui::labelled(QStringLiteral("输出文件"), [&] {
        auto *w = new QWidget;
        w->setLayout(pathRow);
        return w;
    }()));

    auto *params = new QHBoxLayout;
    params->setContentsMargins(0, 0, 0, 0);
    params->setSpacing(10);
    m_hsml = ui::spin(1e-5, 10, m_model.spacing, 6, QStringLiteral("m"));
    m_dt = ui::spin(1e-9, 1, 1e-5, 9, QStringLiteral("s"));
    auto addParam = [&](const QString &name, QDoubleSpinBox *s) {
        auto *block = new QVBoxLayout;
        block->setSpacing(2);
        block->addWidget(ui::label(name, QStringLiteral("tiny")));
        block->addWidget(s);
        params->addLayout(block, 1);
    };
    addParam(QStringLiteral("hsml"), m_hsml);
    addParam(QStringLiteral("dt"), m_dt);
    auto *paramWidget = new QWidget;
    paramWidget->setLayout(params);
    form->add(ui::labelled(QStringLiteral("头部参数"), paramWidget));
    m_hint = ui::label({}, QStringLiteral("tiny"));
    m_hint->setWordWrap(true);
    form->add(m_hint);
    connect(m_hsml, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
            this, [this](double) { updateHint(); });
    root->addWidget(form);

    auto *logHead = new QHBoxLayout;
    logHead->setSpacing(7);
    logHead->addWidget(ui::label(QStringLiteral("生成日志"), QStringLiteral("section")));
    logHead->addStretch(1);
    m_stage = ui::label(QStringLiteral("就绪"), QStringLiteral("tiny"));
    logHead->addWidget(m_stage);
    root->addLayout(logHead);
    m_progress = new QProgressBar;
    m_progress->setRange(0, 100);
    m_progress->setValue(0);
    root->addWidget(m_progress);
    m_log = new QTextEdit;
    m_log->setReadOnly(true);
    m_log->setAcceptRichText(true);
    m_log->setMinimumHeight(180);
    root->addWidget(m_log, 1);

    auto *foot = new QHBoxLayout;
    foot->setSpacing(7);
    m_openFolder = new QPushButton(QStringLiteral("打开输出目录"));
    m_openFolder->setEnabled(false);
    connect(m_openFolder, &QPushButton::clicked, this, &GenerateDialog::openFolder);
    foot->addWidget(m_openFolder);
    foot->addStretch(1);
    m_cancel = new QPushButton(QStringLiteral("取消"));
    connect(m_cancel, &QPushButton::clicked, this, &GenerateDialog::cancelOrClose);
    foot->addWidget(m_cancel);
    m_start = new QPushButton(QStringLiteral("开始生成"));
    m_start->setProperty("role", "primary");
    m_start->setIcon(theme::icon(QStringLiteral("play"), QColor("#06232e"), 15));
    connect(m_start, &QPushButton::clicked, this, &GenerateDialog::startGeneration);
    foot->addWidget(m_start);
    root->addLayout(foot);

    const QString last = QSettings(QStringLiteral("SPH"), QStringLiteral("SphPreProcessorCpp"))
                             .value(QStringLiteral("generate/lastPath")).toString();
    m_path->setText(last.isEmpty() ? defaultPath() : last);
    updateEstimate();
    updateWarnings();
    updateHint();
}

void GenerateDialog::setSuggestedOutput(const QString &path)
{
    if (path.isEmpty())
        return;
    m_path->setText(path);
    updateEstimate();
    updateWarnings();
    updateHint();
}

void GenerateDialog::setDeckDefaults(double hsml, double dt)
{
    if (hsml > 0)
        m_hsml->setValue(hsml);
    if (dt > 0)
        m_dt->setValue(dt);
    updateHint();
}

QString GenerateDialog::defaultPath() const
{
    const QString stem = m_model.path.isEmpty()
        ? QStringLiteral("input") : QFileInfo(m_model.path).completeBaseName();
    const QString folder = m_model.path.isEmpty()
        ? QDir::currentPath() : QFileInfo(m_model.path).absolutePath();
    return QDir(folder).filePath(stem + QStringLiteral("_deck.sphbin"));
}

void GenerateDialog::formatChanged()
{
    QFileInfo info(m_path->text());
    const QString want = m_format->currentData().toString() == QStringLiteral("sphbin")
        ? QStringLiteral(".sphbin") : QStringLiteral(".dat");
    if (info.suffix().toLower() != want.mid(1)) {
        QString base = info.completeBaseName();
        if (base.isEmpty())
            base = QStringLiteral("input");
        const QString dir = info.absolutePath().isEmpty() ? QDir::currentPath()
                                                          : info.absolutePath();
        m_path->setText(QDir(dir).filePath(base + want));
    }
    updateEstimate();
    updateWarnings();
}

void GenerateDialog::updateEstimate()
{
    const CaseStats st = m_model.stats();
    QString particles = CaseModel::formatCount(st.total);
    if (st.hasUnknown)
        particles += QStringLiteral(" + STL");
    m_summary->setText(QStringLiteral(
        "<span style='color:#d7e2ee;font-weight:600;'>%1 个部件</span>"
        "<span style='color:#849cb3;'> · 格点 </span>"
        "<span style='color:#22b8e6;'>%2</span>"
        "<span style='color:#849cb3;'> · 预计粒子 </span>"
        "<span style='color:#22b8e6;'>%3</span><br>"
        "<span style='color:#849cb3;'>流体 </span><span style='color:#38bdf8;'>%4</span>"
        "<span style='color:#849cb3;'>  弹性体 </span><span style='color:#f59e0b;'>%5</span>"
        "<span style='color:#849cb3;'>  刚性壁 </span><span style='color:#94a3b8;'>%6</span>")
        .arg(m_model.parts.size())
        .arg(CaseModel::formatCount(st.latticeCells))
        .arg(st.hasUnknown ? QStringLiteral("待体素化") : particles)
        .arg(CaseModel::formatCount(st.fluid),
             CaseModel::formatCount(st.elastic),
             CaseModel::formatCount(st.rigid)));
    const qint64 bytes = st.hasUnknown ? 0 : st.total * 14 * 8;
    m_path->setToolTip(st.hasUnknown
        ? QStringLiteral("预计输出：体素化后确定")
        : QStringLiteral("预计输出：%1（按 box 部件上限估算）")
              .arg(CaseModel::formatBytes(bytes)));
}

void GenerateDialog::updateWarnings()
{
    QVector<Issue> errors, warnings;
    for (const Issue &i : m_model.validation()) {
        if (i.level == Issue::Level::Error) errors.append(i);
        else if (i.level == Issue::Level::Warning) warnings.append(i);
    }
    if (!errors.isEmpty()) {
        QString html = QStringLiteral("<span style='color:#f87171;font-weight:600;'>无法生成</span>");
        for (int i = 0; i < errors.size() && i < 5; ++i)
            html += QStringLiteral("<br><span style='color:#fca5a5;'>· %1</span>")
                        .arg(errors[i].message.toHtmlEscaped());
        m_warn->setText(html);
        m_start->setEnabled(false);
    } else if (!warnings.isEmpty()) {
        QString html = QStringLiteral("<span style='color:#fbbf24;'>%1 条提示，仍可生成</span>")
                           .arg(warnings.size());
        for (int i = 0; i < warnings.size() && i < 3; ++i)
            html += QStringLiteral("<br><span style='color:#c9a94a;'>· %1</span>")
                        .arg(warnings[i].message.toHtmlEscaped());
        m_warn->setText(html);
        m_start->setEnabled(!m_running);
    } else {
        m_warn->setText(QStringLiteral("<span style='color:#4ade80;'>√ 校验通过</span>"));
        m_start->setEnabled(!m_running);
    }
}

void GenerateDialog::updateHint()
{
    if (!m_hint || !m_hsml)
        return;
    if (std::abs(m_hsml->value() - 0.01) < 1e-12)
        m_hint->setText(QStringLiteral("hsml %1 m 与求解器编译期值一致；.sphbin 头部会写入此值。")
                            .arg(m_hsml->value(), 0, 'g', 6));
    else
        m_hint->setText(QStringLiteral("⚠ hsml %1 m 与编译期值 0.01 m 不一致，"
                                       "需要重新编译求解器。")
                            .arg(m_hsml->value(), 0, 'g', 6));
}

void GenerateDialog::browseOutput()
{
    const bool binary = m_format->currentData().toString() == QStringLiteral("sphbin");
    const QString filter = binary ? QStringLiteral("SPH 二进制 (*.sphbin)")
                                  : QStringLiteral("文本 deck (*.dat);;所有文件 (*)");
    const QString fn = QFileDialog::getSaveFileName(
        this, QStringLiteral("输出文件"), m_path->text(), filter);
    if (!fn.isEmpty())
        m_path->setText(fn);
}

void GenerateDialog::startGeneration()
{
    if (m_running)
        return;
    QString path = m_path->text().trimmed();
    if (path.isEmpty()) {
        QMessageBox::warning(this, QStringLiteral("缺少输出路径"),
                             QStringLiteral("请先指定输出文件。"));
        return;
    }
    const bool binary = m_format->currentData().toString() == QStringLiteral("sphbin");
    const QString want = binary ? QStringLiteral(".sphbin") : QStringLiteral(".dat");
    QFileInfo info(path);
    if (info.suffix().toLower() != want.mid(1))
        path = QDir(info.path()).filePath(info.completeBaseName() + want);
    m_path->setText(path);
    if (QFileInfo::exists(path)) {
        const auto ans = QMessageBox::question(
            this, QStringLiteral("覆盖文件"),
            QStringLiteral("文件已存在：\n%1\n\n要覆盖它吗？").arg(path),
            QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
        if (ans != QMessageBox::Yes)
            return;
    }
    const double hsml = m_hsml->value();
    const double dt = m_dt->value();
    if (!(hsml > 0) || !(dt > 0)) {
        QMessageBox::warning(this, QStringLiteral("参数无效"),
                             QStringLiteral("hsml 和 dt 必须大于 0。"));
        return;
    }
    GenerationOptions options;
    options.output = path;
    options.binary = binary;
    options.hsml = hsml;
    options.dt = dt;
    QSettings(QStringLiteral("SPH"), QStringLiteral("SphPreProcessorCpp"))
        .setValue(QStringLiteral("generate/lastPath"), path);

    m_running = true;
    m_haveResult = false;
    m_start->setEnabled(false);
    m_cancel->setText(QStringLiteral("取消生成"));
    m_openFolder->setEnabled(false);
    m_progress->setValue(0);
    m_stage->setText(QStringLiteral("启动…"));
    m_log->clear();
    appendLog(QStringLiteral("输出：") + path, QStringLiteral("#d7e2ee"));

    m_thread = new QThread(this);
    m_worker = new DeckWorker(m_model, options);
    m_worker->moveToThread(m_thread);
    connect(m_thread, &QThread::started, m_worker, &DeckWorker::run);
    connect(m_worker, &DeckWorker::logLine, this, &GenerateDialog::onWorkerLog);
    connect(m_worker, &DeckWorker::warningLine, this, &GenerateDialog::onWorkerWarning);
    connect(m_worker, &DeckWorker::progressChanged, this, &GenerateDialog::onProgress);
    connect(m_worker, &DeckWorker::finished, this, &GenerateDialog::onWorkerFinished);
    connect(m_worker, &DeckWorker::failed, this, &GenerateDialog::onWorkerFailed);
    connect(m_worker, &DeckWorker::cancelled, this, &GenerateDialog::onWorkerCancelled);
    connect(m_worker, &DeckWorker::finished, m_thread, &QThread::quit);
    connect(m_worker, &DeckWorker::failed, m_thread, &QThread::quit);
    connect(m_worker, &DeckWorker::cancelled, m_thread, &QThread::quit);
    connect(m_thread, &QThread::finished, this, &GenerateDialog::onThreadFinished);
    m_thread->start();
}

void GenerateDialog::cancelOrClose()
{
    if (m_running) {
        if (m_worker)
            m_worker->requestCancel();
        m_stage->setText(QStringLiteral("正在取消…"));
        m_cancel->setEnabled(false);
        return;
    }
    reject();
}

void GenerateDialog::appendLog(const QString &text, const QString &color)
{
    m_log->append(QStringLiteral("<span style='color:%1;'>%2</span>")
                      .arg(color, escape(text)));
    auto *bar = m_log->verticalScrollBar();
    bar->setValue(bar->maximum());
}

void GenerateDialog::onWorkerLog(const QString &text)
{
    appendLog(text, QStringLiteral("#a8c1d6"));
}

void GenerateDialog::onWorkerWarning(const QString &text)
{
    appendLog(QStringLiteral("warning: ") + text, QStringLiteral("#fbbf24"));
}

void GenerateDialog::onProgress(int percent, const QString &stage)
{
    m_progress->setValue(percent);
    m_stage->setText(stage);
}

void GenerateDialog::onWorkerFinished(const GenerationResult &result)
{
    m_result = result;
    m_haveResult = true;
    m_progress->setValue(100);
    m_stage->setText(QStringLiteral("完成 · %1 s").arg(result.elapsedMs / 1000.0, 0, 'f', 1));
    appendLog(QStringLiteral("完成：%1 个粒子，%2")
                  .arg(CaseModel::formatCount(result.total),
                       CaseModel::formatBytes(result.bytes)),
              QStringLiteral("#4ade80"));
    appendLog(QStringLiteral("流体 %1 · 弹性体 %2 · 刚性壁 %3")
                  .arg(CaseModel::formatCount(result.fluid),
                       CaseModel::formatCount(result.elastic),
                       CaseModel::formatCount(result.rigid)),
              QStringLiteral("#9fd7e9"));
    appendLog(QStringLiteral("文件：") + result.path, QStringLiteral("#d7e2ee"));
    m_openFolder->setEnabled(true);
    emit generated(result);
}

void GenerateDialog::onWorkerFailed(const QString &detail)
{
    m_progress->setValue(0);
    m_stage->setText(QStringLiteral("失败"));
    appendLog(QStringLiteral("生成失败"), QStringLiteral("#f87171"));
    appendLog(detail, QStringLiteral("#fca5a5"));
    QMessageBox::critical(this, QStringLiteral("生成失败"),
                          detail.split(QLatin1Char('\n')).value(0));
}

void GenerateDialog::onWorkerCancelled()
{
    m_progress->setValue(0);
    m_stage->setText(QStringLiteral("已取消"));
    appendLog(QStringLiteral("生成已取消。"), QStringLiteral("#fbbf24"));
}

void GenerateDialog::onThreadFinished()
{
    m_running = false;
    m_cancel->setText(QStringLiteral("关闭"));
    m_cancel->setEnabled(true);
    if (!m_haveResult)
        updateWarnings();
    else
        m_start->setEnabled(false);
    if (m_thread) {
        m_thread->deleteLater();
        m_thread = nullptr;
    }
    if (m_worker) {
        delete m_worker;
        m_worker = nullptr;
    }
}

void GenerateDialog::openFolder()
{
    if (m_haveResult)
        QDesktopServices::openUrl(QUrl::fromLocalFile(QFileInfo(m_result.path).absolutePath()));
}

void GenerateDialog::closeEvent(QCloseEvent *event)
{
    if (m_running) {
        QMessageBox::information(this, QStringLiteral("生成进行中"),
                                 QStringLiteral("生成尚未结束。请先点击“取消生成”，"
                                                "等待线程停止后再关闭窗口。"));
        event->ignore();
        return;
    }
    QDialog::closeEvent(event);
}
