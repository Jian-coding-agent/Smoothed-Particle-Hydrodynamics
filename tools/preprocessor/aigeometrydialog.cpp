#include "aigeometrydialog.h"

#include "geometryai.h"
#include "llmsettingsdialog.h"
#include "theme.h"
#include "uihelpers.h"

#include <QDialogButtonBox>
#include <QFontDatabase>
#include <QHBoxLayout>
#include <QLabel>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QTextBrowser>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

namespace {

QString fmt(double v)
{
    return QString::number(v, 'g', 6);
}

bool bbox(const Part &p, Vec3 *lo, Vec3 *hi)
{
    if (p.geom == GeomType::Stl || p.boxes.isEmpty())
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

} // namespace

AiGeometryDialog::AiGeometryDialog(const CaseModel &model, const Part &part,
                                   QWidget *parent)
    : QDialog(parent)
    , m_model(model)
    , m_original(part)
    , m_config(LlmConfig::load())
    , m_client(this)
{
    setWindowTitle(QStringLiteral("AI 修改几何"));
    setModal(true);
    buildUi();
    refreshApi();
    connect(&m_client, &LlmClient::finished, this, &AiGeometryDialog::onReply);
}

void AiGeometryDialog::buildUi()
{
    resize(820, 760);
    auto *root = new QVBoxLayout(this);
    root->setContentsMargins(16, 14, 16, 14);
    root->setSpacing(10);

    root->addWidget(ui::label(QStringLiteral("AI 修改几何"), QStringLiteral("section")));
    auto *sub = ui::label(
        QStringLiteral("把自然语言要求发给大模型，模型只能返回受约束的几何操作；"
                       "这里先预览，确认后才改当前部件。"),
        QStringLiteral("tiny"));
    sub->setWordWrap(true);
    root->addWidget(sub);

    auto *context = new ui::Card(QStringLiteral("当前部件"));
    m_context = ui::label({}, QStringLiteral("dim"));
    m_context->setWordWrap(true);
    context->add(m_context);
    root->addWidget(context);

    auto *input = new ui::Card(QStringLiteral("修改要求"));
    m_instruction = new QPlainTextEdit;
    m_instruction->setPlaceholderText(
        QStringLiteral("例如：把闸门整体抬高 0.05 m，并收进计算域。\n"
                       "或：把水体右侧收到 x=0.60，保持 y/z 不变。\n"
                       "或：让这个盒子贴合 y 方向计算域边界，厚度至少 0.02 m。"));
    m_instruction->setFixedHeight(92);
    m_instruction->setTabChangesFocus(true);
    input->add(m_instruction);
    auto *apiRow = new QHBoxLayout;
    apiRow->setContentsMargins(0, 0, 0, 0);
    apiRow->setSpacing(7);
    m_apiLabel = ui::label({}, QStringLiteral("tiny"));
    m_apiLabel->setWordWrap(true);
    apiRow->addWidget(m_apiLabel, 1);
    m_settingsButton = new QPushButton(QStringLiteral("API 设置…"));
    m_settingsButton->setProperty("role", "mini");
    apiRow->addWidget(m_settingsButton);
    input->addLayout(apiRow);
    m_generateButton = new QPushButton(QStringLiteral("生成修改建议"));
    m_generateButton->setProperty("role", "primary");
    input->add(m_generateButton);
    root->addWidget(input);

    auto *result = new ui::Card(QStringLiteral("模型建议 / 预览"));
    m_output = new QTextBrowser;
    m_output->setReadOnly(true);
    m_output->setMinimumHeight(270);
    m_output->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
    m_output->setPlainText(
        QStringLiteral("还没有请求模型。\n\n"
                       "可用操作：translate、set_box、set_stl_translate、"
                       "set_stl_scale、snap_to_grid、clamp_to_domain。\n"
                       "模型不能修改角色、材料或其它部件。"));
    result->add(m_output);
    m_status = ui::label(
        QStringLiteral("先描述修改，再生成建议；应用前会显示操作和几何变化。"),
        QStringLiteral("tiny"));
    m_status->setWordWrap(true);
    result->add(m_status);
    root->addWidget(result, 1);

    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Cancel);
    m_applyButton = buttons->addButton(QStringLiteral("应用修改"),
                                       QDialogButtonBox::AcceptRole);
    m_applyButton->setProperty("role", "primary");
    m_applyButton->setEnabled(false);
    buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("取消"));
    connect(buttons, &QDialogButtonBox::rejected, this, &AiGeometryDialog::reject);
    connect(m_applyButton, &QPushButton::clicked, this, &AiGeometryDialog::applyProposal);
    connect(m_generateButton, &QPushButton::clicked, this, &AiGeometryDialog::generate);
    connect(m_settingsButton, &QPushButton::clicked, this, &AiGeometryDialog::openSettings);
    root->addWidget(buttons);

    QString ctx = QStringLiteral("%1 · %2 · %3\n计算域 [%4, %5, %6] – [%7, %8, %9]，spacing %10 m")
        .arg(m_original.name, m_original.typeLabel(), roleLabel(m_original.role))
        .arg(fmt(m_model.domainMin.x), fmt(m_model.domainMin.y), fmt(m_model.domainMin.z))
        .arg(fmt(m_model.domainMax.x), fmt(m_model.domainMax.y), fmt(m_model.domainMax.z))
        .arg(fmt(m_model.spacing));
    if (m_original.geom == GeomType::Stl) {
        ctx += QStringLiteral("\nSTL：%1 · scale %2 · translate [%3, %4, %5]")
            .arg(m_original.stlFile.isEmpty() ? QStringLiteral("未选择文件")
                                              : m_original.stlFile)
            .arg(fmt(m_original.stlScale))
            .arg(fmt(m_original.translate.x), fmt(m_original.translate.y),
                 fmt(m_original.translate.z));
    } else {
        Vec3 lo, hi;
        if (bbox(m_original, &lo, &hi))
            ctx += QStringLiteral("\n包围盒 [%1, %2, %3] – [%4, %5, %6]")
                .arg(fmt(lo.x), fmt(lo.y), fmt(lo.z))
                .arg(fmt(hi.x), fmt(hi.y), fmt(hi.z));
    }
    m_context->setText(ctx);
}

void AiGeometryDialog::refreshApi()
{
    m_apiLabel->setText(QStringLiteral("API：%1").arg(m_config.statusText()));
    m_apiLabel->setToolTip(
        QStringLiteral("密钥保存在本机 QSettings；也可用 SPH_LLM_API_KEY 覆盖。"
                       "不写入 workspace。"));
}

void AiGeometryDialog::openSettings()
{
    LlmSettingsDialog dlg(m_config, this);
    if (dlg.exec() != QDialog::Accepted)
        return;
    m_config = dlg.config();
    m_config.save();
    refreshApi();
    m_status->setText(QStringLiteral("API 设置已保存。"));
}

void AiGeometryDialog::generate()
{
    if (m_client.busy())
        return;
    const QString instruction = m_instruction->toPlainText().trimmed();
    if (instruction.isEmpty()) {
        m_status->setText(QStringLiteral("先写一句修改要求。"));
        m_instruction->setFocus();
        return;
    }
    m_config = LlmConfig::load();
    QString error;
    if (!m_config.validate(&error)) {
        m_status->setText(error + QStringLiteral("，请先设置 API。"));
        openSettings();
        return;
    }
    m_proposal = GeometryProposal();
    m_applyButton->setEnabled(false);
    m_generateButton->setEnabled(false);
    m_settingsButton->setEnabled(false);
    m_status->setText(QStringLiteral("正在请求 %1 …").arg(m_config.statusText()));
    m_output->setPlainText(
        QStringLiteral("正在等待模型返回…\n\nAPI：%1\n\n要求：\n%2")
            .arg(m_config.statusText(), instruction));
    m_client.request(m_config, GeometryAi::systemPrompt(),
                     GeometryAi::userPrompt(m_model, m_original, instruction));
}

void AiGeometryDialog::onReply(const QString &content, const QString &error)
{
    m_generateButton->setEnabled(true);
    m_settingsButton->setEnabled(true);
    if (!error.isEmpty()) {
        m_status->setText(QStringLiteral("请求失败。"));
        m_output->setPlainText(QStringLiteral("请求失败：\n%1\n\n"
                                              "检查 Base URL、模型名、API key、网络/代理后重试。")
                                   .arg(error));
        return;
    }
    QString parseError;
    if (!GeometryAi::parseResponse(content, m_model, m_original, &m_proposal,
                                   &parseError)) {
        m_status->setText(QStringLiteral("模型返回无法应用。"));
        m_output->setPlainText(QStringLiteral("模型返回无法应用：\n%1\n\n原始返回：\n%2")
                                   .arg(parseError, content));
        return;
    }
    m_result = m_proposal.part;
    showProposal();
    m_applyButton->setEnabled(!m_proposal.operations.isEmpty());
}

void AiGeometryDialog::showProposal()
{
    m_output->setPlainText(diffText());
    m_status->setText(m_proposal.operations.isEmpty()
        ? QStringLiteral("模型没有给出可应用的几何操作：%1").arg(m_proposal.summary)
        : QStringLiteral("模型返回 %1 个操作，确认预览后应用。")
              .arg(m_proposal.operations.size()));
}

QString AiGeometryDialog::diffText() const
{
    QStringList lines;
    lines << QStringLiteral("摘要：%1").arg(m_proposal.summary);
    lines << QString();
    lines << QStringLiteral("操作：");
    if (m_proposal.operations.isEmpty())
        lines << QStringLiteral("  （空）");
    for (int i = 0; i < m_proposal.operations.size(); ++i)
        lines << QStringLiteral("  %1. %2").arg(i + 1).arg(m_proposal.operations[i]);

    lines << QString();
    lines << QStringLiteral("几何变化：");
    if (m_original.geom == GeomType::Stl) {
        lines << QStringLiteral("  translate: [%1, %2, %3] → [%4, %5, %6]")
            .arg(fmt(m_original.translate.x), fmt(m_original.translate.y),
                 fmt(m_original.translate.z))
            .arg(fmt(m_result.translate.x), fmt(m_result.translate.y),
                 fmt(m_result.translate.z));
        lines << QStringLiteral("  scale: %1 → %2")
            .arg(fmt(m_original.stlScale), fmt(m_result.stlScale));
    } else {
        Vec3 lo0, hi0, lo1, hi1;
        if (bbox(m_original, &lo0, &hi0) && bbox(m_result, &lo1, &hi1)) {
            lines << QStringLiteral("  修改前包围盒: [%1, %2, %3] – [%4, %5, %6]")
                .arg(fmt(lo0.x), fmt(lo0.y), fmt(lo0.z))
                .arg(fmt(hi0.x), fmt(hi0.y), fmt(hi0.z));
            lines << QStringLiteral("  修改后包围盒: [%1, %2, %3] – [%4, %5, %6]")
                .arg(fmt(lo1.x), fmt(lo1.y), fmt(lo1.z))
                .arg(fmt(hi1.x), fmt(hi1.y), fmt(hi1.z));
        }
        const int shown = std::min(8, int(m_result.boxes.size()));
        for (int i = 0; i < shown; ++i) {
            const Box &b = m_result.boxes[i];
            const Box &a = i < m_original.boxes.size() ? m_original.boxes[i] : b;
            if (std::abs(a.lo.x - b.lo.x) < 1e-9 && std::abs(a.lo.y - b.lo.y) < 1e-9 &&
                std::abs(a.lo.z - b.lo.z) < 1e-9 && std::abs(a.hi.x - b.hi.x) < 1e-9 &&
                std::abs(a.hi.y - b.hi.y) < 1e-9 && std::abs(a.hi.z - b.hi.z) < 1e-9)
                continue;
            lines << QStringLiteral("  box #%1: [%2, %3, %4] – [%5, %6, %7]")
                .arg(i).arg(fmt(b.lo.x), fmt(b.lo.y), fmt(b.lo.z))
                .arg(fmt(b.hi.x), fmt(b.hi.y), fmt(b.hi.z));
        }
        if (m_result.boxes.size() > shown)
            lines << QStringLiteral("  … 其余 %1 个盒体未展开").arg(m_result.boxes.size() - shown);
    }
    if (!m_proposal.warnings.isEmpty()) {
        lines << QString();
        lines << QStringLiteral("警告：");
        for (const QString &w : m_proposal.warnings)
            lines << QStringLiteral("  - %1").arg(w);
    }
    lines << QString();
    lines << QStringLiteral("应用只复制几何/变换；角色、名称、rho、velocity、layers 不变。");
    return lines.join(QLatin1Char('\n'));
}

void AiGeometryDialog::applyProposal()
{
    if (!m_proposal.valid || m_proposal.operations.isEmpty())
        return;
    m_result = m_proposal.part;
    QDialog::accept();
}

void AiGeometryDialog::reject()
{
    m_client.cancel();
    QDialog::reject();
}
