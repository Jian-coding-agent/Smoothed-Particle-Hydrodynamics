#include "llmsettingsdialog.h"

#include "uihelpers.h"

#include <QCheckBox>
#include <QDialogButtonBox>
#include <QFormLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPushButton>
#include <QSpinBox>
#include <QVBoxLayout>

#include <algorithm>

LlmSettingsDialog::LlmSettingsDialog(const LlmConfig &config, QWidget *parent)
    : QDialog(parent)
    , m_result(config)
{
    setWindowTitle(QStringLiteral("大模型 API 设置"));
    setModal(true);
    resize(640, 380);

    auto *root = new QVBoxLayout(this);
    root->setContentsMargins(16, 14, 16, 14);
    root->setSpacing(10);
    root->addWidget(ui::label(QStringLiteral("大模型 API"), QStringLiteral("section")));
    auto *sub = ui::label(
        QStringLiteral("OpenAI-compatible chat/completions。API key 只保存在本机 QSettings，"
                       "不写入 workspace；也可用 SPH_LLM_API_KEY 环境变量覆盖。"),
        QStringLiteral("tiny"));
    sub->setWordWrap(true);
    root->addWidget(sub);

    auto *card = new ui::Card(QStringLiteral("连接"));
    auto *form = new QFormLayout;
    form->setContentsMargins(0, 0, 0, 0);
    form->setHorizontalSpacing(12);
    form->setVerticalSpacing(8);
    form->setLabelAlignment(Qt::AlignLeft | Qt::AlignVCenter);

    m_baseUrl = new QLineEdit(config.baseUrl);
    m_baseUrl->setPlaceholderText(QStringLiteral("https://api.deepseek.com/v1"));
    m_model = new QLineEdit(config.model);
    m_model->setPlaceholderText(QStringLiteral("deepseek-chat / gpt-4o-mini / local model"));
    m_key = new QLineEdit(config.apiKey);
    m_key->setEchoMode(QLineEdit::Password);
    m_key->setPlaceholderText(QStringLiteral("sk-...（本地 Ollama 可留空）"));
    m_showKey = new QCheckBox(QStringLiteral("显示密钥"));
    m_timeout = new QSpinBox;
    m_timeout->setRange(5, 300);
    m_timeout->setValue(std::max(5, config.timeoutSec));
    m_timeout->setSuffix(QStringLiteral(" 秒"));
    m_timeout->setFixedWidth(100);

    auto addRow = [form](const QString &text, QWidget *w) {
        auto *l = ui::label(text, QStringLiteral("dim"));
        l->setMinimumWidth(82);
        form->addRow(l, w);
    };
    addRow(QStringLiteral("Base URL"), m_baseUrl);
    addRow(QStringLiteral("模型"), m_model);
    addRow(QStringLiteral("API key"), m_key);
    form->addRow(QString(), m_showKey);
    addRow(QStringLiteral("超时"), m_timeout);
    card->addLayout(form);
    root->addWidget(card);

    auto *note = ui::label(
        QStringLiteral("接口地址会自动补 /chat/completions；如果 Base URL 已包含该路径则直接使用。"
                       "DeepSeek/OpenAI/vLLM/Ollama 的 OpenAI-compatible 端点都适用。"),
        QStringLiteral("tiny"));
    note->setWordWrap(true);
    root->addWidget(note);
    root->addStretch(1);

    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Save | QDialogButtonBox::Cancel);
    buttons->button(QDialogButtonBox::Save)->setText(QStringLiteral("保存"));
    buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("取消"));
    connect(m_showKey, &QCheckBox::toggled, this, [this](bool on) {
        m_key->setEchoMode(on ? QLineEdit::Normal : QLineEdit::Password);
    });
    connect(buttons, &QDialogButtonBox::accepted, this, &LlmSettingsDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    root->addWidget(buttons);
}

void LlmSettingsDialog::accept()
{
    LlmConfig c = m_result;
    c.baseUrl = m_baseUrl->text().trimmed();
    c.model = m_model->text().trimmed();
    c.apiKey = m_key->text();
    c.timeoutSec = m_timeout->value();
    QString error;
    if (!c.validate(&error)) {
        QMessageBox::warning(this, QStringLiteral("API 设置不完整"), error);
        return;
    }
    m_result = c;
    QDialog::accept();
}
