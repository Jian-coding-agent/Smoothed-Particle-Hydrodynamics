#pragma once

#include "llmclient.h"

#include <QDialog>

class QCheckBox;
class QLineEdit;
class QSpinBox;

class LlmSettingsDialog : public QDialog {
public:
    explicit LlmSettingsDialog(const LlmConfig &config, QWidget *parent = nullptr);
    LlmConfig config() const { return m_result; }

protected:
    void accept() override;

private:
    LlmConfig m_result;
    QLineEdit *m_baseUrl = nullptr;
    QLineEdit *m_model = nullptr;
    QLineEdit *m_key = nullptr;
    QCheckBox *m_showKey = nullptr;
    QSpinBox *m_timeout = nullptr;
};
