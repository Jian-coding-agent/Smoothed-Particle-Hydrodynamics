#pragma once

#include "geometryai.h"
#include "llmclient.h"

#include <QDialog>

class QLabel;
class QPlainTextEdit;
class QPushButton;
class QTextBrowser;

class AiGeometryDialog : public QDialog {
public:
    AiGeometryDialog(const CaseModel &model, const Part &part,
                     QWidget *parent = nullptr);

    Part resultPart() const { return m_result; }
    QString summary() const { return m_proposal.summary; }

protected:
    void reject() override;

private:
    void buildUi();
    void refreshApi();
    void generate();
    void openSettings();
    void applyProposal();
    void onReply(const QString &content, const QString &error);
    void showProposal();
    QString diffText() const;

    const CaseModel &m_model;
    Part m_original;
    Part m_result;
    GeometryProposal m_proposal;
    LlmConfig m_config;
    LlmClient m_client;

    QLabel *m_context = nullptr;
    QLabel *m_apiLabel = nullptr;
    QLabel *m_status = nullptr;
    QPlainTextEdit *m_instruction = nullptr;
    QTextBrowser *m_output = nullptr;
    QPushButton *m_settingsButton = nullptr;
    QPushButton *m_generateButton = nullptr;
    QPushButton *m_applyButton = nullptr;
};
