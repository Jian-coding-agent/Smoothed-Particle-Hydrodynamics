#pragma once

#include "case.h"
#include "generator.h"

#include <QDialog>
#include <QMetaType>
#include <QThread>

#include <atomic>

class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QProgressBar;
class QPushButton;
class QTextEdit;

class DeckWorker : public QObject {
    Q_OBJECT
public:
    DeckWorker(const CaseModel &model, const GenerationOptions &options,
               QObject *parent = nullptr);
    void requestCancel() { m_cancel.store(true); }

public slots:
    void run();

signals:
    void logLine(const QString &text);
    void warningLine(const QString &text);
    void progressChanged(int percent, const QString &stage);
    void finished(const GenerationResult &result);
    void failed(const QString &detail);
    void cancelled();

private:
    CaseModel m_model;
    GenerationOptions m_options;
    std::atomic_bool m_cancel{false};
};

Q_DECLARE_METATYPE(GenerationResult)

class GenerateDialog : public QDialog {
    Q_OBJECT
public:
    explicit GenerateDialog(const CaseModel &model, QWidget *parent = nullptr);

    void setSuggestedOutput(const QString &path);
    void setDeckDefaults(double hsml, double dt);

signals:
    void generated(const GenerationResult &result);

protected:
    void closeEvent(QCloseEvent *event) override;

private slots:
    void formatChanged();
    void browseOutput();
    void startGeneration();
    void cancelOrClose();
    void appendLog(const QString &text, const QString &color = QStringLiteral("#a8c1d6"));
    void onWorkerLog(const QString &text);
    void onWorkerWarning(const QString &text);
    void onProgress(int percent, const QString &stage);
    void onWorkerFinished(const GenerationResult &result);
    void onWorkerFailed(const QString &detail);
    void onWorkerCancelled();
    void onThreadFinished();
    void openFolder();
    void updateEstimate();

private:
    QString defaultPath() const;
    void updateWarnings();
    void updateHint();

    CaseModel m_model;
    bool m_running = false;
    bool m_haveResult = false;
    GenerationResult m_result;
    QThread *m_thread = nullptr;
    DeckWorker *m_worker = nullptr;

    QComboBox *m_format = nullptr;
    QLineEdit *m_path = nullptr;
    QDoubleSpinBox *m_hsml = nullptr;
    QDoubleSpinBox *m_dt = nullptr;
    QLabel *m_summary = nullptr;
    QLabel *m_warn = nullptr;
    QLabel *m_hint = nullptr;
    QLabel *m_stage = nullptr;
    QProgressBar *m_progress = nullptr;
    QTextEdit *m_log = nullptr;
    QPushButton *m_start = nullptr;
    QPushButton *m_cancel = nullptr;
    QPushButton *m_openFolder = nullptr;
};
