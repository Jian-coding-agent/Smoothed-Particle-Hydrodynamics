#pragma once

#include "workspace.h"

#include <QDialog>
#include <QProcess>

class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QPushButton;

class RemoteRunDialog : public QDialog {
public:
    RemoteRunDialog(const ServerInfo &server, const QString &deckPath,
                    QWidget *parent = nullptr);
    ~RemoteRunDialog() override;

    ServerInfo serverInfo() const { return m_server; }

protected:
    void accept() override;
    void reject() override;

private:
    enum class Step { Idle, Mkdir, Deck, Boundary, Solver, Script, Run };

    void buildUi();
    void browseRemote();
    void browseDeck();
    void browseSolver();
    void startRun();
    void startStep(Step step);
    void onProcessFinished(int exitCode, QProcess::ExitStatus status);
    void onProcessOutput();
    void nextStep(Step justFinished);
    void setRunning(bool running);
    void fail(const QString &message);
    void appendLog(const QString &text);
    void syncServer();
    QString buildScript(QString *error) const;
    QString runCommand() const;
    QString remotePath(const QString &name) const;

    ServerInfo m_server;
    QString m_deckPath;
    QString m_boundaryPath;
    QString m_remoteDir;
    QString m_remoteSolver;
    QString m_localSolver;
    QString m_scriptPath;
    Step m_step = Step::Idle;
    bool m_running = false;

    QProcess m_proc;
    QLineEdit *m_remoteDirEdit = nullptr;
    QLineEdit *m_deckEdit = nullptr;
    QLineEdit *m_localSolverEdit = nullptr;
    QLineEdit *m_remoteSolverEdit = nullptr;
    QLineEdit *m_argsEdit = nullptr;
    QLabel *m_serverLabel = nullptr;
    QLabel *m_status = nullptr;
    QPlainTextEdit *m_log = nullptr;
    QPushButton *m_runButton = nullptr;
    QPushButton *m_closeButton = nullptr;
    QPushButton *m_remoteBrowse = nullptr;
    QPushButton *m_deckBrowse = nullptr;
    QPushButton *m_solverBrowse = nullptr;
};
