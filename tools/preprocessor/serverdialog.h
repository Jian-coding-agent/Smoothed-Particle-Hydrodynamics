#pragma once

#include "workspace.h"

#include <QDialog>

class QComboBox;
class QLineEdit;
class QPlainTextEdit;
class QPushButton;
class QSpinBox;

class ServerDialog : public QDialog {
public:
    explicit ServerDialog(const ServerInfo &server, QWidget *parent = nullptr);

    ServerInfo server() const { return m_result; }

protected:
    void accept() override;

private:
    void updateMode();
    void updateLauncher();
    void browseKey();

    ServerInfo m_result;
    QLineEdit *m_name = nullptr;
    QComboBox *m_mode = nullptr;
    QLineEdit *m_host = nullptr;
    QSpinBox *m_port = nullptr;
    QLineEdit *m_user = nullptr;
    QLineEdit *m_key = nullptr;
    QPushButton *m_keyBrowse = nullptr;
    QLineEdit *m_workdir = nullptr;
    QLineEdit *m_localSolver = nullptr;
    QLineEdit *m_solver = nullptr;
    QLineEdit *m_solverArgs = nullptr;
    QComboBox *m_launcher = nullptr;
    QLineEdit *m_partition = nullptr;
    QLineEdit *m_account = nullptr;
    QLineEdit *m_submitArgs = nullptr;
    QPlainTextEdit *m_env = nullptr;
    QPlainTextEdit *m_notes = nullptr;
};
