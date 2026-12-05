#pragma once

#include "workspace.h"

#include <QDialog>

class QLabel;
class QLineEdit;
class QListWidget;
class QPushButton;

class RemoteFolderDialog : public QDialog {
public:
    RemoteFolderDialog(const ServerInfo &server, const QString &startPath,
                       QWidget *parent = nullptr);

    QString selectedPath() const { return m_selected; }

private:
    void refresh();
    void enterItem();
    void goUp();
    void useCurrent();

    ServerInfo m_server;
    QString m_selected;
    QLineEdit *m_path = nullptr;
    QListWidget *m_list = nullptr;
    QLabel *m_status = nullptr;
    QPushButton *m_refreshButton = nullptr;
    QPushButton *m_upButton = nullptr;
    QPushButton *m_useButton = nullptr;
};
