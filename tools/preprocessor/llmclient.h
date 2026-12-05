#pragma once

#include <QNetworkAccessManager>
#include <QObject>
#include <QString>

class QNetworkReply;

struct LlmConfig {
    QString baseUrl = QStringLiteral("https://api.deepseek.com/v1");
    QString model = QStringLiteral("deepseek-chat");
    QString apiKey;
    int timeoutSec = 60;

    static LlmConfig load();
    void save() const;
    QString endpoint() const;
    bool validate(QString *error = nullptr) const;
    QString statusText() const;
};

class LlmClient : public QObject {
    Q_OBJECT
public:
    explicit LlmClient(QObject *parent = nullptr);
    ~LlmClient() override;

    void request(const LlmConfig &config, const QString &systemPrompt,
                 const QString &userPrompt);
    void cancel();
    bool busy() const { return m_reply != nullptr; }

signals:
    void finished(const QString &content, const QString &error);

private:
    void handleReply();
    void clearReply();

    QNetworkAccessManager m_nam;
    QNetworkReply *m_reply = nullptr;
};
