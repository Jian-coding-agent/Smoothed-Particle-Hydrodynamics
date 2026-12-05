#include "llmclient.h"

#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QSettings>
#include <QUrl>

#include <algorithm>

namespace {
constexpr auto kSettingsOrg = "SPH";
constexpr auto kSettingsApp = "SphPreProcessorCpp";
constexpr auto kDefaultBase = "https://api.deepseek.com/v1";
constexpr auto kDefaultModel = "deepseek-chat";
}

LlmConfig LlmConfig::load()
{
    QSettings settings(QString::fromLatin1(kSettingsOrg), QString::fromLatin1(kSettingsApp));
    LlmConfig c;
    c.baseUrl = settings.value(QStringLiteral("llm/baseUrl"),
                               QString::fromLatin1(kDefaultBase)).toString();
    c.model = settings.value(QStringLiteral("llm/model"),
                             QString::fromLatin1(kDefaultModel)).toString();
    c.apiKey = settings.value(QStringLiteral("llm/apiKey")).toString();
    c.timeoutSec = settings.value(QStringLiteral("llm/timeoutSec"), 60).toInt();

    const QString envBase = qEnvironmentVariable("SPH_LLM_BASE_URL").trimmed();
    const QString envModel = qEnvironmentVariable("SPH_LLM_MODEL").trimmed();
    const QString envKey = qEnvironmentVariable("SPH_LLM_API_KEY");
    const QString envTimeout = qEnvironmentVariable("SPH_LLM_TIMEOUT");
    if (!envBase.isEmpty())
        c.baseUrl = envBase;
    if (!envModel.isEmpty())
        c.model = envModel;
    if (!envKey.isEmpty())
        c.apiKey = envKey;
    if (!envTimeout.isEmpty()) {
        bool ok = false;
        const int t = envTimeout.toInt(&ok);
        if (ok && t > 0)
            c.timeoutSec = t;
    }
    if (c.timeoutSec < 5)
        c.timeoutSec = 5;
    if (c.timeoutSec > 300)
        c.timeoutSec = 300;
    return c;
}

void LlmConfig::save() const
{
    QSettings settings(QString::fromLatin1(kSettingsOrg), QString::fromLatin1(kSettingsApp));
    settings.setValue(QStringLiteral("llm/baseUrl"), baseUrl.trimmed());
    settings.setValue(QStringLiteral("llm/model"), model.trimmed());
    settings.setValue(QStringLiteral("llm/apiKey"), apiKey);
    settings.setValue(QStringLiteral("llm/timeoutSec"), timeoutSec);
}

QString LlmConfig::endpoint() const
{
    QString base = baseUrl.trimmed();
    while (base.endsWith(QLatin1Char('/')))
        base.chop(1);
    if (base.endsWith(QStringLiteral("/chat/completions")))
        return base;
    return base + QStringLiteral("/chat/completions");
}

bool LlmConfig::validate(QString *error) const
{
    auto fail = [error](const QString &msg) {
        if (error) *error = msg;
        return false;
    };
    const QUrl url(endpoint());
    if (!url.isValid() || url.host().isEmpty() ||
        (url.scheme() != QStringLiteral("http") && url.scheme() != QStringLiteral("https")))
        return fail(QStringLiteral("API 地址需要是合法的 http(s) URL"));
    if (model.trimmed().isEmpty())
        return fail(QStringLiteral("模型名不能为空"));
    if (timeoutSec < 5 || timeoutSec > 300)
        return fail(QStringLiteral("超时时间应在 5–300 秒"));
    return true;
}

QString LlmConfig::statusText() const
{
    const QUrl url(endpoint());
    return QStringLiteral("%1 @ %2 · %3")
        .arg(model, url.host(), apiKey.isEmpty() ? QStringLiteral("无 API key")
                                                 : QStringLiteral("key 已设置"));
}

LlmClient::LlmClient(QObject *parent)
    : QObject(parent)
{
}

LlmClient::~LlmClient()
{
    cancel();
}

void LlmClient::clearReply()
{
    if (!m_reply)
        return;
    disconnect(m_reply, nullptr, this, nullptr);
    m_reply->abort();
    m_reply->deleteLater();
    m_reply = nullptr;
}

void LlmClient::cancel()
{
    clearReply();
}

void LlmClient::request(const LlmConfig &config, const QString &systemPrompt,
                        const QString &userPrompt)
{
    cancel();
    QString error;
    if (!config.validate(&error)) {
        emit finished({}, error);
        return;
    }

    QJsonObject root;
    root.insert("model", config.model.trimmed());
    QJsonArray messages;
    QJsonObject system;
    system.insert("role", QStringLiteral("system"));
    system.insert("content", systemPrompt);
    messages.append(system);
    QJsonObject user;
    user.insert("role", QStringLiteral("user"));
    user.insert("content", userPrompt);
    messages.append(user);
    root.insert("messages", messages);
    root.insert("temperature", 0.1);
    root.insert("stream", false);
    root.insert("max_tokens", 1400);

    QNetworkRequest req{QUrl(config.endpoint())};
    req.setHeader(QNetworkRequest::ContentTypeHeader, QStringLiteral("application/json"));
    req.setRawHeader("Accept", "application/json");
    req.setRawHeader("User-Agent", "SPH-Workbench/1.0");
    if (!config.apiKey.trimmed().isEmpty()) {
        req.setRawHeader("Authorization",
                         QByteArray("Bearer ") + config.apiKey.trimmed().toUtf8());
    }
    req.setTransferTimeout(config.timeoutSec * 1000);

    m_reply = m_nam.post(req, QJsonDocument(root).toJson(QJsonDocument::Compact));
    connect(m_reply, &QNetworkReply::finished, this, &LlmClient::handleReply);
}

void LlmClient::handleReply()
{
    if (!m_reply)
        return;
    QNetworkReply *reply = m_reply;
    m_reply = nullptr;
    const QByteArray body = reply->readAll();
    const int status = reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
    const QNetworkReply::NetworkError netError = reply->error();
    const QString netErrorText = reply->errorString();
    reply->deleteLater();

    QJsonParseError pe{};
    const QJsonDocument doc = QJsonDocument::fromJson(body, &pe);
    const QJsonObject root = doc.isObject() ? doc.object() : QJsonObject();
    const QJsonObject apiError = root.value(QStringLiteral("error")).toObject();
    const QString apiErrorMessage = apiError.value(QStringLiteral("message")).toString();

    if (netError != QNetworkReply::NoError) {
        QString msg = netErrorText;
        if (!apiErrorMessage.isEmpty())
            msg += QStringLiteral("：") + apiErrorMessage;
        emit finished({}, QStringLiteral("API 请求失败（HTTP %1）：%2").arg(status).arg(msg));
        return;
    }
    if (status >= 400) {
        emit finished({}, QStringLiteral("API 返回 HTTP %1：%2")
                              .arg(status)
                              .arg(apiErrorMessage.isEmpty()
                                       ? QString::fromUtf8(body.left(300))
                                       : apiErrorMessage));
        return;
    }
    if (doc.isNull()) {
        emit finished({}, QStringLiteral("API 返回的不是 JSON：%1")
                              .arg(QString::fromUtf8(body.left(300))));
        return;
    }
    if (!apiErrorMessage.isEmpty()) {
        emit finished({}, QStringLiteral("API 错误：%1").arg(apiErrorMessage));
        return;
    }

    const QJsonArray choices = root.value(QStringLiteral("choices")).toArray();
    if (choices.isEmpty()) {
        emit finished({}, QStringLiteral("API 响应没有 choices"));
        return;
    }
    const QJsonValue content = choices.first().toObject()
                                   .value(QStringLiteral("message")).toObject()
                                   .value(QStringLiteral("content"));
    QString text;
    if (content.isString()) {
        text = content.toString();
    } else if (content.isArray()) {
        for (const auto &part : content.toArray()) {
            const QJsonObject o = part.toObject();
            if (o.value(QStringLiteral("type")).toString() == QStringLiteral("text"))
                text += o.value(QStringLiteral("text")).toString();
        }
    }
    text = text.trimmed();
    if (text.isEmpty()) {
        emit finished({}, QStringLiteral("模型返回了空内容"));
        return;
    }
    emit finished(text, {});
}
