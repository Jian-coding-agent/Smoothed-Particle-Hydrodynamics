#pragma once

#include "case.h"

#include <QJsonObject>
#include <QStringList>

struct GeometryProposal {
    Part part;
    QString summary;
    QStringList operations;
    QStringList warnings;
    bool valid = false;
};

class GeometryAi {
public:
    static QString systemPrompt();
    static QString userPrompt(const CaseModel &model, const Part &part,
                              const QString &instruction);
    static QString contextText(const CaseModel &model, const Part &part);

    static bool parseResponse(const QString &content, const CaseModel &model,
                              const Part &part, GeometryProposal *proposal,
                              QString *error);

private:
    static QJsonObject contextJson(const CaseModel &model, const Part &part);
    static bool applyOperation(const QJsonObject &op, Part *part,
                               const CaseModel &model, QString *error);
};
