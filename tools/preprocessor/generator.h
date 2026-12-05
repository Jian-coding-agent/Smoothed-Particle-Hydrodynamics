#pragma once

#include "case.h"

#include <functional>

struct GenerationOptions {
    QString output;
    bool binary = true;
    double hsml = 0.01;
    double dt = 1e-5;
};

struct GeneratedPart {
    QString name;
    Role role = Role::Unknown;
    qint64 rawCells = 0;
    qint64 finalCells = 0;
    int triangles = 0;
    double volumeRatio = 0.0;
    bool volumeWarning = false;
    bool dropped = false;
};

struct GenerationResult {
    QString path;
    qint64 total = 0;
    qint64 fluid = 0;
    qint64 elastic = 0;
    qint64 rigid = 0;
    qint64 bytes = 0;
    qint64 elapsedMs = 0;
    std::array<int, 3> grid{0, 0, 0};
    QVector<GeneratedPart> parts;
    bool binary = true;
    bool cancelled = false;
};

struct GenerationCallbacks {
    std::function<void(const QString &)> log;
    std::function<void(const QString &)> warning;
    std::function<void(int, const QString &)> progress;
    std::function<bool()> cancelled;
};

bool generateDeck(const CaseModel &model, const GenerationOptions &options,
                  const GenerationCallbacks &callbacks, GenerationResult *result,
                  QString *error);
