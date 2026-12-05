#pragma once

#include "case.h"

#include <QJsonObject>
#include <QHash>
#include <QStringList>

struct ServerInfo {
    QString name = QStringLiteral("local");
    QString mode = QStringLiteral("local"); // local | ssh
    QString host;
    int port = 22;
    QString user;
    QString sshKey;
    QString workdir;
    QString localSolver;
    QString solver;
    QString solverArgs;
    QString launcher = QStringLiteral("direct"); // direct | slurm | pbs | custom
    QString partition;
    QString account;
    QString submitArgs;
    QJsonObject env;
    QString notes;
    QJsonObject extra;

    QJsonObject toJson() const;
    static ServerInfo fromJson(const QJsonObject &obj);
    QString summary() const;
    QString tooltip() const;
    bool validate(QString *error = nullptr) const;
};

struct PartCondition {
    Role role = Role::Rigid;
    int layers = 0;
    bool hasItype = false;
    double itype = -2.0;
    double rho = 1000.0;
    Vec3 velocity;
    QJsonObject extra;
};

struct Simulation {
    QString name;
    QHash<QString, PartCondition> conditions; // keyed by geometryKey
    QVector<Part> initialFluids;              // origin InitialCondition
    DomainBoundaries boundaries;
    double hsml = 0.01;
    double dt = 1e-5;
    ServerInfo server;
    QJsonObject extra;
};

struct GeometryData {
    double spacing = 0.01;
    Vec3 domainMin{-0.03, -0.03, -0.03};
    Vec3 domainMax{1.20, 1.00, 0.80};
    QVector<Part> parts; // origin Geometry, geometryKey stable in memory
    QJsonObject extra;
};

class Workspace {
public:
    QString root;
    QString name;
    QString defaultSimulation;
    GeometryData geometry;
    QVector<Simulation> simulations;
    QJsonObject extra;

    static Workspace create(const QString &root, const QString &name, QString *error);
    static Workspace load(const QString &path, QString *error);
    bool save(QString *error);

    int simulationIndex(const QString &name) const;
    int currentIndexOrDefault() const;
    QString geometryDir() const;
    QString simulationDir(int index) const;
    QString simulationFilePath(int index) const;
    QString serverFilePath(int index) const;
    QString simulationDeckPath(int index) const;

    CaseModel resolve(int index, QString *error) const;
    bool syncFromCase(const CaseModel &model, int index, QString *error);
    void ensureConditions();
    QVector<QString> validation() const;

    QString uniqueSimulationName(const QString &base) const;
    bool addSimulation(const QString &name, QString *error);
    bool cloneSimulation(int index, const QString &name, QString *error);
    bool removeSimulation(int index, QString *error);

    bool modified = false;
};
