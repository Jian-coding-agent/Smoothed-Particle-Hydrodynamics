#pragma once

#include "case.h"

#include <QString>
#include <QVector>

enum class ResultFormat { Sphbin, Text };
enum class ResultField { Pressure, Vx, Vy, Vz, Speed, Rho, Itype };

QString resultFieldLabel(ResultField field);
QString resultFieldUnit(ResultField field);

struct ResultFrameInfo {
    int number = 0;
    QString path;
    qint64 count = 0;
    int step = 0;
    int columns = 0;
};

struct ResultFrame {
    int number = 0;
    int step = 0;
    qint64 total = 0;
    int stride = 1;
    int columns = 0;
    QVector<Vec3> positions;
    QVector<float> pressure;
    QVector<float> vx, vy, vz, rho, itype;
    bool hasVelocity = false;
    bool hasRho = false;
    bool hasItype = false;
    Vec3 lo{0, 0, 0};
    Vec3 hi{0, 0, 0};

    int sampledCount() const { return positions.size(); }
};

class ResultSet {
public:
    bool scan(const QString &path, QString *error = nullptr);
    bool loadFrame(int index, int targetSamples, ResultFrame *frame,
                   QString *error = nullptr) const;
    void clear();

    bool isEmpty() const { return m_frames.isEmpty(); }
    int frameCount() const { return m_frames.size(); }
    int columns() const { return m_columns; }
    qint64 pointCount() const { return m_points; }
    QString directory() const { return m_dir; }
    QString displayName() const;
    QString formatLabel() const;
    ResultFormat format() const { return m_format; }
    QVector<ResultFrameInfo> frames() const { return m_frames; }
    QVector<ResultField> fields() const { return m_fields; }

private:
    bool loadText(int index, int targetSamples, ResultFrame *frame, QString *error) const;
    bool loadSphbin(int index, int targetSamples, ResultFrame *frame, QString *error) const;

    QString m_dir;
    ResultFormat m_format = ResultFormat::Sphbin;
    QVector<ResultFrameInfo> m_frames;
    QVector<ResultField> m_fields;
    qint64 m_points = 0;
    int m_columns = 4;
};
