#pragma once

#include "case.h"

QVector<Triangle> boxTriangles(const Box &box);
bool readStl(const QString &path, QVector<Triangle> *tris, QString *error);
QVector<Triangle> transformedStl(const QVector<Triangle> &tris, const Part &part,
                                 QString *error);
QVector<Triangle> partTriangles(const Part &part, const QString &baseDir,
                                QString *error);
double meshVolume(const QVector<Triangle> &tris);
