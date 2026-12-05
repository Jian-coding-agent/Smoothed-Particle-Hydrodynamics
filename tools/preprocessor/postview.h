#pragma once

#include "colormap.h"
#include "resultdata.h"

#include <QPoint>
#include <QVector>
#include <QWidget>

class QKeyEvent;
class QMouseEvent;
class QPainter;
class QWheelEvent;

class ResultView : public QWidget {
public:
    explicit ResultView(QWidget *parent = nullptr);

    void setFrame(const ResultFrame &frame);
    void setScalar(const QVector<float> &values, const QString &field,
                   double vmin, double vmax, ResultColorMap map, bool invert);
    void setRange(double vmin, double vmax);
    void setColorMap(ResultColorMap map, bool invert);
    void setPointSize(double px);
    void clear();
    void fitView();

    QSize sizeHint() const override { return {900, 620}; }

protected:
    void paintEvent(QPaintEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;
    void keyPressEvent(QKeyEvent *event) override;

private:
    struct Basis {
        Vec3 eye;
        Vec3 forward;
        Vec3 right;
        Vec3 up;
        double focal = 1.0;
        int w = 1;
        int h = 1;
    };

    Basis basis() const;
    bool project(const Vec3 &p, const Basis &b, QPointF *screen, double *depth) const;
    void drawBox(QPainter &p, const Basis &b);
    void drawAxes(QPainter &p, const Basis &b);

    QVector<Vec3> m_positions;
    QVector<float> m_values;
    Vec3 m_lo{0, 0, 0};
    Vec3 m_hi{0, 0, 0};
    QString m_field;
    double m_vmin = 0.0;
    double m_vmax = 1.0;
    ResultColorMap m_map = ResultColorMap::Rainbow;
    bool m_invert = false;
    double m_pointSize = 1.7;
    bool m_hasData = false;

    double m_yaw = 0.72;
    double m_pitch = 0.42;
    double m_distance = 4.0;
    Vec3 m_center;
    Vec3 m_basisRight{1, 0, 0};
    Vec3 m_basisUp{0, 0, 1};

    QPoint m_last;
    bool m_leftDown = false;
    bool m_rightDown = false;
};

class ColorBar : public QWidget {
public:
    explicit ColorBar(QWidget *parent = nullptr);

    void setRange(double vmin, double vmax);
    void setColorMap(ResultColorMap map, bool invert);
    void setField(const QString &field, const QString &unit);
    void clear();

    QSize sizeHint() const override { return {360, 42}; }

protected:
    void paintEvent(QPaintEvent *event) override;

private:
    double m_vmin = 0.0;
    double m_vmax = 1.0;
    ResultColorMap m_map = ResultColorMap::Rainbow;
    bool m_invert = false;
    QString m_field;
    QString m_unit;
    bool m_hasRange = false;
};
