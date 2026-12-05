#pragma once

#include "case.h"
#include "stl.h"

#include <QColor>
#include <QHash>
#include <QPointF>
#include <QVector>
#include <QWidget>

class QPainter;

class Preview3D : public QWidget {
    Q_OBJECT
public:
    explicit Preview3D(QWidget *parent = nullptr);

    void setCase(const CaseModel &model, bool fit = false, int selected = -1);
    void setPartVisible(int index, bool visible);
    void selectPart(int index);
    int selectedPart() const { return m_selected; }
    void setShowGrid(bool on);
    void setShowEdges(bool on);
    void setShowPoints(bool on);
    void fitView();
    void focusPart(int index);
    void setView(const QString &preset);
    bool hasGeometry() const;
    bool hasSimplified() const { return m_simplified; }
    QVector<QPair<int, QString>> sceneErrors() const;

signals:
    void partClicked(int index);
    void cameraChanged();

protected:
    void paintEvent(QPaintEvent *) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;
    void resizeEvent(QResizeEvent *event) override;
    void keyPressEvent(QKeyEvent *event) override;

private:
    struct Basis {
        Vec3 d, forward, right, up;
    };
    struct Surface {
        int index = -1;
        Role role = Role::Unknown;
        QVector<Triangle> tris;
        QVector<QColor> colors;
        QVector<QPair<Vec3, Vec3>> edges;
        QVector<Vec3> points;
        bool hasBbox = false;
        Vec3 bboxMin, bboxMax;
        QString error;
        bool simplified = false;
        QColor edgeColor;
    };
    struct Bounds {
        Vec3 lo, hi;
        bool valid = false;
    };
    struct Projected {
        QPointF p;
        double depth = 0.0;
    };

    Basis basis() const;
    Projected project(const Vec3 &v, const Basis &b) const;
    void buildScene();
    QVector<Surface> readSurfaces();
    Bounds sceneBounds() const;
    Bounds visibleBounds() const;
    void drawBackground(QPainter &p);
    void drawGrid(QPainter &p, const Basis &b);
    void drawDomain(QPainter &p, const Basis &b);
    void drawBoundaries(QPainter &p, const Basis &b);
    void drawFaces(QPainter &p, const Basis &b);
    void drawPoints(QPainter &p, const Basis &b);
    void drawEdges(QPainter &p, const Basis &b);
    void drawTriad(QPainter &p, const Basis &b);
    void drawHud(QPainter &p);
    void drawEmpty(QPainter &p);
    int pick(const QPointF &pos) const;

    CaseModel m_model;
    bool m_hasCase = false;
    QVector<Surface> m_surfaces;
    QHash<QString, QVector<Triangle>> m_stlCache;
    int m_selected = -1;
    bool m_showGrid = true;
    bool m_showEdges = true;
    bool m_showPoints = true;
    bool m_fitPending = true;
    bool m_simplified = false;

    double m_yaw = -55.0 * 3.14159265358979323846 / 180.0;
    double m_pitch = 27.0 * 3.14159265358979323846 / 180.0;
    Vec3 m_target;
    double m_scale = 220.0;
    QPointF m_pan;

    Qt::MouseButton m_dragButton = Qt::NoButton;
    QPointF m_press;
    QPointF m_last;
    bool m_dragged = false;
};
