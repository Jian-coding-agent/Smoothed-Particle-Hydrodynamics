#pragma once

#include "case.h"

#include <QDialog>

class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QPushButton;

class BoundaryDialog : public QDialog {
public:
    BoundaryDialog(const DomainBoundaries &boundaries, const Vec3 &domainMin,
                   const Vec3 &domainMax, double spacing, QWidget *parent = nullptr);

    DomainBoundaries boundaries() const { return m_boundaries; }

private:
    void refresh();
    void accept() override;

    DomainBoundaries current() const;

    Vec3 m_min, m_max;
    double m_spacing = 0.01;
    DomainBoundaries m_boundaries;

    QComboBox *m_inletFace = nullptr;
    QComboBox *m_outletFace = nullptr;
    QComboBox *m_mode = nullptr;
    QComboBox *m_profile = nullptr;
    QDoubleSpinBox *m_value = nullptr;
    QDoubleSpinBox *m_depth = nullptr;
    QDoubleSpinBox *m_density = nullptr;
    QDoubleSpinBox *m_pressure = nullptr;
    QDoubleSpinBox *m_outletDepth = nullptr;
    QLabel *m_computed = nullptr;
    QLabel *m_summary = nullptr;
    QLabel *m_message = nullptr;
    QPushButton *m_ok = nullptr;
};
