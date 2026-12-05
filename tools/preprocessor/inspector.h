#pragma once

#include "case.h"

#include <QWidget>

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QSpinBox;
class QStackedWidget;
class QTableWidget;
class QToolButton;

class Inspector : public QWidget {
    Q_OBJECT
public:
    explicit Inspector(QWidget *parent = nullptr);

    void setCase(CaseModel *model, int index);
    void setWorkspaceMode(bool on);
    void refreshValidation();
    int currentIndex() const { return m_index; }

signals:
    void changed();
    void focusRequested();
    void deleteRequested();

private:
    void buildUi();
    QWidget *buildEmptyPage();
    QWidget *buildEditorPage();
    QWidget *buildBoxPage();
    QWidget *buildBoxesPage();
    QWidget *buildStlPage();
    void populate();
    void apply();
    void roleChanged();
    void itypeToggled(bool checked);
    void tableChanged();
    void addBoxRow();
    void removeBoxRows();
    void browseStl();
    void smartAdjust();
    void undoSmart();
    void aiAdjust();
    void updateSmartHint();
    void fitGeometryHeight();
    void syncHeader();
    void updateItypeHint();
    void updateValidation();

    CaseModel *m_model = nullptr;
    int m_index = -1;
    bool m_loading = false;
    bool m_workspaceMode = false;

    QStackedWidget *m_stack = nullptr;
    QLabel *m_title = nullptr;
    QLabel *m_subtitle = nullptr;
    QLabel *m_sourceLabel = nullptr;
    QToolButton *m_focusBtn = nullptr;

    QLineEdit *m_name = nullptr;
    QComboBox *m_role = nullptr;
    QLabel *m_typeBadge = nullptr;
    QStackedWidget *m_geoStack = nullptr;
    QDoubleSpinBox *m_boxSpin[3][2] = {};
    QTableWidget *m_boxes = nullptr;
    QLineEdit *m_stlFile = nullptr;
    QDoubleSpinBox *m_stlScale = nullptr;
    QSpinBox *m_stlSeal = nullptr;
    QDoubleSpinBox *m_stlT[3] = {};
    QDoubleSpinBox *m_stlAxis[3] = {};
    QDoubleSpinBox *m_stlAngle = nullptr;
    QLabel *m_smartInfo = nullptr;
    QPushButton *m_smartButton = nullptr;
    QPushButton *m_smartUndoButton = nullptr;
    QPushButton *m_aiButton = nullptr;
    Part m_smartBefore;
    int m_smartUndoIndex = -1;
    QString m_smartMessage;
    QSpinBox *m_layers = nullptr;
    QLabel *m_layersHint = nullptr;
    QCheckBox *m_itypeCheck = nullptr;
    QDoubleSpinBox *m_itypeSpin = nullptr;
    QLabel *m_itypeHint = nullptr;
    QDoubleSpinBox *m_rho = nullptr;
    QDoubleSpinBox *m_vel[3] = {};
    QLabel *m_validation = nullptr;
};
