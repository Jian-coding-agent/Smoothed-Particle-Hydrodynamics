#pragma once

#include "postview.h"
#include "resultdata.h"

#include <QTimer>
#include <QWidget>

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QPushButton;
class QSlider;
class QSpinBox;

class PostPage : public QWidget {
    Q_OBJECT
public:
    explicit PostPage(QWidget *parent = nullptr);

    bool openPath(const QString &path, QString *error = nullptr);
    void openDialog();
    void exportFrame();
    void togglePlay();
    void pause();
    bool hasResults() const { return !m_set.isEmpty(); }
    QString displayName() const;

signals:
    void stateChanged();

private:
    void buildUi();
    void stopPlay();
    void advanceFrame();
    bool loadFrame(int index, bool fit);
    void updateFields();
    void updateScalar();
    void applyManualRange();
    void updateColor();
    void updateFrameInfo();
    QVector<float> fieldValues(bool *ok) const;
    int targetSamples() const;

    ResultSet m_set;
    ResultFrame m_frame;
    QVector<float> m_values;
    int m_current = -1;
    bool m_syncing = false;
    bool m_playing = false;

    QTimer m_timer;
    ResultView *m_view = nullptr;
    ColorBar *m_bar = nullptr;
    QLabel *m_pathLabel = nullptr;
    QLabel *m_infoLabel = nullptr;
    QLabel *m_frameLabel = nullptr;
    QLabel *m_statsLabel = nullptr;
    QLabel *m_statusLabel = nullptr;
    QPushButton *m_openButton = nullptr;
    QPushButton *m_prevButton = nullptr;
    QPushButton *m_playButton = nullptr;
    QPushButton *m_nextButton = nullptr;
    QPushButton *m_exportButton = nullptr;
    QSlider *m_slider = nullptr;
    QComboBox *m_fieldCombo = nullptr;
    QComboBox *m_colorCombo = nullptr;
    QComboBox *m_rangeCombo = nullptr;
    QComboBox *m_densityCombo = nullptr;
    QDoubleSpinBox *m_vmin = nullptr;
    QDoubleSpinBox *m_vmax = nullptr;
    QDoubleSpinBox *m_pointSize = nullptr;
    QSpinBox *m_fps = nullptr;
    QCheckBox *m_loop = nullptr;
    QCheckBox *m_invert = nullptr;
};
