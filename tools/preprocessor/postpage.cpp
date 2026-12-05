#include "postpage.h"

#include "theme.h"
#include "uihelpers.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QFontMetrics>
#include <QFrame>
#include <QHBoxLayout>
#include <QLabel>
#include <QMessageBox>
#include <QPushButton>
#include <QScrollArea>
#include <QSettings>
#include <QSignalBlocker>
#include <QSlider>
#include <QSpinBox>
#include <QVBoxLayout>
#include <QWidget>

#include <algorithm>
#include <cmath>

namespace {

QString shortNumber(double v, int digits = 5)
{
    if (!std::isfinite(v))
        return QStringLiteral("—");
    return QString::number(v, 'g', digits);
}

QWidget *labelledRow(const QString &text, QWidget *w, int labelWidth = 52)
{
    auto *row = new QWidget;
    auto *h = new QHBoxLayout(row);
    h->setContentsMargins(0, 0, 0, 0);
    h->setSpacing(7);
    auto *l = ui::label(text, QStringLiteral("dim"));
    l->setFixedWidth(labelWidth);
    h->addWidget(l);
    h->addWidget(w, 1);
    return row;
}

} // namespace

PostPage::PostPage(QWidget *parent)
    : QWidget(parent)
{
    buildUi();

    m_timer.setTimerType(Qt::PreciseTimer);
    connect(&m_timer, &QTimer::timeout, this, &PostPage::advanceFrame);

    m_prevButton->setEnabled(false);
    m_playButton->setEnabled(false);
    m_nextButton->setEnabled(false);
    m_exportButton->setEnabled(false);
    m_slider->setEnabled(false);
    m_fieldCombo->setEnabled(false);
    m_colorCombo->setEnabled(false);
    m_rangeCombo->setEnabled(false);
    m_densityCombo->setEnabled(false);
    m_vmin->setEnabled(false);
    m_vmax->setEnabled(false);
    m_loop->setEnabled(false);
    m_fps->setEnabled(false);
    m_invert->setEnabled(false);
    m_pointSize->setEnabled(false);
}

void PostPage::buildUi()
{
    auto *root = new QHBoxLayout(this);
    root->setContentsMargins(12, 10, 12, 12);
    root->setSpacing(10);

    auto *scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    scroll->setFixedWidth(302);
    auto *panel = new QWidget;
    auto *side = new QVBoxLayout(panel);
    side->setContentsMargins(0, 0, 4, 0);
    side->setSpacing(9);

    auto *dataset = new ui::Card(QStringLiteral("结果集"));
    m_openButton = new QPushButton(QStringLiteral("打开结果目录…"));
    m_openButton->setProperty("role", "primary");
    dataset->add(m_openButton);
    m_pathLabel = ui::label(QStringLiteral("未打开"), QStringLiteral("tiny"));
    m_pathLabel->setWordWrap(false);
    m_pathLabel->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    dataset->add(m_pathLabel);
    m_infoLabel = ui::label(
        QStringLiteral("支持 result*.sphbin（4 场）或 result*.dat（4/14 列）。"),
        QStringLiteral("tiny"));
    m_infoLabel->setWordWrap(true);
    dataset->add(m_infoLabel);
    m_exportButton = new QPushButton(QStringLiteral("导出当前帧 PNG…"));
    m_exportButton->setProperty("role", "mini");
    dataset->add(m_exportButton);
    side->addWidget(dataset);

    auto *play = new ui::Card(QStringLiteral("播放"));
    auto *buttons = new QHBoxLayout;
    buttons->setContentsMargins(0, 0, 0, 0);
    buttons->setSpacing(5);
    m_prevButton = new QPushButton(QStringLiteral("上一帧"));
    m_prevButton->setProperty("role", "mini");
    m_playButton = new QPushButton(QStringLiteral("播放"));
    m_playButton->setProperty("role", "primary");
    m_nextButton = new QPushButton(QStringLiteral("下一帧"));
    m_nextButton->setProperty("role", "mini");
    buttons->addWidget(m_prevButton);
    buttons->addWidget(m_playButton, 1);
    buttons->addWidget(m_nextButton);
    play->addLayout(buttons);
    m_slider = new QSlider(Qt::Horizontal);
    m_slider->setRange(0, 0);
    play->add(m_slider);
    m_frameLabel = ui::label(QStringLiteral("未加载帧"), QStringLiteral("tiny"));
    play->add(m_frameLabel);
    auto *speedRow = new QHBoxLayout;
    speedRow->setContentsMargins(0, 0, 0, 0);
    speedRow->setSpacing(6);
    m_fps = new QSpinBox;
    m_fps->setRange(1, 30);
    m_fps->setValue(8);
    m_fps->setSuffix(QStringLiteral(" fps"));
    m_fps->setAlignment(Qt::AlignRight);
    m_loop = new QCheckBox(QStringLiteral("循环"));
    m_loop->setChecked(true);
    speedRow->addWidget(ui::label(QStringLiteral("速度"), QStringLiteral("dim")));
    speedRow->addWidget(m_fps);
    speedRow->addWidget(m_loop);
    speedRow->addStretch(1);
    play->addLayout(speedRow);
    side->addWidget(play);

    auto *display = new ui::Card(QStringLiteral("显示"));
    m_fieldCombo = new QComboBox;
    m_colorCombo = new QComboBox;
    for (ResultColorMap map : resultColorMaps())
        m_colorCombo->addItem(resultColorMapLabel(map), int(map));
    m_rangeCombo = new QComboBox;
    m_rangeCombo->addItem(QStringLiteral("当前帧 1–99%"), 0);
    m_rangeCombo->addItem(QStringLiteral("当前帧 min–max"), 1);
    m_rangeCombo->addItem(QStringLiteral("手动"), 2);
    m_vmin = new QDoubleSpinBox;
    m_vmin->setRange(-1e12, 1e12);
    m_vmin->setDecimals(5);
    m_vmin->setKeyboardTracking(false);
    m_vmin->setAlignment(Qt::AlignRight);
    m_vmin->setMinimumWidth(70);
    m_vmax = new QDoubleSpinBox;
    m_vmax->setRange(-1e12, 1e12);
    m_vmax->setDecimals(5);
    m_vmax->setKeyboardTracking(false);
    m_vmax->setAlignment(Qt::AlignRight);
    m_vmax->setMinimumWidth(70);
    m_invert = new QCheckBox(QStringLiteral("反转色标"));
    m_pointSize = new QDoubleSpinBox;
    m_pointSize->setRange(0.8, 8.0);
    m_pointSize->setSingleStep(0.2);
    m_pointSize->setValue(1.7);
    m_pointSize->setSuffix(QStringLiteral(" px"));
    m_pointSize->setAlignment(Qt::AlignRight);
    m_densityCombo = new QComboBox;
    m_densityCombo->addItem(QStringLiteral("15 万"), 150000);
    m_densityCombo->addItem(QStringLiteral("30 万"), 300000);
    m_densityCombo->addItem(QStringLiteral("60 万"), 600000);
    m_densityCombo->addItem(QStringLiteral("全部"), 0);
    m_densityCombo->setCurrentIndex(1);

    display->add(labelledRow(QStringLiteral("场"), m_fieldCombo));
    display->add(labelledRow(QStringLiteral("色标"), m_colorCombo));
    display->add(labelledRow(QStringLiteral("值域"), m_rangeCombo));
    auto *rangeRow = new QHBoxLayout;
    rangeRow->setContentsMargins(0, 0, 0, 0);
    rangeRow->setSpacing(5);
    rangeRow->addWidget(m_vmin);
    rangeRow->addWidget(ui::label(QStringLiteral("–"), QStringLiteral("dim")));
    rangeRow->addWidget(m_vmax);
    display->addLayout(rangeRow);
    display->add(m_invert);
    display->add(labelledRow(QStringLiteral("点大小"), m_pointSize));
    display->add(labelledRow(QStringLiteral("点密度"), m_densityCombo));
    side->addWidget(display);

    m_statsLabel = ui::label(QStringLiteral("显示点数/范围会在这里显示"), QStringLiteral("tiny"));
    m_statsLabel->setWordWrap(true);
    side->addWidget(m_statsLabel);
    auto *hint = ui::label(
        QStringLiteral("左键旋转 · 右键平移 · 滚轮缩放 · 双击/F 复位。\n"
                       "CUDA 二进制结果为 x,y,z,p 四场；文本结果可切速度/密度/itype。"),
        QStringLiteral("tiny"));
    hint->setWordWrap(true);
    side->addWidget(hint);
    side->addStretch(1);
    panel->setLayout(side);
    scroll->setWidget(panel);
    root->addWidget(scroll);

    auto *center = new QWidget;
    auto *cl = new QVBoxLayout(center);
    cl->setContentsMargins(0, 0, 0, 0);
    cl->setSpacing(7);
    m_view = new ResultView;
    cl->addWidget(m_view, 1);
    auto *footer = new QFrame;
    footer->setObjectName(QStringLiteral("postFooter"));
    auto *fl = new QHBoxLayout(footer);
    fl->setContentsMargins(10, 4, 10, 4);
    fl->setSpacing(10);
    m_bar = new ColorBar;
    fl->addWidget(m_bar, 1);
    m_statusLabel = ui::label(QStringLiteral("打开结果目录开始"), QStringLiteral("tiny"));
    m_statusLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    fl->addWidget(m_statusLabel);
    cl->addWidget(footer);
    root->addWidget(center, 1);

    connect(m_openButton, &QPushButton::clicked, this, &PostPage::openDialog);
    connect(m_exportButton, &QPushButton::clicked, this, &PostPage::exportFrame);
    connect(m_prevButton, &QPushButton::clicked, this, [this] {
        if (m_current > 0) {
            stopPlay();
            loadFrame(m_current - 1, false);
        }
    });
    connect(m_nextButton, &QPushButton::clicked, this, [this] {
        if (m_current + 1 < m_set.frameCount()) {
            stopPlay();
            loadFrame(m_current + 1, false);
        }
    });
    connect(m_playButton, &QPushButton::clicked, this, &PostPage::togglePlay);
    connect(m_slider, &QSlider::valueChanged, this, [this](int value) {
        if (m_syncing || value == m_current)
            return;
        stopPlay();
        loadFrame(value, false);
    });
    connect(m_fieldCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this] { if (!m_syncing) updateScalar(); });
    connect(m_colorCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this] { if (!m_syncing) updateColor(); });
    connect(m_rangeCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this] { if (!m_syncing) updateScalar(); });
    connect(m_vmin, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
            this, [this] { if (!m_syncing) applyManualRange(); });
    connect(m_vmax, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
            this, [this] { if (!m_syncing) applyManualRange(); });
    connect(m_invert, &QCheckBox::toggled, this, [this] { if (!m_syncing) updateColor(); });
    connect(m_pointSize, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
            this, [this](double v) { m_view->setPointSize(v); });
    connect(m_densityCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this] {
        if (!m_syncing && m_current >= 0)
            loadFrame(m_current, false);
    });
    connect(m_fps, QOverload<int>::of(&QSpinBox::valueChanged), this, [this](int fps) {
        if (m_playing)
            m_timer.start(1000 / std::max(1, fps));
    });
}

bool PostPage::openPath(const QString &path, QString *error)
{
    ResultSet set;
    QString e;
    if (!set.scan(path, &e)) {
        if (error) *error = e;
        m_statusLabel->setText(e);
        return false;
    }
    stopPlay();
    m_set = set;
    m_frame = ResultFrame();
    m_values.clear();
    m_current = -1;
    m_view->clear();
    m_bar->clear();

    const QFileInfo fi(m_set.directory());
    const QFontMetrics fm(m_pathLabel->font());
    m_pathLabel->setText(fm.elidedText(QDir::toNativeSeparators(m_set.directory()),
                                       Qt::ElideMiddle, 270));
    m_pathLabel->setToolTip(m_set.directory());
    m_infoLabel->setText(QStringLiteral("%1\n%2 帧 · %3 点/帧")
                             .arg(m_set.formatLabel(),
                                  QString::number(m_set.frameCount()),
                                  CaseModel::formatCount(m_set.pointCount())));

    updateFields();

    m_syncing = true;
    m_slider->setRange(0, std::max(0, m_set.frameCount() - 1));
    m_slider->setValue(0);
    m_syncing = false;

    m_fieldCombo->setEnabled(!m_set.fields().isEmpty());
    m_colorCombo->setEnabled(true);
    m_rangeCombo->setEnabled(true);
    m_densityCombo->setEnabled(true);
    m_pointSize->setEnabled(true);
    m_invert->setEnabled(true);
    m_loop->setEnabled(true);
    m_fps->setEnabled(true);
    m_prevButton->setEnabled(m_set.frameCount() > 1);
    m_playButton->setEnabled(m_set.frameCount() > 1);
    m_nextButton->setEnabled(m_set.frameCount() > 1);
    m_exportButton->setEnabled(true);
    m_slider->setEnabled(m_set.frameCount() > 1);
    m_statusLabel->setText(QStringLiteral("已加载 %1 帧").arg(m_set.frameCount()));
    if (!loadFrame(0, true)) {
        if (error) *error = m_statusLabel->text();
        return false;
    }
    QSettings(QStringLiteral("SPH"), QStringLiteral("SphPreProcessorCpp"))
        .setValue(QStringLiteral("post/lastDir"), m_set.directory());
    emit stateChanged();
    return true;
}

void PostPage::openDialog()
{
    QSettings settings(QStringLiteral("SPH"), QStringLiteral("SphPreProcessorCpp"));
    const QString start = settings.value(QStringLiteral("post/lastDir"),
                                         QDir::currentPath()).toString();
    const QString dir = QFileDialog::getExistingDirectory(
        this, QStringLiteral("打开结果目录"), start,
        QFileDialog::ShowDirsOnly | QFileDialog::DontResolveSymlinks);
    if (dir.isEmpty())
        return;
    QString error;
    if (!openPath(dir, &error))
        QMessageBox::warning(this, QStringLiteral("读取结果失败"), error);
}

void PostPage::stopPlay()
{
    m_playing = false;
    m_timer.stop();
    if (m_playButton)
        m_playButton->setText(QStringLiteral("播放"));
}

void PostPage::pause()
{
    stopPlay();
}

void PostPage::togglePlay()
{
    if (m_set.isEmpty()) {
        openDialog();
        return;
    }
    if (m_set.frameCount() <= 1)
        return;
    if (m_playing) {
        stopPlay();
        return;
    }
    m_playing = true;
    m_playButton->setText(QStringLiteral("暂停"));
    m_timer.start(1000 / std::max(1, m_fps->value()));
}

void PostPage::advanceFrame()
{
    if (!m_playing || m_set.isEmpty())
        return;
    int next = m_current + 1;
    if (next >= m_set.frameCount()) {
        if (!m_loop->isChecked()) {
            stopPlay();
            return;
        }
        next = 0;
    }
    if (!loadFrame(next, false)) {
        stopPlay();
        return;
    }
}

QString PostPage::displayName() const
{
    return m_set.isEmpty() ? QStringLiteral("未打开结果") : m_set.displayName();
}

void PostPage::updateFields()
{
    QSignalBlocker block(m_fieldCombo);
    m_fieldCombo->clear();
    for (ResultField field : m_set.fields())
        m_fieldCombo->addItem(resultFieldLabel(field), int(field));
    if (m_fieldCombo->count() > 0)
        m_fieldCombo->setCurrentIndex(0);
}

int PostPage::targetSamples() const
{
    return m_densityCombo ? m_densityCombo->currentData().toInt() : 300000;
}

bool PostPage::loadFrame(int index, bool fit)
{
    if (index < 0 || index >= m_set.frameCount())
        return false;
    QString error;
    ResultFrame frame;
    if (!m_set.loadFrame(index, targetSamples(), &frame, &error)) {
        m_statusLabel->setText(error);
        return false;
    }
    m_frame = frame;
    m_current = index;
    m_syncing = true;
    m_slider->setValue(index);
    m_syncing = false;
    m_view->setFrame(m_frame);
    if (fit)
        m_view->fitView();
    updateScalar();
    updateFrameInfo();
    m_statusLabel->setText(QStringLiteral("显示 %1 / %2 点")
                               .arg(m_frame.sampledCount())
                               .arg(m_frame.total));
    return true;
}

void PostPage::updateFrameInfo()
{
    QString text = QStringLiteral("第 %1 / %2 帧")
                       .arg(m_current + 1)
                       .arg(m_set.frameCount());
    if (m_frame.step > 0)
        text += QStringLiteral(" · step %1").arg(m_frame.step);
    text += QStringLiteral(" · %1 点").arg(CaseModel::formatCount(m_frame.total));
    m_frameLabel->setText(text);
}

QVector<float> PostPage::fieldValues(bool *ok) const
{
    if (ok) *ok = false;
    if (m_frame.positions.isEmpty())
        return {};
    const ResultField field = static_cast<ResultField>(
        m_fieldCombo->currentData().toInt());
    const int n = m_frame.positions.size();
    auto valid = [n](const QVector<float> &v) { return v.size() == n; };
    switch (field) {
    case ResultField::Pressure:
        if (valid(m_frame.pressure)) {
            if (ok) *ok = true;
            return m_frame.pressure;
        }
        break;
    case ResultField::Vx:
        if (m_frame.hasVelocity && valid(m_frame.vx)) {
            if (ok) *ok = true;
            return m_frame.vx;
        }
        break;
    case ResultField::Vy:
        if (m_frame.hasVelocity && valid(m_frame.vy)) {
            if (ok) *ok = true;
            return m_frame.vy;
        }
        break;
    case ResultField::Vz:
        if (m_frame.hasVelocity && valid(m_frame.vz)) {
            if (ok) *ok = true;
            return m_frame.vz;
        }
        break;
    case ResultField::Speed: {
        if (!m_frame.hasVelocity || !valid(m_frame.vx) || !valid(m_frame.vy) ||
            !valid(m_frame.vz))
            break;
        QVector<float> out;
        out.reserve(n);
        for (int i = 0; i < n; ++i) {
            const double vx = m_frame.vx[i];
            const double vy = m_frame.vy[i];
            const double vz = m_frame.vz[i];
            out.append(float(std::sqrt(vx * vx + vy * vy + vz * vz)));
        }
        if (ok) *ok = true;
        return out;
    }
    case ResultField::Rho:
        if (m_frame.hasRho && valid(m_frame.rho)) {
            if (ok) *ok = true;
            return m_frame.rho;
        }
        break;
    case ResultField::Itype:
        if (m_frame.hasItype && valid(m_frame.itype)) {
            if (ok) *ok = true;
            return m_frame.itype;
        }
        break;
    }
    return {};
}

void PostPage::updateScalar()
{
    if (m_current < 0 || m_fieldCombo->count() == 0)
        return;
    bool ok = false;
    const QVector<float> values = fieldValues(&ok);
    if (!ok || values.isEmpty()) {
        m_view->setScalar({}, {}, 0, 1, ResultColorMap::Rainbow, false);
        m_bar->clear();
        m_statsLabel->setText(QStringLiteral("当前结果没有该场"));
        return;
    }
    m_values = values;
    QVector<float> finite;
    finite.reserve(values.size());
    double vmin = 0, vmax = 0;
    bool first = true;
    for (float v : values) {
        if (!std::isfinite(v))
            continue;
        finite.append(v);
        if (first) {
            vmin = vmax = v;
            first = false;
        } else {
            vmin = std::min(vmin, double(v));
            vmax = std::max(vmax, double(v));
        }
    }
    if (finite.isEmpty()) {
        m_view->setScalar({}, {}, 0, 1, ResultColorMap::Rainbow, false);
        m_bar->clear();
        m_statsLabel->setText(QStringLiteral("该场全部为 NaN/Inf"));
        return;
    }
    const int mode = m_rangeCombo->currentData().toInt();
    if (mode == 1 || finite.size() < 20) {
        // min–max
    } else if (mode == 0) {
        std::sort(finite.begin(), finite.end());
        const int last = std::max(0, int(finite.size()) - 1);
        const int lo = std::clamp(int(finite.size() * 0.01), 0, last);
        const int hi = std::clamp(int(finite.size() * 0.99), 0, last);
        vmin = finite[lo];
        vmax = finite[hi];
    } else {
        vmin = m_vmin->value();
        vmax = m_vmax->value();
    }
    if (!(vmax > vmin)) {
        const double c = (vmin + vmax) * 0.5;
        const double half = std::max(0.5, std::abs(c) * 0.01);
        vmin = c - half;
        vmax = c + half;
    }
    {
        QSignalBlocker b1(m_vmin), b2(m_vmax);
        m_vmin->setValue(vmin);
        m_vmax->setValue(vmax);
    }
    m_vmin->setEnabled(mode == 2);
    m_vmax->setEnabled(mode == 2);

    ResultField field = static_cast<ResultField>(m_fieldCombo->currentData().toInt());
    const ResultColorMap map = static_cast<ResultColorMap>(
        m_colorCombo->currentData().toInt());
    const bool invert = m_invert->isChecked();
    m_view->setColorMap(map, invert);
    m_view->setScalar(values, resultFieldLabel(field), vmin, vmax, map, invert);
    m_bar->setField(resultFieldLabel(field), resultFieldUnit(field));
    m_bar->setColorMap(map, invert);
    m_bar->setRange(vmin, vmax);
    m_statsLabel->setText(QStringLiteral("显示 %1 / %2 点\n%3 – %4")
                              .arg(CaseModel::formatCount(m_values.size()),
                                   CaseModel::formatCount(m_frame.total),
                                   shortNumber(vmin), shortNumber(vmax)));
}

void PostPage::applyManualRange()
{
    if (m_set.isEmpty() || m_current < 0 || m_frame.positions.isEmpty())
        return;
    if (m_rangeCombo->currentData().toInt() != 2)
        return;
    double vmin = m_vmin->value();
    double vmax = m_vmax->value();
    if (!(vmax > vmin)) {
        m_statusLabel->setText(QStringLiteral("手动值域需要 max > min"));
        return;
    }
    m_view->setRange(vmin, vmax);
    m_bar->setRange(vmin, vmax);
    m_statusLabel->setText(QStringLiteral("手动值域 %1 – %2")
                               .arg(shortNumber(vmin), shortNumber(vmax)));
}

void PostPage::updateColor()
{
    const ResultColorMap map = static_cast<ResultColorMap>(
        m_colorCombo->currentData().toInt());
    const bool invert = m_invert->isChecked();
    m_view->setColorMap(map, invert);
    m_bar->setColorMap(map, invert);
    m_view->update();
    m_bar->update();
}

void PostPage::exportFrame()
{
    if (m_set.isEmpty() || m_current < 0) {
        QMessageBox::information(this, QStringLiteral("还没有结果"),
                                 QStringLiteral("先打开一个结果目录并加载一帧。"));
        return;
    }
    const QString dir = m_set.directory();
    const QString suggested = QDir(dir).filePath(
        QStringLiteral("frame_%1.png").arg(m_frame.number));
    const QString fn = QFileDialog::getSaveFileName(
        this, QStringLiteral("导出当前结果帧"), suggested,
        QStringLiteral("PNG 图片 (*.png)"));
    if (fn.isEmpty())
        return;
    if (!m_view->grab().save(fn)) {
        QMessageBox::warning(this, QStringLiteral("导出失败"),
                             QStringLiteral("无法写入：%1").arg(fn));
        return;
    }
    m_statusLabel->setText(QStringLiteral("已导出 %1").arg(fn));
}
