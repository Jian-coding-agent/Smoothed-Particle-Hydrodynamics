#include "boundarydialog.h"

#include "theme.h"
#include "uihelpers.h"

#include <QComboBox>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QVBoxLayout>

BoundaryDialog::BoundaryDialog(const DomainBoundaries &boundaries, const Vec3 &domainMin,
                               const Vec3 &domainMax, double spacing, QWidget *parent)
    : QDialog(parent)
    , m_min(domainMin)
    , m_max(domainMax)
    , m_spacing(spacing)
    , m_boundaries(boundaries)
{
    setWindowTitle(QStringLiteral("计算域边界条件"));
    setModal(true);
    resize(650, 610);

    auto *root = new QVBoxLayout(this);
    root->setContentsMargins(16, 14, 16, 14);
    root->setSpacing(9);
    root->addWidget(ui::label(QStringLiteral("域边界 / 开放边界"), QStringLiteral("section")));
    auto *domainInfo = ui::label(
        QStringLiteral("计算域 %1 × %2 × %3 m · 默认四周刚壁；"
                       "开放边界会随 deck 导出 <deck>.bc.json")
            .arg(m_max.x - m_min.x, 0, 'g', 4)
            .arg(m_max.y - m_min.y, 0, 'g', 4)
            .arg(m_max.z - m_min.z, 0, 'g', 4),
        QStringLiteral("tiny"));
    domainInfo->setWordWrap(true);
    root->addWidget(domainInfo);

    auto *faceCard = new ui::Card(QStringLiteral("入口 / 出口面"));
    auto *faceRow = new QHBoxLayout;
    faceRow->setContentsMargins(0, 0, 0, 0);
    faceRow->setSpacing(8);
    m_inletFace = new QComboBox;
    m_inletFace->setObjectName(QStringLiteral("boundaryInletCombo"));
    m_outletFace = new QComboBox;
    m_outletFace->setObjectName(QStringLiteral("boundaryOutletCombo"));
    for (QComboBox *combo : {m_inletFace, m_outletFace}) {
        combo->addItem(QStringLiteral("无（wall）"), -1);
        for (int i = 0; i < 6; ++i)
            combo->addItem(DomainBoundaries::faceLabel(i) + QStringLiteral(" 面"), i);
    }
    faceRow->addWidget(ui::labelled(QStringLiteral("入口"), m_inletFace, 36), 1);
    faceRow->addWidget(ui::labelled(QStringLiteral("出口"), m_outletFace, 36), 1);
    faceCard->addLayout(faceRow);
    faceCard->add(ui::label(
        QStringLiteral("入口和出口必须是相对的两个面；其余四面自动按 wall 处理。"),
        QStringLiteral("tiny")));
    root->addWidget(faceCard);

    auto *inlet = new ui::Card(QStringLiteral("入口参数"));
    auto *modeRow = new QHBoxLayout;
    modeRow->setContentsMargins(0, 0, 0, 0);
    modeRow->setSpacing(8);
    m_mode = new QComboBox;
    m_mode->addItem(QStringLiteral("法向速度"), QStringLiteral("velocity"));
    m_mode->addItem(QStringLiteral("体积流量"), QStringLiteral("flow_rate"));
    m_value = ui::spin(0.0, 1e6, 0.5, 6, QStringLiteral("m/s"));
    m_value->setObjectName(QStringLiteral("boundaryInletValue"));
    modeRow->addWidget(ui::labelled(QStringLiteral("给定"), m_mode, 42), 1);
    modeRow->addWidget(ui::labelled(QStringLiteral("数值"), m_value, 42), 1);
    inlet->addLayout(modeRow);

    auto *profileRow = new QHBoxLayout;
    profileRow->setContentsMargins(0, 0, 0, 0);
    profileRow->setSpacing(8);
    m_profile = new QComboBox;
    m_profile->addItem(QStringLiteral("均匀"), QStringLiteral("uniform"));
    m_profile->addItem(QStringLiteral("抛物线（断面）"), QStringLiteral("parabolic"));
    m_density = ui::spin(1.0, 5000.0, 1000.0, 3, QStringLiteral("kg/m³"));
    profileRow->addWidget(ui::labelled(QStringLiteral("剖面"), m_profile, 42), 1);
    profileRow->addWidget(ui::labelled(QStringLiteral("密度"), m_density, 42), 1);
    inlet->addLayout(profileRow);

    m_depth = ui::spin(0.0, 1000.0, 0.0, 6, QStringLiteral("m"));
    m_depth->setToolTip(QStringLiteral("入口水层厚度，从计算域 z 最小值向上量；0 表示整个入口断面"));
    inlet->add(ui::labelled(QStringLiteral("入口水深"), m_depth));
    m_computed = ui::label({}, QStringLiteral("tiny"));
    m_computed->setWordWrap(true);
    inlet->add(m_computed);
    root->addWidget(inlet);

    auto *outlet = new ui::Card(QStringLiteral("出口参数"));
    m_pressure = ui::spin(-1e9, 1e9, 0.0, 4, QStringLiteral("Pa (表压)"));
    m_pressure->setToolTip(QStringLiteral("0 表示与大气相通；正压会抑制出口流动"));
    outlet->add(ui::labelled(QStringLiteral("出口压力"), m_pressure));
    m_outletDepth = ui::spin(0.0, 1000.0, 0.0, 6, QStringLiteral("m"));
    m_outletDepth->setToolTip(QStringLiteral("出口水层厚度；0 表示整个出口断面"));
    outlet->add(ui::labelled(QStringLiteral("出口水深"), m_outletDepth));
    root->addWidget(outlet);

    m_summary = ui::label(QStringLiteral("四周刚壁"), QStringLiteral("value"));
    root->addWidget(m_summary);
    m_message = ui::label({}, QStringLiteral("tiny"));
    m_message->setWordWrap(true);
    root->addWidget(m_message, 1);

    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Cancel);
    m_ok = buttons->addButton(QStringLiteral("应用"), QDialogButtonBox::AcceptRole);
    m_ok->setProperty("role", "primary");
    buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("取消"));
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    connect(m_ok, &QPushButton::clicked, this, &BoundaryDialog::accept);
    root->addWidget(buttons);

    const int in = boundaries.inletFace();
    const int out = boundaries.outletFace();
    m_inletFace->setCurrentIndex(m_inletFace->findData(in >= 0 ? in : -1));
    m_outletFace->setCurrentIndex(m_outletFace->findData(out >= 0 ? out : -1));
    if (in >= 0) {
        const FaceBoundary &f = boundaries.faces[in];
        m_mode->setCurrentIndex(m_mode->findData(
            f.inletMode == InletMode::FlowRate ? QStringLiteral("flow_rate")
                                               : QStringLiteral("velocity")));
        m_value->setValue(f.inletValue);
        m_profile->setCurrentIndex(m_profile->findData(
            f.profile == InletProfile::Parabolic ? QStringLiteral("parabolic")
                                                 : QStringLiteral("uniform")));
        m_depth->setValue(f.fluidDepth);
        m_density->setValue(f.density);
    }
    if (out >= 0) {
        m_pressure->setValue(boundaries.faces[out].pressure);
        m_outletDepth->setValue(boundaries.faces[out].fluidDepth);
    }

    connect(m_inletFace, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &BoundaryDialog::refresh);
    connect(m_outletFace, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &BoundaryDialog::refresh);
    connect(m_mode, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &BoundaryDialog::refresh);
    connect(m_profile, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &BoundaryDialog::refresh);
    for (QDoubleSpinBox *spin : {m_value, m_depth, m_density, m_pressure, m_outletDepth})
        connect(spin, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
                this, &BoundaryDialog::refresh);
    refresh();
}

DomainBoundaries BoundaryDialog::current() const
{
    DomainBoundaries b;
    const int in = m_inletFace->currentData().toInt();
    const int out = m_outletFace->currentData().toInt();
    if (in >= 0) {
        FaceBoundary &f = b.faces[in];
        f.type = DomainBcType::Inlet;
        f.inletMode = m_mode->currentData().toString() == QStringLiteral("flow_rate")
            ? InletMode::FlowRate : InletMode::Velocity;
        f.inletValue = m_value->value();
        f.profile = m_profile->currentData().toString() == QStringLiteral("parabolic")
            ? InletProfile::Parabolic : InletProfile::Uniform;
        f.fluidDepth = m_depth->value();
        f.density = m_density->value();
    }
    if (out >= 0) {
        FaceBoundary &f = b.faces[out];
        f.type = DomainBcType::Outlet;
        f.pressure = m_pressure->value();
        f.fluidDepth = m_outletDepth->value();
    }
    return b;
}

void BoundaryDialog::refresh()
{
    const int in = m_inletFace->currentData().toInt();
    const int out = m_outletFace->currentData().toInt();
    const bool hasIn = in >= 0;
    const bool hasOut = out >= 0;
    for (QWidget *w : {static_cast<QWidget *>(m_mode), static_cast<QWidget *>(m_value),
                       static_cast<QWidget *>(m_profile), static_cast<QWidget *>(m_depth),
                       static_cast<QWidget *>(m_density)})
        w->setEnabled(hasIn);
    for (QWidget *w : {static_cast<QWidget *>(m_pressure),
                       static_cast<QWidget *>(m_outletDepth)})
        w->setEnabled(hasOut);

    const bool flow = m_mode->currentData().toString() == QStringLiteral("flow_rate");
    m_value->setSuffix(flow ? QStringLiteral(" m³/s") : QStringLiteral(" m/s"));

    const DomainBoundaries b = current();
    const QVector<Issue> issues = b.validate(m_min, m_max, m_spacing);
    QStringList errors, warnings;
    for (const Issue &i : issues) {
        if (i.level == Issue::Level::Error)
            errors << i.message;
        else if (i.level == Issue::Level::Warning)
            warnings << i.message;
    }
    m_ok->setEnabled(b.hasOpen() ? errors.isEmpty() : true);
    m_summary->setText(b.summary());

    if (hasIn) {
        const double area = b.wetArea(in, m_min, m_max);
        const double mean = b.meanVelocity(in, m_min, m_max);
        const double q = b.flowRate(in, m_min, m_max);
        const double center = b.faces[in].profile == InletProfile::Parabolic ? mean * 1.5 : mean;
        QString text = QStringLiteral("湿面积 %1 m² · 平均法向速度 %2 m/s · 流量 %3 m³/s")
                           .arg(area, 0, 'f', 4)
                           .arg(mean, 0, 'g', 4)
                           .arg(q, 0, 'g', 4);
        if (b.faces[in].profile == InletProfile::Parabolic)
            text += QStringLiteral(" · 中心速度约 %1 m/s").arg(center, 0, 'g', 4);
        m_computed->setText(text);
    } else {
        m_computed->setText(QStringLiteral("入口面未启用。"));
    }

    if (!errors.isEmpty()) {
        QString html = QStringLiteral("<span style='color:#f87171;font-weight:600;'>边界无效</span>");
        for (const QString &e : errors)
            html += QStringLiteral("<br>· %1").arg(e.toHtmlEscaped());
        m_message->setText(html);
    } else if (!warnings.isEmpty()) {
        QString html = QStringLiteral("<span style='color:#fbbf24;'>提示</span>");
        for (const QString &w : warnings)
            html += QStringLiteral("<br>· %1").arg(w.toHtmlEscaped());
        m_message->setText(html);
    } else {
        m_message->setText(QStringLiteral("<span style='color:#4ade80;'>四周刚壁，未启用开放边界。</span>"));
    }
}

void BoundaryDialog::accept()
{
    m_boundaries = current();
    if (m_boundaries.hasOpen()) {
        const QVector<Issue> issues = m_boundaries.validate(m_min, m_max, m_spacing);
        for (const Issue &i : issues) {
            if (i.level == Issue::Level::Error) {
                refresh();
                return;
            }
        }
    }
    QDialog::accept();
}
