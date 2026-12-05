#include "inspector.h"

#include "aigeometrydialog.h"
#include "stl.h"
#include "theme.h"
#include "uihelpers.h"

#include <QAbstractItemView>
#include <QCheckBox>
#include <QComboBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QScrollArea>
#include <QSpinBox>
#include <QStackedWidget>
#include <QStyledItemDelegate>
#include <QTableWidget>
#include <QToolButton>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

namespace {

class NumberDelegate : public QStyledItemDelegate {
public:
    explicit NumberDelegate(QObject *parent = nullptr) : QStyledItemDelegate(parent) {}
    QWidget *createEditor(QWidget *parent, const QStyleOptionViewItem &,
                          const QModelIndex &) const override
    {
        auto *s = new QDoubleSpinBox(parent);
        s->setRange(-1e6, 1e6);
        s->setDecimals(6);
        s->setSingleStep(0.01);
        s->setKeyboardTracking(false);
        return s;
    }
    void setEditorData(QWidget *editor, const QModelIndex &index) const override
    {
        auto *s = static_cast<QDoubleSpinBox *>(editor);
        bool ok = false;
        const double v = index.data(Qt::UserRole).toDouble(&ok);
        s->setValue(ok ? v : index.data(Qt::EditRole).toDouble());
    }
    void setModelData(QWidget *editor, QAbstractItemModel *model,
                      const QModelIndex &index) const override
    {
        auto *s = static_cast<QDoubleSpinBox *>(editor);
        model->setData(index, s->value(), Qt::UserRole);
        model->setData(index, QString::number(s->value(), 'g', 6), Qt::DisplayRole);
    }
};

QString fmt6(double v) { return QString::number(v, 'g', 6); }

void copyGeometry(Part &dst, const Part &src)
{
    dst.geom = src.geom;
    dst.boxes = src.boxes;
    dst.stlFile = src.stlFile;
    dst.stlScale = src.stlScale;
    dst.hasRotate = src.hasRotate;
    dst.rotate = src.rotate;
    dst.translate = src.translate;
    dst.seal = src.seal;
}

struct SmartCounts {
    int boxes = 0;
    int reversed = 0;
    int outside = 0;
    int misaligned = 0;
    int thin = 0;
    int changed = 0;
};

} // namespace

Inspector::Inspector(QWidget *parent) : QWidget(parent)
{
    setMinimumWidth(345);
    buildUi();
}

void Inspector::buildUi()
{
    auto *root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    root->setSpacing(0);

    auto *header = new QFrame;
    header->setObjectName(QStringLiteral("centerHeader"));
    auto *h = new QHBoxLayout(header);
    h->setContentsMargins(15, 11, 12, 11);
    h->setSpacing(8);
    auto *titles = new QVBoxLayout;
    titles->setSpacing(1);
    titles->addWidget(ui::label(QStringLiteral("属性检查器"), QStringLiteral("overline")));
    m_title = ui::label(QStringLiteral("未选择部件"), QStringLiteral("value"));
    m_subtitle = ui::label(QStringLiteral("在视口或左侧列表中选择一个部件"),
                           QStringLiteral("dim"));
    titles->addWidget(m_title);
    titles->addWidget(m_subtitle);
    h->addLayout(titles, 1);
    m_focusBtn = ui::iconButton(QStringLiteral("fit"), QStringLiteral("聚焦所选部件"), 16);
    m_focusBtn->setEnabled(false);
    connect(m_focusBtn, &QToolButton::clicked, this, &Inspector::focusRequested);
    h->addWidget(m_focusBtn);
    root->addWidget(header);

    m_stack = new QStackedWidget;
    root->addWidget(m_stack, 1);
    m_stack->addWidget(buildEmptyPage());
    m_stack->addWidget(buildEditorPage());
    m_stack->setCurrentIndex(0);
}

QWidget *Inspector::buildEmptyPage()
{
    auto *page = new QWidget;
    auto *lay = new QVBoxLayout(page);
    lay->setContentsMargins(28, 40, 28, 28);
    lay->setSpacing(12);
    lay->addStretch(1);
    auto *icon = new QLabel;
    icon->setPixmap(theme::icon(QStringLiteral("cube"), QColor("#36536d"), 46)
                        .pixmap(46, 46));
    icon->setAlignment(Qt::AlignCenter);
    lay->addWidget(icon);
    auto *t = ui::label(QStringLiteral("选择一个部件"), QStringLiteral("section"));
    t->setAlignment(Qt::AlignCenter);
    lay->addWidget(t);
    auto *d = ui::label(QStringLiteral("在 3D 视口中点击几何，或在左侧部件列表中选择。\n"
                                       "选中后可编辑名称、角色、几何和物理参数。"),
                        QStringLiteral("dim"));
    d->setWordWrap(true);
    d->setAlignment(Qt::AlignCenter);
    lay->addWidget(d);
    lay->addStretch(2);
    return page;
}

QWidget *Inspector::buildEditorPage()
{
    auto *scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    auto *content = new QWidget;
    auto *lay = new QVBoxLayout(content);
    lay->setContentsMargins(12, 12, 12, 16);
    lay->setSpacing(11);

    auto *basic = new ui::Card(QStringLiteral("基本信息"));
    m_name = new QLineEdit;
    m_name->setPlaceholderText(QStringLiteral("部件名称"));
    connect(m_name, &QLineEdit::editingFinished, this, &Inspector::apply);
    basic->add(ui::labelled(QStringLiteral("名称"), m_name));
    m_role = new QComboBox;
    for (Role r : {Role::Fluid, Role::Elastic, Role::Rigid})
        m_role->addItem(theme::roleDot(r), QStringLiteral("%1   ·   itype %2")
                        .arg(roleLabel(r)).arg(roleItype(r)), int(r));
    connect(m_role, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &Inspector::roleChanged);
    basic->add(ui::labelled(QStringLiteral("角色"), m_role));
    auto *typeRow = new QHBoxLayout;
    typeRow->setContentsMargins(0, 0, 0, 0);
    typeRow->addWidget(ui::label(QStringLiteral("几何类型"), QStringLiteral("dim")));
    typeRow->addStretch(1);
    m_typeBadge = ui::label(QStringLiteral("长方体"));
    m_typeBadge->setObjectName(QStringLiteral("badge"));
    typeRow->addWidget(m_typeBadge);
    basic->addLayout(typeRow);
    m_sourceLabel = ui::label({}, QStringLiteral("tiny"));
    m_sourceLabel->setWordWrap(true);
    basic->add(m_sourceLabel);
    lay->addWidget(basic);

    auto *geo = new ui::Card(QStringLiteral("几何"));
    m_geoStack = new QStackedWidget;
    m_geoStack->addWidget(buildBoxPage());
    m_geoStack->addWidget(buildBoxesPage());
    m_geoStack->addWidget(buildStlPage());
    geo->add(m_geoStack);
    geo->add(ui::divider());
    geo->add(ui::label(QStringLiteral("智能修改"), QStringLiteral("dim")));
    m_smartInfo = ui::label({}, QStringLiteral("tiny"));
    m_smartInfo->setWordWrap(true);
    geo->add(m_smartInfo);
    auto *smartRow = new QHBoxLayout;
    smartRow->setContentsMargins(0, 0, 0, 0);
    smartRow->setSpacing(6);
    m_smartButton = new QPushButton(QStringLiteral("智能修改几何"));
    m_smartButton->setObjectName(QStringLiteral("smartGeometryButton"));
    m_smartButton->setProperty("role", "primary");
    m_smartButton->setToolTip(
        QStringLiteral("按粒子间距对齐格点、收进计算域、修正反向/过薄盒体；"
                       "STL 会修正 scale/旋转轴并把包围盒收进计算域"));
    m_smartUndoButton = new QPushButton(QStringLiteral("撤销"));
    m_smartUndoButton->setObjectName(QStringLiteral("smartGeometryUndo"));
    m_smartUndoButton->setProperty("role", "mini");
    m_smartUndoButton->setVisible(false);
    smartRow->addWidget(m_smartButton, 1);
    smartRow->addWidget(m_smartUndoButton);
    geo->addLayout(smartRow);
    m_aiButton = new QPushButton(QStringLiteral("AI 修改…"));
    m_aiButton->setObjectName(QStringLiteral("aiGeometryButton"));
    m_aiButton->setProperty("role", "mini");
    m_aiButton->setToolTip(
        QStringLiteral("调用 OpenAI-compatible 大模型，让它根据自然语言返回受约束的几何操作；"
                       "预览确认后才应用"));
    geo->add(m_aiButton);
    connect(m_smartButton, &QPushButton::clicked, this, &Inspector::smartAdjust);
    connect(m_smartUndoButton, &QPushButton::clicked, this, &Inspector::undoSmart);
    connect(m_aiButton, &QPushButton::clicked, this, &Inspector::aiAdjust);
    lay->addWidget(geo);

    auto *phys = new ui::Card(QStringLiteral("物理与角色参数"));
    m_layers = new QSpinBox;
    m_layers->setRange(0, 50);
    m_layers->setKeyboardTracking(false);
    m_layers->setAlignment(Qt::AlignRight);
    m_layers->setFixedWidth(84);
    connect(m_layers, QOverload<int>::of(&QSpinBox::valueChanged),
            this, [this](int) { apply(); });
    auto *layerRow = new QHBoxLayout;
    layerRow->setContentsMargins(0, 0, 0, 0);
    layerRow->addWidget(ui::label(QStringLiteral("壁面层数"), QStringLiteral("dim")));
    layerRow->addStretch(1);
    layerRow->addWidget(m_layers);
    phys->addLayout(layerRow);
    m_layersHint = ui::label({}, QStringLiteral("tiny"));
    m_layersHint->setWordWrap(true);
    phys->add(m_layersHint);

    m_itypeCheck = new QCheckBox(QStringLiteral("覆盖 itype"));
    connect(m_itypeCheck, &QCheckBox::toggled, this, &Inspector::itypeToggled);
    m_itypeSpin = ui::spin(-100, 100, 2, 1, {}, 84);
    m_itypeSpin->setEnabled(false);
    connect(m_itypeSpin, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
            this, [this](double) { apply(); });
    auto *itypeRow = new QHBoxLayout;
    itypeRow->setContentsMargins(0, 0, 0, 0);
    itypeRow->addWidget(m_itypeCheck);
    itypeRow->addStretch(1);
    itypeRow->addWidget(m_itypeSpin);
    phys->addLayout(itypeRow);
    m_itypeHint = ui::label({}, QStringLiteral("tiny"));
    phys->add(m_itypeHint);

    m_rho = ui::spin(1, 30000, 1000, 1, QStringLiteral("kg/m³"));
    connect(m_rho, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
            this, [this](double) { apply(); });
    phys->add(ui::labelled(QStringLiteral("密度 ρ"), m_rho));

    phys->add(ui::label(QStringLiteral("初始速度 v (m/s)"), QStringLiteral("dim")));
    auto *velRow = new QHBoxLayout;
    velRow->setContentsMargins(0, 0, 0, 0);
    velRow->setSpacing(6);
    for (int i = 0; i < 3; ++i) {
        auto *box = new QVBoxLayout;
        box->setSpacing(2);
        auto *a = ui::label(QStringLiteral("xyz").mid(i, 1), QStringLiteral("tiny"));
        a->setAlignment(Qt::AlignCenter);
        m_vel[i] = ui::spin(-1e4, 1e4, 0, 4, {}, 80);
        connect(m_vel[i], QOverload<double>::of(&QDoubleSpinBox::valueChanged),
                this, [this](double) { apply(); });
        box->addWidget(a);
        box->addWidget(m_vel[i]);
        velRow->addLayout(box);
    }
    phys->addLayout(velRow);
    lay->addWidget(phys);

    auto *val = new ui::Card(QStringLiteral("部件检查"));
    m_validation = ui::label({}, QStringLiteral("dim"));
    m_validation->setWordWrap(true);
    m_validation->setTextFormat(Qt::RichText);
    val->add(m_validation);
    lay->addWidget(val);

    auto *actions = new QHBoxLayout;
    actions->setContentsMargins(0, 2, 0, 4);
    actions->setSpacing(7);
    auto *focus = new QPushButton(QStringLiteral("聚焦视图"));
    focus->setIcon(theme::icon(QStringLiteral("fit"), QColor("#a9bfd3"), 15));
    focus->setIconSize(QSize(15, 15));
    connect(focus, &QPushButton::clicked, this, &Inspector::focusRequested);
    actions->addWidget(focus);
    auto *del = new QPushButton(QStringLiteral("删除部件"));
    del->setProperty("role", "danger");
    del->setIcon(theme::icon(QStringLiteral("trash"), QColor("#fca5a5"), 15));
    del->setIconSize(QSize(15, 15));
    connect(del, &QPushButton::clicked, this, &Inspector::deleteRequested);
    actions->addWidget(del);
    actions->addStretch(1);
    lay->addLayout(actions);
    lay->addStretch(1);

    scroll->setWidget(content);
    return scroll;
}

QWidget *Inspector::buildBoxPage()
{
    auto *page = new QWidget;
    auto *lay = new QVBoxLayout(page);
    lay->setContentsMargins(0, 0, 0, 0);
    lay->setSpacing(7);
    const QString colors[3] = {"#f87171", "#4ade80", "#60a5fa"};
    for (int i = 0; i < 3; ++i) {
        auto *row = new QHBoxLayout;
        row->setContentsMargins(0, 0, 0, 0);
        row->setSpacing(6);
        auto *a = ui::label(QStringLiteral("xyz").mid(i, 1));
        a->setStyleSheet(QStringLiteral("color:%1;font-weight:600;font-size:9pt;")
                             .arg(colors[i]));
        a->setFixedWidth(12);
        row->addWidget(a);
        m_boxSpin[i][0] = ui::spin(-1e6, 1e6, 0, 6, {}, 110);
        m_boxSpin[i][1] = ui::spin(-1e6, 1e6, 0.1, 6, {}, 110);
        connect(m_boxSpin[i][0], QOverload<double>::of(&QDoubleSpinBox::valueChanged),
                this, [this](double) { apply(); });
        connect(m_boxSpin[i][1], QOverload<double>::of(&QDoubleSpinBox::valueChanged),
                this, [this](double) { apply(); });
        row->addWidget(m_boxSpin[i][0], 1);
        row->addWidget(ui::label(QStringLiteral("→"), QStringLiteral("tiny")));
        row->addWidget(m_boxSpin[i][1], 1);
        lay->addLayout(row);
    }
    auto *hint = ui::label(QStringLiteral("两端均为闭区间；坐标取到格点上更准确"),
                           QStringLiteral("tiny"));
    hint->setWordWrap(true);
    lay->addWidget(hint);
    return page;
}

QWidget *Inspector::buildBoxesPage()
{
    auto *page = new QWidget;
    auto *lay = new QVBoxLayout(page);
    lay->setContentsMargins(0, 0, 0, 0);
    lay->setSpacing(6);
    auto *top = new QHBoxLayout;
    top->setContentsMargins(0, 0, 0, 0);
    top->addWidget(ui::label(QStringLiteral("x0  y0  z0  →  x1  y1  z1"),
                             QStringLiteral("tiny")));
    top->addStretch(1);
    auto *add = ui::iconButton(QStringLiteral("plus"), QStringLiteral("添加一个 box"), 14);
    add->setFixedSize(26, 24);
    connect(add, &QToolButton::clicked, this, &Inspector::addBoxRow);
    top->addWidget(add);
    auto *del = ui::iconButton(QStringLiteral("minus"), QStringLiteral("删除选中的 box"), 14);
    del->setFixedSize(26, 24);
    connect(del, &QToolButton::clicked, this, &Inspector::removeBoxRows);
    top->addWidget(del);
    lay->addLayout(top);
    m_boxes = new QTableWidget(0, 6);
    m_boxes->setHorizontalHeaderLabels({"x0", "y0", "z0", "x1", "y1", "z1"});
    m_boxes->verticalHeader()->setVisible(false);
    m_boxes->verticalHeader()->setDefaultSectionSize(24);
    m_boxes->setSelectionBehavior(QAbstractItemView::SelectRows);
    m_boxes->setSelectionMode(QAbstractItemView::ExtendedSelection);
    m_boxes->setAlternatingRowColors(true);
    m_boxes->setShowGrid(false);
    m_boxes->setItemDelegate(new NumberDelegate(m_boxes));
    m_boxes->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    m_boxes->horizontalHeader()->setMinimumSectionSize(38);
    m_boxes->setMinimumHeight(180);
    m_boxes->setMaximumHeight(300);
    connect(m_boxes, &QTableWidget::itemChanged, this, &Inspector::tableChanged);
    lay->addWidget(m_boxes);
    auto *hint = ui::label(QStringLiteral("用于重复的栅格结构；重叠部分在渲染时合并"),
                           QStringLiteral("tiny"));
    hint->setWordWrap(true);
    lay->addWidget(hint);
    return page;
}

QWidget *Inspector::buildStlPage()
{
    auto *page = new QWidget;
    auto *lay = new QVBoxLayout(page);
    lay->setContentsMargins(0, 0, 0, 0);
    lay->setSpacing(7);
    auto *fileRow = new QHBoxLayout;
    fileRow->setContentsMargins(0, 0, 0, 0);
    fileRow->setSpacing(5);
    m_stlFile = new QLineEdit;
    m_stlFile->setReadOnly(true);
    m_stlFile->setPlaceholderText(QStringLiteral("选择一个 STL 文件"));
    fileRow->addWidget(m_stlFile, 1);
    auto *browse = new QPushButton(QStringLiteral("浏览"));
    browse->setProperty("role", "mini");
    connect(browse, &QPushButton::clicked, this, &Inspector::browseStl);
    fileRow->addWidget(browse);
    lay->addLayout(fileRow);

    auto *scaleRow = new QHBoxLayout;
    scaleRow->setContentsMargins(0, 0, 0, 0);
    scaleRow->setSpacing(5);
    m_stlScale = ui::spin(1e-6, 1e6, 1, 6, {}, 74);
    m_stlSeal = new QSpinBox;
    m_stlSeal->setRange(0, 10);
    m_stlSeal->setFixedWidth(52);
    m_stlSeal->setKeyboardTracking(false);
    scaleRow->addWidget(ui::label(QStringLiteral("缩放"), QStringLiteral("tiny")));
    scaleRow->addWidget(m_stlScale);
    scaleRow->addSpacing(4);
    scaleRow->addWidget(ui::label(QStringLiteral("封洞"), QStringLiteral("tiny")));
    scaleRow->addWidget(m_stlSeal);
    scaleRow->addStretch(1);
    lay->addLayout(scaleRow);

    lay->addWidget(ui::label(QStringLiteral("平移 (m)"), QStringLiteral("tiny")));
    auto *trans = new QHBoxLayout;
    trans->setContentsMargins(0, 0, 0, 0);
    trans->setSpacing(6);
    for (int i = 0; i < 3; ++i) {
        auto *block = new QVBoxLayout;
        block->setSpacing(1);
        auto *a = ui::label(QStringLiteral("xyz").mid(i, 1), QStringLiteral("tiny"));
        a->setAlignment(Qt::AlignCenter);
        m_stlT[i] = ui::spin(-1e6, 1e6, 0, 6, {}, 80);
        block->addWidget(a);
        block->addWidget(m_stlT[i]);
        trans->addLayout(block);
    }
    lay->addLayout(trans);

    lay->addWidget(ui::label(QStringLiteral("旋转轴 / 角度 (°)"), QStringLiteral("tiny")));
    auto *rot = new QHBoxLayout;
    rot->setContentsMargins(0, 0, 0, 0);
    rot->setSpacing(4);
    for (int i = 0; i < 3; ++i) {
        auto *block = new QVBoxLayout;
        block->setSpacing(1);
        auto *a = ui::label(QStringLiteral("xyz").mid(i, 1), QStringLiteral("tiny"));
        a->setAlignment(Qt::AlignCenter);
        m_stlAxis[i] = ui::spin(-10, 10, i == 2 ? 1 : 0, 2, {}, 56);
        block->addWidget(a);
        block->addWidget(m_stlAxis[i]);
        rot->addLayout(block);
    }
    auto *angleBlock = new QVBoxLayout;
    angleBlock->setSpacing(1);
    auto *al = ui::label(QStringLiteral("角度"), QStringLiteral("tiny"));
    al->setAlignment(Qt::AlignCenter);
    m_stlAngle = ui::spin(-360, 360, 0, 1, {}, 68);
    angleBlock->addWidget(al);
    angleBlock->addWidget(m_stlAngle);
    rot->addLayout(angleBlock);
    lay->addLayout(rot);

    const QList<QDoubleSpinBox *> values = {m_stlScale, m_stlT[0], m_stlT[1],
        m_stlT[2], m_stlAxis[0], m_stlAxis[1], m_stlAxis[2], m_stlAngle};
    for (auto *s : values)
        connect(s, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
                this, [this](double) { apply(); });
    connect(m_stlSeal, QOverload<int>::of(&QSpinBox::valueChanged),
            this, [this](int) { apply(); });
    auto *hint = ui::label(QStringLiteral("毫米模型缩放置 0.001；轴默认 (0,0,1)"),
                           QStringLiteral("tiny"));
    hint->setWordWrap(true);
    lay->addWidget(hint);
    return page;
}

void Inspector::setWorkspaceMode(bool on)
{
    m_workspaceMode = on;
}

void Inspector::setCase(CaseModel *model, int index)
{
    if (model != m_model || index != m_index) {
        m_smartMessage.clear();
        m_smartUndoIndex = -1;
    }
    m_model = model;
    m_index = model ? index : -1;
    if (!model || index < 0 || index >= model->parts.size()) {
        m_stack->setCurrentIndex(0);
        m_title->setText(QStringLiteral("未选择部件"));
        m_subtitle->setText(QStringLiteral("在视口或左侧列表中选择一个部件"));
        m_focusBtn->setEnabled(false);
        m_index = -1;
        return;
    }
    m_stack->setCurrentIndex(1);
    m_focusBtn->setEnabled(true);
    populate();
}

void Inspector::populate()
{
    if (!m_model || m_index < 0 || m_index >= m_model->parts.size())
        return;
    const Part &part = m_model->parts[m_index];
    m_loading = true;
    m_name->setText(part.name);
    m_role->setCurrentIndex(m_role->findData(int(part.role)));
    m_role->setEnabled(part.origin == PartOrigin::Geometry);
    m_typeBadge->setText(part.typeLabel());
    m_sourceLabel->setText(!m_workspaceMode
        ? QStringLiteral("来源：单个 case JSON（几何与条件在同一文件）")
        : part.origin == PartOrigin::InitialCondition
            ? QStringLiteral("来源：simulation 初始条件（仅当前 simulation）")
            : QStringLiteral("来源：workspace 共享 geometry；角色/物理参数属于当前 simulation"));
    if (part.geom == GeomType::Box) m_geoStack->setCurrentIndex(0);
    else if (part.geom == GeomType::Boxes) m_geoStack->setCurrentIndex(1);
    else m_geoStack->setCurrentIndex(2);

    if (part.geom == GeomType::Box) {
        const Box b = part.boxes.isEmpty() ? Box{} : part.boxes.first();
        for (int i = 0; i < 3; ++i) {
            m_boxSpin[i][0]->setValue(b.lo[i]);
            m_boxSpin[i][1]->setValue(b.hi[i]);
        }
    } else if (part.geom == GeomType::Boxes) {
        m_boxes->setRowCount(0);
        for (const Box &b : part.boxes) {
            const int row = m_boxes->rowCount();
            m_boxes->insertRow(row);
            const double vals[6] = {b.lo.x, b.lo.y, b.lo.z, b.hi.x, b.hi.y, b.hi.z};
            for (int c = 0; c < 6; ++c) {
                auto *item = new QTableWidgetItem(fmt6(vals[c]));
                item->setData(Qt::UserRole, vals[c]);
                item->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
                m_boxes->setItem(row, c, item);
            }
        }
    } else if (part.geom == GeomType::Stl) {
        m_stlFile->setText(part.stlFile);
        m_stlScale->setValue(part.stlScale);
        m_stlSeal->setValue(part.seal);
        for (int i = 0; i < 3; ++i) {
            m_stlT[i]->setValue(part.translate[i]);
            m_stlAxis[i]->setValue(part.rotate.axis[i]);
        }
        m_stlAngle->setValue(part.hasRotate ? part.rotate.angleDeg : 0.0);
    }
    m_layers->setValue(part.layers);
    m_layers->setEnabled(part.role == Role::Rigid);
    m_layersHint->setText(part.role == Role::Rigid
        ? QStringLiteral("0 = 填满整个实体；N = 只保留贴合流体的 N 层")
        : QStringLiteral("仅刚性壁使用；当前角色的粒子按整个几何体素化"));
    m_itypeCheck->setChecked(part.hasItype);
    m_itypeSpin->setEnabled(part.hasItype);
    m_itypeSpin->setValue(part.effectiveItype());
    m_rho->setValue(part.rho);
    for (int i = 0; i < 3; ++i)
        m_vel[i]->setValue(part.velocity[i]);
    updateItypeHint();
    fitGeometryHeight();
    syncHeader();
    updateValidation();
    updateSmartHint();
    m_loading = false;
}

void Inspector::fitGeometryHeight()
{
    if (!m_geoStack)
        return;
    QWidget *page = m_geoStack->currentWidget();
    if (page)
        m_geoStack->setFixedHeight(std::max(80, page->sizeHint().height()));
}

void Inspector::roleChanged()
{
    if (m_loading || !m_model || m_index < 0)
        return;
    if (m_model->parts[m_index].origin == PartOrigin::InitialCondition)
        return;
    const Role role = static_cast<Role>(m_role->currentData().toInt());
    m_layers->setEnabled(role == Role::Rigid);
    m_layersHint->setText(role == Role::Rigid
        ? QStringLiteral("0 = 填满整个实体；N = 只保留贴合流体的 N 层")
        : QStringLiteral("仅刚性壁使用；当前角色的粒子按整个几何体素化"));
    if (!m_itypeCheck->isChecked()) {
        m_loading = true;
        m_itypeSpin->setValue(roleItype(role));
        m_loading = false;
    }
    apply();
    updateItypeHint();
}

void Inspector::itypeToggled(bool checked)
{
    m_itypeSpin->setEnabled(checked);
    if (!m_loading)
        apply();
}

void Inspector::tableChanged()
{
    if (!m_loading)
        apply();
}

void Inspector::addBoxRow()
{
    if (!m_model)
        return;
    const int row = m_boxes->rowCount();
    const Vec3 span = m_model->domainMax - m_model->domainMin;
    const double off = (row % 6) * std::min({span.x, span.y, span.z}) * 0.05;
    Box b;
    for (int a = 0; a < 3; ++a) {
        b.lo[a] = m_model->domainMin[a] + span[a] * 0.20 + off;
        b.hi[a] = std::min(m_model->domainMax[a], b.lo[a] + span[a] * 0.18);
    }
    m_loading = true;
    m_boxes->insertRow(row);
    const double vals[6] = {b.lo.x, b.lo.y, b.lo.z, b.hi.x, b.hi.y, b.hi.z};
    for (int c = 0; c < 6; ++c) {
        auto *item = new QTableWidgetItem(fmt6(vals[c]));
        item->setData(Qt::UserRole, vals[c]);
        item->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
        m_boxes->setItem(row, c, item);
    }
    m_loading = false;
    m_boxes->scrollToBottom();
    apply();
}

void Inspector::removeBoxRows()
{
    QSet<int> rows;
    for (const QModelIndex &idx : m_boxes->selectionModel()->selectedRows())
        rows.insert(idx.row());
    QVector<int> sorted;
    for (int r : rows) sorted.append(r);
    std::sort(sorted.begin(), sorted.end(), std::greater<int>());
    if (sorted.isEmpty() && m_boxes->rowCount() > 1)
        sorted.append(m_boxes->rowCount() - 1);
    m_loading = true;
    for (int r : sorted)
        m_boxes->removeRow(r);
    if (m_boxes->rowCount() == 0) {
        m_boxes->insertRow(0);
        const double vals[6] = {0, 0, 0, .1, .1, .1};
        for (int c = 0; c < 6; ++c) {
            auto *item = new QTableWidgetItem(fmt6(vals[c]));
            item->setData(Qt::UserRole, vals[c]);
            m_boxes->setItem(0, c, item);
        }
    }
    m_loading = false;
    apply();
}

void Inspector::browseStl()
{
    if (!m_model)
        return;
    const QString fn = QFileDialog::getOpenFileName(
        this, QStringLiteral("选择 STL 文件"), m_model->baseDir,
        QStringLiteral("STL 网格 (*.stl *.STL);;所有文件 (*)"));
    if (fn.isEmpty())
        return;
    QFileInfo info(fn);
    QString stored = info.absoluteFilePath();
    const QString rel = QDir(m_model->baseDir).relativeFilePath(stored);
    if (!rel.startsWith(".."))
        stored = QDir::fromNativeSeparators(rel);
    m_stlFile->setText(stored);
    apply();
}

void Inspector::updateSmartHint()
{
    if (!m_smartInfo || !m_smartButton || !m_smartUndoButton)
        return;
    const bool valid = m_model && m_index >= 0 && m_index < m_model->parts.size();
    m_smartButton->setEnabled(valid);
    if (m_aiButton)
        m_aiButton->setEnabled(valid);
    m_smartUndoButton->setVisible(valid && m_smartUndoIndex == m_index);
    if (!valid) {
        m_smartInfo->setText(QStringLiteral("选择一个部件后可做几何修改。"));
        return;
    }
    if (!m_smartMessage.isEmpty()) {
        m_smartInfo->setText(m_smartMessage);
        return;
    }
    const Part &p = m_model->parts[m_index];
    if (p.geom == GeomType::Stl) {
        m_smartInfo->setText(
            QStringLiteral("STL：修改 scale/零旋转轴，并把包围盒收进计算域。"));
        return;
    }
    const double dx = m_model->spacing;
    const Vec3 loD = m_model->domainMin;
    const Vec3 hiD = m_model->domainMax;
    if (!(dx > 0) || !(hiD.x > loD.x) || !(hiD.y > loD.y) || !(hiD.z > loD.z)) {
        m_smartInfo->setText(QStringLiteral("计算域或粒子间距无效，先修正计算域。"));
        m_smartButton->setEnabled(false);
        return;
    }
    SmartCounts c;
    c.boxes = p.boxes.size();
    auto aligned = [&](double v, int axis) {
        const double k = (v - loD[axis]) / dx;
        return std::abs(k - std::round(k)) <= 1e-6;
    };
    for (const Box &b : p.boxes) {
        bool rev = false, out = false, mis = false, thin = false;
        for (int i = 0; i < 3; ++i) {
            const double lo = b.lo[i], hi = b.hi[i];
            if (hi < lo - 1e-9)
                rev = true;
            if (lo < loD[i] - 1e-9 || hi > hiD[i] + 1e-9)
                out = true;
            if (!std::isfinite(lo) || !std::isfinite(hi))
                mis = true;
            else if (!aligned(lo, i) || !aligned(hi, i))
                mis = true;
            if (std::abs(hi - lo) < dx - 1e-9)
                thin = true;
        }
        c.reversed += rev ? 1 : 0;
        c.outside += out ? 1 : 0;
        c.misaligned += mis ? 1 : 0;
        c.thin += thin ? 1 : 0;
    }
    if (c.boxes == 0) {
        m_smartInfo->setText(QStringLiteral("当前部件没有盒体。"));
        m_smartButton->setEnabled(false);
        return;
    }
    if (c.reversed + c.outside + c.misaligned + c.thin == 0) {
        m_smartInfo->setText(QStringLiteral("几何已在计算域内，并对齐粒子格点。"));
        return;
    }
    m_smartInfo->setText(
        QStringLiteral("检测到 %1 个反向、%2 个越界、%3 个未对齐格点、%4 个过薄盒体"
                       "（共 %5 个）。")
            .arg(c.reversed).arg(c.outside).arg(c.misaligned).arg(c.thin).arg(c.boxes));
}

void Inspector::smartAdjust()
{
    if (!m_model || m_index < 0 || m_index >= m_model->parts.size())
        return;
    apply();
    Part &part = m_model->parts[m_index];
    const Part before = part;
    const double dx = m_model->spacing;
    const Vec3 loD = m_model->domainMin;
    const Vec3 hiD = m_model->domainMax;
    if (!(dx > 0) || !(hiD.x > loD.x) || !(hiD.y > loD.y) || !(hiD.z > loD.z)) {
        m_smartMessage = QStringLiteral("计算域或粒子间距无效，无法修改。");
        updateSmartHint();
        return;
    }

    if (part.geom == GeomType::Box || part.geom == GeomType::Boxes) {
        SmartCounts c;
        c.boxes = part.boxes.size();
        if (c.boxes == 0) {
            m_smartMessage = QStringLiteral("当前部件没有盒体。");
            updateSmartHint();
            return;
        }
        auto snapDown = [&](double v, int axis) {
            return loD[axis] + std::floor((v - loD[axis]) / dx + 1e-9) * dx;
        };
        auto snapUp = [&](double v, int axis) {
            return loD[axis] + std::ceil((v - loD[axis]) / dx - 1e-9) * dx;
        };
        auto clampD = [&](double v, int axis) {
            return std::clamp(v, loD[axis], hiD[axis]);
        };
        QVector<Box> boxes;
        boxes.reserve(part.boxes.size());
        for (const Box &in : part.boxes) {
            Box b = in;
            bool rev = false, out = false, mis = false, thin = false;
            for (int i = 0; i < 3; ++i) {
                const double lo = b.lo[i], hi = b.hi[i];
                if (hi < lo - 1e-9)
                    rev = true;
                if (lo < loD[i] - 1e-9 || hi > hiD[i] + 1e-9)
                    out = true;
                if (!std::isfinite(lo) || !std::isfinite(hi)) {
                    mis = true;
                    continue;
                }
                const double k = (lo - loD[i]) / dx;
                if (std::abs(k - std::round(k)) > 1e-6)
                    mis = true;
                const double k2 = (hi - loD[i]) / dx;
                if (std::abs(k2 - std::round(k2)) > 1e-6)
                    mis = true;
                if (std::abs(hi - lo) < dx - 1e-9)
                    thin = true;
            }
            c.reversed += rev ? 1 : 0;
            c.outside += out ? 1 : 0;
            c.misaligned += mis ? 1 : 0;
            c.thin += thin ? 1 : 0;

            for (int i = 0; i < 3; ++i) {
                double lo = b.lo[i], hi = b.hi[i];
                if (!std::isfinite(lo) || !std::isfinite(hi)) {
                    lo = loD[i];
                    hi = std::min(hiD[i], loD[i] + dx);
                }
                if (hi < lo)
                    std::swap(lo, hi);
                lo = clampD(snapDown(lo, i), i);
                hi = clampD(snapUp(hi, i), i);
                if (hi < lo)
                    std::swap(lo, hi);
                if (hi - lo < dx - 1e-9) {
                    const double span = hiD[i] - loD[i];
                    if (span <= dx) {
                        lo = loD[i];
                        hi = hiD[i];
                    } else {
                        double center = (lo + hi) * 0.5;
                        center = std::clamp(center, loD[i] + dx * 0.5, hiD[i] - dx * 0.5);
                        lo = center - dx * 0.5;
                        hi = center + dx * 0.5;
                    }
                }
                b.lo[i] = lo;
                b.hi[i] = hi;
            }
            if (std::abs(b.lo.x - in.lo.x) > 1e-9 || std::abs(b.lo.y - in.lo.y) > 1e-9 ||
                std::abs(b.lo.z - in.lo.z) > 1e-9 || std::abs(b.hi.x - in.hi.x) > 1e-9 ||
                std::abs(b.hi.y - in.hi.y) > 1e-9 || std::abs(b.hi.z - in.hi.z) > 1e-9)
                ++c.changed;
            boxes.append(b);
        }
        part.boxes = boxes;
        if (c.changed == 0) {
            m_smartMessage = QStringLiteral("几何已在计算域内并对齐格点，无需修改。");
            m_smartUndoIndex = -1;
        } else {
            m_smartBefore = before;
            m_smartUndoIndex = m_index;
            m_smartMessage =
                QStringLiteral("已修改 %1/%2 个盒体（反向 %3、越界 %4、未对齐 %5、过薄 %6）。")
                    .arg(c.changed).arg(c.boxes).arg(c.reversed).arg(c.outside)
                    .arg(c.misaligned).arg(c.thin);
        }
        populate();
        emit changed();
        return;
    }

    if (part.geom == GeomType::Stl) {
        bool shapeChanged = false;
        if (!(part.stlScale > 0) || !std::isfinite(part.stlScale)) {
            part.stlScale = 1.0;
            shapeChanged = true;
        }
        if (part.hasRotate) {
            if (length(part.rotate.axis) < 1e-12) {
                part.rotate.axis = Vec3(0, 0, 1);
                shapeChanged = true;
            }
            if (std::abs(part.rotate.angleDeg) < 1e-12) {
                part.hasRotate = false;
                shapeChanged = true;
            }
        }
        QString error;
        const QVector<Triangle> tris = partTriangles(part, m_model->baseDir, &error);
        if (tris.isEmpty()) {
            copyGeometry(part, before);
            m_smartMessage = error.isEmpty()
                ? QStringLiteral("STL 没有可用的三角面。")
                : QStringLiteral("无法读取 STL：%1").arg(error);
            updateSmartHint();
            return;
        }
        Vec3 lo = tris.first().a;
        Vec3 hi = tris.first().a;
        for (const Triangle &t : tris) {
            for (const Vec3 &v : {t.a, t.b, t.c}) {
                lo.x = std::min(lo.x, v.x);
                lo.y = std::min(lo.y, v.y);
                lo.z = std::min(lo.z, v.z);
                hi.x = std::max(hi.x, v.x);
                hi.y = std::max(hi.y, v.y);
                hi.z = std::max(hi.z, v.z);
            }
        }
        bool tooLarge = false;
        for (int i = 0; i < 3; ++i) {
            const double span = hi[i] - lo[i];
            const double dspan = hiD[i] - loD[i];
            double delta = 0;
            if (span > dspan + 1e-9) {
                tooLarge = true;
                delta = (loD[i] + hiD[i]) * 0.5 - (lo[i] + hi[i]) * 0.5;
            } else {
                if (lo[i] < loD[i])
                    delta += loD[i] - lo[i];
                if (hi[i] > hiD[i])
                    delta += hiD[i] - hi[i];
            }
            if (std::abs(delta) > 1e-9) {
                part.translate[i] += delta;
                shapeChanged = true;
            }
        }
        if (!shapeChanged) {
            m_smartMessage = QStringLiteral("STL 已在计算域内，无需修改。");
            m_smartUndoIndex = -1;
        } else {
            m_smartBefore = before;
            m_smartUndoIndex = m_index;
            m_smartMessage = tooLarge
                ? QStringLiteral("STL 尺寸大于计算域，已居中；无法完全收进域内。")
                : QStringLiteral("STL 已修正变换并把包围盒收进计算域。");
        }
        populate();
        emit changed();
        return;
    }

    m_smartMessage = QStringLiteral("当前几何类型不支持智能修改。");
    updateSmartHint();
}

void Inspector::aiAdjust()
{
    if (!m_model || m_index < 0 || m_index >= m_model->parts.size())
        return;
    apply();
    Part &part = m_model->parts[m_index];
    const Part before = part;
    AiGeometryDialog dlg(*m_model, part, this);
    if (dlg.exec() != QDialog::Accepted)
        return;
    const Part result = dlg.resultPart();
    copyGeometry(part, result);
    m_smartBefore = before;
    m_smartUndoIndex = m_index;
    m_smartMessage = QStringLiteral("AI 修改已应用：%1").arg(dlg.summary());
    populate();
    emit changed();
}

void Inspector::undoSmart()
{
    if (!m_model || m_smartUndoIndex < 0 || m_smartUndoIndex >= m_model->parts.size())
        return;
    Part &part = m_model->parts[m_smartUndoIndex];
    copyGeometry(part, m_smartBefore);
    m_smartMessage = QStringLiteral("已撤销上一次几何修改。");
    m_smartUndoIndex = -1;
    if (m_index >= 0)
        populate();
    emit changed();
}

void Inspector::apply()
{
    if (m_loading || !m_model || m_index < 0 || m_index >= m_model->parts.size())
        return;
    m_smartMessage.clear();
    Part &part = m_model->parts[m_index];
    if (part.origin == PartOrigin::InitialCondition) {
        m_loading = true;
        m_role->setCurrentIndex(m_role->findData(int(Role::Fluid)));
        m_loading = false;
    }
    const QString name = m_name->text().trimmed();
    if (!name.isEmpty())
        part.name = name;
    else {
        m_loading = true;
        m_name->setText(part.name);
        m_loading = false;
    }
    part.role = part.origin == PartOrigin::InitialCondition
        ? Role::Fluid : static_cast<Role>(m_role->currentData().toInt());
    if (part.geom == GeomType::Box) {
        Box b;
        for (int i = 0; i < 3; ++i) {
            b.lo[i] = m_boxSpin[i][0]->value();
            b.hi[i] = m_boxSpin[i][1]->value();
        }
        part.boxes = {b};
    } else if (part.geom == GeomType::Boxes) {
        QVector<Box> boxes;
        for (int r = 0; r < m_boxes->rowCount(); ++r) {
            Box b;
            for (int c = 0; c < 6; ++c) {
                auto *item = m_boxes->item(r, c);
                double v = 0.0;
                if (item) {
                    bool ok = false;
                    v = item->data(Qt::UserRole).toDouble(&ok);
                    if (!ok) v = item->text().toDouble();
                }
                if (c < 3) b.lo[c] = v; else b.hi[c - 3] = v;
            }
            boxes.append(b);
        }
        if (!boxes.isEmpty())
            part.boxes = boxes;
    } else if (part.geom == GeomType::Stl) {
        part.stlFile = m_stlFile->text().trimmed();
        part.stlScale = m_stlScale->value();
        part.seal = m_stlSeal->value();
        for (int i = 0; i < 3; ++i) {
            part.translate[i] = m_stlT[i]->value();
            part.rotate.axis[i] = m_stlAxis[i]->value();
        }
        part.hasRotate = std::abs(m_stlAngle->value()) > 1e-12;
        part.rotate.angleDeg = m_stlAngle->value();
    }
    if (part.role == Role::Rigid && part.origin != PartOrigin::InitialCondition)
        part.layers = m_layers->value();
    else
        part.layers = 0;
    part.rho = m_rho->value();
    for (int i = 0; i < 3; ++i)
        part.velocity[i] = m_vel[i]->value();
    part.hasItype = m_itypeCheck->isChecked();
    if (part.hasItype)
        part.itype = m_itypeSpin->value();
    syncHeader();
    updateItypeHint();
    updateValidation();
    updateSmartHint();
    emit changed();
}

void Inspector::syncHeader()
{
    if (!m_model || m_index < 0 || m_index >= m_model->parts.size())
        return;
    const Part &part = m_model->parts[m_index];
    m_title->setText(part.name);
    m_subtitle->setText(QStringLiteral("%1  ·  %2").arg(roleLabel(part.role),
                                                        part.typeLabel()));
    m_typeBadge->setText(part.typeLabel());
    m_sourceLabel->setText(!m_workspaceMode
        ? QStringLiteral("来源：单个 case JSON（几何与条件在同一文件）")
        : part.origin == PartOrigin::InitialCondition
            ? QStringLiteral("来源：simulation 初始条件（仅当前 simulation）")
            : QStringLiteral("来源：workspace 共享 geometry；角色/物理参数属于当前 simulation"));
}

void Inspector::updateItypeHint()
{
    if (!m_model || m_index < 0 || m_index >= m_model->parts.size())
        return;
    const Part &part = m_model->parts[m_index];
    QString hint = QStringLiteral("默认 %1 · ").arg(roleItype(part.role));
    if (part.role == Role::Fluid) hint += QStringLiteral("itype > 0");
    else if (part.role == Role::Elastic) hint += QStringLiteral("itype < -10");
    else hint += QStringLiteral("-10 ≤ itype ≤ 0");
    if (part.role == Role::Fluid)
        hint += QStringLiteral(" · 密度由连续方程更新");
    m_itypeHint->setText(hint);
    m_layersHint->setText(part.role == Role::Rigid
        ? QStringLiteral("0 = 填满整个实体；N = 只保留贴合流体的 N 层")
        : QStringLiteral("仅刚性壁使用；当前角色的粒子按整个几何体素化"));
    m_layers->setEnabled(part.role == Role::Rigid);
}

void Inspector::updateValidation()
{
    if (!m_model || m_index < 0) {
        m_validation->clear();
        return;
    }
    const QVector<Issue> issues = m_model->partIssues(m_index);
    if (issues.isEmpty()) {
        m_validation->setText(QStringLiteral(
            "<span style='color:#4ade80;'>√</span> "
            "<span style='color:#9db4c8;'>几何和参数未发现问题</span>"));
        return;
    }
    QString html;
    for (const Issue &issue : issues) {
        QString color = "#7dd3fc", mark = "i";
        if (issue.level == Issue::Level::Error) { color = "#f87171"; mark = "×"; }
        else if (issue.level == Issue::Level::Warning) { color = "#fbbf24"; mark = "!"; }
        html += QStringLiteral("<div style='margin-bottom:4px;'><span style='color:%1;'>"
                               "%2</span> <span style='color:#b8cadb;'>%3</span></div>")
                    .arg(color, mark, issue.message.toHtmlEscaped());
    }
    m_validation->setText(html);
}

void Inspector::refreshValidation()
{
    updateValidation();
}
