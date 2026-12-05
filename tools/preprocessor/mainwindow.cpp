#include "mainwindow.h"

#include "generatedialog.h"
#include "inspector.h"
#include "boundarydialog.h"
#include "postpage.h"
#include "preview3d.h"
#include "remoterundialog.h"
#include "serverdialog.h"
#include "theme.h"
#include "uihelpers.h"

#include <QAbstractItemView>
#include <QAction>
#include <QActionGroup>
#include <QApplication>
#include <QButtonGroup>
#include <QCloseEvent>
#include <QComboBox>
#include <QCursor>
#include <QDateTime>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QFontMetrics>
#include <QFrame>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QIcon>
#include <QInputDialog>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QPushButton>
#include <QScrollArea>
#include <QScrollBar>
#include <QSettings>
#include <QSignalBlocker>
#include <QSplitter>
#include <QStyle>
#include <QTabWidget>
#include <QTextEdit>
#include <QTimer>
#include <QToolButton>
#include <QTreeWidget>
#include <QTreeWidgetItem>
#include <QVBoxLayout>

#ifdef Q_OS_WIN
#include <windows.h>
#include <dwmapi.h>
#endif

#include <algorithm>

namespace {

QString levelColor(const QString &level)
{
    if (level == "ok") return QStringLiteral("#4ade80");
    if (level == "warn") return QStringLiteral("#fbbf24");
    if (level == "error") return QStringLiteral("#f87171");
    if (level == "dim") return QStringLiteral("#6d879e");
    return QStringLiteral("#a8c1d6");
}

QString escape(const QString &s)
{
    return s.toHtmlEscaped();
}

} // namespace

MainWindow::MainWindow(const QString &casePath, QWidget *parent)
    : QMainWindow(parent),
      m_settings(QStringLiteral("SPH"), QStringLiteral("SphPreProcessorCpp"))
{
    setWindowTitle(QStringLiteral("SPH PreProcessor"));
    setWindowIcon(QIcon(theme::logo(64)));
    setMinimumSize(1180, 720);
    resize(1480, 900);

    m_previewTimer = new QTimer(this);
    m_previewTimer->setSingleShot(true);
    m_previewTimer->setInterval(35);
    connect(m_previewTimer, &QTimer::timeout, this, &MainWindow::refreshPreview);

    buildActions();
    buildMenus();
    buildUi();
    connectSignals();
    restoreSettings();
    logLine(QStringLiteral("SPH PreProcessor 已启动。"), QStringLiteral("ok"));

    bool loaded = false;
    if (!casePath.isEmpty()) {
        const QFileInfo fi(casePath);
        const bool looksWorkspace = fi.isDir() ||
            fi.fileName() == QStringLiteral("workspace.json");
        QString error;
        if (looksWorkspace) {
            m_workspace = Workspace::load(casePath, &error);
            if (error.isEmpty()) {
                m_workspaceMode = true;
                m_currentSimulation = m_workspace.currentIndexOrDefault();
                CaseModel resolved = m_workspace.resolve(m_currentSimulation, &error);
                if (error.isEmpty()) {
                    installCase(resolved, true);
                    refreshWorkspaceUi();
                    loaded = true;
                    logLine(QStringLiteral("已打开 workspace %1 / %2")
                                .arg(m_workspace.name,
                                     m_workspace.simulations[m_currentSimulation].name),
                            QStringLiteral("ok"));
                }
            }
            if (!loaded)
                QMessageBox::warning(this, QStringLiteral("Workspace 读取失败"),
                                     casePath + QStringLiteral("\n\n") + error);
        } else {
            CaseModel initial = CaseModel::load(casePath, &error);
            if (error.isEmpty()) {
                m_workspaceMode = false;
                m_workspace = Workspace();
                m_currentSimulation = -1;
                installCase(initial, true);
                rememberRecent(initial.path);
                loaded = true;
            } else {
                QMessageBox::warning(this, QStringLiteral("算例读取失败"),
                                     casePath + QStringLiteral("\n\n") + error);
            }
        }
    }
    if (!loaded) {
        m_workspaceMode = false;
        m_currentSimulation = -1;
        m_workspace = Workspace();
        installCase(CaseModel::createDefault(), true);
    }
    refreshWorkspaceUi();
    updateUiState();
}

void MainWindow::buildActions()
{
    auto make = [this](const QString &text, const QString &iconName,
                       const QString &shortcut = {}, bool checkable = false) {
        auto *a = new QAction(text, this);
        if (!iconName.isEmpty())
            a->setIcon(theme::icon(iconName, QColor("#a9bfd3"), 16));
        if (!shortcut.isEmpty())
            a->setShortcut(QKeySequence(shortcut));
        a->setCheckable(checkable);
        return a;
    };
    m_actNew = make(QStringLiteral("新建旧式算例"), QStringLiteral("plus"), "Ctrl+N");
    m_actOpen = make(QStringLiteral("打开旧式算例…"), QStringLiteral("folder"), "Ctrl+O");
    m_actOpenWorkspace = make(QStringLiteral("打开 Workspace…"), QStringLiteral("folder"),
                              "Ctrl+Shift+O");
    m_actNewWorkspace = make(QStringLiteral("新建 Workspace…"), QStringLiteral("plus"));
    m_actOpenResults = make(QStringLiteral("打开结果目录…"), QStringLiteral("folder"),
                            "Ctrl+Shift+R");
    m_actExportFrame = make(QStringLiteral("导出当前帧 PNG…"), QStringLiteral("camera"), "Ctrl+E");
    m_actPlayPause = make(QStringLiteral("播放 / 暂停"), QStringLiteral("play"));
    m_actRemoteRun = make(QStringLiteral("远程运行…"), QStringLiteral("play"), "Ctrl+Shift+U");
    m_actBoundaries = make(QStringLiteral("边界条件…"), QStringLiteral("layers"), "Ctrl+B");
    m_actSave = make(QStringLiteral("保存"), QStringLiteral("save"), "Ctrl+S");
    m_actSaveAs = make(QStringLiteral("另存为…"), {}, "Ctrl+Shift+S");
    m_actImport = make(QStringLiteral("导入 STL 部件…"), QStringLiteral("stl"), "Ctrl+I");
    m_actGenerate = make(QStringLiteral("生成粒子 deck…"), QStringLiteral("play"), "Ctrl+G");
    m_actExportPng = make(QStringLiteral("导出当前视图 PNG…"), QStringLiteral("camera"));
    m_actExit = make(QStringLiteral("退出"), QStringLiteral("close"), "Ctrl+Q");

    m_actAddFluid = make(QStringLiteral("添加流体盒子"), QStringLiteral("cube"));
    m_actAddSolid = make(QStringLiteral("添加固体盒子"), QStringLiteral("cube"));
    m_actAddWall = make(QStringLiteral("添加刚性壁盒子"), QStringLiteral("cube"));
    m_actAddBoxes = make(QStringLiteral("添加多盒体组"), QStringLiteral("boxes"));
    m_actAddInitialFluid = make(QStringLiteral("添加初始流体盒"), QStringLiteral("cube"));
    m_actImportInitialStl = make(QStringLiteral("导入初始流体 STL…"), QStringLiteral("stl"));
    m_actDuplicate = make(QStringLiteral("复制所选部件"), QStringLiteral("copy"));
    m_actDelete = make(QStringLiteral("删除所选部件"), QStringLiteral("trash"));
    m_actUp = make(QStringLiteral("上移部件"), QStringLiteral("up"));
    m_actDown = make(QStringLiteral("下移部件"), QStringLiteral("down"));

    m_actFit = make(QStringLiteral("适应窗口"), QStringLiteral("fit"));
    m_actIso = make(QStringLiteral("轴测视图"), {}, "Ctrl+1", true);
    m_actFront = make(QStringLiteral("前视图"), {}, "Ctrl+2", true);
    m_actSide = make(QStringLiteral("侧视图"), {}, "Ctrl+3", true);
    m_actTop = make(QStringLiteral("顶视图"), {}, "Ctrl+4", true);
    m_actGrid = make(QStringLiteral("显示地面网格"), QStringLiteral("grid"), {}, true);
    m_actEdges = make(QStringLiteral("显示几何边线"), QStringLiteral("edges"), {}, true);
    m_actPoints = make(QStringLiteral("显示流体粒子点"), QStringLiteral("dots"), {}, true);
    m_actLog = make(QStringLiteral("输出日志"), QStringLiteral("log"), "Ctrl+L", true);
    m_actGrid->setChecked(true);
    m_actEdges->setChecked(true);
    m_actPoints->setChecked(true);
    m_actGuide = make(QStringLiteral("快速入门"), {});
    m_actAbout = make(QStringLiteral("关于 SPH PreProcessor"), {});
    m_actIso->setChecked(true);

    m_viewGroup = new QActionGroup(this);
    m_viewGroup->setExclusive(true);
    m_viewActions = {m_actIso, m_actFront, m_actSide, m_actTop};
    for (QAction *a : m_viewActions)
        m_viewGroup->addAction(a);
    m_recentMenu = new QMenu(QStringLiteral("最近打开"), this);
}

void MainWindow::buildMenus()
{
    QMenu *file = menuBar()->addMenu(QStringLiteral("文件(&F)"));
    file->addAction(m_actOpenWorkspace);
    file->addAction(m_actNewWorkspace);
    file->addSeparator();
    file->addAction(m_actOpenResults);
    file->addSeparator();
    file->addAction(m_actNew);
    file->addAction(m_actOpen);
    file->addMenu(m_recentMenu);
    file->addSeparator();
    file->addAction(m_actSave);
    file->addAction(m_actSaveAs);
    file->addSeparator();
    file->addAction(m_actImport);
    file->addAction(m_actGenerate);
    file->addAction(m_actBoundaries);
    file->addAction(m_actRemoteRun);
    file->addAction(m_actExportPng);
    file->addSeparator();
    file->addAction(m_actExit);

    QMenu *edit = menuBar()->addMenu(QStringLiteral("编辑(&E)"));
    QMenu *add = edit->addMenu(QStringLiteral("添加部件"));
    add->addAction(m_actAddFluid);
    add->addAction(m_actAddSolid);
    add->addAction(m_actAddWall);
    add->addSeparator();
    add->addAction(m_actAddBoxes);
    add->addAction(m_actImport);
    add->addSeparator();
    add->addAction(m_actAddInitialFluid);
    add->addAction(m_actImportInitialStl);
    edit->addSeparator();
    edit->addAction(m_actDuplicate);
    edit->addAction(m_actDelete);
    edit->addSeparator();
    edit->addAction(m_actUp);
    edit->addAction(m_actDown);

    QMenu *view = menuBar()->addMenu(QStringLiteral("视图(&V)"));
    view->addAction(m_actFit);
    view->addSeparator();
    for (QAction *a : m_viewActions)
        view->addAction(a);
    view->addSeparator();
    view->addAction(m_actGrid);
    view->addAction(m_actEdges);
    view->addAction(m_actPoints);
    view->addSeparator();
    view->addAction(m_actLog);

    QMenu *post = menuBar()->addMenu(QStringLiteral("后处理(&P)"));
    post->addAction(m_actOpenResults);
    post->addAction(m_actPlayPause);
    post->addAction(m_actExportFrame);

    QMenu *help = menuBar()->addMenu(QStringLiteral("帮助(&H)"));
    help->addAction(m_actGuide);
    help->addAction(m_actAbout);
}

void MainWindow::buildUi()
{
    auto *root = new QWidget;
    root->setObjectName(QStringLiteral("centralRoot"));
    setCentralWidget(root);
    auto *lay = new QVBoxLayout(root);
    lay->setContentsMargins(0, 0, 0, 0);
    lay->setSpacing(0);
    lay->addWidget(buildHeader());

    m_tabs = new QTabWidget;
    m_tabs->setObjectName(QStringLiteral("appTabs"));
    m_tabs->setDocumentMode(true);
    auto *pre = new QWidget;
    auto *preLay = new QVBoxLayout(pre);
    preLay->setContentsMargins(0, 0, 0, 0);
    preLay->setSpacing(0);

    m_splitter = new QSplitter(Qt::Horizontal);
    m_splitter->setChildrenCollapsible(false);
    m_splitter->setHandleWidth(1);
    m_splitter->addWidget(buildSidebar());
    m_splitter->addWidget(buildCenter());
    m_inspector = new Inspector;
    m_splitter->addWidget(m_inspector);
    m_splitter->setStretchFactor(0, 0);
    m_splitter->setStretchFactor(1, 1);
    m_splitter->setStretchFactor(2, 0);
    m_splitter->setSizes({320, 800, 360});
    preLay->addWidget(m_splitter, 1);

    m_logPanel = qobject_cast<QFrame *>(buildLogPanel());
    m_logPanel->setVisible(false);
    preLay->addWidget(m_logPanel);
    preLay->addWidget(buildBottom());

    m_postPage = new PostPage;
    m_tabs->addTab(pre, QStringLiteral("前处理"));
    m_tabs->addTab(m_postPage, QStringLiteral("后处理"));
    lay->addWidget(m_tabs, 1);
    connect(m_tabs, &QTabWidget::currentChanged, this, &MainWindow::onTabChanged);
    connect(m_postPage, &PostPage::stateChanged, this, &MainWindow::updateUiState);
}

QWidget *MainWindow::buildHeader()
{
    auto *header = new QFrame;
    header->setObjectName(QStringLiteral("appHeader"));
    header->setFixedHeight(66);
    auto *h = new QHBoxLayout(header);
    h->setContentsMargins(16, 9, 16, 9);
    h->setSpacing(11);
    auto *logo = new QLabel;
    logo->setPixmap(theme::logo(40));
    logo->setFixedSize(40, 40);
    h->addWidget(logo);
    auto *titles = new QVBoxLayout;
    titles->setSpacing(0);
    auto *title = ui::label(QStringLiteral("SPH Workbench"), QStringLiteral("title"));
    title->setStyleSheet(QStringLiteral("font-size:14.5pt;"));
    titles->addWidget(title);
    titles->addWidget(ui::label(QStringLiteral("几何 / 工况  →  求解器 deck  →  结果分析"),
                                QStringLiteral("subtitle")));
    h->addLayout(titles);
    h->addSpacing(16);
    m_fileChip = ui::label(QStringLiteral("未命名算例.json"));
    m_fileChip->setObjectName(QStringLiteral("fileChip"));
    m_fileChip->setMaximumWidth(330);
    m_fileChip->setToolTip(QStringLiteral("当前算例文件"));
    h->addWidget(m_fileChip);
    m_modifiedDot = ui::label(QStringLiteral("●"));
    m_modifiedDot->setObjectName(QStringLiteral("modifiedDot"));
    m_modifiedDot->setToolTip(QStringLiteral("有未保存的修改"));
    h->addWidget(m_modifiedDot);
    h->addStretch(1);

    auto *open = new QPushButton(QStringLiteral(" 打开"));
    open->setIcon(theme::icon(QStringLiteral("folder"), QColor("#a9bfd3"), 15));
    open->setIconSize(QSize(15, 15));
    open->setProperty("role", "ghost");
    connect(open, &QPushButton::clicked, this, &MainWindow::showOpenMenu);
    h->addWidget(open);
    m_saveButton = ui::iconButton(QStringLiteral("save"), QStringLiteral("保存算例 (Ctrl+S)"), 17);
    connect(m_saveButton, &QToolButton::clicked, this, &MainWindow::save);
    h->addWidget(m_saveButton);
    m_generateButton = new QPushButton(QStringLiteral("  生成 deck"));
    m_generateButton->setProperty("role", "primary");
    m_generateButton->setIcon(theme::icon(QStringLiteral("play"), QColor("#06232e"), 15));
    m_generateButton->setIconSize(QSize(15, 15));
    m_generateButton->setMinimumWidth(128);
    connect(m_generateButton, &QPushButton::clicked, this, &MainWindow::generateDeck);
    h->addWidget(m_generateButton);
    return header;
}

QWidget *MainWindow::buildSidebar()
{
    auto *scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    scroll->setMinimumWidth(310);
    scroll->setMaximumWidth(420);
    auto *content = new QWidget;
    auto *lay = new QVBoxLayout(content);
    lay->setContentsMargins(12, 12, 12, 12);
    lay->setSpacing(10);

    auto *workspace = new ui::Card(QStringLiteral("Workspace"));
    m_workspaceBadge = workspace->badgeLabel();
    m_workspaceBadge->show();
    m_workspaceName = ui::label(QStringLiteral("未打开 workspace"), QStringLiteral("value"));
    m_workspaceName->setStyleSheet(QStringLiteral("font-size:10.5pt;"));
    m_workspacePath = ui::label({}, QStringLiteral("tiny"));
    m_workspacePath->setWordWrap(false);
    m_workspacePath->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    workspace->add(m_workspaceName);
    workspace->add(m_workspacePath);
    auto *simRow = new QHBoxLayout;
    simRow->setContentsMargins(0, 0, 0, 0);
    simRow->setSpacing(5);
    simRow->addWidget(ui::label(QStringLiteral("simulation"), QStringLiteral("dim")));
    m_simCombo = new QComboBox;
    m_simCombo->setObjectName(QStringLiteral("simulationCombo"));
    simRow->addWidget(m_simCombo, 1);
    m_simNewButton = ui::iconButton(QStringLiteral("plus"), QStringLiteral("新建 simulation"), 14);
    m_simCloneButton = ui::iconButton(QStringLiteral("copy"), QStringLiteral("复制当前 simulation"), 14);
    m_simDeleteButton = ui::iconButton(QStringLiteral("trash"), QStringLiteral("删除当前 simulation"), 14);
    for (auto *b : {m_simNewButton, m_simCloneButton, m_simDeleteButton}) {
        b->setFixedSize(25, 24);
        simRow->addWidget(b);
    }
    workspace->addLayout(simRow);
    auto *serverRow = new QHBoxLayout;
    serverRow->setContentsMargins(0, 0, 0, 0);
    serverRow->setSpacing(5);
    serverRow->addWidget(ui::label(QStringLiteral("server"), QStringLiteral("dim")));
    m_serverLabel = ui::label({}, QStringLiteral("tiny"));
    m_serverLabel->setWordWrap(false);
    m_serverLabel->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    serverRow->addWidget(m_serverLabel, 1);
    m_serverButton = new QPushButton(QStringLiteral("编辑"));
    m_serverButton->setObjectName(QStringLiteral("serverButton"));
    m_serverButton->setProperty("role", "mini");
    serverRow->addWidget(m_serverButton);
    workspace->addLayout(serverRow);
    auto *wsButtons = new QHBoxLayout;
    wsButtons->setContentsMargins(0, 0, 0, 0);
    wsButtons->setSpacing(5);
    m_wsOpenButton = new QPushButton(QStringLiteral("打开"));
    m_wsOpenButton->setProperty("role", "mini");
    m_wsNewButton = new QPushButton(QStringLiteral("新建"));
    m_wsNewButton->setProperty("role", "mini");
    m_wsRunButton = new QPushButton(QStringLiteral("运行…"));
    m_wsRunButton->setObjectName(QStringLiteral("remoteRunButton"));
    m_wsRunButton->setProperty("role", "mini");
    m_wsRunButton->setToolTip(QStringLiteral("把 deck 和 solver 上传到当前 simulation 的 server，然后远程运行"));
    wsButtons->addWidget(m_wsOpenButton);
    wsButtons->addWidget(m_wsNewButton);
    wsButtons->addWidget(m_wsRunButton);
    wsButtons->addStretch(1);
    workspace->addLayout(wsButtons);
    lay->addWidget(workspace);

    auto *boundary = new ui::Card(QStringLiteral("边界条件"));
    auto *boundaryRow = new QHBoxLayout;
    boundaryRow->setContentsMargins(0, 0, 0, 0);
    boundaryRow->setSpacing(6);
    m_bcSummary = ui::label(QStringLiteral("四周刚壁"), QStringLiteral("tiny"));
    m_bcSummary->setWordWrap(true);
    m_bcSummary->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    boundaryRow->addWidget(m_bcSummary, 1);
    m_bcEditButton = new QPushButton(QStringLiteral("编辑…"));
    m_bcEditButton->setObjectName(QStringLiteral("boundaryButton"));
    m_bcEditButton->setProperty("role", "mini");
    boundaryRow->addWidget(m_bcEditButton);
    boundary->addLayout(boundaryRow);
    boundary->add(ui::label(QStringLiteral("入口/出口随 deck 导出 .bc.json"), QStringLiteral("tiny")));
    lay->addWidget(boundary);

    auto *domain = new ui::Card(QStringLiteral("计算域"));
    m_domainBadge = domain->badgeLabel();
    m_domainBadge->setText(QStringLiteral("—"));
    m_domainBadge->show();
    auto *spacingRow = new QHBoxLayout;
    spacingRow->setContentsMargins(0, 0, 0, 0);
    spacingRow->addWidget(ui::label(QStringLiteral("粒子间距"), QStringLiteral("dim")));
    spacingRow->addStretch(1);
    m_spacingSpin = ui::spin(1e-5, 10, 0.01, 6, QStringLiteral("m"), 138);
    m_spacingSpin->setToolTip(QStringLiteral("必须与求解器编译期 SPH_HSML 一致（默认 0.01 m）"));
    spacingRow->addWidget(m_spacingSpin);
    domain->addLayout(spacingRow);
    auto *headRow = new QHBoxLayout;
    headRow->setContentsMargins(0, 0, 0, 0);
    headRow->addWidget(ui::label({}, QStringLiteral("tiny")));
    auto *minLab = ui::label(QStringLiteral("最小"), QStringLiteral("tiny"));
    minLab->setAlignment(Qt::AlignRight);
    auto *maxLab = ui::label(QStringLiteral("最大"), QStringLiteral("tiny"));
    maxLab->setAlignment(Qt::AlignRight);
    headRow->addWidget(minLab);
    headRow->addSpacing(12);
    headRow->addWidget(maxLab);
    domain->addLayout(headRow);
    const QString axisColors[3] = {"#f87171", "#4ade80", "#60a5fa"};
    for (int i = 0; i < 3; ++i) {
        auto *row = new QHBoxLayout;
        row->setContentsMargins(0, 0, 0, 0);
        row->setSpacing(5);
        auto *a = ui::label(QStringLiteral("xyz").mid(i, 1));
        a->setStyleSheet(QStringLiteral("color:%1;font-weight:600;").arg(axisColors[i]));
        a->setFixedWidth(12);
        row->addWidget(a);
        m_domainSpin[i][0] = ui::spin(-1e6, 1e6, 0, 6, {}, 104);
        m_domainSpin[i][1] = ui::spin(-1e6, 1e6, 1, 6, {}, 104);
        row->addWidget(m_domainSpin[i][0], 1);
        auto *arrow = ui::label(QStringLiteral("→"), QStringLiteral("tiny"));
        arrow->setFixedWidth(10);
        row->addWidget(arrow);
        row->addWidget(m_domainSpin[i][1], 1);
        domain->addLayout(row);
    }
    m_domainWarn = ui::label({}, QStringLiteral("tiny"));
    m_domainWarn->setWordWrap(true);
    domain->add(m_domainWarn);
    lay->addWidget(domain);

    auto *parts = new ui::Card(QStringLiteral("部件"));
    m_partsBadge = parts->badgeLabel();
    m_partsBadge->setText(QStringLiteral("0"));
    m_partsBadge->show();
    m_tree = new QTreeWidget;
    m_tree->setHeaderHidden(true);
    m_tree->setColumnCount(3);
    m_tree->setRootIsDecorated(false);
    m_tree->setIndentation(0);
    m_tree->setAnimated(false);
    m_tree->setUniformRowHeights(true);
    m_tree->setAllColumnsShowFocus(true);
    m_tree->setSelectionBehavior(QAbstractItemView::SelectRows);
    m_tree->setContextMenuPolicy(Qt::CustomContextMenu);
    m_tree->setMinimumHeight(220);
    m_tree->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    m_tree->header()->setSectionResizeMode(0, QHeaderView::Stretch);
    m_tree->header()->setSectionResizeMode(1, QHeaderView::Fixed);
    m_tree->header()->setSectionResizeMode(2, QHeaderView::Fixed);
    m_tree->header()->setStretchLastSection(false);
    m_tree->setColumnWidth(1, 55);
    m_tree->setColumnWidth(2, 42);
    parts->add(m_tree, 1);

    auto *tools = new QHBoxLayout;
    tools->setContentsMargins(0, 0, 0, 0);
    tools->setSpacing(5);
    auto *addBox = new QPushButton(QStringLiteral("盒子"));
    addBox->setProperty("role", "mini");
    addBox->setIcon(theme::icon(QStringLiteral("cube"), QColor("#9fc6dc"), 15));
    addBox->setIconSize(QSize(15, 15));
    addBox->setToolTip(QStringLiteral("添加一个新部件"));
    connect(addBox, &QPushButton::clicked, this, [this, addBox] {
        QMenu menu(this);
        menu.addAction(m_actAddFluid);
        menu.addAction(m_actAddSolid);
        menu.addAction(m_actAddWall);
        menu.addSeparator();
        menu.addAction(m_actAddBoxes);
        menu.addAction(m_actImport);
        menu.addSeparator();
        menu.addAction(m_actAddInitialFluid);
        menu.addAction(m_actImportInitialStl);
        menu.exec(addBox->mapToGlobal(QPoint(0, addBox->height() + 2)));
    });
    tools->addWidget(addBox);
    auto *addStl = new QPushButton(QStringLiteral("STL"));
    addStl->setProperty("role", "mini");
    addStl->setIcon(theme::icon(QStringLiteral("stl"), QColor("#9fc6dc"), 15));
    addStl->setIconSize(QSize(15, 15));
    connect(addStl, &QPushButton::clicked, this, &MainWindow::importStl);
    tools->addWidget(addStl);
    tools->addStretch(1);
    m_dupButton = ui::iconButton(QStringLiteral("copy"), QStringLiteral("复制部件"), 15);
    m_delButton = ui::iconButton(QStringLiteral("trash"), QStringLiteral("删除部件"), 15);
    m_upButton = ui::iconButton(QStringLiteral("up"), QStringLiteral("上移"), 15);
    m_downButton = ui::iconButton(QStringLiteral("down"), QStringLiteral("下移"), 15);
    for (auto *b : {m_dupButton, m_delButton, m_upButton, m_downButton}) {
        b->setFixedSize(26, 25);
        tools->addWidget(b);
    }
    parts->addLayout(tools);
    auto *hint = ui::label(QStringLiteral("勾选控制预览可见性；顺序决定几何重叠时的优先级"),
                           QStringLiteral("tiny"));
    hint->setWordWrap(true);
    parts->add(hint);
    lay->addWidget(parts, 1);
    scroll->setWidget(content);
    return scroll;
}

QWidget *MainWindow::buildCenter()
{
    auto *panel = new QWidget;
    auto *lay = new QVBoxLayout(panel);
    lay->setContentsMargins(0, 0, 0, 0);
    lay->setSpacing(0);
    auto *head = new QFrame;
    head->setObjectName(QStringLiteral("centerHeader"));
    head->setFixedHeight(47);
    auto *h = new QHBoxLayout(head);
    h->setContentsMargins(13, 6, 10, 6);
    h->setSpacing(4);
    h->addWidget(ui::label(QStringLiteral("3D 预览"), QStringLiteral("section")));
    m_viewMeta = ui::label({}, QStringLiteral("tiny"));
    h->addWidget(m_viewMeta);
    h->addStretch(1);
    auto *group = new QButtonGroup(this);
    group->setExclusive(true);
    const QString names[4] = {"iso", "front", "side", "top"};
    const QString texts[4] = {"轴测", "前视", "侧视", "顶视"};
    for (int i = 0; i < 4; ++i) {
        auto *b = new QToolButton;
        b->setText(texts[i]);
        b->setProperty("role", "view");
        b->setCheckable(true);
        b->setCursor(Qt::PointingHandCursor);
        group->addButton(b);
        m_viewButtons[i] = b;
        connect(b, &QToolButton::clicked, this,
                [this, n = names[i]] { setViewPreset(n); });
        h->addWidget(b);
    }
    m_viewButtons[0]->setChecked(true);
    auto *vsep1 = new QFrame;
    vsep1->setFixedSize(1, 20);
    vsep1->setStyleSheet(QStringLiteral("background:#223346;"));
    h->addWidget(vsep1);
    auto *fit = ui::iconButton(QStringLiteral("fit"), QStringLiteral("适应窗口"), 16);
    connect(fit, &QToolButton::clicked, this, [this] { m_preview->fitView(); });
    h->addWidget(fit);
    auto *vsep2 = new QFrame;
    vsep2->setFixedSize(1, 20);
    vsep2->setStyleSheet(QStringLiteral("background:#223346;"));
    h->addWidget(vsep2);
    auto toggle = [this, h](const QString &iconName, const QString &tip) {
        auto *b = new QToolButton;
        b->setIcon(theme::icon(iconName, QColor("#a9bfd3"), 16));
        b->setIconSize(QSize(16, 16));
        b->setCheckable(true);
        b->setChecked(true);
        b->setProperty("role", "icon");
        b->setToolTip(tip);
        b->setCursor(Qt::PointingHandCursor);
        b->setFixedSize(29, 28);
        h->addWidget(b);
        return b;
    };
    m_gridButton = toggle(QStringLiteral("grid"), QStringLiteral("地面网格"));
    m_edgesButton = toggle(QStringLiteral("edges"), QStringLiteral("几何边线"));
    m_pointsButton = toggle(QStringLiteral("dots"), QStringLiteral("流体粒子点"));
    lay->addWidget(head);
    m_preview = new Preview3D;
    lay->addWidget(m_preview, 1);
    return panel;
}

QWidget *MainWindow::buildLogPanel()
{
    auto *panel = new QFrame;
    panel->setObjectName(QStringLiteral("logPanel"));
    panel->setFixedHeight(164);
    auto *lay = new QVBoxLayout(panel);
    lay->setContentsMargins(15, 6, 12, 8);
    lay->setSpacing(4);
    auto *h = new QHBoxLayout;
    h->setSpacing(6);
    h->addWidget(ui::label(QStringLiteral("输出日志"), QStringLiteral("section")));
    h->addStretch(1);
    auto *clear = new QPushButton(QStringLiteral("清空"));
    clear->setProperty("role", "mini");
    connect(clear, &QPushButton::clicked, this, &MainWindow::clearLog);
    h->addWidget(clear);
    auto *close = ui::iconButton(QStringLiteral("close"), QStringLiteral("收起日志"), 13);
    close->setFixedSize(25, 23);
    connect(close, &QToolButton::clicked, this, [this] { setLogVisible(false); });
    h->addWidget(close);
    lay->addLayout(h);
    m_log = new QTextEdit;
    m_log->setReadOnly(true);
    m_log->setAcceptRichText(true);
    m_log->setFrameShape(QFrame::NoFrame);
    lay->addWidget(m_log, 1);
    return panel;
}

QWidget *MainWindow::buildBottom()
{
    auto *bar = new QFrame;
    bar->setObjectName(QStringLiteral("bottomBar"));
    bar->setFixedHeight(42);
    auto *h = new QHBoxLayout(bar);
    h->setContentsMargins(15, 5, 12, 5);
    h->setSpacing(10);
    m_totalLabel = ui::label(QStringLiteral("—"), QStringLiteral("value"));
    m_totalLabel->setStyleSheet(QStringLiteral("font-size:10.5pt;"));
    h->addWidget(m_totalLabel);
    m_roleLabel = ui::label({}, QStringLiteral("dim"));
    m_roleLabel->setTextFormat(Qt::RichText);
    h->addWidget(m_roleLabel);
    auto *sep = new QFrame;
    sep->setFixedSize(1, 20);
    sep->setStyleSheet(QStringLiteral("background:#223346;"));
    h->addWidget(sep);
    m_sizeLabel = ui::label({}, QStringLiteral("tiny"));
    h->addWidget(m_sizeLabel);
    h->addStretch(1);
    m_issuePill = ui::label(QStringLiteral("校验通过"));
    m_issuePill->setObjectName(QStringLiteral("pillOk"));
    m_issuePill->setAlignment(Qt::AlignCenter);
    h->addWidget(m_issuePill);
    m_issuesButton = new QPushButton(QStringLiteral("查看"));
    m_issuesButton->setProperty("role", "mini");
    m_issuesButton->setVisible(false);
    connect(m_issuesButton, &QPushButton::clicked, this, &MainWindow::showIssues);
    h->addWidget(m_issuesButton);
    m_logButton = new QToolButton;
    m_logButton->setText(QStringLiteral(" 日志"));
    m_logButton->setIcon(theme::icon(QStringLiteral("log"), QColor("#9fb6ca"), 15));
    m_logButton->setIconSize(QSize(15, 15));
    m_logButton->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
    m_logButton->setCheckable(true);
    m_logButton->setProperty("role", "view");
    m_logButton->setToolTip(QStringLiteral("展开 / 收起输出日志 (Ctrl+L)"));
    h->addWidget(m_logButton);
    return bar;
}

void MainWindow::connectSignals()
{
    connect(m_actNew, &QAction::triggered, this, &MainWindow::newCase);
    connect(m_actOpen, &QAction::triggered, this, &MainWindow::openCaseDialog);
    connect(m_actOpenWorkspace, &QAction::triggered, this, &MainWindow::openWorkspaceDialog);
    connect(m_actNewWorkspace, &QAction::triggered, this, &MainWindow::newWorkspaceDialog);
    connect(m_actOpenResults, &QAction::triggered, this, [this] {
        m_tabs->setCurrentIndex(1);
        m_postPage->openDialog();
        updateUiState();
    });
    connect(m_actExportFrame, &QAction::triggered, this, [this] {
        m_tabs->setCurrentIndex(1);
        m_postPage->exportFrame();
    });
    connect(m_actPlayPause, &QAction::triggered, this, [this] {
        m_tabs->setCurrentIndex(1);
        m_postPage->togglePlay();
    });
    connect(m_actSave, &QAction::triggered, this, &MainWindow::save);
    connect(m_actSaveAs, &QAction::triggered, this, &MainWindow::saveAs);
    connect(m_actImport, &QAction::triggered, this, &MainWindow::importStl);
    connect(m_actGenerate, &QAction::triggered, this, &MainWindow::generateDeck);
    connect(m_actExportPng, &QAction::triggered, this, &MainWindow::exportPng);
    connect(m_actRemoteRun, &QAction::triggered, this, &MainWindow::remoteRun);
    connect(m_actExit, &QAction::triggered, this, &QWidget::close);
    connect(m_actDuplicate, &QAction::triggered, this, &MainWindow::duplicatePart);
    connect(m_actDelete, &QAction::triggered, this, &MainWindow::deletePart);
    connect(m_actUp, &QAction::triggered, this, [this] { movePart(-1); });
    connect(m_actDown, &QAction::triggered, this, [this] { movePart(1); });
    connect(m_actAddFluid, &QAction::triggered, this, [this] { addBox(Role::Fluid); });
    connect(m_actAddSolid, &QAction::triggered, this, [this] { addBox(Role::Elastic); });
    connect(m_actAddWall, &QAction::triggered, this, [this] { addBox(Role::Rigid); });
    connect(m_actAddBoxes, &QAction::triggered, this, &MainWindow::addBoxes);
    connect(m_actAddInitialFluid, &QAction::triggered, this, &MainWindow::addInitialFluid);
    connect(m_actImportInitialStl, &QAction::triggered, this, &MainWindow::importInitialStl);
    connect(m_wsOpenButton, &QPushButton::clicked, this, &MainWindow::openWorkspaceDialog);
    connect(m_wsNewButton, &QPushButton::clicked, this, &MainWindow::newWorkspaceDialog);
    connect(m_wsRunButton, &QPushButton::clicked, this, &MainWindow::remoteRun);
    connect(m_bcEditButton, &QPushButton::clicked, this, &MainWindow::editBoundaries);
    connect(m_actBoundaries, &QAction::triggered, this, &MainWindow::editBoundaries);
    connect(m_serverButton, &QPushButton::clicked, this, &MainWindow::editServer);
    connect(m_simNewButton, &QToolButton::clicked, this, &MainWindow::addSimulation);
    connect(m_simCloneButton, &QToolButton::clicked, this, &MainWindow::cloneSimulation);
    connect(m_simDeleteButton, &QToolButton::clicked, this, &MainWindow::deleteSimulation);
    connect(m_simCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &MainWindow::switchSimulation);
    connect(m_actFit, &QAction::triggered, this, [this] { m_preview->fitView(); });
    for (int i = 0; i < 4; ++i) {
        const QString names[4] = {"iso", "front", "side", "top"};
        connect(m_viewActions[i], &QAction::triggered, this,
                [this, n = names[i]] { setViewPreset(n); });
    }
    connect(m_actGrid, &QAction::toggled, this, &MainWindow::setGridVisible);
    connect(m_actEdges, &QAction::toggled, this, &MainWindow::setEdgesVisible);
    connect(m_actPoints, &QAction::toggled, this, &MainWindow::setPointsVisible);
    connect(m_actLog, &QAction::toggled, this, &MainWindow::setLogVisible);
    connect(m_actGuide, &QAction::triggered, this, &MainWindow::showGuide);
    connect(m_actAbout, &QAction::triggered, this, &MainWindow::showAbout);
    connect(m_gridButton, &QToolButton::toggled, this, &MainWindow::setGridVisible);
    connect(m_edgesButton, &QToolButton::toggled, this, &MainWindow::setEdgesVisible);
    connect(m_pointsButton, &QToolButton::toggled, this, &MainWindow::setPointsVisible);
    connect(m_logButton, &QToolButton::toggled, this, &MainWindow::setLogVisible);
    connect(m_issuesButton, &QPushButton::clicked, this, &MainWindow::showIssues);

    connect(m_spacingSpin, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
            this, [this](double) { onDomainChanged(); });
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 2; ++j)
            connect(m_domainSpin[i][j], QOverload<double>::of(&QDoubleSpinBox::valueChanged),
                    this, [this](double) { onDomainChanged(); });
    }
    connect(m_tree, &QTreeWidget::itemSelectionChanged, this, &MainWindow::onTreeSelection);
    connect(m_tree, &QTreeWidget::itemChanged, this, &MainWindow::onTreeItemChanged);
    connect(m_tree, &QTreeWidget::customContextMenuRequested,
            this, &MainWindow::treeContextMenu);
    connect(m_dupButton, &QToolButton::clicked, this, &MainWindow::duplicatePart);
    connect(m_delButton, &QToolButton::clicked, this, &MainWindow::deletePart);
    connect(m_upButton, &QToolButton::clicked, this, [this] { movePart(-1); });
    connect(m_downButton, &QToolButton::clicked, this, [this] { movePart(1); });
    connect(m_preview, &Preview3D::partClicked, this, &MainWindow::selectPart);
    connect(m_inspector, &Inspector::changed, this, &MainWindow::onPartChanged);
    connect(m_inspector, &Inspector::focusRequested, this, &MainWindow::focusSelected);
    connect(m_inspector, &Inspector::deleteRequested, this, &MainWindow::deletePart);
}

void MainWindow::installCase(const CaseModel &model, bool fit)
{
    m_model = model;
    m_previewTimer->stop();
    m_loading = true;
    {
        QSignalBlocker b0(m_spacingSpin);
        m_spacingSpin->setValue(m_model.spacing);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 2; ++j) {
                QSignalBlocker b(m_domainSpin[i][j]);
                m_domainSpin[i][j]->setValue(j == 0 ? m_model.domainMin[i]
                                                    : m_model.domainMax[i]);
            }
    }
    m_currentIndex = m_model.parts.isEmpty() ? -1 : 0;
    rebuildTree();
    m_inspector->setWorkspaceMode(m_workspaceMode);
    m_inspector->setCase(&m_model, m_currentIndex);
    m_preview->setCase(m_model, fit, m_currentIndex);
    m_loading = false;
    refreshBoundaryUi();
    refreshStats();
    updateUiState();
    if (fit) {
        QTimer::singleShot(80, this, [this] { m_preview->fitView(); });
    }
    if (m_workspaceMode && m_currentSimulation >= 0 &&
        m_currentSimulation < m_workspace.simulations.size()) {
        logLine(QStringLiteral("已载入 workspace %1 / %2（%3 个部件）")
                    .arg(m_workspace.name,
                         m_workspace.simulations[m_currentSimulation].name)
                    .arg(m_model.parts.size()));
    } else {
        logLine(QStringLiteral("已载入 %1（%2 个部件）")
                    .arg(m_model.path.isEmpty() ? QStringLiteral("新算例")
                                                : QFileInfo(m_model.path).fileName())
                    .arg(m_model.parts.size()));
    }
}

void MainWindow::newCase()
{
    if (!maybeSave())
        return;
    if (m_tabs)
        m_tabs->setCurrentIndex(0);
    m_workspaceMode = false;
    m_currentSimulation = -1;
    m_workspace = Workspace();
    installCase(CaseModel::createDefault(), true);
    refreshWorkspaceUi();
}

void MainWindow::openCaseDialog()
{
    if (!maybeSave())
        return;
    const QString start = m_settings.value(QStringLiteral("open/lastDir"),
                                           m_model.baseDir).toString();
    const QString fn = QFileDialog::getOpenFileName(
        this, QStringLiteral("打开旧式 SPH 算例"), start,
        QStringLiteral("算例文件 (*.json);;所有文件 (*)"));
    if (fn.isEmpty())
        return;
    QString error;
    const CaseModel c = CaseModel::load(fn, &error);
    if (!error.isEmpty()) {
        QMessageBox::critical(this, QStringLiteral("无法打开算例"),
                              fn + QStringLiteral("\n\n") + error);
        return;
    }
    m_settings.setValue(QStringLiteral("open/lastDir"), QFileInfo(fn).absolutePath());
    if (m_tabs)
        m_tabs->setCurrentIndex(0);
    m_workspaceMode = false;
    m_currentSimulation = -1;
    m_workspace = Workspace();
    installCase(c, true);
    refreshWorkspaceUi();
    rememberRecent(c.path);
}

bool MainWindow::openCasePath(const QString &path)
{
    QString error;
    const CaseModel c = CaseModel::load(path, &error);
    if (!error.isEmpty()) {
        QMessageBox::critical(this, QStringLiteral("无法打开算例"),
                              path + QStringLiteral("\n\n") + error);
        return false;
    }
    m_settings.setValue(QStringLiteral("open/lastDir"), QFileInfo(path).absolutePath());
    if (m_tabs)
        m_tabs->setCurrentIndex(0);
    m_workspaceMode = false;
    m_currentSimulation = -1;
    m_workspace = Workspace();
    installCase(c, true);
    refreshWorkspaceUi();
    rememberRecent(c.path);
    return true;
}

void MainWindow::refreshWorkspaceUi()
{
    if (!m_simCombo)
        return;
    QSignalBlocker block(m_simCombo);
    const bool ws = m_workspaceMode;
    m_simCombo->clear();
    const QFontMetrics fm(m_workspacePath->font());
    if (ws) {
        m_workspaceName->setText(m_workspace.name);
        m_workspacePath->setText(fm.elidedText(QDir::toNativeSeparators(m_workspace.root),
                                               Qt::ElideMiddle, 280));
        m_workspacePath->setToolTip(m_workspace.root);
        m_workspaceBadge->setText(QStringLiteral("%1 SIM").arg(m_workspace.simulations.size()));
        for (const Simulation &s : m_workspace.simulations)
            m_simCombo->addItem(s.name);
        if (m_currentSimulation >= 0 && m_currentSimulation < m_simCombo->count())
            m_simCombo->setCurrentIndex(m_currentSimulation);
        m_simCombo->setEnabled(true);
        m_simNewButton->setEnabled(true);
        m_simCloneButton->setEnabled(m_currentSimulation >= 0);
        m_simDeleteButton->setEnabled(m_workspace.simulations.size() > 1);
        m_actAddInitialFluid->setEnabled(true);
        m_actImportInitialStl->setEnabled(true);
        m_actSaveAs->setEnabled(false);
        m_wsOpenButton->setText(QStringLiteral("切换…"));
        m_wsNewButton->setText(QStringLiteral("新建…"));
        m_wsRunButton->setEnabled(m_currentSimulation >= 0);
        m_wsRunButton->show();
        if (m_currentSimulation >= 0 &&
            m_currentSimulation < m_workspace.simulations.size()) {
            const ServerInfo &srv = m_workspace.simulations[m_currentSimulation].server;
            m_serverLabel->setText(fm.elidedText(srv.summary(), Qt::ElideRight, 168));
            m_serverLabel->setToolTip(srv.tooltip());
            m_serverButton->setEnabled(true);
        }
    } else {
        m_workspaceName->setText(QStringLiteral("单算例模式"));
        m_workspacePath->setText(fm.elidedText(
            m_model.path.isEmpty() ? QStringLiteral("尚未保存")
                                   : QDir::toNativeSeparators(m_model.path),
            Qt::ElideMiddle, 280));
        m_workspacePath->setToolTip(m_model.path);
        m_workspaceBadge->setText(QStringLiteral("CASE"));
        m_simCombo->addItem(QStringLiteral("（旧式 case JSON）"));
        m_simCombo->setCurrentIndex(0);
        m_simCombo->setEnabled(false);
        m_simNewButton->setEnabled(false);
        m_simCloneButton->setEnabled(false);
        m_simDeleteButton->setEnabled(false);
        m_actAddInitialFluid->setEnabled(false);
        m_actImportInitialStl->setEnabled(false);
        m_actSaveAs->setEnabled(true);
        m_wsOpenButton->setText(QStringLiteral("打开"));
        m_wsNewButton->setText(QStringLiteral("新建"));
        m_wsRunButton->setEnabled(false);
        m_wsRunButton->show();
        m_serverLabel->setText(QStringLiteral("未配置（旧式算例）"));
        m_serverLabel->setToolTip(QStringLiteral("服务器信息只在 workspace 的 simulation 中管理"));
        m_serverButton->setEnabled(false);
    }
    m_workspaceBadge->show();
    refreshBoundaryUi();
}

void MainWindow::refreshBoundaryUi()
{
    if (!m_bcSummary)
        return;
    const QString summary = m_model.boundaries.summary();
    m_bcSummary->setText(summary);
    m_bcSummary->setToolTip(
        QStringLiteral("%1\n开放边界会导出 <deck>.bc.json；外部求解器读取该文件执行入口注入/出口删除。")
            .arg(summary));
    m_bcSummary->setStyleSheet(m_model.boundaries.hasOpen()
        ? QStringLiteral("color:#5eead4;") : QString());
}

void MainWindow::editBoundaries()
{
    BoundaryDialog dlg(m_model.boundaries, m_model.domainMin, m_model.domainMax,
                       m_model.spacing, this);
    if (dlg.exec() != QDialog::Accepted)
        return;
    m_model.boundaries = dlg.boundaries();
    m_model.markModified();
    if (m_workspaceMode)
        m_workspace.modified = true;
    m_preview->setCase(m_model, false, m_currentIndex);
    refreshBoundaryUi();
    refreshStats();
    updateUiState();
    logLine(m_model.boundaries.hasOpen()
                ? QStringLiteral("边界条件：%1").arg(m_model.boundaries.summary())
                : QStringLiteral("边界条件：四周刚壁"),
            QStringLiteral("ok"));
}

void MainWindow::editServer()
{
    if (!m_workspaceMode || m_currentSimulation < 0 ||
        m_currentSimulation >= m_workspace.simulations.size())
        return;
    ServerInfo &server = m_workspace.simulations[m_currentSimulation].server;
    ServerDialog dlg(server, this);
    if (dlg.exec() != QDialog::Accepted)
        return;
    server = dlg.server();
    m_workspace.modified = true;
    m_model.markModified();
    refreshWorkspaceUi();
    updateUiState();
    logLine(QStringLiteral("已更新 simulation %1 的计算服务器：%2")
                .arg(m_workspace.simulations[m_currentSimulation].name, server.summary()),
            QStringLiteral("ok"));
}

void MainWindow::remoteRun()
{
    if (!m_workspaceMode || m_currentSimulation < 0 ||
        m_currentSimulation >= m_workspace.simulations.size()) {
        QMessageBox::information(this, QStringLiteral("远程运行"),
                                 QStringLiteral("先打开一个 workspace 并选择一个 simulation。"));
        return;
    }
    ServerInfo &server = m_workspace.simulations[m_currentSimulation].server;
    if (server.mode != QStringLiteral("ssh")) {
        QMessageBox::information(
            this, QStringLiteral("远程运行"),
            QStringLiteral("当前 simulation 的 server 还是本地模式。\n"
                           "先在 server 里切到 SSH 并填 host/user/远程目录。"));
        return;
    }
    const QString deck = m_workspace.simulationDeckPath(m_currentSimulation);
    if (!QFileInfo::exists(deck)) {
        QMessageBox::warning(
            this, QStringLiteral("还没有二进制 deck"),
            QStringLiteral("请先生成 .sphbin：\n%1\n\n"
                           "生成后再点“运行…”。").arg(deck));
        return;
    }
    RemoteRunDialog dlg(server, deck, this);
    if (dlg.exec() != QDialog::Accepted)
        return;
    server = dlg.serverInfo();
    m_workspace.modified = true;
    m_model.markModified();
    refreshWorkspaceUi();
    updateUiState();
    logLine(QStringLiteral("远程运行配置已更新：%1@%2")
                .arg(server.user, server.host), QStringLiteral("ok"));
}

void MainWindow::installWorkspaceSimulation(int index, bool fit)
{
    if (!m_workspaceMode || index < 0 || index >= m_workspace.simulations.size())
        return;
    QString error;
    const CaseModel resolved = m_workspace.resolve(index, &error);
    if (!error.isEmpty()) {
        QMessageBox::critical(this, QStringLiteral("打开 simulation 失败"), error);
        refreshWorkspaceUi();
        return;
    }
    m_currentSimulation = index;
    installCase(resolved, fit);
    refreshWorkspaceUi();
    updateUiState();
}

bool MainWindow::openWorkspacePath(const QString &path)
{
    QString error;
    Workspace ws = Workspace::load(path, &error);
    if (!error.isEmpty()) {
        QMessageBox::critical(this, QStringLiteral("打开 Workspace 失败"),
                              path + QStringLiteral("\n\n") + error);
        return false;
    }
    if (m_tabs)
        m_tabs->setCurrentIndex(0);
    m_workspace = ws;
    m_workspaceMode = true;
    m_currentSimulation = m_workspace.currentIndexOrDefault();
    if (m_currentSimulation < 0) {
        QMessageBox::warning(this, QStringLiteral("Workspace 为空"),
                             QStringLiteral("该 workspace 没有 simulation。"));
        return false;
    }
    const CaseModel resolved = m_workspace.resolve(m_currentSimulation, &error);
    if (!error.isEmpty()) {
        QMessageBox::critical(this, QStringLiteral("解析 simulation 失败"), error);
        return false;
    }
    m_settings.setValue(QStringLiteral("workspace/lastDir"), m_workspace.root);
    installCase(resolved, true);
    refreshWorkspaceUi();
    updateUiState();
    logLine(QStringLiteral("已打开 workspace %1").arg(m_workspace.root), QStringLiteral("ok"));
    return true;
}

void MainWindow::openWorkspaceDialog()
{
    if (!maybeSave())
        return;
    const QString start = m_settings.value(QStringLiteral("workspace/lastDir"),
                                           QDir::currentPath()).toString();
    const QString dir = QFileDialog::getExistingDirectory(
        this, QStringLiteral("打开 SPH Workspace"), start);
    if (!dir.isEmpty())
        openWorkspacePath(dir);
}

void MainWindow::newWorkspaceDialog()
{
    if (!maybeSave())
        return;
    const QString parent = QFileDialog::getExistingDirectory(
        this, QStringLiteral("选择新 workspace 的目录"),
        m_settings.value(QStringLiteral("workspace/lastDir"), QDir::currentPath()).toString());
    if (parent.isEmpty())
        return;
    bool ok = false;
    const QString name = QInputDialog::getText(
        this, QStringLiteral("新建 Workspace"), QStringLiteral("workspace 名称："),
        QLineEdit::Normal, QFileInfo(parent).fileName(), &ok);
    if (!ok)
        return;
    QString error;
    const Workspace ws = Workspace::create(parent, name, &error);
    if (!error.isEmpty()) {
        QMessageBox::critical(this, QStringLiteral("新建 Workspace 失败"), error);
        return;
    }
    m_settings.setValue(QStringLiteral("workspace/lastDir"), ws.root);
    openWorkspacePath(ws.root);
}

void MainWindow::switchSimulation(int comboIndex)
{
    if (m_syncingSimulation || !m_workspaceMode || comboIndex < 0)
        return;
    if (comboIndex == m_currentSimulation)
        return;
    const int old = m_currentSimulation;
    if (m_model.modified && !saveWorkspace()) {
        m_syncingSimulation = true;
        if (old >= 0)
            m_simCombo->setCurrentIndex(old);
        m_syncingSimulation = false;
        return;
    }
    installWorkspaceSimulation(comboIndex, false);
}

void MainWindow::addSimulation()
{
    if (!m_workspaceMode)
        return;
    if (m_model.modified && !saveWorkspace())
        return;
    bool ok = false;
    const QString name = QInputDialog::getText(
        this, QStringLiteral("新建 Simulation"), QStringLiteral("simulation 名称："),
        QLineEdit::Normal, m_workspace.uniqueSimulationName(QStringLiteral("simulation")),
        &ok);
    if (!ok || name.trimmed().isEmpty())
        return;
    QString error;
    if (!m_workspace.addSimulation(name.trimmed(), &error)) {
        QMessageBox::critical(this, QStringLiteral("新建 simulation 失败"), error);
        return;
    }
    if (!m_workspace.save(&error)) {
        QMessageBox::critical(this, QStringLiteral("保存 workspace 失败"), error);
        return;
    }
    m_currentSimulation = m_workspace.simulations.size() - 1;
    m_workspace.defaultSimulation = m_workspace.simulations[m_currentSimulation].name;
    installWorkspaceSimulation(m_currentSimulation, false);
    logLine(QStringLiteral("已新建 simulation %1").arg(name.trimmed()), QStringLiteral("ok"));
}

void MainWindow::cloneSimulation()
{
    if (!m_workspaceMode || m_currentSimulation < 0)
        return;
    if (m_model.modified && !saveWorkspace())
        return;
    bool ok = false;
    const QString base = m_workspace.simulations[m_currentSimulation].name +
                         QStringLiteral("_copy");
    const QString name = QInputDialog::getText(
        this, QStringLiteral("复制 Simulation"), QStringLiteral("新 simulation 名称："),
        QLineEdit::Normal, m_workspace.uniqueSimulationName(base), &ok);
    if (!ok || name.trimmed().isEmpty())
        return;
    QString error;
    if (!m_workspace.cloneSimulation(m_currentSimulation, name.trimmed(), &error)) {
        QMessageBox::critical(this, QStringLiteral("复制 simulation 失败"), error);
        return;
    }
    if (!m_workspace.save(&error)) {
        QMessageBox::critical(this, QStringLiteral("保存 workspace 失败"), error);
        return;
    }
    m_currentSimulation = m_workspace.simulations.size() - 1;
    m_workspace.defaultSimulation = m_workspace.simulations[m_currentSimulation].name;
    installWorkspaceSimulation(m_currentSimulation, false);
    logLine(QStringLiteral("已复制 simulation 为 %1").arg(name.trimmed()), QStringLiteral("ok"));
}

void MainWindow::deleteSimulation()
{
    if (!m_workspaceMode || m_currentSimulation < 0)
        return;
    if (m_workspace.simulations.size() <= 1) {
        QMessageBox::warning(this, QStringLiteral("不能删除"),
                             QStringLiteral("workspace 至少需要保留一个 simulation。"));
        return;
    }
    const QString name = m_workspace.simulations[m_currentSimulation].name;
    const auto ans = QMessageBox::question(
        this, QStringLiteral("删除 Simulation"),
        QStringLiteral("确定删除 simulation “%1”及其目录吗？\n"
                       "共享 geometry 不受影响。").arg(name),
        QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
    if (ans != QMessageBox::Yes)
        return;
    const int old = m_currentSimulation;
    QString error;
    if (!m_workspace.removeSimulation(old, &error)) {
        QMessageBox::critical(this, QStringLiteral("删除 simulation 失败"), error);
        return;
    }
    if (!m_workspace.save(&error)) {
        QMessageBox::critical(this, QStringLiteral("保存 workspace 失败"), error);
        return;
    }
    m_currentSimulation = std::min(old, int(m_workspace.simulations.size()) - 1);
    installWorkspaceSimulation(m_currentSimulation, false);
    logLine(QStringLiteral("已删除 simulation %1").arg(name), QStringLiteral("warn"));
}

bool MainWindow::maybeSave()
{
    if (!m_model.modified)
        return true;
    QMessageBox box(this);
    box.setWindowTitle(QStringLiteral("未保存的修改"));
    box.setIcon(QMessageBox::Question);
    box.setText(m_workspaceMode
        ? QStringLiteral("workspace 有未保存的修改。")
        : QStringLiteral("算例已有未保存的修改。"));
    box.setInformativeText(QStringLiteral("要先保存再继续吗？"));
    box.setStandardButtons(QMessageBox::Save | QMessageBox::Discard | QMessageBox::Cancel);
    box.setDefaultButton(QMessageBox::Save);
    const int ans = box.exec();
    if (ans == QMessageBox::Save)
        return save();
    if (ans == QMessageBox::Cancel)
        return false;
    return true;
}

bool MainWindow::save()
{
    if (m_tabs && m_tabs->currentIndex() == 1)
        m_tabs->setCurrentIndex(0);
    if (m_workspaceMode)
        return saveWorkspace();
    if (m_model.path.isEmpty())
        return saveAs();
    QString error;
    const QString path = m_model.path;
    if (!m_model.save(path, &error)) {
        QMessageBox::critical(this, QStringLiteral("保存失败"), error);
        return false;
    }
    rememberRecent(path);
    updateUiState();
    logLine(QStringLiteral("已保存 %1").arg(path), QStringLiteral("ok"));
    return true;
}

bool MainWindow::saveWorkspace()
{
    if (!m_workspaceMode || m_currentSimulation < 0 ||
        m_currentSimulation >= m_workspace.simulations.size())
        return false;
    QString error;
    if (!m_workspace.syncFromCase(m_model, m_currentSimulation, &error)) {
        QMessageBox::critical(this, QStringLiteral("保存 workspace 失败"), error);
        return false;
    }
    if (!m_workspace.save(&error)) {
        QMessageBox::critical(this, QStringLiteral("保存 workspace 失败"), error);
        return false;
    }
    m_model.modified = false;
    refreshWorkspaceUi();
    updateUiState();
    logLine(QStringLiteral("已保存 workspace：%1").arg(m_workspace.root), QStringLiteral("ok"));
    return true;
}

void MainWindow::showOpenMenu()
{
    QMenu menu(this);
    menu.addAction(m_actOpenWorkspace);
    menu.addAction(m_actNewWorkspace);
    menu.addSeparator();
    menu.addAction(m_actOpenResults);
    menu.addSeparator();
    menu.addAction(m_actNew);
    menu.addAction(m_actOpen);
    menu.exec(QCursor::pos());
}

bool MainWindow::saveAs()
{
    if (m_workspaceMode)
        return false;
    const QString startDir = m_settings.value(QStringLiteral("save/lastDir"),
                                              m_model.baseDir).toString();
    const QString stem = m_model.path.isEmpty()
        ? QStringLiteral("case") : QFileInfo(m_model.path).completeBaseName();
    QString fn = QFileDialog::getSaveFileName(
        this, QStringLiteral("另存为 SPH 算例"),
        QDir(startDir).filePath(stem + QStringLiteral(".json")),
        QStringLiteral("算例文件 (*.json);;所有文件 (*)"));
    if (fn.isEmpty())
        return false;
    if (!fn.toLower().endsWith(QStringLiteral(".json")))
        fn += QStringLiteral(".json");
    QString error;
    if (!m_model.save(fn, &error)) {
        QMessageBox::critical(this, QStringLiteral("保存失败"), error);
        return false;
    }
    m_settings.setValue(QStringLiteral("save/lastDir"), QFileInfo(fn).absolutePath());
    rememberRecent(fn);
    refreshStats();
    updateUiState();
    refreshPreview();
    logLine(QStringLiteral("已另存为 %1").arg(fn), QStringLiteral("ok"));
    return true;
}

void MainWindow::rememberRecent(const QString &path)
{
    if (path.isEmpty())
        return;
    const QString norm = QFileInfo(path).absoluteFilePath();
    QStringList items = recentFiles();
    items.removeAll(norm);
    items.prepend(norm);
    while (items.size() > 9)
        items.removeLast();
    m_settings.setValue(QStringLiteral("recentFiles"), items);
    rebuildRecentMenu();
}

QStringList MainWindow::recentFiles() const
{
    QStringList items = m_settings.value(QStringLiteral("recentFiles")).toStringList();
    items.removeAll(QString());
    return items;
}

void MainWindow::rebuildRecentMenu()
{
    if (!m_recentMenu)
        return;
    m_recentMenu->clear();
    const QStringList items = recentFiles();
    if (items.isEmpty()) {
        auto *a = m_recentMenu->addAction(QStringLiteral("（暂无最近文件）"));
        a->setEnabled(false);
        return;
    }
    for (const QString &path : items) {
        auto *a = m_recentMenu->addAction(QFileInfo(path).fileName());
        a->setToolTip(path);
        connect(a, &QAction::triggered, this, [this, path] { openRecent(path); });
    }
    m_recentMenu->addSeparator();
    auto *clear = m_recentMenu->addAction(QStringLiteral("清除最近记录"));
    connect(clear, &QAction::triggered, this, [this] {
        m_settings.setValue(QStringLiteral("recentFiles"), QStringList());
        rebuildRecentMenu();
    });
}

void MainWindow::openRecent(const QString &path)
{
    if (!QFileInfo::exists(path)) {
        QMessageBox::warning(this, QStringLiteral("文件不存在"), path);
        QStringList items = recentFiles();
        items.removeAll(path);
        m_settings.setValue(QStringLiteral("recentFiles"), items);
        rebuildRecentMenu();
        return;
    }
    if (!maybeSave())
        return;
    openCasePath(path);
}

void MainWindow::rebuildTree()
{
    m_treeLoading = true;
    {
        QSignalBlocker block(m_tree);
        m_tree->clear();
        for (int i = 0; i < m_model.parts.size(); ++i) {
            const Part &p = m_model.parts[i];
            auto *item = new QTreeWidgetItem(m_tree);
            item->setText(0, p.name);
            item->setText(1, roleLabel(p.role));
            item->setText(2, !m_workspaceMode ? QStringLiteral("单例")
                                             : p.origin == PartOrigin::InitialCondition
                                                   ? QStringLiteral("初始") : QStringLiteral("几何"));
            item->setData(0, Qt::UserRole, i);
            item->setFlags(Qt::ItemIsSelectable | Qt::ItemIsEnabled |
                           Qt::ItemIsUserCheckable);
            item->setCheckState(0, p.visible ? Qt::Checked : Qt::Unchecked);
            item->setIcon(0, theme::roleDot(p.role));
            item->setForeground(1, p.color());
            item->setForeground(2, QColor("#647d93"));
            item->setTextAlignment(1, Qt::AlignCenter);
            item->setTextAlignment(2, Qt::AlignCenter);
            QFont f = item->font(1);
            f.setPointSizeF(8.0);
            item->setFont(1, f);
            item->setFont(2, f);
            bool known = false;
            const qint64 count = m_model.partEstimate(p, &known);
            item->setToolTip(0, QStringLiteral("%1\n%2 · %3\n来源：%4\n%5")
                .arg(p.name, roleLabel(p.role), p.typeLabel(),
                     !m_workspaceMode ? QStringLiteral("旧式单算例")
                         : p.origin == PartOrigin::InitialCondition
                             ? QStringLiteral("simulation 初始条件")
                             : QStringLiteral("workspace 共享几何"),
                     known ? QStringLiteral("格点 %1").arg(CaseModel::formatCount(count))
                           : QStringLiteral("生成时体素化")));
        }
        if (m_currentIndex >= 0 && m_currentIndex < m_model.parts.size())
            m_tree->setCurrentItem(m_tree->topLevelItem(m_currentIndex));
    }
    m_treeLoading = false;
    m_partsBadge->setText(QString::number(m_model.parts.size()));
    m_partsBadge->show();
    updatePartButtons();
}

void MainWindow::updateTreeLabels()
{
    m_treeLoading = true;
    {
        QSignalBlocker block(m_tree);
        for (int i = 0; i < m_model.parts.size() && i < m_tree->topLevelItemCount(); ++i) {
            const Part &p = m_model.parts[i];
            auto *item = m_tree->topLevelItem(i);
            item->setText(0, p.name);
            item->setText(1, roleLabel(p.role));
            item->setText(2, !m_workspaceMode ? QStringLiteral("单例")
                                             : p.origin == PartOrigin::InitialCondition
                                                   ? QStringLiteral("初始") : QStringLiteral("几何"));
            item->setIcon(0, theme::roleDot(p.role));
            item->setForeground(1, p.color());
            item->setForeground(2, QColor("#647d93"));
            item->setCheckState(0, p.visible ? Qt::Checked : Qt::Unchecked);
            bool known = false;
            const qint64 count = m_model.partEstimate(p, &known);
            item->setToolTip(0, QStringLiteral("%1\n%2 · %3\n来源：%4\n%5")
                .arg(p.name, roleLabel(p.role), p.typeLabel(),
                     !m_workspaceMode ? QStringLiteral("旧式单算例")
                         : p.origin == PartOrigin::InitialCondition
                             ? QStringLiteral("simulation 初始条件")
                             : QStringLiteral("workspace 共享几何"),
                     known ? QStringLiteral("格点 %1").arg(CaseModel::formatCount(count))
                           : QStringLiteral("生成时体素化")));
        }
    }
    m_treeLoading = false;
    m_partsBadge->setText(QString::number(m_model.parts.size()));
    updatePartButtons();
}

void MainWindow::updatePartButtons()
{
    const int n = m_model.parts.size();
    const int i = m_currentIndex;
    const bool has = i >= 0 && i < n;
    for (auto *b : {m_dupButton, m_delButton})
        b->setEnabled(has);
    m_upButton->setEnabled(has && i > 0);
    m_downButton->setEnabled(has && i < n - 1);
    m_actDuplicate->setEnabled(has);
    m_actDelete->setEnabled(has);
    m_actUp->setEnabled(has && i > 0);
    m_actDown->setEnabled(has && i < n - 1);
    m_inspector->setEnabled(has);
}

void MainWindow::selectIndex(int index)
{
    selectPart(index);
}

void MainWindow::selectPart(int index)
{
    if (index < 0 || index >= m_model.parts.size())
        index = -1;
    m_currentIndex = index;
    if (index >= 0) {
        auto *item = m_tree->topLevelItem(index);
        if (item && m_tree->currentItem() != item) {
            QSignalBlocker block(m_tree);
            m_tree->setCurrentItem(item);
        }
    }
    m_inspector->setCase(&m_model, index);
    m_preview->selectPart(index);
    updatePartButtons();
}

void MainWindow::onTreeSelection()
{
    if (m_treeLoading)
        return;
    auto *item = m_tree->currentItem();
    if (!item) {
        selectPart(-1);
        return;
    }
    selectPart(item->data(0, Qt::UserRole).toInt());
}

void MainWindow::onTreeItemChanged(QTreeWidgetItem *item, int)
{
    if (m_treeLoading || m_loading || !item)
        return;
    const int idx = item->data(0, Qt::UserRole).toInt();
    if (idx < 0 || idx >= m_model.parts.size())
        return;
    const bool visible = item->checkState(0) == Qt::Checked;
    m_model.parts[idx].visible = visible;
    m_preview->setPartVisible(idx, visible);
}

void MainWindow::treeContextMenu(const QPoint &pos)
{
    auto *item = m_tree->itemAt(pos);
    if (item)
        selectPart(item->data(0, Qt::UserRole).toInt());
    QMenu menu(this);
    menu.addAction(m_actDuplicate);
    menu.addAction(m_actDelete);
    menu.addSeparator();
    menu.addAction(m_actUp);
    menu.addAction(m_actDown);
    menu.addSeparator();
    auto *focus = menu.addAction(QStringLiteral("聚焦此部件"));
    connect(focus, &QAction::triggered, this, &MainWindow::focusSelected);
    focus->setEnabled(m_currentIndex >= 0);
    menu.exec(m_tree->viewport()->mapToGlobal(pos));
}

void MainWindow::addBox(Role role)
{
    Part &part = m_model.addBox(role);
    part.origin = PartOrigin::Geometry;
    part.geometryKey.clear();
    m_currentIndex = m_model.parts.size() - 1;
    rebuildTree();
    selectPart(m_currentIndex);
    refreshPreview();
    m_preview->focusPart(m_currentIndex);
    refreshStats();
    updateUiState();
    logLine(QStringLiteral("已添加共享几何%1盒子 %2")
                .arg(roleLabel(role), part.name));
}

void MainWindow::addInitialFluid()
{
    if (!m_workspaceMode) {
        QMessageBox::information(this, QStringLiteral("需要 Workspace"),
                                 QStringLiteral("初始条件属于 simulation，请先打开或新建一个 workspace。"));
        return;
    }
    Part &part = m_model.addBox(Role::Fluid);
    part.origin = PartOrigin::InitialCondition;
    part.geometryKey.clear();
    m_currentIndex = m_model.parts.size() - 1;
    rebuildTree();
    selectPart(m_currentIndex);
    refreshPreview();
    m_preview->focusPart(m_currentIndex);
    refreshStats();
    updateUiState();
    logLine(QStringLiteral("已添加初始流体 %1（仅当前 simulation）").arg(part.name),
            QStringLiteral("ok"));
}

void MainWindow::addBoxes()
{
    m_model.addBoxes(Role::Elastic);
    m_currentIndex = m_model.parts.size() - 1;
    rebuildTree();
    selectPart(m_currentIndex);
    refreshPreview();
    m_preview->focusPart(m_currentIndex);
    refreshStats();
    updateUiState();
    logLine(QStringLiteral("已添加多盒体组 %1").arg(m_model.parts.last().name));
}

void MainWindow::importStl()
{
    const QString start = m_settings.value(QStringLiteral("import/lastDir"),
                                           m_model.baseDir).toString();
    const QString fn = QFileDialog::getOpenFileName(
        this, QStringLiteral("导入共享几何 STL"), start,
        QStringLiteral("STL 网格 (*.stl *.STL);;所有文件 (*)"));
    if (fn.isEmpty())
        return;
    m_settings.setValue(QStringLiteral("import/lastDir"), QFileInfo(fn).absolutePath());
    QString error;
    if (!m_model.addStl(fn, Role::Elastic, &error)) {
        QMessageBox::critical(this, QStringLiteral("导入失败"), error);
        return;
    }
    Part &p = m_model.parts.last();
    p.origin = PartOrigin::Geometry;
    p.geometryKey.clear();
    m_currentIndex = m_model.parts.size() - 1;
    rebuildTree();
    selectPart(m_currentIndex);
    refreshPreview();
    m_preview->focusPart(m_currentIndex);
    refreshStats();
    updateUiState();
    logLine(QStringLiteral("已导入共享几何 STL：%1").arg(fn), QStringLiteral("ok"));
}

void MainWindow::importInitialStl()
{
    if (!m_workspaceMode) {
        QMessageBox::information(this, QStringLiteral("需要 Workspace"),
                                 QStringLiteral("初始条件属于 simulation，请先打开或新建一个 workspace。"));
        return;
    }
    const QString start = m_settings.value(QStringLiteral("import/lastDir"),
                                           m_model.baseDir).toString();
    const QString fn = QFileDialog::getOpenFileName(
        this, QStringLiteral("导入初始流体 STL"), start,
        QStringLiteral("STL 网格 (*.stl *.STL);;所有文件 (*)"));
    if (fn.isEmpty())
        return;
    m_settings.setValue(QStringLiteral("import/lastDir"), QFileInfo(fn).absolutePath());
    QString error;
    if (!m_model.addStl(fn, Role::Fluid, &error)) {
        QMessageBox::critical(this, QStringLiteral("导入失败"), error);
        return;
    }
    Part &p = m_model.parts.last();
    p.origin = PartOrigin::InitialCondition;
    p.geometryKey.clear();
    p.stlFile = QFileInfo(fn).absoluteFilePath();
    m_currentIndex = m_model.parts.size() - 1;
    rebuildTree();
    selectPart(m_currentIndex);
    refreshPreview();
    m_preview->focusPart(m_currentIndex);
    refreshStats();
    updateUiState();
    logLine(QStringLiteral("已导入初始流体 STL：%1（仅当前 simulation）").arg(fn),
            QStringLiteral("ok"));
}

void MainWindow::duplicatePart()
{
    if (m_currentIndex < 0 || m_currentIndex >= m_model.parts.size())
        return;
    m_model.duplicatePart(m_currentIndex);
    ++m_currentIndex;
    rebuildTree();
    selectPart(m_currentIndex);
    refreshPreview();
    refreshStats();
    updateUiState();
    logLine(QStringLiteral("已复制部件 %1").arg(m_model.parts[m_currentIndex].name));
}

void MainWindow::deletePart()
{
    if (m_currentIndex < 0 || m_currentIndex >= m_model.parts.size())
        return;
    const Part &part = m_model.parts[m_currentIndex];
    const QString name = part.name;
    QString text = QStringLiteral("确定删除“%1”吗？此操作不可撤销。").arg(name);
    if (m_workspaceMode && part.origin == PartOrigin::Geometry)
        text += QStringLiteral("\n\n这是共享 geometry 部件，删除后会从所有 simulations 中移除。");
    const auto ans = QMessageBox::question(
        this, QStringLiteral("删除部件"), text,
        QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
    if (ans != QMessageBox::Yes)
        return;
    const int old = m_currentIndex;
    m_model.removePart(old);
    m_currentIndex = m_model.parts.isEmpty()
        ? -1 : std::min(old, int(m_model.parts.size()) - 1);
    rebuildTree();
    selectPart(m_currentIndex);
    refreshPreview();
    refreshStats();
    updateUiState();
    logLine(QStringLiteral("已删除部件 %1").arg(name), QStringLiteral("warn"));
}

void MainWindow::movePart(int delta)
{
    if (m_currentIndex < 0 || m_currentIndex >= m_model.parts.size())
        return;
    const int n = m_model.movePart(m_currentIndex, delta);
    if (n == m_currentIndex)
        return;
    m_currentIndex = n;
    rebuildTree();
    selectPart(n);
    refreshPreview();
    refreshStats();
    updateUiState();
}

void MainWindow::focusSelected()
{
    if (m_currentIndex >= 0)
        m_preview->focusPart(m_currentIndex);
}

void MainWindow::onDomainChanged()
{
    if (m_loading)
        return;
    m_model.spacing = m_spacingSpin->value();
    for (int i = 0; i < 3; ++i) {
        m_model.domainMin[i] = m_domainSpin[i][0]->value();
        m_model.domainMax[i] = m_domainSpin[i][1]->value();
    }
    m_model.markModified();
    m_previewTimer->start();
    updateTreeLabels();
    refreshStats();
    updateUiState();
    m_inspector->refreshValidation();
}

void MainWindow::onPartChanged()
{
    m_model.markModified();
    m_previewTimer->start();
    updateTreeLabels();
    refreshStats();
    updateUiState();
    m_inspector->refreshValidation();
}

void MainWindow::refreshPreview()
{
    m_preview->setCase(m_model, false, m_currentIndex);
    if (m_viewMeta)
        m_viewMeta->setText(QStringLiteral("%1 个部件  ·  %2%3")
            .arg(m_model.parts.size())
            .arg(m_actIso->isChecked() ? QStringLiteral("轴测")
                 : m_actFront->isChecked() ? QStringLiteral("前视")
                 : m_actSide->isChecked() ? QStringLiteral("侧视") : QStringLiteral("顶视"))
            .arg(m_preview->hasSimplified() ? QStringLiteral("  ·  预览已简化") : QString()));
}

void MainWindow::refreshStats()
{
    const CaseStats st = m_model.stats();
    const auto err = m_model.latticeError();
    const qint64 cells = m_model.latticeCells();
    QString total = CaseModel::formatCount(st.total);
    if (st.hasUnknown && st.total == 0)
        total = QStringLiteral("STL 待统计");
    else if (st.hasUnknown)
        total += QStringLiteral(" + STL");
    m_totalLabel->setText(total);
    m_totalLabel->setToolTip(QStringLiteral("按 box 部件落在格点上的粒子数估算；STL 需生成时体素化。"));
    m_roleLabel->setText(QStringLiteral(
        "<span style='color:#38bdf8;'>●</span> 流体 %1&nbsp;&nbsp;"
        "<span style='color:#f59e0b;'>●</span> 固体 %2&nbsp;&nbsp;"
        "<span style='color:#94a3b8;'>●</span> 壁面 %3")
        .arg(compactNumber(st.fluid), compactNumber(st.elastic), compactNumber(st.rigid)));
    m_roleLabel->setToolTip(QStringLiteral("流体 %1  ·  弹性体 %2  ·  刚性壁 %3")
        .arg(CaseModel::formatCount(st.fluid), CaseModel::formatCount(st.elastic),
             CaseModel::formatCount(st.rigid)));
    const qint64 size = st.total * 14 * 8;
    m_sizeLabel->setText(st.hasUnknown ? QStringLiteral("输出 ≈ 待体素化")
                                       : QStringLiteral("输出 ≈ %1").arg(CaseModel::formatBytes(size)));
    m_sizeLabel->setToolTip(QStringLiteral("按 .sphbin 的 112 B/粒子估算；文本 deck 会更大。"));
    const auto dims = m_model.latticeDims();
    m_domainBadge->setText(QStringLiteral("%1 格点").arg(compactNumber(cells)));
    m_domainBadge->setToolTip(QStringLiteral("%1 × %2 × %3 = %4 个格点\n间距 %5 m")
        .arg(dims[0]).arg(dims[1]).arg(dims[2])
        .arg(CaseModel::formatCount(cells)).arg(m_model.spacing, 0, 'g', 6));
    QStringList notes;
    const double maxErr = std::max({err[0], err[1], err[2]});
    if (maxErr > 1e-9)
        notes << QStringLiteral("域边界不在格点上，生成时吸附（最大 %1 m）")
                     .arg(maxErr, 0, 'g', 4);
    if (cells > 80000000LL)
        notes << QStringLiteral("格点规模较大，体素化可能占用数 GiB 内存");
    if (notes.isEmpty()) {
        if (std::abs(m_model.spacing - 0.01) < 1e-12)
            notes << QStringLiteral("间距与求解器 SPH_HSML = 0.01 m 一致");
        else
            notes << QStringLiteral("间距 %1 m 与编译期 hsml 不同，需重编译求解器")
                         .arg(m_model.spacing, 0, 'g', 6);
    }
    m_domainWarn->setText(notes.join(QStringLiteral("  ·  ")));
    const bool warn = maxErr > 1e-9 || cells > 80000000LL ||
                      std::abs(m_model.spacing - 0.01) > 1e-12;
    m_domainWarn->setStyleSheet(warn ? QStringLiteral("color:#fbbf24;")
                                     : QStringLiteral("color:#5f7a91;"));
    refreshValidation();
}

void MainWindow::refreshValidation()
{
    const QVector<Issue> issues = m_model.validation();
    int errors = 0, warnings = 0, infos = 0;
    for (const Issue &i : issues) {
        if (i.level == Issue::Level::Error) ++errors;
        else if (i.level == Issue::Level::Warning) ++warnings;
        else ++infos;
    }
    if (errors) {
        m_issuePill->setObjectName(QStringLiteral("pillError"));
        m_issuePill->setText(QStringLiteral("%1 个错误").arg(errors));
    } else if (warnings) {
        m_issuePill->setObjectName(QStringLiteral("pillWarn"));
        m_issuePill->setText(QStringLiteral("%1 条提示").arg(warnings));
    } else {
        m_issuePill->setObjectName(QStringLiteral("pillOk"));
        m_issuePill->setText(QStringLiteral("校验通过"));
    }
    m_issuePill->style()->unpolish(m_issuePill);
    m_issuePill->style()->polish(m_issuePill);
    m_issuesButton->setVisible(!issues.isEmpty());
    m_issuesButton->setText(infos && !errors && !warnings
                                ? QStringLiteral("信息") : QStringLiteral("查看"));
    QString tip;
    for (int i = 0; i < issues.size() && i < 8; ++i)
        tip += QStringLiteral("· %1\n").arg(issues[i].message);
    m_issuePill->setToolTip(tip.isEmpty() ? QStringLiteral("算例检查通过") : tip);
    m_generateButton->setEnabled(errors == 0);
    m_actGenerate->setEnabled(errors == 0);
    if (errors) {
        QString first;
        for (const Issue &i : issues)
            if (i.isError()) { first = i.message; break; }
        m_generateButton->setToolTip(QStringLiteral("请先修复： ") + first);
    } else {
        m_generateButton->setToolTip(QStringLiteral("生成 .sphbin 或文本 deck (Ctrl+G)"));
    }
    if (m_viewMeta)
        m_viewMeta->setText(QStringLiteral("%1 个部件  ·  %2")
            .arg(m_model.parts.size())
            .arg(m_actIso->isChecked() ? QStringLiteral("轴测")
                 : m_actFront->isChecked() ? QStringLiteral("前视")
                 : m_actSide->isChecked() ? QStringLiteral("侧视") : QStringLiteral("顶视")));
}

void MainWindow::updateUiState()
{
    const bool post = m_tabs && m_tabs->currentIndex() == 1;
    if (post) {
        const QString result = m_postPage ? m_postPage->displayName()
                                          : QStringLiteral("未打开结果");
        const QString name = QStringLiteral("后处理 · %1").arg(result);
        setWindowTitle(QStringLiteral("%1 — SPH Workbench").arg(name));
        m_fileChip->setText(elide(name, 330));
        m_fileChip->setToolTip(m_postPage ? result : name);
        m_modifiedDot->hide();
        m_saveButton->hide();
        m_generateButton->hide();
        m_actSave->setEnabled(false);
        m_actSaveAs->setEnabled(false);
        m_actExportFrame->setEnabled(m_postPage && m_postPage->hasResults());
        m_actPlayPause->setEnabled(m_postPage && m_postPage->hasResults());
        m_actRemoteRun->setEnabled(false);
        m_actBoundaries->setEnabled(false);
        if (m_bcEditButton)
            m_bcEditButton->setEnabled(false);
        return;
    }

    QString name;
    if (m_workspaceMode && m_currentSimulation >= 0 &&
        m_currentSimulation < m_workspace.simulations.size()) {
        name = m_workspace.name + QStringLiteral(" / ") +
               m_workspace.simulations[m_currentSimulation].name;
        m_fileChip->setToolTip(m_workspace.root);
    } else {
        name = m_model.displayName();
        m_fileChip->setToolTip(m_model.path.isEmpty() ? QStringLiteral("尚未保存的新算例")
                                                      : m_model.path);
    }
    setWindowTitle(QStringLiteral("%1%2 — SPH Workbench")
                       .arg(name, m_model.modified ? QStringLiteral(" *") : QString()));
    m_fileChip->setText(elide(name, 330));
    m_modifiedDot->setVisible(m_model.modified);
    m_saveButton->show();
    m_generateButton->show();
    m_actSave->setEnabled(m_model.modified || (!m_workspaceMode && m_model.path.isEmpty()));
    m_saveButton->setEnabled(m_actSave->isEnabled());
    m_actSaveAs->setEnabled(!m_workspaceMode);
    m_actExportFrame->setEnabled(m_postPage && m_postPage->hasResults());
    m_actPlayPause->setEnabled(m_postPage && m_postPage->hasResults());
    m_actRemoteRun->setEnabled(m_workspaceMode);
    m_actBoundaries->setEnabled(true);
    if (m_bcEditButton)
        m_bcEditButton->setEnabled(true);
    updatePartButtons();
    refreshValidation();
}

void MainWindow::onTabChanged(int index)
{
    if (index == 0 && m_postPage)
        m_postPage->pause();
    updateUiState();
    if (index == 1 && m_postPage)
        m_postPage->setFocus(Qt::OtherFocusReason);
}

bool MainWindow::openPostResults(const QString &path)
{
    if (!m_postPage || !m_tabs)
        return false;
    m_tabs->setCurrentIndex(1);
    QString error;
    if (!m_postPage->openPath(path, &error)) {
        QMessageBox::warning(this, QStringLiteral("打开结果失败"), error);
        return false;
    }
    updateUiState();
    return true;
}

QString MainWindow::elide(const QString &text, int width) const
{
    const QFontMetrics fm(m_fileChip->font());
    return fm.elidedText(text, Qt::ElideMiddle, width - 26);
}

QString MainWindow::compactNumber(qint64 n) const
{
    if (n >= 1000000000LL)
        return QStringLiteral("%1G").arg(n / 1e9, 0, 'f', 2);
    if (n >= 1000000LL)
        return QStringLiteral("%1M").arg(n / 1e6, 0, 'f', 2);
    if (n >= 1000)
        return QStringLiteral("%1K").arg(n / 1e3, 0, 'f', 1);
    return QString::number(n);
}

void MainWindow::setViewPreset(const QString &name)
{
    m_preview->setView(name);
    syncViewChecks(name);
    refreshValidation();
}

void MainWindow::syncViewChecks(const QString &name)
{
    for (int i = 0; i < 4; ++i) {
        const QString names[4] = {"iso", "front", "side", "top"};
        m_viewActions[i]->setChecked(names[i] == name);
        m_viewButtons[i]->setChecked(names[i] == name);
    }
}

void MainWindow::setGridVisible(bool on)
{
    m_preview->setShowGrid(on);
    if (m_syncingToggles)
        return;
    m_syncingToggles = true;
    QSignalBlocker b1(m_actGrid), b2(m_gridButton);
    m_actGrid->setChecked(on);
    m_gridButton->setChecked(on);
    m_syncingToggles = false;
}

void MainWindow::setEdgesVisible(bool on)
{
    m_preview->setShowEdges(on);
    if (m_syncingToggles)
        return;
    m_syncingToggles = true;
    QSignalBlocker b1(m_actEdges), b2(m_edgesButton);
    m_actEdges->setChecked(on);
    m_edgesButton->setChecked(on);
    m_syncingToggles = false;
}

void MainWindow::setPointsVisible(bool on)
{
    m_preview->setShowPoints(on);
    if (m_syncingToggles)
        return;
    m_syncingToggles = true;
    QSignalBlocker b1(m_actPoints), b2(m_pointsButton);
    m_actPoints->setChecked(on);
    m_pointsButton->setChecked(on);
    m_syncingToggles = false;
}

void MainWindow::setLogVisible(bool on)
{
    if (m_syncingToggles)
        return;
    m_syncingToggles = true;
    m_logVisible = on;
    m_logPanel->setVisible(on);
    {
        QSignalBlocker b1(m_actLog), b2(m_logButton);
        m_actLog->setChecked(on);
        m_logButton->setChecked(on);
    }
    m_syncingToggles = false;
}

void MainWindow::exportPng()
{
    const QString stem = m_model.path.isEmpty()
        ? QStringLiteral("view") : QFileInfo(m_model.path).completeBaseName();
    const QString start = m_settings.value(QStringLiteral("export/lastDir"),
                                           m_model.baseDir).toString();
    QString fn = QFileDialog::getSaveFileName(
        this, QStringLiteral("导出视图"),
        QDir(start).filePath(stem + QStringLiteral("_view.png")),
        QStringLiteral("PNG 图像 (*.png)"));
    if (fn.isEmpty())
        return;
    if (!fn.toLower().endsWith(QStringLiteral(".png")))
        fn += QStringLiteral(".png");
    if (!m_preview->grab().save(fn, "PNG")) {
        QMessageBox::critical(this, QStringLiteral("保存失败"),
                              QStringLiteral("无法写入 PNG 文件。"));
        return;
    }
    m_settings.setValue(QStringLiteral("export/lastDir"), QFileInfo(fn).absolutePath());
    logLine(QStringLiteral("已导出视图 %1").arg(fn), QStringLiteral("ok"));
}

void MainWindow::generateDeck()
{
    if (m_tabs && m_tabs->currentIndex() == 1)
        m_tabs->setCurrentIndex(0);
    if (m_model.hasErrors()) {
        showIssues();
        return;
    }
    GenerateDialog dlg(m_model, this);
    if (m_workspaceMode && m_currentSimulation >= 0 &&
        m_currentSimulation < m_workspace.simulations.size()) {
        const Simulation &sim = m_workspace.simulations[m_currentSimulation];
        dlg.setDeckDefaults(sim.hsml, sim.dt);
        dlg.setSuggestedOutput(m_workspace.simulationDeckPath(m_currentSimulation));
    }
    connect(&dlg, &GenerateDialog::generated, this, &MainWindow::onGenerated);
    dlg.exec();
}

void MainWindow::onGenerated(const GenerationResult &result)
{
    setLogVisible(true);
    logLine(QStringLiteral("deck 已生成：%1（%2）")
                .arg(result.path, CaseModel::formatBytes(result.bytes)),
            QStringLiteral("ok"));
    logLine(QStringLiteral("粒子总数 %1 · %2 s")
                .arg(CaseModel::formatCount(result.total))
                .arg(result.elapsedMs / 1000.0, 0, 'f', 1));
    logLine(QStringLiteral("  流体 %1   弹性体 %2   刚性壁 %3")
                .arg(CaseModel::formatCount(result.fluid),
                     CaseModel::formatCount(result.elastic),
                     CaseModel::formatCount(result.rigid)));
    m_settings.setValue(QStringLiteral("generate/lastPath"), result.path);
}

void MainWindow::showIssues()
{
    const QVector<Issue> issues = m_model.validation();
    if (issues.isEmpty()) {
        QMessageBox::information(this, QStringLiteral("检查结果"),
                                 QStringLiteral("没有发现问题。"));
        return;
    }
    int errors = 0, warnings = 0;
    QStringList summary;
    QStringList detail;
    for (const Issue &i : issues) {
        const QString label = i.level == Issue::Level::Error ? QStringLiteral("错误")
            : i.level == Issue::Level::Warning ? QStringLiteral("提示")
                                               : QStringLiteral("信息");
        detail << QStringLiteral("[%1] %2").arg(label, i.message);
        if (i.level == Issue::Level::Error) ++errors;
        else if (i.level == Issue::Level::Warning) ++warnings;
        if (summary.size() < 12)
            summary << QStringLiteral("%1：%2").arg(label, i.message);
    }
    QMessageBox box(this);
    box.setWindowTitle(QStringLiteral("算例检查"));
    box.setIcon(errors ? QMessageBox::Critical : QMessageBox::Warning);
    box.setText(errors ? QStringLiteral("发现 %1 个错误").arg(errors)
                       : QStringLiteral("%1 条提示").arg(warnings));
    box.setInformativeText(summary.join('\n'));
    box.setDetailedText(detail.join('\n'));
    box.exec();
}

void MainWindow::showGuide()
{
    QMessageBox box(this);
    box.setWindowTitle(QStringLiteral("快速入门"));
    box.setIcon(QMessageBox::Information);
    box.setTextFormat(Qt::RichText);
    box.setText(QStringLiteral("<b>SPH 前处理器的四步流程</b>"));
    box.setInformativeText(QStringLiteral(
        "1. 在左侧设置<b>计算域</b>和<b>粒子间距</b>；间距必须等于求解器的 "
        "SPH_HSML（默认 0.01 m）。<br><br>"
        "2. 用“盒子”或“STL”添加部件，并在右侧指定<b>角色</b>："
        "流体 / 弹性体 / 刚性壁。刚性壁可用 layers 只保留贴水面的几层。<br><br>"
        "3. 在 3D 视图中检查几何。左键旋转，右键平移，滚轮缩放，双击聚焦。"
        "部件树中的勾选只控制预览，不会改变输出。<br><br>"
        "4. 点右上角<b>生成 deck</b>，写出 .sphbin（CUDA）或 14 列文本 deck"
        "（CPU 参考实现）。<br><br>"
        "算例保存为 geom2deck 同格式 JSON，随时可用命令行复现。"));
    box.exec();
}

void MainWindow::showAbout()
{
    QMessageBox box(this);
    box.setWindowTitle(QStringLiteral("关于"));
    box.setIcon(QMessageBox::Information);
    box.setTextFormat(Qt::RichText);
    box.setText(QStringLiteral("<b>SPH PreProcessor</b>"));
    box.setInformativeText(QStringLiteral(
        "用于 Smoothed Particle Hydrodynamic 求解器的纯 C++ / Qt 6 前处理器。<br><br>"
        "C++17 · Qt 6 · 复刻 tools/geom2deck.py 的体素化与 itype 逻辑。<br>"
        "box 算例生成的 .sphbin 与命令行工具逐字节一致。<br><br>"
        "几何精度受粒子间距限制；曲面边界为半格台阶。"));
    box.exec();
}

void MainWindow::logLine(const QString &text, const QString &level)
{
    if (!m_log)
        return;
    const QString ts = QDateTime::currentDateTime().toString(QStringLiteral("HH:mm:ss"));
    m_log->append(QStringLiteral("<span style='color:#4a6379;'>%1</span> "
                                 "<span style='color:%2;'>%3</span>")
                      .arg(ts, levelColor(level), escape(text)));
    auto *bar = m_log->verticalScrollBar();
    bar->setValue(bar->maximum());
}

void MainWindow::clearLog()
{
    if (m_log)
        m_log->clear();
}

void MainWindow::saveSettings()
{
    m_settings.setValue(QStringLiteral("windowGeometry"), saveGeometry());
    QVariantList sizes;
    for (int s : m_splitter->sizes())
        sizes.append(s);
    m_settings.setValue(QStringLiteral("splitterSizes"), sizes);
    m_settings.setValue(QStringLiteral("logVisible"), m_logVisible);
}

void MainWindow::restoreSettings()
{
    const QByteArray geo = m_settings.value(QStringLiteral("windowGeometry")).toByteArray();
    if (!geo.isEmpty())
        restoreGeometry(geo);
    const QVariantList sizes = m_settings.value(QStringLiteral("splitterSizes")).toList();
    if (sizes.size() == 3) {
        QList<int> ints;
        for (const auto &v : sizes)
            ints << v.toInt();
        m_splitter->setSizes(ints);
    }
    rebuildRecentMenu();
    setLogVisible(m_settings.value(QStringLiteral("logVisible"), false).toBool());
}

void MainWindow::closeEvent(QCloseEvent *event)
{
    if (!maybeSave()) {
        event->ignore();
        return;
    }
    saveSettings();
    event->accept();
}

void MainWindow::showEvent(QShowEvent *event)
{
    QMainWindow::showEvent(event);
    if (!m_darkTitleDone) {
        m_darkTitleDone = true;
        applyDarkTitleBar();
    }
}

void MainWindow::applyDarkTitleBar()
{
#ifdef Q_OS_WIN
    const HWND hwnd = reinterpret_cast<HWND>(winId());
    const BOOL on = TRUE;
    // DWMWA_USE_IMMERSIVE_DARK_MODE: 20 on current Windows, 19 on older builds.
    if (FAILED(DwmSetWindowAttribute(hwnd, 20, &on, sizeof(on))))
        DwmSetWindowAttribute(hwnd, 19, &on, sizeof(on));
#endif
}
