#pragma once

#include "case.h"
#include "generator.h"
#include "workspace.h"

#include <QMainWindow>
#include <QSettings>

class PostPage;
class QTabWidget;

class QAction;
class QActionGroup;
class QComboBox;
class QDoubleSpinBox;
class QFrame;
class QLabel;
class QMenu;
class QPlainTextEdit;
class QPushButton;
class QSplitter;
class QTextEdit;
class QTimer;
class QToolButton;
class QTreeWidget;
class QTreeWidgetItem;
class Inspector;
class Preview3D;

class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    explicit MainWindow(const QString &casePath = {}, QWidget *parent = nullptr);

    CaseModel &model() { return m_model; }
    Preview3D *preview() const { return m_preview; }
    Workspace &workspace() { return m_workspace; }
    bool workspaceMode() const { return m_workspaceMode; }
    void selectIndex(int index);
    bool openPostResults(const QString &path);

protected:
    void closeEvent(QCloseEvent *event) override;
    void showEvent(QShowEvent *event) override;

private:
    void buildActions();
    void buildMenus();
    void buildUi();
    QWidget *buildHeader();
    QWidget *buildSidebar();
    QWidget *buildCenter();
    QWidget *buildLogPanel();
    QWidget *buildBottom();
    void connectSignals();

    void installCase(const CaseModel &model, bool fit);
    void installWorkspaceSimulation(int index, bool fit);
    void newCase();
    void openCaseDialog();
    bool openCasePath(const QString &path);
    void openWorkspaceDialog();
    void newWorkspaceDialog();
    bool openWorkspacePath(const QString &path);
    bool saveWorkspace();
    void switchSimulation(int comboIndex);
    void addSimulation();
    void cloneSimulation();
    void deleteSimulation();
    void refreshWorkspaceUi();
    bool maybeSave();
    bool save();
    bool saveAs();
    void rememberRecent(const QString &path);
    QStringList recentFiles() const;
    void rebuildRecentMenu();
    void openRecent(const QString &path);

    void rebuildTree();
    void updateTreeLabels();
    void updatePartButtons();
    void selectPart(int index);
    void onTreeSelection();
    void onTreeItemChanged(QTreeWidgetItem *item, int column);
    void treeContextMenu(const QPoint &pos);
    void addBox(Role role);
    void addBoxes();
    void addInitialFluid();
    void importStl();
    void importInitialStl();
    void duplicatePart();
    void deletePart();
    void movePart(int delta);
    void focusSelected();
    void editServer();
    void editBoundaries();
    void refreshBoundaryUi();
    void remoteRun();
    void showOpenMenu();
    void onTabChanged(int index);

    void onDomainChanged();
    void onPartChanged();
    void refreshPreview();
    void refreshStats();
    void refreshValidation();
    void updateUiState();
    void updateItypeUi();
    QString elide(const QString &text, int width) const;
    QString compactNumber(qint64 n) const;

    void setViewPreset(const QString &name);
    void syncViewChecks(const QString &name);
    void setGridVisible(bool on);
    void setEdgesVisible(bool on);
    void setPointsVisible(bool on);
    void setLogVisible(bool on);
    void exportPng();
    void generateDeck();
    void onGenerated(const GenerationResult &result);
    void showIssues();
    void showGuide();
    void showAbout();

    void logLine(const QString &text, const QString &level = QStringLiteral("info"));
    void clearLog();
    void saveSettings();
    void restoreSettings();
    void applyDarkTitleBar();

    CaseModel m_model;
    Workspace m_workspace;
    bool m_workspaceMode = false;
    int m_currentSimulation = -1;
    bool m_syncingSimulation = false;
    int m_currentIndex = -1;
    bool m_loading = false;
    bool m_treeLoading = false;
    bool m_syncingToggles = false;
    bool m_logVisible = false;
    bool m_darkTitleDone = false;
    QSettings m_settings;

    QSplitter *m_splitter = nullptr;
    Preview3D *m_preview = nullptr;
    Inspector *m_inspector = nullptr;
    QTreeWidget *m_tree = nullptr;
    QTabWidget *m_tabs = nullptr;
    PostPage *m_postPage = nullptr;
    QLabel *m_fileChip = nullptr;
    QLabel *m_modifiedDot = nullptr;
    QLabel *m_workspaceName = nullptr;
    QLabel *m_workspacePath = nullptr;
    QLabel *m_workspaceBadge = nullptr;
    QLabel *m_serverLabel = nullptr;
    QPushButton *m_serverButton = nullptr;
    QComboBox *m_simCombo = nullptr;
    QToolButton *m_simNewButton = nullptr;
    QToolButton *m_simCloneButton = nullptr;
    QToolButton *m_simDeleteButton = nullptr;
    QPushButton *m_wsOpenButton = nullptr;
    QPushButton *m_wsNewButton = nullptr;
    QPushButton *m_wsRunButton = nullptr;
    QPushButton *m_bcEditButton = nullptr;
    QLabel *m_bcSummary = nullptr;
    QLabel *m_partsBadge = nullptr;
    QLabel *m_domainBadge = nullptr;
    QLabel *m_domainWarn = nullptr;
    QLabel *m_totalLabel = nullptr;
    QLabel *m_roleLabel = nullptr;
    QLabel *m_sizeLabel = nullptr;
    QLabel *m_issuePill = nullptr;
    QLabel *m_viewMeta = nullptr;
    QPushButton *m_issuesButton = nullptr;
    QPushButton *m_generateButton = nullptr;
    QToolButton *m_logButton = nullptr;
    QToolButton *m_viewButtons[4] = {};
    QToolButton *m_gridButton = nullptr;
    QToolButton *m_edgesButton = nullptr;
    QToolButton *m_pointsButton = nullptr;
    QToolButton *m_saveButton = nullptr;
    QToolButton *m_dupButton = nullptr;
    QToolButton *m_delButton = nullptr;
    QToolButton *m_upButton = nullptr;
    QToolButton *m_downButton = nullptr;
    QDoubleSpinBox *m_spacingSpin = nullptr;
    QDoubleSpinBox *m_domainSpin[3][2] = {};
    QFrame *m_logPanel = nullptr;
    QTextEdit *m_log = nullptr;

    QAction *m_actNew = nullptr;
    QAction *m_actOpen = nullptr;
    QAction *m_actOpenWorkspace = nullptr;
    QAction *m_actNewWorkspace = nullptr;
    QAction *m_actOpenResults = nullptr;
    QAction *m_actExportFrame = nullptr;
    QAction *m_actPlayPause = nullptr;
    QAction *m_actRemoteRun = nullptr;
    QAction *m_actBoundaries = nullptr;
    QAction *m_actSave = nullptr;
    QAction *m_actSaveAs = nullptr;
    QAction *m_actImport = nullptr;
    QAction *m_actGenerate = nullptr;
    QAction *m_actExportPng = nullptr;
    QAction *m_actExit = nullptr;
    QAction *m_actDuplicate = nullptr;
    QAction *m_actDelete = nullptr;
    QAction *m_actUp = nullptr;
    QAction *m_actDown = nullptr;
    QAction *m_actAddFluid = nullptr;
    QAction *m_actAddSolid = nullptr;
    QAction *m_actAddWall = nullptr;
    QAction *m_actAddBoxes = nullptr;
    QAction *m_actAddInitialFluid = nullptr;
    QAction *m_actImportInitialStl = nullptr;
    QAction *m_actFit = nullptr;
    QAction *m_actIso = nullptr;
    QAction *m_actFront = nullptr;
    QAction *m_actSide = nullptr;
    QAction *m_actTop = nullptr;
    QAction *m_actGrid = nullptr;
    QAction *m_actEdges = nullptr;
    QAction *m_actPoints = nullptr;
    QAction *m_actLog = nullptr;
    QAction *m_actGuide = nullptr;
    QAction *m_actAbout = nullptr;
    QActionGroup *m_viewGroup = nullptr;
    QMenu *m_recentMenu = nullptr;
    QList<QAction *> m_viewActions;

    QTimer *m_previewTimer = nullptr;
};
