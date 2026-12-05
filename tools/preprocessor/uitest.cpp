#include "boundarydialog.h"
#include "case.h"
#include "generatedialog.h"
#include "geometryai.h"
#include "inspector.h"
#include "llmclient.h"
#include "mainwindow.h"
#include "postpage.h"
#include "remoterundialog.h"
#include "resultdata.h"
#include "serverdialog.h"
#include "sshtools.h"
#include "theme.h"

#include <QAction>
#include <QApplication>
#include <QDir>
#include <QComboBox>
#include <QDirIterator>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QFile>
#include <QFileInfo>
#include <QHostAddress>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLineEdit>
#include <QPushButton>
#include <QSettings>
#include <QTabWidget>
#include <QTableWidget>
#include <QTcpServer>
#include <QTcpSocket>
#include <QThread>
#include <QTimer>
#include <QTreeWidget>
#include <QTreeWidgetItem>
#include <QtEndian>

#include <cstdio>
#include <cstring>

static bool writeSphbinFrame(const QString &path, const QVector<double> &pressure,
                             quint32 step)
{
    QByteArray head(128, '\0');
    std::memcpy(head.data(), "SPHBIN\0\0", 8);
    auto put32 = [&](int off, quint32 v) {
        v = qToLittleEndian(v);
        std::memcpy(head.data() + off, &v, 4);
    };
    auto put64 = [&](int off, quint64 v) {
        v = qToLittleEndian(v);
        std::memcpy(head.data() + off, &v, 8);
    };
    put32(8, 1);
    put32(12, 128);
    put32(16, quint32(pressure.size()));
    put32(20, quint32(pressure.size()));
    put32(24, 0);
    put32(28, 4);
    put32(32, step);
    put32(36, 0);
    put64(40, 0);
    QByteArray data;
    for (int i = 0; i < pressure.size(); ++i) {
        const double values[4] = {0.1 * i, 0.2 * i, 0.3 * i, pressure[i]};
        for (double v : values) {
            quint64 bits = 0;
            std::memcpy(&bits, &v, 8);
            bits = qToLittleEndian(bits);
            data.append(reinterpret_cast<const char *>(&bits), 8);
        }
    }
    QFile f(path);
    if (!f.open(QIODevice::WriteOnly))
        return false;
    return f.write(head) == head.size() && f.write(data) == data.size();
}

static bool copyTree(const QString &src, const QString &dst)
{
    QDir srcDir(src);
    if (!srcDir.exists())
        return false;
    QDir().mkpath(dst);
    QDirIterator it(src, QDir::Files | QDir::Dirs | QDir::NoDotAndDotDot,
                    QDirIterator::Subdirectories);
    while (it.hasNext()) {
        const QString path = it.next();
        const QString rel = srcDir.relativeFilePath(path);
        const QFileInfo fi(path);
        if (fi.isDir()) {
            if (!QDir().mkpath(QDir(dst).filePath(rel)))
                return false;
        } else {
            // Generated decks can be hundreds of MB; tests only need the
            // workspace metadata and geometry.
            if (fi.suffix().compare(QStringLiteral("sphbin"), Qt::CaseInsensitive) == 0)
                continue;
            QDir().mkpath(QFileInfo(QDir(dst).filePath(rel)).absolutePath());
            if (!QFile::copy(path, QDir(dst).filePath(rel)))
                return false;
        }
    }
    return true;
}

static void check(bool ok, const char *what)
{
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::fflush(stderr);
        std::exit(1);
    }
    std::printf("ok: %s\n", what);
    std::fflush(stdout);
}

int main(int argc, char **argv)
{
    QApplication app(argc, argv);
    theme::apply(app);

    QString root = QDir::currentPath();
    for (int i = 0; i < 7; ++i) {
        if (QFileInfo::exists(QDir(root).filePath(QStringLiteral("cases/8hole_gate.json"))))
            break;
        QDir d(root);
        if (!d.cdUp())
            break;
        root = d.absolutePath();
    }
    const QString demo = QDir(root).filePath(QStringLiteral("cases/8hole_gate.json"));
    MainWindow win(demo);
    win.resize(1480, 900);
    win.show();
    app.processEvents();
    check(win.model().parts.size() == 8, "demo has 8 parts");
    check(win.model().stats().total == 3715828, "demo box estimate is 3,715,828");

    win.selectIndex(1);
    app.processEvents();
    auto *table = win.findChild<QTableWidget *>();
    check(table != nullptr, "boxes table exists");
    check(table->rowCount() == 25, "gate has 25 box rows");
    check(table->item(0, 0) && table->item(0, 0)->text() == QStringLiteral("1.51"),
          "boxes table populated with 1.51");
    check(win.model().stats().total == 3715828, "selecting the table did not rewrite geometry");

    auto *tree = win.findChild<QTreeWidget *>();
    check(tree && tree->topLevelItemCount() == 8, "part tree exists");
    tree->topLevelItem(1)->setCheckState(0, Qt::Unchecked);
    app.processEvents();
    check(!win.model().parts[1].visible, "tree checkbox hides a part");
    tree->topLevelItem(1)->setCheckState(0, Qt::Checked);
    app.processEvents();

    bool added = false;
    for (QAction *a : win.findChildren<QAction *>()) {
        if (a->text() == QStringLiteral("添加流体盒子")) {
            a->trigger();
            added = true;
            break;
        }
    }
    check(added, "add-fluid action found");
    app.processEvents();
    check(win.model().parts.size() == 9, "add-fluid action added one part");
    check(win.model().stats().total > 3715828, "statistics updated after add");

    const QString workspacePath = QDir(root).filePath(
        QStringLiteral("cases/8hole_gate_workspace"));
    const QString wsUi = QDir(root).filePath(QStringLiteral("_local/ws_ui"));
    QDir(wsUi).removeRecursively();
    check(copyTree(workspacePath, wsUi), "workspace UI test copy created");
    MainWindow wsWin(wsUi);
    wsWin.resize(1480, 900);
    wsWin.show();
    app.processEvents();
    check(wsWin.workspaceMode(), "workspace mode detected");
    check(wsWin.workspace().simulations.size() == 3, "workspace has three simulations");
    check(wsWin.model().parts.size() == 7, "workspace resolves 7 parts");
    const CaseStats wsKnown = wsWin.model().stats();
    check(wsKnown.hasUnknown && wsKnown.total == 3109828 &&
              wsKnown.fluid == 2194500 && wsKnown.rigid == 915328,
          "workspace STL parts are unknown until generation; known boxes counted");
    check(wsWin.workspace().simulations[0].server.name == QStringLiteral("local"),
          "workspace loads server.json");
    auto *serverButton = wsWin.findChild<QPushButton *>(QStringLiteral("serverButton"));
    check(serverButton != nullptr && serverButton->isEnabled(),
          "server editor button is available");
    check(wsWin.findChild<QPushButton *>(QStringLiteral("boundaryButton")) != nullptr,
          "boundary editor button available");
    ServerInfo sshInfo;
    sshInfo.name = QStringLiteral("gpu-a");
    sshInfo.mode = QStringLiteral("ssh");
    sshInfo.host = QStringLiteral("gpu-a.example.com");
    sshInfo.user = QStringLiteral("sph");
    sshInfo.port = 2222;
    sshInfo.workdir = QStringLiteral("/data/sph");
    ServerDialog serverDialog(sshInfo);
    check(serverDialog.server().host == QStringLiteral("gpu-a.example.com"),
          "server dialog round-trips server info");
    auto *simCombo = wsWin.findChild<QComboBox *>(QStringLiteral("simulationCombo"));
    check(simCombo && simCombo->count() == 3, "simulation selector populated");
    simCombo->setCurrentIndex(1);
    app.processEvents();
    const CaseStats wsStats = wsWin.model().stats();
    check(wsStats.fluid == 2194500 && wsStats.elastic == 0 &&
              wsStats.rigid == 915328 && wsStats.hasUnknown,
          "switching to rigid_gates changes boundary conditions (STL still unknown)");
    auto *wsTree = wsWin.findChild<QTreeWidget *>();
    check(wsTree && wsTree->topLevelItemCount() == 7, "workspace tree has 7 parts");
    check(wsTree && wsTree->topLevelItem(0)->text(2) == QStringLiteral("几何"),
          "shared geometry marked in tree");
    check(wsTree && wsTree->topLevelItem(6)->text(2) == QStringLiteral("初始"),
          "initial fluid marked in tree");
    auto *tabs = wsWin.findChild<QTabWidget *>(QStringLiteral("appTabs"));
    check(tabs && tabs->count() == 2, "pre/post tabs exist");
    tabs->setCurrentIndex(1);
    app.processEvents();
    check(wsWin.windowTitle().contains(QStringLiteral("后处理")),
          "post tab updates window title");
    tabs->setCurrentIndex(0);
    app.processEvents();
    wsWin.hide();
    QDir(wsUi).removeRecursively();

    // Save/sync round-trip on a private copy of the sample workspace.
    const QString roundtrip = QDir(root).filePath(QStringLiteral("_local/ws_roundtrip"));
    QDir(roundtrip).removeRecursively();
    check(copyTree(workspacePath, roundtrip), "workspace sample copied");
    QString wsError;
    Workspace ws = Workspace::load(roundtrip, &wsError);
    check(wsError.isEmpty(), "workspace copy loads");
    if (!wsError.isEmpty()) {
        std::fprintf(stderr, "%s\n", wsError.toLocal8Bit().constData());
        return 1;
    }
    CaseModel edited = ws.resolve(0, &wsError);
    check(wsError.isEmpty(), "workspace copy resolves");
    ws.simulations[0].server.name = QStringLiteral("gpu-test");
    ws.simulations[0].server.mode = QStringLiteral("ssh");
    ws.simulations[0].server.host = QStringLiteral("gpu-test.example.com");
    ws.simulations[0].server.user = QStringLiteral("sph");
    ws.simulations[0].server.port = 2200;
    ws.simulations[0].server.launcher = QStringLiteral("slurm");
    ws.simulations[0].server.partition = QStringLiteral("gpu");
    ws.simulations[0].server.localSolver = QStringLiteral("C:/local/sph_cuda.exe");
    ws.simulations[0].server.env.insert(QStringLiteral("SPH_PRECISION"), QStringLiteral("fp32"));
    edited.parts[0].role = Role::Rigid;
    edited.parts[0].name += QStringLiteral("_renamed");
    edited.boundaries.faces[0].type = DomainBcType::Inlet;
    edited.boundaries.faces[0].inletValue = 0.3;
    edited.boundaries.faces[0].density = 1000.0;
    edited.boundaries.faces[1].type = DomainBcType::Outlet;
    Part extra;
    extra.name = QStringLiteral("extra_water");
    extra.role = Role::Fluid;
    extra.origin = PartOrigin::InitialCondition;
    extra.geom = GeomType::Box;
    extra.boxes = {Box{Vec3(0.70, 0.70, 0.05), Vec3(0.80, 0.80, 0.20)}};
    edited.parts.append(extra);
    Part newWall;
    newWall.name = QStringLiteral("extra_wall");
    newWall.role = Role::Rigid;
    newWall.origin = PartOrigin::Geometry;
    newWall.geom = GeomType::Box;
    newWall.boxes = {Box{Vec3(0.80, 0.05, 0.05), Vec3(0.90, 0.10, 0.10)}};
    edited.parts.append(newWall);
    check(ws.syncFromCase(edited, 0, &wsError), "workspace sync accepts edits");
    if (!wsError.isEmpty())
        std::fprintf(stderr, "%s\n", wsError.toLocal8Bit().constData());
    check(ws.save(&wsError), "workspace copy saves");
    Workspace reread = Workspace::load(roundtrip, &wsError);
    check(wsError.isEmpty(), "workspace copy reloads");
    CaseModel rr = reread.resolve(0, &wsError);
    check(wsError.isEmpty(), "workspace copy resolves after reload");
    check(rr.parts[0].name == QStringLiteral("gate_downstream_renamed"),
          "geometry rename persisted");
    check(rr.parts[0].role == Role::Rigid, "boundary condition persisted");
    check(rr.parts.last().name == QStringLiteral("extra_water"),
          "initial fluid persisted");
    check(rr.boundaries.inletFace() == 0 && rr.boundaries.outletFace() == 1 &&
              std::abs(rr.boundaries.faces[0].inletValue - 0.3) < 1e-12,
          "domain boundaries persisted in simulation.json");
    check(reread.simulations[0].server.name == QStringLiteral("gpu-test") &&
              reread.simulations[0].server.mode == QStringLiteral("ssh") &&
              reread.simulations[0].server.host == QStringLiteral("gpu-test.example.com") &&
              reread.simulations[0].server.port == 2200 &&
              reread.simulations[0].server.launcher == QStringLiteral("slurm") &&
              reread.simulations[0].server.localSolver ==
                  QStringLiteral("C:/local/sph_cuda.exe") &&
              reread.simulations[0].server.env.value(QStringLiteral("SPH_PRECISION")).toString() ==
                  QStringLiteral("fp32"),
          "server.json persisted with simulation");
    check(QFileInfo::exists(QDir(roundtrip).filePath(
              QStringLiteral("simulations/baseline/server.json"))),
          "per-simulation server.json written");
    CaseModel rr2 = reread.resolve(1, &wsError);
    check(rr2.parts[0].name == QStringLiteral("gate_downstream_renamed"),
          "shared geometry rename visible in other simulation");
    bool otherHasNewWall = false;
    for (const Part &p : rr2.parts)
        otherHasNewWall = otherHasNewWall || p.name == QStringLiteral("extra_wall");
    check(otherHasNewWall, "new shared geometry appears in other simulation");
    QDir(roundtrip).removeRecursively();

    // Exercise the GUI's Save action on a private copy.
    const QString uiCopy = QDir(root).filePath(QStringLiteral("_local/ws_uicopy"));
    QDir(uiCopy).removeRecursively();
    check(copyTree(workspacePath, uiCopy), "workspace UI copy created");
    {
        MainWindow saveWin(uiCopy);
        saveWin.model().parts[0].role = Role::Rigid;
        saveWin.model().markModified();
        QAction *saveAction = nullptr;
        for (QAction *a : saveWin.findChildren<QAction *>()) {
            if (a->text() == QStringLiteral("保存")) {
                saveAction = a;
                break;
            }
        }
        check(saveAction != nullptr, "save action found");
        if (saveAction) {
            saveAction->setEnabled(true);
            saveAction->trigger();
        }
        Workspace savedWs = Workspace::load(uiCopy, &wsError);
        check(wsError.isEmpty(), "workspace saved by GUI reloads");
        CaseModel savedModel = savedWs.resolve(0, &wsError);
        check(!savedModel.parts.isEmpty() &&
                  savedModel.parts[0].role == Role::Rigid,
              "GUI Save persisted current simulation condition");
    }
    QDir(uiCopy).removeRecursively();

    const QString createdPath = QDir(root).filePath(QStringLiteral("_local/ws_created"));
    QDir(createdPath).removeRecursively();
    Workspace created = Workspace::create(createdPath, QStringLiteral("created_ws"), &wsError);
    check(wsError.isEmpty(), "new workspace created");
    check(QFileInfo::exists(QDir(createdPath).filePath(QStringLiteral("workspace.json"))),
          "workspace.json written");
    check(created.simulations.size() == 1, "new workspace has one simulation");
    CaseModel createdModel = created.resolve(0, &wsError);
    check(wsError.isEmpty() && createdModel.parts.size() == 1,
          "new workspace resolves its initial fluid");
    check(created.addSimulation(QStringLiteral("second"), &wsError),
          "simulation added");
    check(created.cloneSimulation(0, QStringLiteral("copy"), &wsError),
          "simulation cloned");
    check(created.save(&wsError), "workspace with new simulations saved");
    Workspace simsReload = Workspace::load(createdPath, &wsError);
    check(wsError.isEmpty() && simsReload.simulations.size() == 3,
          "simulation list persisted");
    check(simsReload.simulations[2].initialFluids.size() == 1,
          "cloned simulation kept initial fluid");
    check(simsReload.removeSimulation(0, &wsError), "simulation removed");
    check(simsReload.save(&wsError), "workspace after removal saved");
    check(!QFileInfo::exists(QDir(createdPath).filePath(
              QStringLiteral("simulations/baseline/simulation.json"))),
          "removed simulation directory deleted");
    QDir(createdPath).removeRecursively();

    // Smart geometry adjustment on a deliberately bad box.
    CaseModel smartModel = CaseModel::createDefault();
    smartModel.spacing = 0.01;
    smartModel.domainMin = Vec3(0, 0, 0);
    smartModel.domainMax = Vec3(1, 1, 1);
    smartModel.parts.clear();
    Part &bad = smartModel.addBox(Role::Rigid);
    bad.name = QStringLiteral("bad_box");
    bad.boxes = {Box{Vec3(-0.005, 0.005, 0.005), Vec3(0.502, 0.498, 0.004)}};
    Inspector smartInspector;
    smartInspector.setCase(&smartModel, 0);
    auto *smartButton = smartInspector.findChild<QPushButton *>(
        QStringLiteral("smartGeometryButton"));
    check(smartButton != nullptr && smartButton->isEnabled(),
          "smart geometry button available");
    check(smartInspector.findChild<QPushButton *>(
              QStringLiteral("aiGeometryButton")) != nullptr,
          "AI geometry button available");
    smartButton->click();
    const Box fixed = smartModel.parts[0].boxes.first();
    check(std::abs(fixed.lo.x) < 1e-9 && std::abs(fixed.hi.x - 0.51) < 1e-9,
          "smart edit snapped x face to the lattice");
    check(std::abs(fixed.lo.y) < 1e-9 && std::abs(fixed.hi.y - 0.50) < 1e-9,
          "smart edit clamped/snapped y face");
    check(std::abs(fixed.lo.z) < 1e-9 && std::abs(fixed.hi.z - 0.01) < 1e-9,
          "smart edit repaired reversed thin box");
    auto *undoButton = smartInspector.findChild<QPushButton *>(
        QStringLiteral("smartGeometryUndo"));
    check(undoButton != nullptr && !undoButton->isHidden(), "smart undo button shown");
    undoButton->click();
    const Box undone = smartModel.parts[0].boxes.first();
    check(std::abs(undone.lo.x + 0.005) < 1e-9 && std::abs(undone.hi.x - 0.502) < 1e-9,
          "smart undo restored original geometry");

    const QString stlDir = QDir(root).filePath(QStringLiteral("_local/geom/stl"));
    if (QFileInfo::exists(QDir(stlDir).filePath(QStringLiteral("dam.stl")))) {
        CaseModel stlModel = CaseModel::createDefault();
        stlModel.spacing = 0.01;
        stlModel.baseDir = stlDir;
        stlModel.domainMin = Vec3(-1, -1, -1);
        stlModel.domainMax = Vec3(4, 4, 2);
        stlModel.parts.clear();
        QString stlError;
        check(stlModel.addStl(QDir(stlDir).filePath(QStringLiteral("dam.stl")),
                              Role::Rigid, &stlError),
              "smart STL fixture loads");
        stlModel.parts[0].translate = Vec3(100, 100, 100);
        Inspector stlInspector;
        stlInspector.setCase(&stlModel, 0);
        auto *stlSmart = stlInspector.findChild<QPushButton *>(
            QStringLiteral("smartGeometryButton"));
        check(stlSmart != nullptr, "smart STL button available");
        stlSmart->click();
        check(std::abs(stlModel.parts[0].translate.x - 100.0) > 1.0 ||
                  std::abs(stlModel.parts[0].translate.y - 100.0) > 1.0 ||
                  std::abs(stlModel.parts[0].translate.z - 100.0) > 1.0,
              "smart STL moved its bounding box toward the domain");
    }

    // Offline tests for the LLM geometry skill; no network request is made.
    CaseModel aiModel = CaseModel::createDefault();
    aiModel.spacing = 0.01;
    aiModel.domainMin = Vec3(0, 0, 0);
    aiModel.domainMax = Vec3(1, 1, 1);
    aiModel.parts.clear();
    Part &aiPart = aiModel.addBox(Role::Rigid);
    aiPart.name = QStringLiteral("ai_box");
    aiPart.boxes = {Box{Vec3(0.0, 0.0, 0.0), Vec3(0.1, 0.1, 0.1)}};
    check(GeometryAi::systemPrompt().contains(QStringLiteral("operations")),
          "LLM skill prompt contains operations schema");
    const QString aiUser = GeometryAi::userPrompt(
        aiModel, aiPart, QStringLiteral("把盒子抬高 5 cm"));
    check(aiUser.contains(QStringLiteral("selected_part")) &&
              aiUser.contains(QStringLiteral("domain")),
          "LLM skill prompt carries geometry context");
    GeometryProposal proposal;
    QString aiError;
    const QString response = QStringLiteral(
        "```json\n"
        "{\"summary\":\"抬高并调整盒体\",\"operations\":["
        "{\"op\":\"translate\",\"delta\":[0,0,0.05]},"
        "{\"op\":\"set_box\",\"index\":0,\"lo\":[0.01,0.01,0.06],"
        "\"hi\":[0.2,0.2,0.1]}]}\n"
        "```");
    check(GeometryAi::parseResponse(response, aiModel, aiPart, &proposal, &aiError),
          "LLM geometry response parses");
    check(proposal.valid && proposal.operations.size() == 2,
          "LLM geometry proposal has two operations");
    check(std::abs(proposal.part.boxes[0].lo.z - 0.06) < 1e-9 &&
              std::abs(proposal.part.boxes[0].hi.x - 0.2) < 1e-9,
          "LLM geometry operations applied");
    GeometryProposal badProposal;
    check(!GeometryAi::parseResponse(
              QStringLiteral("{\"summary\":\"bad\",\"operations\":[{\"op\":\"rm_rf\"}]}"),
              aiModel, aiPart, &badProposal, &aiError),
          "unknown LLM operation rejected");
    LlmConfig localConfig;
    localConfig.baseUrl = QStringLiteral("http://127.0.0.1:11434/v1");
    localConfig.model = QStringLiteral("local-model");
    check(localConfig.validate() &&
              localConfig.endpoint().endsWith(QStringLiteral("/chat/completions")),
          "OpenAI-compatible endpoint construction");

    check(sshtools::shellQuote(QStringLiteral("a'b")) == QStringLiteral("'a'\\''b'"),
          "remote shell quoting");
    check(sshtools::remoteJoin(QStringLiteral("/data/sph"), QStringLiteral("input.sphbin")) ==
              QStringLiteral("/data/sph/input.sphbin"),
          "remote path join");
    ServerInfo remoteInfo;
    remoteInfo.mode = QStringLiteral("ssh");
    remoteInfo.host = QStringLiteral("gpu.example.com");
    remoteInfo.user = QStringLiteral("sph");
    remoteInfo.port = 2222;
    remoteInfo.sshKey = QStringLiteral("C:/keys/id_ed25519");
    const QStringList remoteArgs = sshtools::connectionArgs(remoteInfo, false);
    check(remoteArgs.contains(QStringLiteral("-p")) &&
              remoteArgs.contains(QStringLiteral("2222")) &&
              remoteArgs.contains(QStringLiteral("BatchMode=yes")) &&
              remoteArgs.contains(QStringLiteral("C:/keys/id_ed25519")),
          "SSH argument builder");
    RemoteRunDialog remoteDialog(remoteInfo, QStringLiteral("input.sphbin"));
    check(remoteDialog.serverInfo().host == QStringLiteral("gpu.example.com"),
          "remote run dialog keeps server info");

    // Local mock OpenAI-compatible endpoint validates the transport without
    // requiring a real key or external service.
    QTcpServer mockServer;
    check(mockServer.listen(QHostAddress::LocalHost, 0), "mock LLM server listens");
    QByteArray mockRequest;
    QObject::connect(&mockServer, &QTcpServer::newConnection, &mockServer, [&] {
        QTcpSocket *socket = mockServer.nextPendingConnection();
        QObject::connect(socket, &QTcpSocket::readyRead, socket, [&, socket] {
            mockRequest += socket->readAll();
            if (socket->property("replied").toBool())
                return;
            socket->setProperty("replied", true);
            const QJsonObject message{
                {QStringLiteral("role"), QStringLiteral("assistant")},
                {QStringLiteral("content"),
                 QStringLiteral("{\"summary\":\"mock ok\",\"operations\":[]}")}};
            const QJsonObject choice{{QStringLiteral("message"), message}};
            const QJsonObject response{
                {QStringLiteral("choices"), QJsonArray{choice}}};
            const QByteArray body = QJsonDocument(response).toJson(QJsonDocument::Compact);
            const QByteArray http =
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                QByteArray::number(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
            socket->write(http);
            socket->disconnectFromHost();
        });
    });
    LlmClient mockClient;
    QEventLoop mockLoop;
    QString mockContent;
    QString mockError;
    QObject::connect(&mockClient, &LlmClient::finished, &mockLoop,
                     [&](const QString &content, const QString &error) {
                         mockContent = content;
                         mockError = error;
                         mockLoop.quit();
                     });
    LlmConfig mockConfig;
    mockConfig.baseUrl = QStringLiteral("http://127.0.0.1:%1/v1")
                             .arg(mockServer.serverPort());
    mockConfig.model = QStringLiteral("mock-model");
    mockConfig.apiKey = QStringLiteral("test-key");
    mockConfig.timeoutSec = 10;
    mockClient.request(mockConfig, QStringLiteral("system"), QStringLiteral("user"));
    QTimer::singleShot(5000, &mockLoop, &QEventLoop::quit);
    mockLoop.exec();
    check(mockError.isEmpty() && mockContent.contains(QStringLiteral("mock ok")),
          "LLM client parses a mock chat-completions response");
    check(mockRequest.contains("POST /v1/chat/completions") &&
              mockRequest.contains("Bearer test-key"),
          "LLM client sends endpoint, JSON and bearer auth");
    mockServer.close();

    // Open-boundary model: one opposite inlet/outlet pair, velocity or flow
    // rate, profile and the companion .bc.json contract.
    CaseModel bc;
    bc.spacing = 0.02;
    bc.domainMin = Vec3(0, 0, 0);
    bc.domainMax = Vec3(0.20, 0.20, 0.20);
    Part &bcWater = bc.addBox(Role::Fluid);
    bcWater.boxes[0] = Box{Vec3(0.01, 0.01, 0.01), Vec3(0.19, 0.19, 0.19)};
    bc.boundaries.faces[0].type = DomainBcType::Inlet;
    bc.boundaries.faces[0].inletMode = InletMode::Velocity;
    bc.boundaries.faces[0].inletValue = 0.5;
    bc.boundaries.faces[0].fluidDepth = 0.0;
    bc.boundaries.faces[0].density = 1000.0;
    bc.boundaries.faces[1].type = DomainBcType::Outlet;
    bc.boundaries.faces[1].pressure = 0.0;
    check(!bc.hasErrors(), "opposite inlet/outlet boundaries validate");
    check(std::abs(bc.boundaries.wetArea(0, bc.domainMin, bc.domainMax) - 0.04) < 1e-12,
          "inlet wet area is computed");
    check(std::abs(bc.boundaries.meanVelocity(0, bc.domainMin, bc.domainMax) - 0.5) < 1e-12,
          "inlet velocity is preserved");
    check(std::abs(bc.boundaries.flowRate(0, bc.domainMin, bc.domainMax) - 0.02) < 1e-12,
          "inlet flow rate is derived");
    DomainBoundaries flowInlet = bc.boundaries;
    flowInlet.faces[0].inletMode = InletMode::FlowRate;
    flowInlet.faces[0].inletValue = 0.02;
    check(std::abs(flowInlet.meanVelocity(0, bc.domainMin, bc.domainMax) - 0.5) < 1e-12,
          "flow-rate inlet derives mean velocity");
    flowInlet.faces[0].profile = InletProfile::Parabolic;
    const QJsonObject flowSide = flowInlet.sidecar(QStringLiteral("input.sphbin"), 100,
                                                   bc.spacing, bc.domainMin, bc.domainMax,
                                                   QStringLiteral("deadbeef"));
    check(std::abs(flowSide.value(QStringLiteral("faces")).toObject()
                       .value(QStringLiteral("xmin")).toObject()
                       .value(QStringLiteral("profile_center_velocity")).toDouble() - 0.75) < 1e-12,
          "parabolic inlet exports 1.5x mean center velocity");
    DomainBoundaries fromJsonBoundary =
        DomainBoundaries::fromJson(bc.boundaries.toJson());
    check(fromJsonBoundary.hasOpen() && fromJsonBoundary.inletFace() == 0 &&
              fromJsonBoundary.outletFace() == 1,
          "domain boundaries JSON round-trips");
    DomainBoundaries adjacent = bc.boundaries;
    adjacent.faces[2].type = DomainBcType::Outlet;
    adjacent.faces[1].type = DomainBcType::Wall;
    check(adjacent.validate(bc.domainMin, bc.domainMax, bc.spacing)
              .first().level == Issue::Level::Error,
          "adjacent inlet/outlet is rejected");

    GenerationOptions bcOptions;
    bcOptions.output = QDir(root).filePath(QStringLiteral("_local/open_bc.sphbin"));
    GenerationResult bcResult;
    QString bcError;
    const bool bcGenerated = generateDeck(bc, bcOptions, {}, &bcResult, &bcError);
    const QString bcPath = bcOptions.output + QStringLiteral(".bc.json");
    QFile bcFile(bcPath);
    QJsonObject bcSidecar;
    if (bcFile.open(QIODevice::ReadOnly)) {
        bcSidecar = QJsonDocument::fromJson(bcFile.readAll()).object();
        bcFile.close();
    }
    check(bcGenerated && QFileInfo::exists(bcPath), "open-boundary sidecar is generated");
    check(bcSidecar.value(QStringLiteral("format")).toString() ==
                  QStringLiteral("sph-open-boundaries") &&
              bcSidecar.value(QStringLiteral("open")).toBool() &&
              bcSidecar.value(QStringLiteral("inlet_outlet")).toObject()
                      .value(QStringLiteral("inlet")).toString() == QStringLiteral("xmin"),
          "open-boundary sidecar identifies inlet/outlet");
    const QJsonObject bcFaces = bcSidecar.value(QStringLiteral("faces")).toObject();
    check(std::abs(bcFaces.value(QStringLiteral("xmin")).toObject()
                       .value(QStringLiteral("velocity")).toDouble() - 0.5) < 1e-9 &&
              std::abs(bcFaces.value(QStringLiteral("xmin")).toObject()
                       .value(QStringLiteral("flow_rate")).toDouble() - 0.02) < 1e-9,
          "open-boundary sidecar carries velocity and flow rate");
    BoundaryDialog boundaryDialog(bc.boundaries, bc.domainMin, bc.domainMax, bc.spacing);
    check(boundaryDialog.boundaries().inletFace() == 0 &&
              boundaryDialog.boundaries().outletFace() == 1,
          "boundary dialog round-trips faces");
    QFile::remove(bcOptions.output);
    QFile::remove(bcPath);

    // A deck with only rigid particles is not a usable fluid deck: validation
    // and the generator must both reject ntotal=0.
    CaseModel dry;
    dry.spacing = 0.01;
    dry.domainMin = Vec3(0, 0, 0);
    dry.domainMax = Vec3(0.10, 0.10, 0.10);
    dry.addBox(Role::Rigid);
    dry.parts[0].boxes[0] = Box{Vec3(0.01, 0.01, 0.01), Vec3(0.09, 0.09, 0.09)};
    check(dry.hasErrors(), "no-fluid case is rejected by validation");
    GenerationOptions dryOptions;
    dryOptions.output = QDir(root).filePath(QStringLiteral("_local/no_fluid.sphbin"));
    GenerationResult dryResult;
    QString dryError;
    const bool dryGenerated = generateDeck(dry, dryOptions, {}, &dryResult, &dryError);
    check(!dryGenerated && dryError.contains(QStringLiteral("fluid")),
          "generator refuses a deck with no fluid particles");
    QFile::remove(dryOptions.output);

    // Result reader: 14-column text and 4-field sphbin.
    const QString postRoot = QDir(root).filePath(QStringLiteral("_local/post_test"));
    const QString datDir = QDir(postRoot).filePath(QStringLiteral("dat"));
    const QString binDir = QDir(postRoot).filePath(QStringLiteral("bin"));
    QDir(postRoot).removeRecursively();
    QDir().mkpath(datDir);
    QDir().mkpath(binDir);
    for (int frame = 0; frame < 3; ++frame) {
        QFile f(QDir(datDir).filePath(QStringLiteral("result%1.dat").arg(frame)));
        check(f.open(QIODevice::WriteOnly), "text result frame created");
        for (int i = 0; i < 5; ++i) {
            const QString line = QStringLiteral(
                "%1 %2 %3 %4 %5 %6 %7 %8 %9 %10 %11 %12 %13 %14\n")
                .arg(0.1 * i).arg(0.2 * i).arg(0.3 * i).arg(frame * 10 + i)
                .arg(0.01 * i).arg(0.02 * i).arg(0.03 * i).arg(1000 + i)
                .arg(1.0).arg(2).arg(0.1 * i).arg(0.2 * i).arg(0.3 * i)
                .arg(1000 + i);
            f.write(line.toLatin1());
        }
        f.close();
    }
    QString postError;
    ResultSet textSet;
    check(textSet.scan(datDir, &postError), "14-column result directory scans");
    check(textSet.frameCount() == 3 && textSet.columns() == 14,
          "text result has 3 frames and 14 columns");
    check(textSet.fields().contains(ResultField::Speed) &&
              textSet.fields().contains(ResultField::Itype),
          "text result exposes velocity and itype fields");
    ResultFrame textFrame;
    check(textSet.loadFrame(1, 0, &textFrame, &postError), "text frame loads");
    check(textFrame.positions.size() == 5 && textFrame.hasVelocity &&
              textFrame.hasRho && textFrame.hasItype,
          "text frame parsed positions and fields");
    check(textFrame.pressure[0] == 10.0f && textFrame.rho[0] == 1000.0f,
          "text frame values are correct");
    ResultFrame sampled;
    check(textSet.loadFrame(1, 2, &sampled, &postError) &&
              sampled.positions.size() == 2 && sampled.total == 5,
          "text frame sampling keeps total and reduces display points");

    for (int frame = 0; frame < 2; ++frame) {
        check(writeSphbinFrame(QDir(binDir).filePath(
                  QStringLiteral("result%1.sphbin").arg(frame)),
              QVector<double>{10.0 * frame, 1.0 + 10.0 * frame, 2.0 + 10.0 * frame},
              quint32(500 * (frame + 1))),
              "sphbin result frame created");
    }
    ResultSet binSet;
    check(binSet.scan(binDir, &postError), "sphbin result directory scans");
    check(binSet.frameCount() == 2 && binSet.format() == ResultFormat::Sphbin,
          "sphbin result has 2 frames");
    ResultFrame binFrame;
    check(binSet.loadFrame(1, 0, &binFrame, &postError), "sphbin frame loads");
    check(binFrame.positions.size() == 3 && binFrame.pressure[0] == 10.0f &&
              binFrame.step == 1000,
          "sphbin frame values and step are correct");
    PostPage postPage;
    check(postPage.openPath(datDir, &postError), "post page loads a result set");
    check(postPage.hasResults() && postPage.displayName() == QStringLiteral("dat"),
          "post page reports result set");
    QDir(postRoot).removeRecursively();

    const QString outDir = QDir(root).filePath(QStringLiteral("_local/cpp_gui"));
    QDir().mkpath(outDir);
    const QString deck = QDir(outDir).filePath(
        QStringLiteral("ui_small_%1.sphbin").arg(QCoreApplication::applicationPid()));
    QFile::remove(deck);

    CaseModel c = CaseModel::createDefault();
    c.spacing = 0.01;
    c.domainMin = Vec3(-0.03, -0.03, -0.03);
    c.domainMax = Vec3(0.40, 0.30, 0.25);
    c.parts.clear();
    Part &water = c.addBox(Role::Fluid);
    water.boxes = {Box{Vec3(0.01, 0.01, 0.01), Vec3(0.25, 0.28, 0.15)}};
    Part &wall = c.addBox(Role::Rigid);
    wall.boxes = {Box{Vec3(-0.03, -0.03, -0.03), Vec3(0.40, 0.30, 0.00)}};
    c.modified = false;
    c.path.clear();

    GenerateDialog dlg(c);
    dlg.show();
    app.processEvents();
    auto *pathEdit = dlg.findChild<QLineEdit *>(QStringLiteral("outputPath"));
    check(pathEdit != nullptr, "generate path edit exists");
    pathEdit->setText(deck);
    bool got = false;
    qint64 total = 0;
    QObject::connect(&dlg, &GenerateDialog::generated, &dlg,
                     [&](const GenerationResult &r) { got = true; total = r.total; });
    QMetaObject::invokeMethod(&dlg, "startGeneration", Qt::QueuedConnection);
    QElapsedTimer timer;
    timer.start();
    while (!got && timer.elapsed() < 30000) {
        app.processEvents();
        QThread::msleep(10);
    }
    for (int i = 0; i < 80; ++i) {
        app.processEvents();
        QThread::msleep(10);
    }
    check(got, "generate dialog emitted a result");
    check(QFileInfo::exists(deck), "generate dialog wrote the deck");
    check(total == 16484, "generated particle count is 16,484");
    QFile::remove(deck);
    QSettings(QStringLiteral("SPH"), QStringLiteral("SphPreProcessorCpp"))
        .remove(QStringLiteral("generate/lastPath"));
    dlg.hide();
    win.hide();
    app.processEvents();
    std::printf("all C++ UI smoke tests passed\n");
    return 0;
}
