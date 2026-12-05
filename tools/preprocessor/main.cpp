#include "mainwindow.h"
#include "preview3d.h"
#include "theme.h"

#include <QApplication>
#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QGuiApplication>
#include <QImage>
#include <QPixmap>
#include <QTimer>
#include <QtGlobal>

#include <clocale>
#include <cstdio>
#include <cstdlib>

#ifdef Q_OS_WIN
#include <windows.h>
#endif

namespace {

QString findRepoRoot()
{
    QStringList starts{QDir::currentPath(), QCoreApplication::applicationDirPath()};
    for (QString start : starts) {
        QDir dir(start);
        for (int i = 0; i < 7; ++i) {
            if (QFileInfo::exists(dir.filePath(QStringLiteral("cases/8hole_gate_workspace"))) ||
                QFileInfo::exists(dir.filePath(QStringLiteral("cases/8hole_gate.json"))))
                return dir.absolutePath();
            if (!dir.cdUp())
                break;
        }
    }
    return QDir::currentPath();
}

QSize parseSize(const QString &text)
{
    const QStringList parts = text.toLower().split(QLatin1Char('x'));
    if (parts.size() != 2)
        return {1480, 900};
    bool ok1 = false, ok2 = false;
    const int w = parts[0].toInt(&ok1), h = parts[1].toInt(&ok2);
    if (!ok1 || !ok2)
        return {1480, 900};
    return {std::max(900, w), std::max(600, h)};
}

} // namespace

int main(int argc, char **argv)
{
    std::setlocale(LC_NUMERIC, "C");
#ifdef Q_OS_WIN
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
#endif
    QGuiApplication::setHighDpiScaleFactorRoundingPolicy(
        Qt::HighDpiScaleFactorRoundingPolicy::PassThrough);
    QString casePath;
    QString postPath;
    QString screenshot;
    QSize size(1480, 900);
    int delay = 1000;
    int selectIndex = -1;
    bool blank = false;
    for (int i = 1; i < argc; ++i) {
        const QString a = QString::fromLocal8Bit(argv[i]);
        if (a == "--case" && i + 1 < argc) {
            casePath = QString::fromLocal8Bit(argv[++i]);
        } else if (a == "--post" && i + 1 < argc) {
            postPath = QString::fromLocal8Bit(argv[++i]);
        } else if (a == "--screenshot" && i + 1 < argc) {
            screenshot = QString::fromLocal8Bit(argv[++i]);
        } else if (a == "--size" && i + 1 < argc) {
            size = parseSize(QString::fromLocal8Bit(argv[++i]));
        } else if (a == "--delay" && i + 1 < argc) {
            delay = std::max(200, QString::fromLocal8Bit(argv[++i]).toInt());
        } else if (a == "--offscreen") {
            qputenv("QT_QPA_PLATFORM", "offscreen");
        } else if (a == "--select" && i + 1 < argc) {
            selectIndex = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--blank") {
            blank = true;
        } else if (a == "--help" || a == "-h") {
            std::printf("sph_preprocessor [--case workspace|case.json] [--post result-dir] "
                        "[--blank] [--screenshot out.png --size WxH --delay ms] "
                        "[--select N] [--offscreen]\n");
            return 0;
        }
    }

    QApplication app(argc, argv);
    app.setApplicationName(QStringLiteral("SPH Workbench"));
    app.setOrganizationName(QStringLiteral("SPH"));
    app.setApplicationDisplayName(QStringLiteral("SPH Workbench"));
    theme::apply(app);

    if (casePath.isEmpty() && !blank) {
        const QString root = findRepoRoot();
        const QString workspace = QDir(root).filePath(
            QStringLiteral("cases/8hole_gate_workspace"));
        const QString demo = QDir(root).filePath(QStringLiteral("cases/8hole_gate.json"));
        if (QFileInfo::exists(workspace))
            casePath = workspace;
        else if (QFileInfo::exists(demo))
            casePath = demo;
    }

    MainWindow win(casePath);
    if (!screenshot.isEmpty())
        win.resize(size);
    win.show();
    if (selectIndex >= 0)
        win.selectIndex(selectIndex);
    if (!postPath.isEmpty())
        win.openPostResults(postPath);

    if (!screenshot.isEmpty()) {
        const QString out = QFileInfo(screenshot).absoluteFilePath();
        QTimer::singleShot(delay, &win, [&win, out] {
            if (win.preview())
                win.preview()->fitView();
            QApplication::processEvents();
            const QPixmap pix = win.grab();
            const QString path = QFileInfo(out).absolutePath();
            QDir().mkpath(path);
            const bool ok = pix.save(out, "PNG");
            std::printf("%s %s\n", ok ? "saved" : "FAILED",
                        out.toLocal8Bit().constData());
            std::fflush(stdout);
            win.close();
            QApplication::quit();
        });
    }
    return app.exec();
}
