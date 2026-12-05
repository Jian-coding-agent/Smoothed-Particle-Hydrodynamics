#include "case.h"
#include "generator.h"
#include "workspace.h"

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QTextStream>

#include <clocale>
#include <cstdio>
#include <cstdlib>

static void usage()
{
    QTextStream out(stdout);
    out << "sph_deck_cli -- pure C++ geom2deck-compatible generator\n\n"
        << "Usage:\n"
        << "  sph_deck_cli case.json --sphbin out.sphbin [--hsml 0.01] [--dt 1e-5]\n"
        << "  sph_deck_cli case.json --out out.dat [--quiet]\n"
        << "  sph_deck_cli --workspace DIR [--simulation NAME] --sphbin out.sphbin\n"
        << "  sph_deck_cli --workspace DIR --list-simulations\n\n"
        << "Options:\n"
        << "  --workspace DIR     workspace directory (or workspace.json)\n"
        << "  --simulation NAME   simulation under simulations/NAME (default: workspace default)\n"
        << "  --list-simulations  list simulation names and exit\n"
        << "  --sphbin PATH       write the binary container used by the CUDA solver\n"
        << "  --out PATH          write the 14-column text deck\n"
        << "  --hsml VALUE        header hsml (default: spacing / simulation deck setting)\n"
        << "  --dt VALUE          header dt (default: simulation deck setting / 1e-5)\n"
        << "  --quiet             only print the final summary\n";
}

int main(int argc, char **argv)
{
    std::setlocale(LC_NUMERIC, "C");
    QCoreApplication app(argc, argv);
    const QStringList args = app.arguments().mid(1);
    if (args.isEmpty() || args.contains("--help") || args.contains("-h")) {
        usage();
        return args.isEmpty() ? 2 : 0;
    }

    QString casePath;
    QString workspacePath;
    QString simulationName;
    QString binaryPath, textPath;
    double hsml = -1.0, dt = -1.0;
    bool hsmlSet = false, dtSet = false;
    bool quiet = false;
    bool listSimulations = false;
    for (int i = 0; i < args.size(); ++i) {
        const QString &a = args[i];
        if (a == "--workspace" && i + 1 < args.size()) workspacePath = args[++i];
        else if (a == "--simulation" && i + 1 < args.size()) simulationName = args[++i];
        else if (a == "--list-simulations") listSimulations = true;
        else if (a == "--sphbin" && i + 1 < args.size()) binaryPath = args[++i];
        else if (a == "--out" && i + 1 < args.size()) textPath = args[++i];
        else if (a == "--hsml" && i + 1 < args.size()) { hsml = args[++i].toDouble(); hsmlSet = true; }
        else if (a == "--dt" && i + 1 < args.size()) { dt = args[++i].toDouble(); dtSet = true; }
        else if (a == "--quiet") quiet = true;
        else if (a.startsWith("-")) {
            QTextStream(stderr) << "unknown option: " << a << "\n";
            return 2;
        } else if (casePath.isEmpty()) casePath = a;
        else {
            QTextStream(stderr) << "unexpected argument: " << a << "\n";
            return 2;
        }
    }
    if (workspacePath.isEmpty() && !casePath.isEmpty()) {
        QFileInfo fi(casePath);
        if (fi.isDir() || fi.fileName() == QStringLiteral("workspace.json"))
            workspacePath = casePath;
    }
    if (workspacePath.isEmpty() && !listSimulations &&
        (casePath.isEmpty() || (binaryPath.isEmpty() && textPath.isEmpty()))) {
        usage();
        return 2;
    }

    QString error;
    CaseModel model;
    double defaultHsml = 0.01, defaultDt = 1e-5;
    if (!workspacePath.isEmpty()) {
        Workspace ws = Workspace::load(workspacePath, &error);
        if (!error.isEmpty()) {
            QTextStream(stderr) << "error: " << error << "\n";
            return 1;
        }
        if (listSimulations) {
            QTextStream out(stdout);
            out << "workspace " << ws.name << " (" << ws.root << ")\n";
            for (const Simulation &s : ws.simulations) {
                out << "  " << s.name << (s.name == ws.defaultSimulation ? "  *" : "")
                    << "  server: " << s.server.summary() << "\n";
            }
            return 0;
        }
        const QStringList structural = [&] {
            QStringList q;
            for (const QString &s : ws.validation()) q << s;
            return q;
        }();
        if (!structural.isEmpty()) {
            QTextStream(stderr) << "workspace error: " << structural.join("; ") << "\n";
            return 1;
        }
        int si = simulationName.isEmpty() ? ws.currentIndexOrDefault()
                                          : ws.simulationIndex(simulationName);
        if (si < 0) {
            QTextStream(stderr) << "error: simulation not found: " << simulationName << "\n";
            return 1;
        }
        model = ws.resolve(si, &error);
        if (!error.isEmpty()) {
            QTextStream(stderr) << "error: " << error << "\n";
            return 1;
        }
        defaultHsml = ws.simulations[si].hsml;
        defaultDt = ws.simulations[si].dt;
        if (!quiet)
            QTextStream(stdout) << "simulation " << ws.simulations[si].name << "\n";
    } else {
        model = CaseModel::load(casePath, &error);
        if (!error.isEmpty()) {
            QTextStream(stderr) << "error: " << error << "\n";
            return 1;
        }
        defaultHsml = model.spacing;
        defaultDt = 1e-5;
    }
    if (!hsmlSet)
        hsml = defaultHsml;
    if (!dtSet)
        dt = defaultDt;
    if (hsml <= 0 || dt <= 0) {
        QTextStream(stderr) << "error: hsml and dt must be positive\n";
        return 1;
    }
    for (const Issue &issue : model.validation()) {
        if (issue.level == Issue::Level::Error) {
            QTextStream(stderr) << "error: " << issue.message << "\n";
            return 1;
        }
        if (!quiet && issue.level == Issue::Level::Warning)
            QTextStream(stderr) << "warning: " << issue.message << "\n";
    }
    if (binaryPath.isEmpty() && textPath.isEmpty()) {
        usage();
        return 2;
    }

    GenerationOptions options;
    options.output = binaryPath.isEmpty() ? textPath : binaryPath;
    options.binary = !binaryPath.isEmpty();
    options.hsml = hsml;
    options.dt = dt;
    GenerationCallbacks cb;
    QTextStream out(stdout), err(stderr);
    cb.log = [&](const QString &s) { if (!quiet) out << s << "\n"; out.flush(); };
    cb.warning = [&](const QString &s) { err << "warning: " << s << "\n"; err.flush(); };
    cb.progress = [&](int, const QString &) {};
    cb.cancelled = []() { return false; };

    GenerationResult result;
    if (!generateDeck(model, options, cb, &result, &error)) {
        if (error == "cancelled")
            err << "cancelled\n";
        else
            err << "error: " << error << "\n";
        return 1;
    }
    out << "total " << CaseModel::formatCount(result.total)
        << "  fluid " << CaseModel::formatCount(result.fluid)
        << "  elastic " << CaseModel::formatCount(result.elastic)
        << "  rigid " << CaseModel::formatCount(result.rigid)
        << "  " << CaseModel::formatBytes(result.bytes) << "\n";
    out.flush();
    return 0;
}
