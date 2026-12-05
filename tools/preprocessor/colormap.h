#pragma once

#include <QColor>
#include <QString>
#include <QVector>

#include <algorithm>

enum class ResultColorMap { Rainbow, Turbo, Jet, Viridis, CoolWarm, Gray };

inline QString resultColorMapLabel(ResultColorMap map)
{
    switch (map) {
    case ResultColorMap::Rainbow: return QStringLiteral("Tecplot 彩虹");
    case ResultColorMap::Turbo: return QStringLiteral("Turbo");
    case ResultColorMap::Jet: return QStringLiteral("Jet");
    case ResultColorMap::Viridis: return QStringLiteral("Viridis");
    case ResultColorMap::CoolWarm: return QStringLiteral("Cool-Warm");
    case ResultColorMap::Gray: return QStringLiteral("灰度");
    }
    return QStringLiteral("彩虹");
}

inline QVector<ResultColorMap> resultColorMaps()
{
    return {ResultColorMap::Rainbow, ResultColorMap::Turbo, ResultColorMap::Jet,
            ResultColorMap::Viridis, ResultColorMap::CoolWarm, ResultColorMap::Gray};
}

inline QColor resultColorMapColor(double t, ResultColorMap map, bool invert = false)
{
    t = std::clamp(t, 0.0, 1.0);
    if (invert)
        t = 1.0 - t;
    struct Stop { double t; const char *hex; };
    static const Stop rainbow[] = {
        {0.00, "#3b4cc0"}, {0.18, "#2f80ed"}, {0.36, "#00d4ff"},
        {0.54, "#35e08a"}, {0.70, "#f4e04d"}, {0.86, "#ff8a3c"}, {1.00, "#d62828"}};
    static const Stop turbo[] = {
        {0.00, "#30123b"}, {0.12, "#4145ab"}, {0.25, "#4675ed"},
        {0.38, "#39a2fc"}, {0.50, "#1bcfd4"}, {0.62, "#24eca6"},
        {0.75, "#61fc6c"}, {0.88, "#a4fc3b"}, {1.00, "#7a0403"}};
    static const Stop jet[] = {
        {0.00, "#000080"}, {0.17, "#0000ff"}, {0.34, "#00ffff"},
        {0.50, "#00ff00"}, {0.67, "#ffff00"}, {0.84, "#ff0000"}, {1.00, "#800000"}};
    static const Stop viridis[] = {
        {0.00, "#440154"}, {0.12, "#482878"}, {0.25, "#3e4989"},
        {0.38, "#31688e"}, {0.50, "#26828e"}, {0.62, "#1f9e89"},
        {0.75, "#35b779"}, {0.87, "#b5de2b"}, {1.00, "#fde725"}};
    static const Stop coolwarm[] = {
        {0.00, "#3b4cc0"}, {0.25, "#7b9ff9"}, {0.50, "#dddddd"},
        {0.75, "#f6a582"}, {1.00, "#b40426"}};
    static const Stop gray[] = {{0.00, "#111827"}, {1.00, "#f8fafc"}};

    const Stop *stops = rainbow;
    int count = int(sizeof rainbow / sizeof rainbow[0]);
    switch (map) {
    case ResultColorMap::Rainbow:
        break;
    case ResultColorMap::Turbo:
        stops = turbo;
        count = int(sizeof turbo / sizeof turbo[0]);
        break;
    case ResultColorMap::Jet:
        stops = jet;
        count = int(sizeof jet / sizeof jet[0]);
        break;
    case ResultColorMap::Viridis:
        stops = viridis;
        count = int(sizeof viridis / sizeof viridis[0]);
        break;
    case ResultColorMap::CoolWarm:
        stops = coolwarm;
        count = int(sizeof coolwarm / sizeof coolwarm[0]);
        break;
    case ResultColorMap::Gray:
        stops = gray;
        count = int(sizeof gray / sizeof gray[0]);
        break;
    }

    for (int i = 1; i < count; ++i) {
        if (t <= stops[i].t) {
            const double span = stops[i].t - stops[i - 1].t;
            const double f = span > 0 ? (t - stops[i - 1].t) / span : 0.0;
            const QColor a(stops[i - 1].hex);
            const QColor b(stops[i].hex);
            return QColor(int(a.red() + (b.red() - a.red()) * f),
                          int(a.green() + (b.green() - a.green()) * f),
                          int(a.blue() + (b.blue() - a.blue()) * f));
        }
    }
    return QColor(stops[count - 1].hex);
}
