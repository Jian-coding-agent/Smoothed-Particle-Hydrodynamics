#pragma once

#include <QColor>
#include <QJsonObject>
#include <QSet>
#include <QString>
#include <QVector>
#include <array>
#include <cmath>

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
    Vec3() = default;
    Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
    double &operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
    double operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};

inline Vec3 operator+(const Vec3 &a, const Vec3 &b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(const Vec3 &a, const Vec3 &b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(const Vec3 &a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator*(double s, const Vec3 &a) { return a * s; }
inline Vec3 operator/(const Vec3 &a, double s) { return {a.x / s, a.y / s, a.z / s}; }
inline Vec3 &operator+=(Vec3 &a, const Vec3 &b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
inline double dot(const Vec3 &a, const Vec3 &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3 &a, const Vec3 &b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double length2(const Vec3 &a) { return dot(a, a); }
inline double length(const Vec3 &a) { return std::sqrt(length2(a)); }
inline Vec3 normalized(const Vec3 &a) {
    const double n = length(a);
    return n > 1e-300 ? a / n : Vec3{0, 0, 1};
}

struct Box {
    Vec3 lo{0, 0, 0};
    Vec3 hi{0.1, 0.1, 0.1};
};

struct Triangle {
    Vec3 a, b, c;
};

enum class Role { Fluid, Elastic, Rigid, Unknown };
enum class GeomType { Box, Boxes, Stl, Unknown };
enum class PartOrigin { Geometry, InitialCondition };

QString roleKey(Role role);
QString roleLabel(Role role);
QColor roleColor(Role role);
double roleItype(Role role);
QString geomLabel(GeomType type);

struct Rotate {
    Vec3 axis{0, 0, 1};
    double angleDeg = 0.0;
};

struct Part {
    QString name = QStringLiteral("part");
    Role role = Role::Fluid;
    GeomType geom = GeomType::Box;
    QVector<Box> boxes;
    QString stlFile;
    double stlScale = 1.0;
    bool hasRotate = false;
    Rotate rotate;
    Vec3 translate;
    int seal = 0;
    int layers = 0;
    bool hasItype = false;
    double itype = 2.0;
    double rho = 1000.0;
    Vec3 velocity;
    bool visible = true;
    QJsonObject extra;

    // Runtime provenance for a resolved workspace simulation.  These fields
    // are not written to the legacy single-case JSON.
    PartOrigin origin = PartOrigin::Geometry;
    QString geometryKey;

    double effectiveItype() const;
    QColor color() const { return roleColor(role); }
    QString typeLabel() const { return geomLabel(geom); }
};

struct Issue {
    enum class Level { Info, Warning, Error };
    Level level = Level::Info;
    QString message;
    int part = -1;
    bool isError() const { return level == Level::Error; }
};

enum class DomainFace { XMin = 0, XMax, YMin, YMax, ZMin, ZMax };
enum class DomainBcType { Wall, Inlet, Outlet };
enum class InletMode { Velocity, FlowRate };
enum class InletProfile { Uniform, Parabolic };

struct FaceBoundary {
    DomainBcType type = DomainBcType::Wall;
    InletMode inletMode = InletMode::Velocity;
    double inletValue = 0.0;      // m/s or m^3/s, depending on inletMode
    InletProfile profile = InletProfile::Uniform;
    double fluidDepth = 0.0;      // 0 = full span; measured up from domain min z
    double density = 1000.0;
    double pressure = 0.0;        // outlet gauge pressure, Pa
    QJsonObject toJson() const;
    static FaceBoundary fromJson(const QJsonObject &obj);
};

struct DomainBoundaries {
    std::array<FaceBoundary, 6> faces{};

    bool hasOpen() const;
    int inletFace() const;
    int outletFace() const;
    QString summary() const;

    double wetArea(int face, const Vec3 &min, const Vec3 &max) const;
    double meanVelocity(int face, const Vec3 &min, const Vec3 &max) const;
    double flowRate(int face, const Vec3 &min, const Vec3 &max) const;

    QVector<Issue> validate(const Vec3 &min, const Vec3 &max, double spacing) const;
    QJsonObject toJson() const;
    static DomainBoundaries fromJson(const QJsonObject &obj);

    QJsonObject sidecar(const QString &deckPath, qint64 particles, double spacing,
                        const Vec3 &min, const Vec3 &max, const QString &sha256) const;

    static QString faceKey(int face);
    static QString faceLabel(int face);
    static Vec3 faceNormal(int face);
    static int opposite(int face);
    static int axis(int face);
};

struct CaseStats {
    QVector<qint64> perPart;   // -1 means an STL part (unknown before voxelisation)
    qint64 fluid = 0;
    qint64 elastic = 0;
    qint64 rigid = 0;
    qint64 total = 0;
    bool hasUnknown = false;
    double waterLiters = 0.0;
    qint64 latticeCells = 0;
};

class CaseModel {
public:
    double spacing = 0.01;
    Vec3 domainMin{-0.03, -0.03, -0.03};
    Vec3 domainMax{1.20, 1.00, 0.80};
    QVector<Part> parts;
    DomainBoundaries boundaries;
    QJsonObject extra;
    QString path;
    QString baseDir;
    bool modified = false;

    CaseModel();

    static CaseModel createDefault();
    static CaseModel load(const QString &path, QString *error);
    bool save(const QString &path, QString *error);
    QJsonObject toJson() const;

    QString displayName() const;
    QString displayDir() const;
    void markModified() { modified = true; }

    std::array<int, 3> latticeDims() const;
    std::array<double, 3> latticeError() const;
    qint64 latticeCells() const;
    qint64 boxIndexCount(const Box &box) const;
    qint64 partEstimate(const Part &part, bool *known) const;
    CaseStats stats() const;

    QVector<Issue> validation() const;
    bool hasErrors() const;
    QVector<Issue> partIssues(int index) const;

    QString uniqueName(const QString &base) const;
    Part &addBox(Role role);
    Part &addBoxes(Role role);
    bool addStl(const QString &file, Role role, QString *error);
    Part &duplicatePart(int index);
    void removePart(int index);
    int movePart(int index, int delta);

    QString absoluteStlPath(const Part &part) const;

    static QString formatCount(qint64 n);
    static QString formatBytes(qint64 n);

private:
    void rebaseAssets(const QString &newBase);
};
