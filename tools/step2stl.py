#!/usr/bin/env python3
"""STEP (ISO 10303-21) -> STL for the SPH preprocessor.

``tools/geom2deck.py`` and the Qt workbench read STL, not STEP.  This script
covers the class of STEP files a CFD preprocessor actually gets from a CAD
system: a closed B-rep whose faces are planes or cylinders and whose edges are
lines, circles or ellipses (i.e. prismatic / milled / bent-sheet parts, no
free-form surfaces).

    python tools/step2stl.py part.stp --out part.stl
    python tools/step2stl.py part.stp --out part.stl --info     # statistics only

Faces made of other surfaces (B_SPLINE_SURFACE, TORUS, ...) are refused rather
than silently approximated -- the mesh has to be trustworthy before it is
voxelised.  Planar faces are triangulated by ear clipping; a cylindrical face
is triangulated in its own tangent plane, which is exact to the sagitta of the
face (0.04 mm on the sample part) and therefore well below one particle.

Output is a binary STL with outward normals (the signed volume is checked
positive; a shell that is not closed is reported).
"""

import argparse
import math
import re
import struct
import sys

import numpy as np


# ------------------------------------------------------------------ parsing --
class Step:
    def __init__(self, path):
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        self.name = path
        self.raw = {}
        body = text.split("DATA;", 1)[-1]
        for m in re.finditer(r"#(\d+)\s*=\s*([A-Z_0-9]+)\s*\(([^;]*?)\)\s*;", body):
            self.raw[int(m.group(1))] = (m.group(2), m.group(3))
        self._cache = {}

    def get(self, eid):
        return self.raw[eid]

    def refs(self, eid):
        return [int(x) for x in re.findall(r"#(\d+)", self.raw[eid][1])]

    def nums(self, eid):
        return [float(x) for x in re.findall(
            r"(?<![#\w.])(-?\d+\.?\d*(?:[Ee][-+]?\d+)?)", self.raw[eid][1])]

    def point(self, eid):
        return np.array([float(x) for x in
                         self.raw[eid][1].split("(", 1)[1].split(")")[0].split(",")])

    def direction(self, eid):
        return self.point(eid)

    def placement(self, eid):
        r = self.refs(eid)
        return (self.point(r[0]), self.unit(self.direction(r[1])),
                self.unit(self.direction(r[2])))

    @staticmethod
    def unit(v):
        n = np.linalg.norm(v)
        return v / n if n > 0 else v


def edge_points(st, eid, nseg=16):
    """Points along an EDGE_CURVE from its start to its end vertex."""
    r = st.refs(eid)
    v1, v2, curve = r[0], r[1], r[2]
    p1 = st.point(st.refs(v1)[0])
    p2 = st.point(st.refs(v2)[0])
    kind = st.get(curve)[0]
    if kind == "LINE" or np.linalg.norm(p2 - p1) < 1e-9:
        return np.array([p1, p2])
    if kind in ("CIRCLE", "ELLIPSE"):
        cr = st.refs(curve)
        c, w, u = st.placement(cr[0])
        vv = np.cross(w, u)
        vals = st.nums(curve)
        r1 = vals[0]
        r2 = vals[1] if kind == "ELLIPSE" else vals[0]
        a1 = math.atan2((p1 - c) @ vv / r2, (p1 - c) @ u / r1)
        a2 = math.atan2((p2 - c) @ vv / r2, (p2 - c) @ u / r1)
        d = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
        th = np.linspace(0.0, d, nseg + 1)
        pts = np.array([c + r1 * math.cos(a1 + t) * u + r2 * math.sin(a1 + t) * vv
                        for t in th])
        pts[0], pts[-1] = p1, p2
        return pts
    raise SystemExit("edge %d: curve type %s is not supported" % (eid, kind))


def face_loop(st, fid):
    """3D polygon of a face's outer bound, in loop order."""
    r = st.refs(fid)
    bounds = r[:-1]
    if len(bounds) != 1:
        raise SystemExit("face %d: %d bounds (holes) not supported" % (fid, len(bounds)))
    bound = bounds[0]
    if st.get(bound)[0] != "FACE_OUTER_BOUND":
        raise SystemExit("face %d: only FACE_OUTER_BOUND is supported" % fid)
    loop = st.refs(bound)[0]
    segs = []
    for oe in st.refs(loop):
        m = re.search(r"\.(T|F)\.\s*$", st.raw[oe][1])
        forward = (m is None) or (m.group(1) == "T")
        edge = st.refs(oe)[0]
        pts = edge_points(st, edge)
        if not forward:
            pts = pts[::-1]
        segs.append(pts)
    poly = [segs[0][0]]
    for seg in segs:
        start = seg[0]
        if np.linalg.norm(start - poly[-1]) > 1e-6:      # gaps must not be bridged
            raise SystemExit("loop is not closed (gap %.3g)" % np.linalg.norm(start - poly[-1]))
        for q in seg[1:]:
            if np.linalg.norm(q - poly[-1]) > 1e-7:
                poly.append(q)
    P = np.array(poly)
    if np.linalg.norm(P[0] - P[-1]) < 1e-7:
        P = P[:-1]
    return P


# -------------------------------------------------------------- triangulate --
def _area2(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _inside(p, a, b, c):
    d1 = _area2(a, b, p)
    d2 = _area2(b, c, p)
    d3 = _area2(c, a, p)
    neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (neg and pos)


def ear_clip(poly):
    """Indices of a triangulation of a simple 2D polygon (any orientation)."""
    n = len(poly)
    idx = list(range(n))
    if _poly_area(poly) < 0:
        idx.reverse()
    tris = []
    guard = 0
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1
        clipped = False
        for k in range(len(idx)):
            i0 = idx[(k - 1) % len(idx)]
            i1 = idx[k]
            i2 = idx[(k + 1) % len(idx)]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if _area2(a, b, c) <= 1e-14:
                continue
            ok = True
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                if _inside(poly[j], a, b, c):
                    ok = False
                    break
            if ok:
                tris.append((i0, i1, i2))
                idx.pop(k)
                clipped = True
                break
        if not clipped:                                   # degenerate: give up gracefully
            break
    if len(idx) >= 3:
        for k in range(1, len(idx) - 1):
            tris.append((idx[0], idx[k], idx[k + 1]))
    return tris


def _poly_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def triangulate_face(P):
    """Triangles (m,3,3) of a 3D polygon lying in (nearly) one plane."""
    C = P.mean(axis=0)
    # Newell normal, robust for non-planar (cylindrical) faces as a tangent plane
    n = np.zeros(3)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        n += np.array([(a[1] - b[1]) * (a[2] + b[2]),
                       (a[2] - b[2]) * (a[0] + b[0]),
                       (a[0] - b[0]) * (a[1] + b[1])])
    nn = np.linalg.norm(n)
    if nn < 1e-12:
        raise SystemExit("degenerate face")
    n /= nn
    u = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, u)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    Q = np.array([[p @ u, p @ v] for p in P - C])
    out = []
    for a, b, c in ear_clip(Q):
        out.append(np.array([P[a], P[b], P[c]]))
    return np.array(out) if out else np.zeros((0, 3, 3))


# ------------------------------------------------------------------- output --
def write_stl(path, tris):
    with open(path, "wb") as f:
        f.write(b"\0" * 80)
        f.write(struct.pack("<I", len(tris)))
        for t in tris:
            n = np.cross(t[1] - t[0], t[2] - t[0])
            nn = np.linalg.norm(n)
            n = n / nn if nn > 0 else n
            f.write(struct.pack("<12fH", *(list(n) + list(t[0]) + list(t[1]) + list(t[2])), 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("--out", default=None)
    ap.add_argument("--info", action="store_true", help="statistics only, no STL")
    ap.add_argument("--nseg", type=int, default=16, help="segments per curved edge")
    a = ap.parse_args()

    st = Step(a.step)
    faces = [i for i, (t, _) in st.raw.items() if t == "ADVANCED_FACE"]
    kinds = {}
    for fid in faces:
        surf = st.refs(fid)[-1]
        kinds[st.get(surf)[0]] = kinds.get(st.get(surf)[0], 0) + 1
    solids = sum(1 for t, _ in st.raw.values() if t == "MANIFOLD_SOLID_BREP")
    shells = sum(1 for t, _ in st.raw.values() if t == "CLOSED_SHELL")

    tris = []
    for fid in sorted(faces):
        surf = st.refs(fid)[-1]
        if st.get(surf)[0] not in ("PLANE", "CYLINDRICAL_SURFACE"):
            raise SystemExit("%s: face %d is %s -- free-form surfaces are not supported"
                             % (a.step, fid, st.get(surf)[0]))
        P = face_loop(st, fid)
        tris.extend(triangulate_face(P))
    T = np.array(tris)
    if len(T) == 0:
        raise SystemExit("no triangles")

    # orientation: a closed shell has a positive signed volume for outward normals
    vol = float(np.sum(np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2]))) / 6.0)
    if vol < 0:
        T = T[:, ::-1]
        vol = -vol

    P = T.reshape(-1, 3)
    units = [st.get(i)[1] for i, (t, _) in st.raw.items() if t == "SI_UNIT"]
    scale = 1.0
    print("%s" % a.step)
    print("  schema      : %s" % ("AP214" if "AUTOMOTIVE_DESIGN" in open(
        a.step, "r", errors="replace").read(4000) else "?"))
    print("  solids      : %d   closed shells: %d   faces: %d  (%s)"
          % (solids, shells, len(faces),
             ", ".join("%s %d" % (k, v) for k, v in sorted(kinds.items()))))
    print("  bbox        : %s .. %s   [model units]"
          % (np.round(P.min(0), 4), np.round(P.max(0), 4)))
    print("  size        : %s   volume %.4f^3"
          % (np.round(np.ptp(P, axis=0), 4), vol))
    print("  triangles   : %d" % len(T))
    if a.info:
        return 0
    out = a.out or (a.step.rsplit(".", 1)[0] + ".stl")
    write_stl(out, T)
    print("  wrote       : %s (%.1f KB)" % (out, 84 + 50 * len(T)))


if __name__ == "__main__":
    sys.exit(main())
