#!/usr/bin/env python3
"""Dayudu second-stage pumping station -- 1:100 layout model.

Real station (1974, upgraded 2011):
    forebay -> pump house (20 units: 12 x KSY1900-105x2 + 8 x 10DK-9x2A)
    -> 6 x DN1200 PCCP pressure pipes up the loess slope
    -> 193.2 m higher discharge pool -> main canal

Scale 1:100 (undistorted).  Lift 193.2 m -> 1.93 m, DN1200 -> 12 mm bore,
18 mm OD.  This file builds the geometry (STL + case.json) only; the deck and
the pumps-as-actuators come after the layout is agreed.

usage: python cases/dayudu_station_case/make_station.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)

from tools import geom2deck as g2d  # noqa: E402

GEOM = os.path.join(HERE, "geom")
T = 0.010                      # wall thickness (2 cells at dx=5 mm)

# ---------------- domain ----------------
DX0, DX1 = -0.30, 4.90
DY0, DY1 = 0.00, 0.90
DZ0, DZ1 = 0.00, 2.45

# ---------------- forebay (前池) ----------------
FX0, FX1 = 0.00, 0.55
FY0, FY1 = 0.10, 0.80
FZ0, FZ1 = 0.00, 0.18
F_LEVEL = 0.12

# ---------------- pump house ----------------
HX0, HX1 = 0.55, 1.55
HY0, HY1 = 0.10, 0.80
HZ0, HZ1 = 0.00, 0.26

# ---------------- pressure pipes ----------------
PX0, PZ0 = 1.50, 0.20
PX1, PZ1 = 3.35, 1.93
PIPE_Y = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
R_OUT, R_BORE = 0.009, 0.006

# ---------------- upper pool (出水池) ----------------
UX0, UX1 = 3.35, 4.15
UY0, UY1 = 0.15, 0.75
UZ0, UZ1 = 1.93, 2.06
U_LEVEL = 1.99

# ---------------- main canal (总干渠) ----------------
CX0, CX1 = 4.15, 4.70
CY0, CY1 = 0.20, 0.70
CZ0, CZ1 = 1.95, 2.03
C_LEVEL = 1.99

# ---------------- hillside ramp ----------------
RAMP_Y0, RAMP_Y1 = 0.05, 0.85
RAMP_T = 0.030
RAMP_TOP1 = PZ1 - 0.020


# --------------------------------------------------------------------------
# STL helpers (same conventions as the pump cases)
# --------------------------------------------------------------------------
def _tri(a, b, c, out):
    t = np.array([a, b, c], dtype=np.float64)
    n = np.cross(t[1] - t[0], t[2] - t[0])
    if float(n @ out) < 0:
        t[[1, 2]] = t[[2, 1]]
    return t


def _tris_for_quad(a, b, c, d, out):
    t1, t2 = np.array([a, b, c]), np.array([a, c, d])
    for t in (t1, t2):
        n = np.cross(t[1] - t[0], t[2] - t[0])
        if float(n @ out) < 0:
            t[[1, 2]] = t[[2, 1]]
    return t1, t2


def write_stl(path, tris):
    g2d.write_ascii_stl(path, np.asarray(tris, dtype=np.float64),
                        os.path.basename(path))


def _frame(p0, p1):
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    ax = p1 - p0
    L = float(np.linalg.norm(ax))
    ax = ax / L
    ref = np.array([0.0, 0.0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ax, ref)
    u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    return p0, p1, ax, u, v, L


def _ring(p, r, u, v, th):
    return p + r * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v)


def cyl_stl(p0, p1, r, n=48):
    p0, p1, ax, u, v, L = _frame(p0, p1)
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    r0, r1 = _ring(p0, r, u, v, th), _ring(p1, r, u, v, th)
    tris = []
    for k in range(n):
        j = (k + 1) % n
        mid = 0.5 * (r0[k] + r0[j]) - p0
        mid -= ax * float(mid @ ax)
        tris.extend(_tris_for_quad(r0[k], r0[j], r1[j], r1[k], mid))
        tris.extend(_tris_for_quad(p0, r0[j], r0[k], r0[k], -ax))
        tris.extend(_tris_for_quad(p1, r1[k], r1[j], r1[j], ax))
    return np.asarray(tris)


def tube_stl(p0, p1, r_out, r_in, n=48):
    p0, p1, ax, u, v, L = _frame(p0, p1)
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    o0, o1 = _ring(p0, r_out, u, v, th), _ring(p1, r_out, u, v, th)
    i0, i1 = _ring(p0, r_in, u, v, th), _ring(p1, r_in, u, v, th)
    tris = []
    for k in range(n):
        j = (k + 1) % n
        out = 0.5 * (o0[k] + o0[j]) - p0
        out -= ax * float(out @ ax)
        out /= np.linalg.norm(out)
        tris.extend(_tris_for_quad(o0[k], o0[j], o1[j], o1[k], out))
        tris.extend(_tris_for_quad(i0[k], i0[j], i1[j], i1[k], -out))
        tris.extend(_tris_for_quad(o0[k], i0[k], i0[j], o0[j], -ax))
        tris.extend(_tris_for_quad(o1[k], o1[j], i1[j], i1[k], ax))
    return np.asarray(tris)


def extrude_y(poly_xz, y0, y1):
    """Prism: a CCW polygon in the x-z plane, extruded from y0 to y1."""
    P = np.asarray(poly_xz, dtype=np.float64)
    m = len(P)
    tris = []
    for i in range(m):
        ax_, az_ = P[i]
        bx_, bz_ = P[(i + 1) % m]
        dx, dz = bx_ - ax_, bz_ - az_
        out = np.array([dz, 0.0, -dx])
        a = (ax_, y0, az_)
        b = (bx_, y0, bz_)
        c = (bx_, y1, bz_)
        d = (ax_, y1, az_)
        tris.extend(_tris_for_quad(a, b, c, d, out))
    cx, cz = P[:, 0].mean(), P[:, 1].mean()
    for i in range(m):
        ax_, az_ = P[i]
        bx_, bz_ = P[(i + 1) % m]
        tris.append(_tri((cx, y0, cz), (ax_, y0, az_), (bx_, y0, bz_),
                         np.array([0.0, -1.0, 0.0])))
        tris.append(_tri((cx, y1, cz), (bx_, y1, bz_), (ax_, y1, az_),
                         np.array([0.0, 1.0, 0.0])))
    return np.asarray(tris)


# --------------------------------------------------------------------------
def make_geometry():
    os.makedirs(GEOM, exist_ok=True)

    def w(name, tris):
        write_stl(os.path.join(GEOM, name), tris)

    # hillside ramp: a thin slab whose top face is the pipe grade
    poly = [(HX1, 0.0), (PX1, RAMP_TOP1),
            (PX1, RAMP_TOP1 - RAMP_T), (HX1, -RAMP_T)]
    w("ramp.stl", extrude_y(poly, RAMP_Y0, RAMP_Y1))

    # six pressure pipes + their water columns
    for k, y in enumerate(PIPE_Y):
        w("pipe_%02d.stl" % k,
          tube_stl((PX0, y, PZ0), (PX1, y, PZ1), R_OUT, R_BORE))
        w("water_pipe_%02d.stl" % k,
          cyl_stl((PX0, y, PZ0), (PX1, y, PZ1), R_BORE))


def build_case():
    case = {"spacing": 0.005,
            "domain": {"min": [DX0, DY0, DZ0], "max": [DX1, DY1, DZ1]},
            "parts": []}

    def part(name, geom, role="rigid", **kw):
        p = {"name": name, "role": role, "geom": geom}
        p.update(kw)
        case["parts"].append(p)

    def bx(name, boxes, role="rigid", **kw):
        part(name, {"type": "boxes", "boxes": boxes}, role, **kw)

    def stl(name, file, role="rigid", **kw):
        g = {"type": "stl", "file": os.path.join("geom", file)}
        p = {"name": name, "role": role, "geom": g}
        p.update(kw)
        case["parts"].append(p)

    def B(x0, y0, z0, x1, y1, z1):
        return [x0, y0, z0, x1, y1, z1]

    # ---------------- hillside ----------------
    stl("ramp", "ramp.stl")
    bx("ground", [B(0.0, 0.05, 0.0, HX1, 0.85, 0.02)])
    bx("plateau", [B(UX0, 0.05, 1.91, DX1, 0.85, 1.93)])

    # ---------------- forebay ----------------
    bx("F_floor", [B(FX0, FY0, FZ0, FX1, FY1, FZ0 + T)])
    bx("F_wall_x0", [B(FX0, FY0, FZ0, FX0 + T, FY1, FZ1)])
    bx("F_wall_y0", [B(FX0, FY0, FZ0, FX1, FY0 + T, FZ1)])
    bx("F_wall_y1", [B(FX0, FY1 - T, FZ0, FX1, FY1, FZ1)])
    bx("water_forebay", [B(FX0 + T, FY0 + T, FZ0 + T, FX1 - T, FY1 - T,
                          F_LEVEL)], role="fluid")

    # ---------------- pump house ----------------
    bx("H_floor", [B(HX0, HY0, HZ0, HX1, HY1, HZ0 + T)])
    bx("H_wall_y0", [B(HX0, HY0, HZ0, HX1, HY0 + T, HZ1)])
    bx("H_wall_y1", [B(HX0, HY1 - T, HZ0, HX1, HY1, HZ1)])
    bx("H_roof", [B(HX0, HY0, HZ1 - T, HX1, HY1, HZ1)])
    # twenty pump blocks (12 KSY + 8 old DK), two rows
    for k in range(20):
        row, col = divmod(k, 10)
        yc = HY0 + 0.05 + col * 0.062
        xc = HX0 + 0.20 + row * 0.42
        bx("pump_%02d" % k, [B(xc - 0.035, yc - 0.022, HZ0 + T,
                               xc + 0.035, yc + 0.022, HZ0 + 0.10)])

    # ---------------- six pressure pipes ----------------
    for k, y in enumerate(PIPE_Y):
        stl("pipe_%02d" % k, "pipe_%02d.stl" % k)
        stl("water_pipe_%02d" % k, "water_pipe_%02d.stl" % k, role="fluid")

    # ---------------- upper pool ----------------
    bx("U_floor", [B(UX0, UY0, UZ0, UX1, UY1, UZ0 + T)])
    bx("U_wall_x1", [B(UX1 - T, UY0, UZ0, UX1, UY1, UZ1)])
    bx("U_wall_y0", [B(UX0, UY0, UZ0, UX1, UY0 + T, UZ1)])
    bx("U_wall_y1", [B(UX0, UY1 - T, UZ0, UX1, UY1, UZ1)])
    bx("water_upper", [B(UX0 + T, UY0 + T, UZ0 + T, UX1 - T, UY1 - T,
                        U_LEVEL)], role="fluid")

    # ---------------- main canal ----------------
    bx("C_floor", [B(CX0, CY0, CZ0, CX1, CY1, CZ0 + T)])
    bx("C_wall_y0", [B(CX0, CY0, CZ0, CX1, CY0 + T, CZ1)])
    bx("C_wall_y1", [B(CX0, CY1 - T, CZ0, CX1, CY1, CZ1)])
    bx("water_canal", [B(CX0, CY0 + T, CZ0 + T, CX1, CY1 - T, C_LEVEL)],
       role="fluid")

    return case


def main():
    make_geometry()
    case = build_case()
    with open(os.path.join(HERE, "case.json"), "w", encoding="utf-8") as f:
        json.dump(case, f, indent=2)
    print("wrote case.json (%d parts)" % len(case["parts"]))

    grid, parts = g2d.build(case, HERE, verbose=True)
    rows, report, pids = g2d.assemble(grid, parts, return_pids=True)
    g2d.write_sphbin(os.path.join(HERE, "input.sphbin"), rows,
                     hsml=0.005, dt=5e-6)
    np.savez(os.path.join(HERE, "input_parts.npz"),
             fluid_pids=pids["fluid"],
             part_names=np.array([p["name"] for p in case["parts"]]))
    print("total %d particles: fluid %d, elastic %d, rigid %d"
          % (sum(r.shape[0] for r in rows), report["fluid"]["n"],
             report["elastic"]["n"], report["rigid"]["n"]))


if __name__ == "__main__":
    main()
