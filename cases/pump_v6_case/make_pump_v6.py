#!/usr/bin/env python3
"""Centrifugal pump v6 -- closed impeller with a bowl-shaped meridian channel.

v5 had the volute right but the impeller was a flat sandwich: two flat discs
and six straight boxes.  A real closed impeller is a bowl.  This case keeps the
v5 volute, pipes and loop, and replaces only the impeller with a revolved
meridian profile and curved, twisted blades:

    front shroud   axial at the eye, quarter-torus bowl into the radial tip
    back shroud    dished disc, 8 mm thick, 9 mm clearance to the casing
    channel        41 mm wide at the eye, 21 mm at the tip (b2/D2 = 0.105)
    blades         6 logarithmic-spiral backswept blades, beta = 26 deg,
                   91 deg wrap, 9 mm thick, 9 deg circumferential lean,
                   spanning the full shroud-to-shroud passage
    hub            rounded cone 0.015 -> 0.042 m with a hex impeller nut

The front shroud is a solid of revolution between the inner (flow) surface and
an 8 mm offset, so its outer face is a bowl too; the eye lip is at y = 0.168,
just behind the 0.040 m front-cap hole.  Blades run from R_LE = 0.046 to the
tip R2 = 0.100 and are buried 3 mm into each shroud so the lattice fuses them.

The volute is the v5 Stepanoff spiral (D3/D2 = 1.05, 340 deg wrap, 70 deg
cutwater), the rest of the loop is unchanged.

usage: python cases/pump_v6_case/make_pump_v6.py [--json]
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)

from tools import geom2deck as g2d  # noqa: E402

GEOM = os.path.join(HERE, "geom")
T = 0.015                      # tank wall thickness

# ---------------- domain ----------------
DX0, DX1 = -0.60, 0.34
DY0, DY1 = 0.00, 0.30
DZ0, DZ1 = -0.58, 0.36

# ---------------- lower tank ----------------
LX0, LX1 = -0.56, -0.18
LY0, LY1 = 0.02, 0.28
LZ0, LZ1 = -0.46, 0.00
L_LEVEL = -0.24

# ---------------- upper tank ----------------
UX0, UX1 = -0.14, 0.24
UY0, UY1 = 0.02, 0.28
UZ0, UZ1 = 0.06, 0.32
U_LEVEL = 0.16

# ---------------- pump (horizontal shaft along +y) ----------------
PX, PY, PZ = 0.02, 0.20, -0.36

R3 = 0.105                     # volute base circle / impeller tip gap
R_CAP = 0.190                  # bearing-cap radius (covers the spiral wall)
HW = 0.035                     # half width of the casing along y
CAP_T = 0.020                  # bearing-cap thickness
R_EYE = 0.040                  # eye / front-cap hole
R2 = 0.100                     # impeller tip (D2 = 0.200 m)

# closed impeller: the meridian channel turns from axial at the eye into a
# radial discharge between a bowl-shaped front shroud and a dished back shroud.
Y_LIP = PY - 0.032             # front shroud outer face at the eye (0.168)
T_SH = 0.008                   # shroud thickness (1.6 lattice cells)
Y_F0 = Y_LIP + T_SH            # front shroud inner face at the eye (0.176)
Y_FR = PY + 0.003              # front shroud inner face at the tip (0.203)
Y_B0 = PY + 0.018              # back shroud inner face at the hub (0.218)
Y_BR = PY + 0.024              # back shroud inner face at the tip (0.224)
HUB_R0, HUB_R1 = 0.015, 0.042  # hub nose / back radius
NUT_R, NUT_Y0, NUT_Y1 = 0.022, PY - 0.044, PY - 0.028   # impeller nut

R_LE = 0.046                   # blade leading-edge radius
N_VANES = 6
BLADE_BETA = 26.0              # backswept angle from radial (deg)
BLADE_WRAP = math.degrees(math.log(R2 / R_LE)
                          / math.tan(math.radians(BLADE_BETA)))
BLADE_T = 0.009                # blade thickness (1.8 cells)
BLADE_LEAN = 9.0               # circumferential twist across the passage (deg)

R_OUT0 = R3 + 0.008            # wall radius at the cutwater (8 mm tongue gap)
GROWTH = 0.055                 # radial growth over the wrap -> 0.168 at outlet
THETA0 = 70.0                  # cutwater angle (deg)
SWEEP = 340.0                  # CW wrap to the 90 deg outlet
WALL_T = 0.018

# ---------------- pipes ----------------
R_BORE = 0.030                 # all main pipe bores are 60 mm
R_WALL = 0.045                 # 90 mm OD
R_WALL_OUT = 0.050             # discharge bend / riser are 100 mm OD
R_BORE_RET = 0.025
R_WALL_RET = 0.0425

# axial suction: tank -> straight x -> 90 deg bend in the x-y plane -> eye
SUC_Y = 0.075
SUC_X0 = -0.30
SUC_R = 0.070
SUC_CX = PX - SUC_R            # -0.050
SUC_CY = SUC_Y + SUC_R         # 0.145, the front cap outer face
SUC_X1 = SUC_CX

# The impeller in this solver drives the *effective* tangential flow opposite to
# its rotation (the mirrored wall term reverses the tangential coupling; measured
# on v4 and again here).  With SPH_ROTOR omega=+70 the channel water circulates
# CCW, so the volute must grow CCW too.  Mirror the volute/outlet (and the vane
# lean) about x=PX; the axial suction and the tanks are symmetric/unchanged.
MIRROR_PUMP = False

# tangential outlet: spiral end -> 90 deg bend up -> riser -> tank
OUT_BEND_R = 0.075
RISER_X_GEN = PX + OUT_BEND_R      # CW generation position
RISER_X = PX - OUT_BEND_R if MIRROR_PUMP else RISER_X_GEN
RISER_Z0 = PZ + R3 + 0.030     # -0.225, centre of the spiral outlet
RISER_Z1 = 0.110
ELB_R = 0.060
ELB_CX_GEN = RISER_X_GEN - ELB_R
ELB_CZ = 0.110
OUT_Z = 0.170
OUT_X1_GEN = ELB_CX_GEN - 0.135

# 45-deg return from the upper tank's left wall to above the lower tank
RET = ((-0.125, 0.12, 0.28), (-0.49, 0.12, -0.085))


# --------------------------------------------------------------------------
# STL helpers
# --------------------------------------------------------------------------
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


def mirror_x(tris, cx=PX):
    """Reflect an outward-oriented triangle set about x=cx (keeps outward)."""
    t = np.array(tris, copy=True)
    t[:, :, 0] = 2.0 * cx - t[:, :, 0]
    t[:, [1, 2], :] = t[:, [2, 1], :]   # swap two vertices: restore winding
    return t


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


def cyl_stl(p0, p1, r, n=64):
    p0, p1, ax, u, v, L = _frame(p0, p1)
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    r0, r1 = _ring(p0, r, u, v, th), _ring(p1, r, u, v, th)
    c0, c1 = p0, p1
    tris = []
    for k in range(n):
        j = (k + 1) % n
        mid = 0.5 * (r0[k] + r0[j]) - p0
        mid -= ax * float(mid @ ax)
        tris.extend(_tris_for_quad(r0[k], r0[j], r1[j], r1[k], mid))
        tris.extend(_tris_for_quad(c0, r0[j], r0[k], r0[k], -ax))
        tris.extend(_tris_for_quad(c1, r1[k], r1[j], r1[j], ax))
    return np.asarray(tris)


def tube_stl(p0, p1, r_out, r_in, n=64):
    p0, p1, ax, u, v, L = _frame(p0, p1)
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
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


def prism_stl(p0, p1, r, n=6):
    """Closed regular n-gon prism from p0 to p1 (flat cap fans, no slivers)."""
    p0, p1, ax, u, v, L = _frame(p0, p1)
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    a0, a1 = _ring(p0, r, u, v, th), _ring(p1, r, u, v, th)
    tris = []
    for k in range(n):
        j = (k + 1) % n
        mid = 0.5 * (a0[k] + a0[j]) - p0
        mid -= ax * float(mid @ ax)
        tris.extend(_tris_for_quad(a0[k], a0[j], a1[j], a1[k], mid))
        tris.append(_tri(p0, a0[j], a0[k], -ax))
        tris.append(_tri(p1, a1[k], a1[j], ax))
    return np.asarray(tris)


def _tri(a, b, c, out):
    t = np.array([a, b, c], dtype=np.float64)
    n = np.cross(t[1] - t[0], t[2] - t[0])
    if float(n @ out) < 0:
        t[[1, 2]] = t[[2, 1]]
    return t


def revolve_stl(profile, n=96, cx=PX, cz=PZ):
    """Solid of revolution about the +y axis through (cx, cz).

    ``profile`` is a closed polygon of (r, y) points, counter-clockwise in the
    (r, y) half-plane, so (dy, -dr) points out of the solid.  Points at r = 0
    collapse to the axis and become triangle fans.
    """
    P = np.asarray(profile, dtype=np.float64)
    m = len(P)
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    rings = [np.column_stack([cx + r * c, np.full(n, y), cz + r * s])
             for r, y in P]
    tris = []
    for i in range(m):
        r0, y0 = P[i]
        r1, y1 = P[(i + 1) % m]
        dr, dy = r1 - r0, y1 - y0
        nr, ny = dy, -dr
        L = math.hypot(nr, ny)
        if L < 1e-12:
            continue
        nr, ny = nr / L, ny / L
        a0, b0 = rings[i], rings[(i + 1) % m]
        for k in range(n):
            j = (k + 1) % n
            tm = th[k] + math.pi / n
            out = np.array([nr * math.cos(tm), ny, nr * math.sin(tm)])
            if r0 == 0.0 and r1 == 0.0:
                continue
            if r0 == 0.0:
                tris.append(_tri((cx, y0, cz), b0[k], b0[j], out))
            elif r1 == 0.0:
                tris.append(_tri(a0[k], a0[j], (cx, y1, cz), out))
            else:
                tris.extend(_tris_for_quad(a0[k], a0[j], b0[j], b0[k], out))
    return np.asarray(tris)


def bezier_ry(p0, p1, p2, p3, n=160):
    """Cubic Bezier in the (r, y) meridian half-plane."""
    t = np.linspace(0.0, 1.0, n)[:, None]
    p0, p1, p2, p3 = (np.asarray(p, dtype=np.float64)
                      for p in (p0, p1, p2, p3))
    b = ((1.0 - t) ** 3 * p0 + 3.0 * (1.0 - t) ** 2 * t * p1
         + 3.0 * (1.0 - t) * t ** 2 * p2 + t ** 3 * p3)
    return b


def _wall_interp(curve):
    return lambda r: np.interp(r, curve[:, 0], curve[:, 1])


def blade_stl(theta0, y_front, y_back, nseg=40, nspan=8, r_le=R_LE, r_te=R2,
              beta=BLADE_BETA, t_blade=BLADE_T, lean=BLADE_LEAN, sink=0.003):
    """Closed backswept blade between two meridian shroud curves.

    ``y_front(r)`` / ``y_back(r)`` are the passage walls.  The sheet runs from
    r_le to r_te on a logarithmic spiral (theta grows with r for +y rotation,
    i.e. backwards), spans the front-to-back passage, and leans by ``lean``
    degrees across that span.  It is buried ``sink`` into both shrouds so the
    lattice fuses blade and shroud.
    """
    u = np.linspace(0.0, 1.0, nseg + 1)
    r = r_le + (r_te - r_le) * u
    th = np.empty_like(r)
    th[0] = math.radians(theta0)
    tb = math.tan(math.radians(beta))
    for i in range(nseg):
        rm = 0.5 * (r[i] + r[i + 1])
        th[i + 1] = th[i] + (r[i + 1] - r[i]) / (rm * tb)
    t = np.full_like(r, t_blade)
    near = u < 0.10
    t[near] = t_blade * (0.55 + 0.45 * u[near] / 0.10)
    v = np.linspace(0.0, 1.0, nspan + 1)
    lean_r = math.radians(lean)
    P = np.empty((nseg + 1, nspan + 1, 3))
    for i in range(nseg + 1):
        yf = float(y_front(r[i])) - sink
        yb = float(y_back(r[i])) + sink
        for j in range(nspan + 1):
            y = yf + v[j] * (yb - yf)
            a = th[i] + lean_r * (v[j] - 0.5)
            P[i, j] = (PX + r[i] * math.cos(a), y, PZ + r[i] * math.sin(a))
    du = np.gradient(P, axis=0)
    dv = np.gradient(P, axis=1)
    N = np.cross(du, dv)
    N /= (np.linalg.norm(N, axis=2, keepdims=True) + 1e-30)
    half = 0.5 * t[:, None, None]
    top, bot = P + half * N, P - half * N
    tris = []
    for i in range(nseg):
        for j in range(nspan):
            out = (N[i, j] + N[i + 1, j] + N[i + 1, j + 1] + N[i, j + 1])
            tris.extend(_tris_for_quad(top[i, j], top[i + 1, j],
                                       top[i + 1, j + 1], top[i, j + 1], out))
            tris.extend(_tris_for_quad(bot[i, j], bot[i, j + 1],
                                       bot[i + 1, j + 1], bot[i + 1, j], -out))
    for i in range(nseg):
        tris.extend(_tris_for_quad(bot[i, 0], bot[i + 1, 0],
                                   top[i + 1, 0], top[i, 0],
                                   -(dv[i, 0] + dv[i + 1, 0])))
        tris.extend(_tris_for_quad(bot[i, -1], top[i, -1],
                                   top[i + 1, -1], bot[i + 1, -1],
                                   dv[i, -1] + dv[i + 1, -1]))
    for j in range(nspan):
        tris.extend(_tris_for_quad(bot[0, j], top[0, j],
                                   top[0, j + 1], bot[0, j + 1],
                                   -(du[0, j] + du[0, j + 1])))
        tris.extend(_tris_for_quad(bot[-1, j], bot[-1, j + 1],
                                   top[-1, j + 1], top[-1, j],
                                   du[-1, j] + du[-1, j + 1]))
    return np.asarray(tris)


def swept_tube_stl(cx, cz, R, phi0, phi1, r_out, r_in, yc, nseg=24, ncirc=40):
    """Tube swept along a circular arc in the x-z plane (a pipe bend).

    Arc centre (cx, cz), radius R, sweep phi0..phi1 (deg, +x toward +z).
    """
    ph = np.linspace(math.radians(phi0), math.radians(phi1), nseg)

    def centre(phi):
        return np.array([cx + R * math.cos(phi), yc, cz + R * math.sin(phi)])

    def ring(phi, r):
        ux, uz = math.cos(phi), math.sin(phi)
        psi = np.linspace(0.0, 2.0 * math.pi, ncirc, endpoint=False)
        return np.column_stack([cx + R * ux + r * np.cos(psi) * ux,
                                np.full(ncirc, yc) + r * np.sin(psi),
                                cz + R * uz + r * np.cos(psi) * uz])

    tris = []
    for k in range(nseg - 1):
        p0, p1 = ph[k], ph[k + 1]
        o0, o1 = ring(p0, r_out), ring(p1, r_out)
        c0, c1 = centre(p0), centre(p1)
        if r_in > 0:
            i0, i1 = ring(p0, r_in), ring(p1, r_in)
        for i in range(ncirc):
            j = (i + 1) % ncirc
            rad = 0.5 * (o0[i] + o0[j]) - 0.5 * (c0 + c1)
            rad /= (np.linalg.norm(rad) + 1e-30)
            tris.extend(_tris_for_quad(o0[i], o0[j], o1[j], o1[i], rad))
            if r_in > 0:
                tris.extend(_tris_for_quad(i0[i], i1[i], i1[j], i0[j], -rad))
    for phi, sgn in ((ph[0], -1.0), (ph[-1], 1.0)):
        t = np.array([-math.sin(phi), 0.0, math.cos(phi)]) * sgn
        o = ring(phi, r_out)
        if r_in > 0:
            inn = ring(phi, r_in)
            for i in range(ncirc):
                j = (i + 1) % ncirc
                tris.extend(_tris_for_quad(o[i], inn[i], inn[j], o[j], t))
        else:
            c = centre(phi)
            for i in range(ncirc):
                j = (i + 1) % ncirc
                tris.extend(_tris_for_quad(c, o[i], o[j], o[j], t))
    return np.asarray(tris)


def swept_tube_xy_stl(cx, cy, R, phi0, phi1, r_out, r_in, zc,
                      nseg=24, ncirc=40):
    """Tube swept along a circular arc in the x-y plane (horizontal bend)."""
    ph = np.linspace(math.radians(phi0), math.radians(phi1), nseg)

    def centre(phi):
        return np.array([cx + R * math.cos(phi), cy + R * math.sin(phi), zc])

    def ring(phi, r):
        ux, uy = math.cos(phi), math.sin(phi)
        psi = np.linspace(0.0, 2.0 * math.pi, ncirc, endpoint=False)
        return np.column_stack([cx + R * ux + r * np.cos(psi) * ux,
                                cy + R * uy + r * np.cos(psi) * uy,
                                np.full(ncirc, zc) + r * np.sin(psi)])

    tris = []
    for k in range(nseg - 1):
        p0, p1 = ph[k], ph[k + 1]
        o0, o1 = ring(p0, r_out), ring(p1, r_out)
        c0, c1 = centre(p0), centre(p1)
        if r_in > 0:
            i0, i1 = ring(p0, r_in), ring(p1, r_in)
        for i in range(ncirc):
            j = (i + 1) % ncirc
            rad = 0.5 * (o0[i] + o0[j]) - 0.5 * (c0 + c1)
            rad /= (np.linalg.norm(rad) + 1e-30)
            tris.extend(_tris_for_quad(o0[i], o0[j], o1[j], o1[i], rad))
            if r_in > 0:
                tris.extend(_tris_for_quad(i0[i], i1[i], i1[j], i0[j], -rad))
    for phi, sgn in ((ph[0], -1.0), (ph[-1], 1.0)):
        t = np.array([-math.sin(phi), math.cos(phi), 0.0]) * sgn
        o = ring(phi, r_out)
        if r_in > 0:
            inn = ring(phi, r_in)
            for i in range(ncirc):
                j = (i + 1) % ncirc
                tris.extend(_tris_for_quad(o[i], inn[i], inn[j], o[j], t))
        else:
            c = centre(phi)
            for i in range(ncirc):
                j = (i + 1) % ncirc
                tris.extend(_tris_for_quad(c, o[i], o[j], o[j], t))
    return np.asarray(tris)


def _spiral_pt(cx, cz, r, theta_deg, y):
    t = math.radians(theta_deg)
    return np.array([cx + r * math.cos(t), y, cz + r * math.sin(t)])


def _rad(theta_deg):
    t = math.radians(theta_deg)
    return np.array([math.cos(t), 0.0, math.sin(t)])


def _tan_dec(theta_deg):
    """Tangent for a clockwise (decreasing theta) sweep."""
    t = math.radians(theta_deg)
    return np.array([math.sin(t), 0.0, -math.cos(t)])


def spiral_wall_stl(cx, cz, r_in0, growth, theta0, sweep, y0, y1, t,
                    nseg=180):
    """Solid ribbon: the spiral volute wall between r_out(t) and r_out+t."""
    tris = []
    for i in range(nseg):
        s0, s1 = i / nseg, (i + 1) / nseg
        th0, th1 = theta0 - sweep * s0, theta0 - sweep * s1
        ri0, ri1 = r_in0 + growth * s0, r_in0 + growth * s1
        ro0, ro1 = ri0 + t, ri1 + t
        a0 = _spiral_pt(cx, cz, ri0, th0, y0)
        b0 = _spiral_pt(cx, cz, ro0, th0, y0)
        c0 = _spiral_pt(cx, cz, ro0, th0, y1)
        d0 = _spiral_pt(cx, cz, ri0, th0, y1)
        a1 = _spiral_pt(cx, cz, ri1, th1, y0)
        b1 = _spiral_pt(cx, cz, ro1, th1, y0)
        c1 = _spiral_pt(cx, cz, ro1, th1, y1)
        d1 = _spiral_pt(cx, cz, ri1, th1, y1)
        mth = 0.5 * (th0 + th1)
        tris.extend(_tris_for_quad(a0, a1, d1, d0, -_rad(mth)))
        tris.extend(_tris_for_quad(b0, c0, c1, b1, _rad(mth)))
        tris.extend(_tris_for_quad(a0, b0, b1, a1, np.array([0.0, -1.0, 0.0])))
        tris.extend(_tris_for_quad(d0, d1, c1, c0, np.array([0.0, 1.0, 0.0])))
    a0 = _spiral_pt(cx, cz, r_in0, theta0, y0)
    b0 = _spiral_pt(cx, cz, r_in0 + t, theta0, y0)
    c0 = _spiral_pt(cx, cz, r_in0 + t, theta0, y1)
    d0 = _spiral_pt(cx, cz, r_in0, theta0, y1)
    tris.extend(_tris_for_quad(a0, b0, c0, d0, -_tan_dec(theta0)))
    th1 = theta0 - sweep
    a1 = _spiral_pt(cx, cz, r_in0 + growth, th1, y0)
    b1 = _spiral_pt(cx, cz, r_in0 + growth + t, th1, y0)
    c1 = _spiral_pt(cx, cz, r_in0 + growth + t, th1, y1)
    d1 = _spiral_pt(cx, cz, r_in0 + growth, th1, y1)
    tris.extend(_tris_for_quad(a1, b1, c1, d1, _tan_dec(th1)))
    return np.asarray(tris)


def spiral_channel_stl(cx, cz, r_inner, r_out0, growth, theta0, sweep,
                       y0, y1, nseg=180):
    """Solid fluid volume of the spiral channel between r_inner and r_out(s)."""
    tris = []
    for i in range(nseg):
        s0, s1 = i / nseg, (i + 1) / nseg
        th0, th1 = theta0 - sweep * s0, theta0 - sweep * s1
        ro0, ro1 = r_out0 + growth * s0, r_out0 + growth * s1
        a0 = _spiral_pt(cx, cz, r_inner, th0, y0)
        b0 = _spiral_pt(cx, cz, ro0, th0, y0)
        c0 = _spiral_pt(cx, cz, ro0, th0, y1)
        d0 = _spiral_pt(cx, cz, r_inner, th0, y1)
        a1 = _spiral_pt(cx, cz, r_inner, th1, y0)
        b1 = _spiral_pt(cx, cz, ro1, th1, y0)
        c1 = _spiral_pt(cx, cz, ro1, th1, y1)
        d1 = _spiral_pt(cx, cz, r_inner, th1, y1)
        mth = 0.5 * (th0 + th1)
        tris.extend(_tris_for_quad(a0, a1, d1, d0, -_rad(mth)))
        tris.extend(_tris_for_quad(b0, c0, c1, b1, _rad(mth)))
        tris.extend(_tris_for_quad(a0, b0, b1, a1, np.array([0.0, -1.0, 0.0])))
        tris.extend(_tris_for_quad(d0, d1, c1, c0, np.array([0.0, 1.0, 0.0])))
    a0 = _spiral_pt(cx, cz, r_inner, theta0, y0)
    b0 = _spiral_pt(cx, cz, r_out0, theta0, y0)
    c0 = _spiral_pt(cx, cz, r_out0, theta0, y1)
    d0 = _spiral_pt(cx, cz, r_inner, theta0, y1)
    tris.extend(_tris_for_quad(a0, b0, c0, d0, -_tan_dec(theta0)))
    th1 = theta0 - sweep
    a1 = _spiral_pt(cx, cz, r_inner, th1, y0)
    b1 = _spiral_pt(cx, cz, r_out0 + growth, th1, y0)
    c1 = _spiral_pt(cx, cz, r_out0 + growth, th1, y1)
    d1 = _spiral_pt(cx, cz, r_inner, th1, y1)
    tris.extend(_tris_for_quad(a1, b1, c1, d1, _tan_dec(th1)))
    return np.asarray(tris)


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def make_geometry():
    os.makedirs(GEOM, exist_ok=True)
    w = lambda n, tris: write_stl(os.path.join(GEOM, n), tris)

    def wm(n, tris):
        w(n, mirror_x(tris) if MIRROR_PUMP else tris)

    # pump casing (mirrored if the effective flow is CCW)
    wm("volute_wall.stl", spiral_wall_stl(PX, PZ, R_OUT0, GROWTH, THETA0,
                                          SWEEP, PY - HW, PY + HW, WALL_T))
    wm("fluid_volute.stl", spiral_channel_stl(PX, PZ, R3, R_OUT0, GROWTH,
                                              THETA0, SWEEP, PY - HW, PY + HW))
    w("casing_cap_front.stl", tube_stl((PX, PY - HW - CAP_T, PZ),
                                       (PX, PY - HW, PZ), R_CAP, R_EYE))
    w("casing_cap_back.stl", cyl_stl((PX, PY + HW, PZ),
                                     (PX, PY + HW + CAP_T, PZ), R_CAP))
    # ---------------- closed impeller ----------------
    # Inner (flow-side) front shroud: axial at the eye, quarter-torus bowl into
    # the radial tip.  y grows with r, r is monotone (all control points do).
    f_in = bezier_ry((R_EYE, Y_F0), (0.060, Y_F0 + 0.014),
                     (0.075, Y_FR), (R2, Y_FR))
    f_out = f_in - np.array([0.0, T_SH])
    w("impeller_front.stl", revolve_stl(np.vstack([f_out, f_in[::-1]])))
    # Dished back shroud, 8 mm thick, hub radius to the tip.
    b_in = bezier_ry((HUB_R1, Y_B0), (0.062, Y_B0 + 0.002),
                     (0.090, Y_BR), (R2, Y_BR))
    b_out = b_in + np.array([0.0, T_SH])
    w("impeller_back.stl", revolve_stl(np.vstack([b_in, b_out[::-1]])))
    # Rounded hub cone, closed at the front face (under the nut) and the back.
    hub_side = bezier_ry((HUB_R0, PY - 0.030), (0.020, PY - 0.014),
                         (0.032, PY + 0.002), (HUB_R1, Y_B0))
    hub = np.vstack([[0.0, PY - 0.030], hub_side, [0.0, Y_B0]])
    w("hub.stl", revolve_stl(hub))
    # hex impeller nut (背帽), buried 2 mm into the hub nose
    w("impeller_nut.stl",
      prism_stl((PX, NUT_Y0, PZ), (PX, NUT_Y1, PZ), NUT_R, n=6))
    f_front, f_back = _wall_interp(f_in), _wall_interp(b_in)
    for k in range(N_VANES):
        w("vane_%02d.stl" % k,
          blade_stl(360.0 * k / N_VANES, f_front, f_back))

    # suction: straight + horizontal 90 deg bend + tank-wall flange (not mirrored)
    w("pipe_suction.stl", tube_stl((SUC_X0, SUC_Y, PZ), (SUC_X1, SUC_Y, PZ),
                                   R_WALL, R_BORE))
    w("pipe_suction_bend.stl", swept_tube_xy_stl(SUC_CX, SUC_CY, SUC_R,
                                                 -90.0, 0.0, R_WALL, R_BORE,
                                                 PZ))
    w("pipe_suction_flange.stl", tube_stl((LX1 - 0.02, SUC_Y, PZ),
                                          (LX1 + 0.02, SUC_Y, PZ),
                                          0.075, R_WALL))
    # discharge: tangential bend + riser + top elbow + horizontal outlet
    wm("pipe_discharge_bend.stl", swept_tube_stl(PX, RISER_Z0 + OUT_BEND_R,
                                                 OUT_BEND_R, -90.0, 0.0,
                                                 R_WALL_OUT, R_BORE, PY))
    wm("pipe_riser.stl", tube_stl((RISER_X_GEN, PY, RISER_Z0 + OUT_BEND_R),
                                  (RISER_X_GEN, PY, RISER_Z1),
                                  R_WALL_OUT, R_BORE))
    wm("pipe_elbow.stl", swept_tube_stl(ELB_CX_GEN, ELB_CZ, ELB_R, 0.0, 90.0,
                                        R_WALL, R_BORE, PY))
    wm("pipe_out.stl", tube_stl((ELB_CX_GEN, PY, OUT_Z),
                                (OUT_X1_GEN, PY, OUT_Z), R_WALL, R_BORE))
    wm("pipe_riser_flange.stl", tube_stl((RISER_X_GEN, PY, UZ0 - 0.015),
                                         (RISER_X_GEN, PY, UZ0 + T + 0.015),
                                         0.075, R_WALL_OUT))
    w("pipe_return.stl", tube_stl(RET[0], RET[1], R_WALL_RET, R_BORE_RET))

    # fluid volumes
    w("fluid_casing.stl", cyl_stl((PX, PY - HW + 0.002, PZ),
                                  (PX, PY + HW - 0.002, PZ), R3 + 0.003))
    w("fluid_suction.stl", cyl_stl((SUC_X0, SUC_Y, PZ), (SUC_X1, SUC_Y, PZ),
                                   R_BORE))
    w("fluid_suction_bend.stl", swept_tube_xy_stl(SUC_CX, SUC_CY, SUC_R,
                                                  -90.0, 0.0, R_BORE, 0.0, PZ))
    w("fluid_eye.stl", cyl_stl((PX, PY - HW - CAP_T - 0.005, PZ),
                               (PX, PY - 0.030, PZ), R_EYE))
    wm("fluid_discharge_bend.stl", swept_tube_stl(PX, RISER_Z0 + OUT_BEND_R,
                                                  OUT_BEND_R, -90.0, 0.0,
                                                  R_BORE, 0.0, PY))
    wm("fluid_riser.stl", cyl_stl((RISER_X_GEN, PY,
                                   RISER_Z0 + OUT_BEND_R - 0.010),
                                  (RISER_X_GEN, PY, RISER_Z1), R_BORE))
    wm("fluid_elbow.stl", swept_tube_stl(ELB_CX_GEN, ELB_CZ, ELB_R, 0.0, 90.0,
                                         R_BORE, 0.0, PY))
    wm("fluid_out.stl", cyl_stl((ELB_CX_GEN, PY, OUT_Z),
                                (OUT_X1_GEN, PY, OUT_Z), R_BORE))
    w("fluid_return.stl", cyl_stl(RET[0], RET[1], R_BORE_RET))


def build_case():
    case = {"spacing": 0.005,
            "domain": {"min": [DX0, DY0, DZ0], "max": [DX1, DY1, DZ1]},
            "parts": []}

    def part(name, geom, role="rigid", itype=None, **kw):
        p = {"name": name, "role": role, "geom": geom}
        if itype is not None:
            p["itype"] = itype
        p.update(kw)
        case["parts"].append(p)

    def bx(name, boxes, role="rigid", **kw):
        part(name, {"type": "boxes", "boxes": boxes}, role, **kw)

    def stl(name, file, role="rigid", itype=None, seal=0):
        g = {"type": "stl", "file": os.path.join("geom", file)}
        if seal:
            g["seal"] = int(seal)
        part(name, g, role, itype)

    def B(x0, y0, z0, x1, y1, z1):
        return [x0, y0, z0, x1, y1, z1]

    # ---------------- water ----------------
    bx("water_lower", [B(LX0 + T, LY0 + T, LZ0 + T, LX1 - T, LY1 - T, L_LEVEL)],
       role="fluid")
    bx("water_upper", [B(UX0 + T, UY0 + T, UZ0 + T, UX1 - T, UY1 - T, U_LEVEL)],
       role="fluid")
    stl("water_casing", "fluid_casing.stl", role="fluid", seal=1)
    stl("water_volute", "fluid_volute.stl", role="fluid", seal=1)
    stl("water_suction", "fluid_suction.stl", role="fluid")
    stl("water_suction_bend", "fluid_suction_bend.stl", role="fluid")
    stl("water_eye", "fluid_eye.stl", role="fluid")
    stl("water_discharge_bend", "fluid_discharge_bend.stl", role="fluid")
    stl("water_riser", "fluid_riser.stl", role="fluid")
    stl("water_elbow", "fluid_elbow.stl", role="fluid")
    stl("water_out", "fluid_out.stl", role="fluid")

    # ---------------- tanks (5 walls each, open top) ----------------
    # lower
    bx("L_floor", [B(LX0, LY0, LZ0, LX1, LY1, LZ0 + T)])
    bx("L_wall_x0", [B(LX0, LY0, LZ0 + T, LX0 + T, LY1, LZ1)])
    # suction pipe pierces the right wall
    sx0, sx1 = LX1 - T, LX1
    sy0, sy1 = SUC_Y - R_WALL, SUC_Y + R_WALL
    sz0, sz1 = PZ - R_WALL, PZ + R_WALL
    bx("L_wall_x1a", [B(sx0, LY0, LZ0 + T, sx1, sy0, LZ1)])
    bx("L_wall_x1b", [B(sx0, sy1, LZ0 + T, sx1, LY1, LZ1)])
    bx("L_wall_x1c", [B(sx0, sy0, LZ0 + T, sx1, sy1, sz0)])
    bx("L_wall_x1d", [B(sx0, sy0, sz1, sx1, sy1, LZ1)])
    bx("L_wall_y0", [B(LX0 + T, LY0, LZ0 + T, LX1 - T, LY0 + T, LZ1)])
    bx("L_wall_y1", [B(LX0 + T, LY1 - T, LZ0 + T, LX1 - T, LY1, LZ1)])
    # upper floor with the riser hole at (RISER_X, PY)
    by0, by1 = PY - R_WALL_OUT, PY + R_WALL_OUT
    bxx0, bxx1 = RISER_X - R_WALL_OUT, RISER_X + R_WALL_OUT
    bx("U_floor_a", [B(UX0, UY0, UZ0, bxx0, UY1, UZ0 + T)])
    bx("U_floor_b", [B(bxx1, UY0, UZ0, UX1, UY1, UZ0 + T)])
    bx("U_floor_c", [B(bxx0, UY0, UZ0, bxx1, by0, UZ0 + T)])
    bx("U_floor_d", [B(bxx0, by1, UZ0, bxx1, UY1, UZ0 + T)])
    # return pipe pierces the upper tank's left wall
    rz = RET[0][2] - (RET[0][0] - (UX0 + T))
    rz0, rz1 = rz - 0.050, rz + 0.050
    ry0, ry1 = RET[0][1] - 0.034, RET[0][1] + 0.034
    bx("U_wall_x0a", [B(UX0, UY0, UZ0 + T, UX0 + T, ry0, UZ1)])
    bx("U_wall_x0b", [B(UX0, ry1, UZ0 + T, UX0 + T, UY1, UZ1)])
    bx("U_wall_x0c", [B(UX0, ry0, UZ0 + T, UX0 + T, ry1, rz0)])
    bx("U_wall_x0d", [B(UX0, ry0, rz1, UX0 + T, ry1, UZ1)])
    # upper
    bx("U_wall_x1", [B(UX1 - T, UY0, UZ0 + T, UX1, UY1, UZ1)])
    bx("U_wall_y0", [B(UX0 + T, UY0, UZ0 + T, UX1 - T, UY0 + T, UZ1)])
    bx("U_wall_y1", [B(UX0 + T, UY1 - T, UZ0 + T, UX1 - T, UY1, UZ1)])
    # user request: cover the upper tank so the 150 rad/s jet cannot spray water
    # out; the tank is still vented by the 45-degree return hole in the left wall.
    bx("U_ceiling", [B(UX0, UY0, UZ1, UX1, UY1, UZ1 + T)])

    # ---------------- pipes ----------------
    stl("pipe_suction", "pipe_suction.stl", seal=1)
    stl("pipe_suction_bend", "pipe_suction_bend.stl", seal=1)
    stl("pipe_suction_flange", "pipe_suction_flange.stl")
    stl("pipe_discharge_bend", "pipe_discharge_bend.stl", seal=1)
    stl("pipe_riser", "pipe_riser.stl", seal=1)
    stl("pipe_elbow", "pipe_elbow.stl", seal=1)
    stl("pipe_out", "pipe_out.stl", seal=1)
    stl("pipe_return", "pipe_return.stl", seal=0)

    # riser flange: seals the square hole in the upper tank floor
    stl("pipe_riser_flange", "pipe_riser_flange.stl", seal=0)

    # ---------------- pump ----------------
    stl("volute_wall", "volute_wall.stl", seal=0)
    stl("casing_cap_front", "casing_cap_front.stl", seal=0)
    stl("casing_cap_back", "casing_cap_back.stl", seal=0)
    stl("impeller_hub", "hub.stl", role="rigid", itype=-3)
    stl("impeller_front", "impeller_front.stl", role="rigid", itype=-3)
    stl("impeller_back", "impeller_back.stl", role="rigid", itype=-3)
    stl("impeller_nut", "impeller_nut.stl", role="rigid", itype=-3)
    for k in range(N_VANES):
        stl("vane_%02d" % k, "vane_%02d.stl" % k, role="rigid", itype=-3)

    return case


def main():
    json_only = "--json" in sys.argv
    make_geometry()
    case = build_case()
    with open(os.path.join(HERE, "case.json"), "w", encoding="utf-8") as f:
        json.dump(case, f, indent=2)
    print("wrote case.json (%d parts)" % len(case["parts"]))
    if json_only:
        return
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
