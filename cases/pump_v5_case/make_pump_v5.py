#!/usr/bin/env python3
"""Centrifugal pump v5 -- real spiral volute + axial eye inlet.

The v4 casing was a constant-width ring with two peripheral openings.  That is
a annular cavity, not a volute: it cannot collect the impeller discharge and
convert the tangential velocity into pressure.  This case replaces it with the
classical Stepanoff volute:

    base circle        D3 = 1.05 * D2          -> R3 = 0.105 m (tip gap 5 mm)
    throat area        A8 = Q / v8             -> 4.4e-3 m^2
    area growth        A(theta) = A8 * s       -> radial width = A8 / b
    outlet             R_out = R3 + 0.055      -> 0.168 m

The impeller is 0.200 m diameter (same as v4), 6 backward-leaned straight
vanes (20 deg), a truncated-cone hub and a 0.040 m eye.  Water enters axially
through the front bearing cap (eye), is thrown radially by the vanes, and is
collected by the 350 deg spiral channel.  The channel ends at the 90 deg
(top) outlet, which turns tangentially into a 90 deg bend and the existing
vertical riser.

The rest of the loop (two open tanks, round pipes, 45 deg return) is the v4
layout, shifted in y so that the axial inlet elbow fits in front of the pump.

usage: python cases/pump_v5_case/make_pump_v5.py [--json]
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
R_HUB_F, R_HUB_B = 0.018, 0.050  # truncated-cone hub, front/back radius

R_VANE0, R_VANE1 = 0.045, 0.100
N_VANES = 6
VANE_LEAN = -20.0              # ang = 60k - VANE_LEAN -> +20 deg (backward, CW)
VANE_T = 0.012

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


def cone_stl(p0, p1, r0, r1, n=64):
    """Truncated cone from p0 (radius r0) to p1 (radius r1), closed ends."""
    p0, p1, ax, u, v, L = _frame(p0, p1)
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    a0, a1 = _ring(p0, r0, u, v, th), _ring(p1, r1, u, v, th)
    tris = []
    for k in range(n):
        j = (k + 1) % n
        mid = 0.25 * (a0[k] + a0[j] + a1[k] + a1[j]) - 0.5 * (p0 + p1)
        mid -= ax * float(mid @ ax)
        mid /= (np.linalg.norm(mid) + 1e-30)
        tris.extend(_tris_for_quad(a0[k], a0[j], a1[j], a1[k], mid))
        tris.extend(_tris_for_quad(p0, a0[j], a0[k], a0[k], -ax))
        tris.extend(_tris_for_quad(p1, a1[k], a1[j], a1[j], ax))
    return np.asarray(tris)


def box_rot_stl(x0, x1, z0, z1, y0, y1, rot_deg, cx, cz):
    """box spanning [x0,x1]x[z0,z1] rotated about (cx,cz) in the x-z plane."""
    pts = []
    for y in (y0, y1):
        for z in (z0, z1):
            for x in (x0, x1):
                pts.append((x, y, z))
    p = np.asarray(pts, dtype=np.float64)
    p[:, 0] -= cx
    p[:, 2] -= cz
    c = math.radians(rot_deg)
    R = np.array([[math.cos(c), -math.sin(c)], [math.sin(c), math.cos(c)]])
    p[:, [0, 2]] = p[:, [0, 2]] @ R.T
    p[:, 0] += cx
    p[:, 2] += cz

    def rot_n(n):
        n = np.asarray(n, dtype=np.float64)
        return np.array([n[0] * math.cos(c) - n[2] * math.sin(c), n[1],
                         n[0] * math.sin(c) + n[2] * math.cos(c)])

    faces = [
        ((0, 2, 6, 4), (0, -1, 0)), ((1, 5, 7, 3), (0, +1, 0)),
        ((0, 4, 5, 1), (0, 0, -1)), ((2, 3, 7, 6), (0, 0, +1)),
        ((0, 1, 3, 2), (-1, 0, 0)), ((4, 6, 7, 5), (+1, 0, 0)),
    ]
    tris = []
    for idx, n in faces:
        a, b, c2, d = (p[i] for i in idx)
        tris.extend(_tris_for_quad(a, b, c2, d, rot_n(n)))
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
    w("hub.stl", cone_stl((PX, PY - 0.030, PZ), (PX, PY + 0.030, PZ),
                          R_HUB_F, R_HUB_B))
    # closed impeller: front shroud (annular, eye open) and back shroud.  Without
    # them the 5 mm front/back clearances short-circuit the volute back to the
    # eye; the pump then pushes water out of the suction instead of drawing it in.
    w("impeller_front.stl", tube_stl((PX, PY - 0.030, PZ),
                                    (PX, PY - 0.020, PZ), R_VANE1, R_EYE))
    w("impeller_back.stl", cyl_stl((PX, PY + 0.020, PZ),
                                   (PX, PY + 0.030, PZ), R_VANE1))
    for k in range(N_VANES):
        ang = (360.0 / N_VANES) * k - VANE_LEAN
        wm("vane_%02d.stl" % k,
           box_rot_stl(PX + R_VANE0, PX + R_VANE1,
                       PZ - 0.5 * VANE_T, PZ + 0.5 * VANE_T,
                       PY - 0.030, PY + 0.028, ang, PX, PZ))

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
    rows, report = g2d.assemble(grid, parts)
    g2d.write_sphbin(os.path.join(HERE, "input.sphbin"), rows,
                     hsml=0.005, dt=5e-6)
    print("total %d particles: fluid %d, elastic %d, rigid %d"
          % (sum(r.shape[0] for r in rows), report["fluid"]["n"],
             report["elastic"]["n"], report["rigid"]["n"]))


if __name__ == "__main__":
    main()
