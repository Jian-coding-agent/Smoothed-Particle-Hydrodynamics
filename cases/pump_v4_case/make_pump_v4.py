#!/usr/bin/env python3
"""Centrifugal pump v4 -- fully 3D: box tanks, round pipes, in-line pump.

User's layout (2026-12-04):
  * tanks are much wider than the pipes (that is where the 3D pays off),
  * the pipes are round tubes,
  * the upper tank drains back through a 45-degree round pipe whose outlet sits
    right above the lower tank, so the water falls back into it.

    lower tank --[straight round suction]--> PUMP --[straight round riser]-->
    upper tank --[45-deg round return]--> (falls into) lower tank

The pump is an end-suction centrifugal unit with a horizontal shaft along +y:
a drum-shaped volute (R 0.13-0.15, width 0.07) with a radial inlet at 180 deg
and a radial outlet at 90 deg; a hub + 8 backward-leaned blades inside, driven
by SPH_ROTOR about the y axis.

usage: python cases/pump_v4_case/make_pump_v4.py [--json]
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
T = 0.015                      # wall thickness

# ---------------- domain ----------------
DX0, DX1 = -0.60, 0.34
DY0, DY1 = 0.00, 0.32
DZ0, DZ1 = -0.50, 0.36

# ---------------- lower tank ----------------
LX0, LX1 = -0.56, -0.18
LY0, LY1 = 0.02, 0.28
LZ0, LZ1 = -0.46, 0.00
L_LEVEL = -0.24

# ---------------- upper tank ----------------
UX0, UX1 = -0.14, 0.24
UY0, UY1 = 0.02, 0.22
UZ0, UZ1 = 0.06, 0.32
U_LEVEL = 0.16

# ---------------- pump (shaft along +y) ----------------
PX, PY, PZ = 0.02, 0.15, -0.36
R_HUB = 0.05
R_VANE0, R_VANE1 = 0.045, 0.100
N_VANES = 8
VANE_LEAN = 20.0
RING0, RING1 = 0.130, 0.150
HW = 0.035                      # half width along y
IN_ANG, IN_SPAN = 180.0, 14.0
OUT_ANG, OUT_SPAN = 90.0, 14.0

# ---------------- pipes ----------------
R_BORE = 0.030
R_WALL = 0.045
SUC = ((-0.30, PY, PZ), (-0.11, PY, PZ))          # inside tank -> into casing
DIS = ((PX, PY, -0.23), (PX, PY, 0.12))           # casing top -> elbow
ELB = (PX - 0.05, 0.12)                            # bend centre (R = 0.05)
OUT = ((ELB[0], PY, ELB[1] + 0.05), (-0.10, PY, ELB[1] + 0.05))   # horizontal outlet
# 45-deg return: thinner bore, attached to the upper tank's SIDE WALL with its
# mouth above the initial water level (0.16), so the tank fills first and then
# spills over into the pipe; the outlet hangs above the lower tank's opening.
R_BORE_RET = 0.025
R_WALL_RET = 0.0425
RET = ((-0.125, 0.12, 0.28), (-0.49, 0.12, -0.085))   # dx = dz = -0.365, 45 deg


def _tris_for_quad(a, b, c, d, out):
    t1, t2 = np.array([a, b, c]), np.array([a, c, d])
    for t in (t1, t2):
        n = np.cross(t[1] - t[0], t[2] - t[0])
        if float(n @ out) < 0:
            t[[1, 2]] = t[[2, 1]]
    return t1, t2


def write_stl(path, tris):
    g2d.write_ascii_stl(path, np.asarray(tris, dtype=np.float64), os.path.basename(path))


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


def box_stl(x0, x1, y0, y1, z0, z1):
    p = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)],
                 dtype=np.float64)
    faces = [
        ((0, 2, 6, 4), (0, 0, -1)), ((1, 5, 7, 3), (0, 0, +1)),
        ((0, 4, 5, 1), (0, -1, 0)), ((2, 3, 7, 6), (0, +1, 0)),
        ((0, 1, 3, 2), (-1, 0, 0)), ((4, 6, 7, 5), (+1, 0, 0)),
    ]
    tris = []
    for idx, n in faces:
        a, b, c, d = (p[i] for i in idx)
        tris.extend(_tris_for_quad(a, b, c, d, np.asarray(n, dtype=np.float64)))
    return np.asarray(tris)


def box_rot_stl(x0, x1, z0, z1, y0, y1, rot_deg, cx, cz):
    """box spanning [x0,x1]x[z0,z1] rotated about (cx,cz) in the x-z plane"""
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
    faces = [
        ((0, 2, 6, 4), (0, -1, 0)), ((1, 5, 7, 3), (0, +1, 0)),
        ((0, 4, 5, 1), (0, 0, -1)), ((2, 3, 7, 6), (0, 0, +1)),
        ((0, 1, 3, 2), (-1, 0, 0)), ((4, 6, 7, 5), (+1, 0, 0)),
    ]
    tris = []
    for idx, n in faces:
        a, b, c2, d = (p[i] for i in idx)
        tris.extend(_tris_for_quad(a, b, c2, d, np.asarray(n, dtype=np.float64)))
    return np.asarray(tris)


def ann_sector_stl(cx, cz, r0, r1, a0, a1, y0, y1, n=20):
    th = np.linspace(math.radians(a0), math.radians(a1), n)

    def ring(r, y):
        return np.column_stack([cx + r * np.cos(th), np.full(n, y),
                                cz + r * np.sin(th)])

    po0, po1 = ring(r1, y0), ring(r1, y1)
    pi0, pi1 = ring(r0, y0), ring(r0, y1)
    tris = []
    for i in range(n - 1):
        j = i + 1
        out = po1[i] - np.array([cx, y1, cz])
        out[1] = 0.0
        out /= np.linalg.norm(out)
        tris.extend(_tris_for_quad(po1[i], po0[i], po1[j], po0[j], out))
        tris.extend(_tris_for_quad(pi1[i], pi1[j], pi0[j], pi0[i], -out))
        tris.extend(_tris_for_quad(po1[i], po1[j], pi1[j], pi1[i],
                                   np.array([0.0, 1.0, 0.0])))
        tris.extend(_tris_for_quad(po0[i], pi0[j], po0[j], pi0[i],
                                   np.array([0.0, -1.0, 0.0])))
    for k, idx in ((0, 0), (1, -1)):
        t = th[idx]
        az = np.array([-math.sin(t), 0.0, math.cos(t)]) * (-1 if k == 0 else 1)
        tris.extend(_tris_for_quad(po0[idx], po1[idx], pi1[idx], pi0[idx], az))
    return np.asarray(tris)



def swept_tube_stl(cx, cz, R, phi0, phi1, r_out, r_in, yc, nseg=20, ncirc=40):
    """Tube swept along a circular arc in the x-z plane (a pipe bend).

    Arc centre (cx, cz), radius R, sweep phi0..phi1 (deg, +x toward +z).
    Cross-section: a circle of radius r_out in the (radial, y) plane centred at
    y = yc; r_in > 0 hollows it out, r_in <= 0 gives a solid bent cylinder.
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


def make_geometry():
    os.makedirs(GEOM, exist_ok=True)
    w = lambda n, tris: write_stl(os.path.join(GEOM, n), tris)

    # pump: casing drum, impeller, end caps
    parts = [
        ann_sector_stl(PX, PZ, RING0, RING1, OUT_ANG + OUT_SPAN, IN_ANG - IN_SPAN,
                       PY - HW, PY + HW, n=24),
        ann_sector_stl(PX, PZ, RING0, RING1, IN_ANG + IN_SPAN,
                       OUT_ANG - OUT_SPAN + 360.0, PY - HW, PY + HW, n=40),
    ]
    w("volute_ring.stl", np.concatenate(parts))
    # flat end caps of the drum
    w("casing_cap_a.stl", cyl_stl((PX, PY - HW - 0.02, PZ), (PX, PY - HW, PZ), RING1, n=64))
    w("casing_cap_b.stl", cyl_stl((PX, PY + HW, PZ), (PX, PY + HW + 0.02, PZ), RING1, n=64))
    w("hub.stl", cyl_stl((PX, PY - 0.030, PZ), (PX, PY + 0.030, PZ), R_HUB, n=48))
    for k in range(N_VANES):
        ang = (360.0 / N_VANES) * k - VANE_LEAN
        tris = box_rot_stl(PX + R_VANE0, PX + R_VANE1, PZ - 0.0075, PZ + 0.0075,
                           PY - 0.030, PY + 0.030, ang, PX, PZ)
        w("vane_%02d.stl" % k, tris)

    # pipes
    w("pipe_suction.stl", tube_stl(SUC[0], SUC[1], R_WALL, R_BORE))
    w("pipe_discharge.stl", tube_stl(DIS[0], DIS[1], R_WALL, R_BORE))
    w("pipe_elbow.stl", swept_tube_stl(ELB[0], ELB[1], 0.05, 0.0, 90.0,
                                      R_WALL, R_BORE, PY))
    w("pipe_out.stl", tube_stl(OUT[0], OUT[1], R_WALL, R_BORE))
    w("pipe_return.stl", tube_stl(RET[0], RET[1], R_WALL_RET, R_BORE_RET))

    # fluid volumes (casing + pipe bores)
    w("fluid_casing.stl", cyl_stl((PX, PY - HW + 0.005, PZ),
                                  (PX, PY + HW - 0.005, PZ), 0.125, n=64))
    w("fluid_suction.stl", cyl_stl(SUC[0], SUC[1], R_BORE))
    w("fluid_discharge.stl", cyl_stl(DIS[0], DIS[1], R_BORE))
    w("fluid_elbow.stl", swept_tube_stl(ELB[0], ELB[1], 0.05, 0.0, 90.0,
                                       R_BORE, 0.0, PY))
    w("fluid_out.stl", cyl_stl(OUT[0], OUT[1], R_BORE))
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
    stl("water_casing", "fluid_casing.stl", role="fluid")
    stl("water_suction", "fluid_suction.stl", role="fluid")
    stl("water_discharge", "fluid_discharge.stl", role="fluid")
    stl("water_elbow", "fluid_elbow.stl", role="fluid")
    stl("water_out", "fluid_out.stl", role="fluid")

    # ---------------- tanks (5 walls each, open top) ----------------
    # lower
    bx("L_floor", [B(LX0, LY0, LZ0, LX1, LY1, LZ0 + T)])
    bx("L_wall_x0", [B(LX0, LY0, LZ0 + T, LX0 + T, LY1, LZ1)])
    # the pipes pierce these walls; a fluid part can never carve a solid one,
    # so the opening has to be a real hole in the wall geometry
    # suction: L_wall_x1 around (y=0.15, z=-0.36), pipe OD 0.09
    sx0, sx1 = LX1 - T, LX1
    sy0, sy1 = PY - R_WALL, PY + R_WALL
    sz0, sz1 = PZ - R_WALL, PZ + R_WALL
    bx("L_wall_x1a", [B(sx0, LY0, LZ0 + T, sx1, sy0, LZ1)])
    bx("L_wall_x1b", [B(sx0, sy1, LZ0 + T, sx1, LY1, LZ1)])
    bx("L_wall_x1c", [B(sx0, sy0, LZ0 + T, sx1, sy1, sz0)])
    bx("L_wall_x1d", [B(sx0, sy0, sz1, sx1, sy1, LZ1)])
    # discharge: U_floor around (x=PX, y=PY)
    by0, by1 = PY - R_WALL, PY + R_WALL
    bxx0, bxx1 = PX - R_WALL, PX + R_WALL
    bx("U_floor_a", [B(UX0, UY0, UZ0, bxx0, UY1, UZ0 + T)])
    bx("U_floor_b", [B(bxx1, UY0, UZ0, UX1, UY1, UZ0 + T)])
    bx("U_floor_c", [B(bxx0, UY0, UZ0, bxx1, by0, UZ0 + T)])
    bx("U_floor_d", [B(bxx0, by1, UZ0, bxx1, UY1, UZ0 + T)])
    # return: U_wall_x0 where the 45-deg pipe crosses it
    rz = RET[0][2] - (RET[0][0] - (UX0 + T))
    rz0, rz1 = rz - 0.050, rz + 0.050
    ry0, ry1 = RET[0][1] - 0.034, RET[0][1] + 0.034
    bx("U_wall_x0a", [B(UX0, UY0, UZ0 + T, UX0 + T, ry0, UZ1)])
    bx("U_wall_x0b", [B(UX0, ry1, UZ0 + T, UX0 + T, UY1, UZ1)])
    bx("U_wall_x0c", [B(UX0, ry0, UZ0 + T, UX0 + T, ry1, rz0)])
    bx("U_wall_x0d", [B(UX0, ry0, rz1, UX0 + T, ry1, UZ1)])
    bx("L_wall_y0", [B(LX0 + T, LY0, LZ0 + T, LX1 - T, LY0 + T, LZ1)])
    bx("L_wall_y1", [B(LX0 + T, LY1 - T, LZ0 + T, LX1 - T, LY1, LZ1)])
    # upper
    bx("U_wall_x1", [B(UX1 - T, UY0, UZ0 + T, UX1, UY1, UZ1)])
    bx("U_wall_y0", [B(UX0 + T, UY0, UZ0 + T, UX1 - T, UY0 + T, UZ1)])
    bx("U_wall_y1", [B(UX0 + T, UY1 - T, UZ0 + T, UX1 - T, UY1, UZ1)])

    # ---------------- pipes (return starts empty: the water falls through it) --
    stl("pipe_suction", "pipe_suction.stl", seal=1)
    stl("pipe_discharge", "pipe_discharge.stl", seal=1)
    stl("pipe_elbow", "pipe_elbow.stl", seal=1)
    stl("pipe_out", "pipe_out.stl", seal=1)
    stl("pipe_return", "pipe_return.stl", seal=0)

    # ---------------- pump ----------------
    stl("volute_ring", "volute_ring.stl", seal=1)
    stl("casing_cap_a", "casing_cap_a.stl", seal=1)
    stl("casing_cap_b", "casing_cap_b.stl", seal=1)
    stl("impeller_hub", "hub.stl", role="rigid", itype=-3, seal=1)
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
    g2d.write_sphbin(os.path.join(HERE, "input.sphbin"), rows, hsml=0.005, dt=5e-6)
    print("total %d particles: fluid %d, elastic %d, rigid %d"
          % (sum(r.shape[0] for r in rows), report["fluid"]["n"],
             report["elastic"]["n"], report["rigid"]["n"]))


if __name__ == "__main__":
    main()









