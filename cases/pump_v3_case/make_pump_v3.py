#!/usr/bin/env python3
"""Centrifugal pump v3 -- two independent tanks, three pipe runs, pump in line.

    tank A (low) --[suction]--> PUMP --[discharge]--> tank B (high)
        ^                                                  |
        +------------------[overflow return]---------------+

Everything is a separate body: the tanks are closed vessels with nozzle holes
in their walls, the pipes are their own ducts, the pump is an in-line unit.
The pump sits below tank A's water level, so its casing and the suction line are
flooded at t = 0 (no dry start -- pump_v2's 24x density spikes came from that).

    domain    x [-0.62, 0.74]   z [-0.47, 0.56]   y [-0.005, 0.065]
    tank A    x [-0.60,-0.15]  z [-0.42, 0.06]   level 0.02
    tank B    x [ 0.25, 0.62]  z [ 0.10, 0.52]   level 0.20, overflow 0.34-0.40
    pump      centre (0.10, -0.19), volute R 0.13-0.15, impeller R 0.10
    pipes     bore 0.06, wall 0.015

usage: python cases/pump_v3_case/make_pump_v3.py [--json]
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

Y0, Y1 = -0.005, 0.065
YW0, YW1 = 0.015, 0.045

W = 0.015                 # wall thickness
BORE = 0.06               # pipe bore

D_X0, D_X1 = -0.62, 0.74
D_Z0, D_Z1 = -0.47, 0.56

# tank A
AX0, AX1, AZ0, AZ1 = -0.60, -0.15, -0.42, 0.06
A_LEVEL = 0.02
A_SUCT0, A_SUCT1 = -0.22, -0.16      # suction nozzle in the right wall
A_RET0, A_RET1 = -0.40, -0.34        # return nozzle in the right wall

# tank B
BX0, BX1, BZ0, BZ1 = 0.25, 0.62, 0.10, 0.52
B_LEVEL = 0.20
B_IN0, B_IN1 = 0.16, 0.22            # inlet nozzle in the left wall
B_OVF0, B_OVF1 = 0.34, 0.40          # overflow nozzle in the right wall

# pump
PX, PZ = 0.10, -0.19
R_HUB = 0.05
R_VANE0, R_VANE1 = 0.045, 0.100
N_VANES = 8
VANE_LEAN = 20.0
RING0, RING1 = 0.130, 0.150
R_CASING = 0.125                      # casing water disc, just inside the ring
IN_ANG, IN_SPAN = 180.0, 14.0
OUT_ANG, OUT_SPAN = 90.0, 14.0

# riser (pump -> tank B)
RX0, RX1 = 0.07, 0.13
RZ0, RZ1 = -0.04, 0.235
# horizontal discharge into tank B
HX0, HX1 = RX1, BX0 + W
HZ0, HZ1 = 0.16, 0.22
# return: overflow out of B's right wall, down, then left into A
OX0, OX1 = BX1 - W, 0.71              # overflow horizontal run
OZ0, OZ1 = B_OVF0, B_OVF1
VX0, VX1 = 0.65, 0.71                 # vertical drop
VZ0, VZ1 = -0.40, B_OVF1
LX0, LX1 = A_RET1 and AX1 - W, VX1    # bottom horizontal run (into A)
LZ0, LZ1 = -0.40, -0.34


def _tris_for_quad(a, b, c, d, out):
    t1, t2 = np.array([a, b, c]), np.array([a, c, d])
    for t in (t1, t2):
        n = np.cross(t[1] - t[0], t[2] - t[0])
        if float(n @ out) < 0:
            t[[1, 2]] = t[[2, 1]]
    return t1, t2


def write_stl(path, tris):
    g2d.write_ascii_stl(path, np.asarray(tris, dtype=np.float64), os.path.basename(path))


def box_stl(x0, x1, z0, z1, rot_deg=0.0, cx=0.0, cz=0.0):
    pts = []
    for y in (Y0, Y1):
        for z in (z0, z1):
            for x in (x0, x1):
                pts.append((x, y, z))
    p = np.asarray(pts, dtype=np.float64)
    p[:, 0] -= cx
    p[:, 2] -= cz
    c = math.radians(rot_deg)
    R = np.array([[math.cos(c), -math.sin(c)],
                  [math.sin(c), math.cos(c)]])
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


def cylinder_stl(cx, cz, r, n=80):
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)

    def ring(y):
        return np.column_stack([cx + r * np.cos(th), np.full(n, y),
                                cz + r * np.sin(th)])

    p0, p1 = ring(Y0), ring(Y1)
    c0 = np.array([cx, Y0, cz])
    c1 = np.array([cx, Y1, cz])
    tris = []
    for i in range(n):
        j = (i + 1) % n
        out = p1[i] - np.array([cx, Y1, cz])
        out[1] = 0.0
        tris.extend(_tris_for_quad(p1[i], p0[i], p1[j], p0[j],
                                   out / np.linalg.norm(out)))
        t = np.array([c1, p1[i], p1[j], p1[j]])
        nrm = np.cross(t[1] - t[0], t[2] - t[0])
        if float(nrm @ np.array([0.0, 1.0, 0.0])) < 0:
            t[[1, 2]] = t[[2, 1]]
        tris.append(t[:3])
        t = np.array([c0, p0[j], p0[i], p0[i]])
        nrm = np.cross(t[1] - t[0], t[2] - t[0])
        if float(nrm @ np.array([0.0, -1.0, 0.0])) < 0:
            t[[1, 2]] = t[[2, 1]]
        tris.append(t[:3])
    return np.asarray(tris)


def ann_sector_stl(cx, cz, r0, r1, a0, a1, n=20):
    th = np.linspace(math.radians(a0), math.radians(a1), n)

    def ring(r, y):
        return np.column_stack([cx + r * np.cos(th), np.full(n, y),
                                cz + r * np.sin(th)])

    po0, po1 = ring(r1, Y0), ring(r1, Y1)
    pi0, pi1 = ring(r0, Y0), ring(r0, Y1)
    tris = []
    for i in range(n - 1):
        j = i + 1
        out = po1[i] - np.array([cx, Y1, cz])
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


def make_geometry():
    os.makedirs(GEOM, exist_ok=True)
    write_stl(os.path.join(GEOM, "hub.stl"), cylinder_stl(PX, PZ, R_HUB))
    for k in range(N_VANES):
        ang = (360.0 / N_VANES) * k - VANE_LEAN
        tris = box_stl(PX + R_VANE0, PX + R_VANE1, PZ - 0.0075, PZ + 0.0075,
                       rot_deg=ang, cx=PX, cz=PZ)
        write_stl(os.path.join(GEOM, "vane_%02d.stl" % k), tris)
    parts = [
        ann_sector_stl(PX, PZ, RING0, RING1,
                       OUT_ANG + OUT_SPAN, IN_ANG - IN_SPAN, n=24),
        ann_sector_stl(PX, PZ, RING0, RING1,
                       IN_ANG + IN_SPAN, OUT_ANG - OUT_SPAN + 360.0, n=40),
    ]
    write_stl(os.path.join(GEOM, "ring.stl"), np.concatenate(parts))
    write_stl(os.path.join(GEOM, "casing_water.stl"),
              cylinder_stl(PX, PZ, R_CASING, n=96))


def build_case():
    case = {"spacing": 0.005,
            "domain": {"min": [D_X0, Y0, D_Z0], "max": [D_X1, Y1, D_Z1]},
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

    def slab(x0, z0, x1, z1):
        return [x0, Y0, z0, x1, Y1, z1]

    def wbox(x0, z0, x1, z1):
        return [x0, YW0, z0, x1, YW1, z1]

    # ---------------- water first (solids overwrite it) ----------------
    bx("water_A", [wbox(AX0 + W, AZ0 + W, AX1 - W, A_LEVEL)], role="fluid")
    bx("water_suction", [wbox(AX1 - W, A_SUCT0, -0.03, A_SUCT1)], role="fluid")
    stl("water_casing", "casing_water.stl", role="fluid")
    bx("water_riser", [wbox(RX0, RZ0, RX1, HZ1)], role="fluid")
    bx("water_discharge", [wbox(RX1, HZ0, HX1, HZ1)], role="fluid")
    bx("water_B", [wbox(BX0 + W, BZ0 + W, BX1 - W, B_LEVEL)], role="fluid")

    # ---------------- tanks ----------------
    # A: floor + left wall + right wall split by the two nozzles
    bx("A_floor", [slab(AX0, AZ0, AX1, AZ0 + W)])
    bx("A_left", [slab(AX0, AZ0 + W, AX0 + W, AZ1)])
    bx("A_right_lo", [slab(AX1 - W, AZ0 + W, AX1, A_RET0)])
    bx("A_right_mid", [slab(AX1 - W, A_RET1, AX1, A_SUCT0)])
    bx("A_right_hi", [slab(AX1 - W, A_SUCT1, AX1, AZ1)])

    # B: floor + left wall (inlet) + right wall (overflow)
    bx("B_floor", [slab(BX0, BZ0, BX1, BZ0 + W)])
    bx("B_left_lo", [slab(BX0, BZ0 + W, BX0 + W, B_IN0)])
    bx("B_left_hi", [slab(BX0, B_IN1, BX0 + W, BZ1)])
    bx("B_right_lo", [slab(BX1 - W, BZ0 + W, BX1, B_OVF0)])
    bx("B_right_hi", [slab(BX1 - W, B_OVF1, BX1, BZ1)])

    # ---------------- pipes ----------------
    # suction: two walls around the bore
    bx("suc_wall_lo", [slab(AX1 - W, A_SUCT0 - W, -0.03, A_SUCT0)])
    bx("suc_wall_hi", [slab(AX1 - W, A_SUCT1, -0.03, A_SUCT1 + W)])
    # riser
    bx("riser_wall_l", [slab(RX0 - W, RZ0 - 0.01, RX0, RZ1)])
    bx("riser_wall_r", [slab(RX1, RZ0 - 0.01, RX1 + W, RZ1)])
    # horizontal discharge
    bx("dis_wall_lo", [slab(RX1, HZ0 - W, HX1, HZ0)])
    bx("dis_wall_hi", [slab(RX1, HZ1, HX1, HZ1 + W)])
    # overflow run out of B
    bx("ovf_wall_lo", [slab(OX0, OZ0 - W, OX1, OZ0)])
    bx("ovf_wall_hi", [slab(OX0, OZ1, OX1, OZ1 + W)])
    # vertical drop
    bx("ret_wall_l", [slab(VX0 - W, VZ0 - W, VX0, VZ1 + W)])
    bx("ret_wall_r", [slab(VX1, VZ0 - W, VX1 + W, VZ1 + W)])
    # bottom run back into A
    bx("ret_bot_lo", [slab(AX1 - W, LZ0 - W, VX1 + W, LZ0)])
    bx("ret_bot_hi", [slab(AX1 - W, LZ1, VX1 + W, LZ1 + W)])

    # ---------------- pump ----------------
    stl("impeller_hub", "hub.stl", role="elastic", itype=-21, seal=1)
    for k in range(N_VANES):
        stl("vane_%02d" % k, "vane_%02d.stl" % k, role="elastic", itype=-21)
    stl("volute_ring", "ring.stl", seal=1)

    return case


def main():
    json_only = "--json" in sys.argv
    make_geometry()
    case = build_case()
    with open(os.path.join(HERE, "case.json"), "w", encoding="utf-8") as f:
        json.dump(case, f, indent=2)
    print("wrote", os.path.join(HERE, "case.json"), "(%d parts)" % len(case["parts"]))
    if json_only:
        return
    grid, parts = g2d.build(case, HERE, verbose=True)
    rows, report = g2d.assemble(grid, parts)
    g2d.write_sphbin(os.path.join(HERE, "input.sphbin"), rows, hsml=0.005, dt=5e-6)
    print("total %d particles: fluid %d, solid %d, wall %d"
          % (sum(r.shape[0] for r in rows), report["fluid"]["n"],
             report["solid"]["n"], report["rigid"]["n"]))


if __name__ == "__main__":
    main()
