#!/usr/bin/env python3
"""Centrifugal pump v2 -- OPEN circuit with inlet/outlet at the boundaries.

Why v2: the v1 pump was a CLOSED loop (recirculating test stand), so the
videos showed no inlet and no outlet.  v2 is the open version:

    [inlet piston, left boundary] -> upstream water -> PUMP (impeller +
    volute, inlet break at 180 deg, discharge throat at 70 deg) -> free
    jet up-right -> tailwater basin -> [right wall, downstream boundary]

The impeller is driven (prescribed rotation, SPH_ROTOR without FREE): it
has 12 backward-leaned vanes (6 straight ones showed the textbook slip
problem).  The drive torque on the shaft is printed every window.

Design sources: see cases/pump_case/README.md (IS50-32-125A product data,
patent CN110030209A impeller formulas).

x-z plane, gravity -z, thin slab along y.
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

CX, CZ = 0.18, 0.06          # impeller centre
R_HUB = 0.05
R_VANE0, R_VANE1 = 0.045, 0.100   # vanes overlap the hub so the rotor is one body
N_VANES = 8
VANE_LEAN = 20.0             # backward lean (deg)
RING0, RING1 = 0.130, 0.15   # volute ring radii (vane tips leave a 6-cell gap)
INLET_SPAN = 20.0            # +-deg around 180 (inlet break)
THROAT_ANG = 70.0            # discharge throat direction
THROAT_SPAN = 14.0
INLET_VX = 0.2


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
        a, b, c, d = (p[i] for i in idx)
        tris.extend(_tris_for_quad(a, b, c, d, np.asarray(n, dtype=np.float64)))
    return np.asarray(tris)


def cylinder_stl(cx, cz, r, n=72):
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
        tris.extend(_tris_for_quad(p1[i], p0[i], p1[j], p0[j], out / np.linalg.norm(out)))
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
        out = po1[i] - np.array([cx, Y1, cz]); out[1] = 0.0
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
    write_stl(os.path.join(GEOM, "hub.stl"), cylinder_stl(CX, CZ, R_HUB))
    # 8 backward-leaned vanes (boxes rotated about the impeller centre)
    for k in range(N_VANES):
        ang = 45.0 * k - VANE_LEAN
        tris = box_stl(CX + R_VANE0, CX + R_VANE1, CZ - 0.0075, CZ + 0.0075,
                       rot_deg=ang, cx=CX, cz=CZ)
        write_stl(os.path.join(GEOM, "vane_%02d.stl" % k), tris)
    # volute ring: two arcs, leaving the inlet break (180 deg) and the
    # discharge throat (THROAT_ANG); arcs are [84,168] and [192,416]
    parts = [
        ann_sector_stl(CX, CZ, RING0, RING1, THROAT_ANG + THROAT_SPAN,
                       180.0 - INLET_SPAN, n=24),
        ann_sector_stl(CX, CZ, RING0, RING1, 180.0 + INLET_SPAN,
                       THROAT_ANG - THROAT_SPAN + 360.0, n=36),
    ]
    write_stl(os.path.join(GEOM, "ring.stl"), np.concatenate(parts))


def build_case():
    case = {
        "spacing": 0.005,
        "domain": {"min": [-0.65, Y0, -0.30], "max": [0.75, Y1, 0.50]},
        "parts": [],
    }

    def box_part(name, boxes, role="rigid", itype=None, **kw):
        p = {"name": name, "role": role, "geom": {"type": "boxes", "boxes": boxes}}
        if itype is not None:
            p["itype"] = itype
        p.update(kw)
        case["parts"].append(p)

    def stl_part(name, file, role="rigid", itype=None, seal=0, **kw):
        p = {"name": name, "role": role,
             "geom": {"type": "stl", "file": os.path.join("geom", file)}}
        if seal:
            p["geom"]["seal"] = int(seal)
        if itype is not None:
            p["itype"] = itype
        p.update(kw)
        case["parts"].append(p)

    def slab_box(x0, z0, x1, z1):
        return [x0, Y0, z0, x1, Y1, z1]

    def water_box(x0, z0, x1, z1):
        return [x0, YW0, z0, x1, YW1, z1]

    box_part("slab_back",  [[-0.65, Y0, -0.30, 0.75, YW0, 0.50]])
    box_part("slab_front", [[-0.65, YW1, -0.30, 0.75, Y1, 0.50]])

    # inlet: the left boundary.  A static backstop wall plus a PRESCRIBED
    # inflow velocity on the upstream water (a driven piston would run over
    # slow particles and squeeze them into the wall, which blows up).
    box_part("wall_left", [slab_box(-0.65, -0.29, -0.64, 0.48)])

    # impeller (driven rotor) + volute
    stl_part("impeller_hub", "hub.stl", role="elastic", itype=-21, seal=1)
    for k in range(N_VANES):
        stl_part("vane_%02d" % k, "vane_%02d.stl" % k, role="elastic", itype=-21)
    stl_part("volute_ring", "ring.stl", seal=1)

    # plinth under the volute (blocks the underflow around the casing)
    box_part("plinth", [slab_box(0.04, -0.29, 0.32, -0.06)])

    # floor + right wall (downstream boundary) + CEILING: the domain must be
    # closed on top, otherwise the piston pushes water out of the open top,
    # the escaped particles stretch the uniform grid and the step time explodes
    box_part("floor",      [slab_box(-0.65, -0.30, 0.75, -0.29)])
    box_part("wall_right", [slab_box(0.74, -0.29, 0.75, 0.50)])
    box_part("ceiling",    [slab_box(-0.65, 0.48, 0.75, 0.50)])

    # upstream water only: prescribed inflow velocity, the pump takes it in
    box_part("water_upstream", [water_box(-0.64, -0.29, 0.03, 0.30)], role="fluid",
             velocity=[INLET_VX, 0.0, 0.0])

    return case


def main():
    make_geometry()
    case = build_case()
    case_path = os.path.join(HERE, "case.json")
    with open(case_path, "w", encoding="utf-8") as f:
        json.dump(case, f, indent=2)
    print("wrote", case_path)

    grid, parts = g2d.build(case, HERE, verbose=True)
    rows, report = g2d.assemble(grid, parts)
    out = os.path.join(HERE, "input.sphbin")
    g2d.write_sphbin(out, rows, hsml=0.005, dt=5e-6)

    n = sum(r.shape[0] for r in rows)
    # the impeller is the elastic rotor (itype -21), not the rigid-wall one (-3)
    nrot = int(sum(p["mask"].sum() for p in parts
                   if p["role"] == "elastic" and p["itype"] == -21))
    print("total %d particles: fluid %d, wall %d, rotor(elastic itype -21) %d"
          % (n, report["fluid"]["n"], report["rigid"]["n"], nrot))
    print()
    print("run (10 s, 2000000 steps; driven impeller, open circuit):")
    print("  set SPH_ROTOR=0.18,0.03,0.06,0,1,0,25")
    print("  set SPH_ROTOR_TAG=-21")
    print("  set SPH_MAXSTEP=2000000 & set SPH_OUTCADENCE=2000 & set SPH_OUT_F32=1")
    print("  set SPH_STEPTIME=1 & set SPH_SOLDBOX=off")
    print("  _local\\vid\\build-fine3\\sph_cuda.exe input.sphbin --fp32")


if __name__ == "__main__":
    main()
