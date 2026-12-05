#!/usr/bin/env python3
"""Pelton turbine v2 -- free runner + inlet/outlet ports.

The runner starts from REST and is spun up by the jet; when the upstream
pool has drained down to the downstream level the flow dies out and the
wheel coasts back to rest on bearing friction (SPH_ROTOR_FREE integrates
the measured fluid torque: d(omega)/dt = (T - mu*omega) / I).

Domain layout (x-z plane, thin slab along y; gravity is -z):
  upstream pool (left) -> inlet port -> channel -> runner -> outlet port
  -> downstream pool (right).  Both pools have free surfaces, so the head
  difference drives the flow and the event ends by itself.

Design sources: see cases/turbine_case/README.md (Nigussie 2017 Pelton
paper DOI 10.1155/2017/3030217, Thake manual, SEIAPI guidelines).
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

# slab layout along y (the rotation axis)
Y0, Y1 = -0.005, 0.065
YW0, YW1 = 0.015, 0.045

WHEEL = (0.18, 0.15)   # runner centre in x, z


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
    """Closed box in the x-z plane (full slab in y), rotated about (cx, cz)."""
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
        ((0, 2, 6, 4), (0, -1, 0)),   # y0
        ((1, 5, 7, 3), (0, +1, 0)),   # y1
        ((0, 4, 5, 1), (0, 0, -1)),   # z0
        ((2, 3, 7, 6), (0, 0, +1)),   # z1
        ((0, 1, 3, 2), (-1, 0, 0)),   # x0
        ((4, 6, 7, 5), (+1, 0, 0)),   # x1
    ]
    tris = []
    for idx, n in faces:
        a, b, c, d = (p[i] for i in idx)
        tris.extend(_tris_for_quad(a, b, c, d, np.asarray(n, dtype=np.float64)))
    return np.asarray(tris)


def cylinder_stl(cx, cz, r, n=72):
    """Closed cylinder in the x-z plane (full slab in y), outward normals."""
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


def make_geometry():
    os.makedirs(GEOM, exist_ok=True)
    # 18 straight radial buckets, 0.025 m thick, R = 0.125..0.175
    for k in range(18):
        tris = box_stl(0.125, 0.175, -0.0125, 0.0125,
                       rot_deg=20.0 * k, cx=WHEEL[0], cz=WHEEL[1])
        write_stl(os.path.join(GEOM, "bucket_%02d.stl" % k), tris)
    write_stl(os.path.join(GEOM, "hub.stl"),
              cylinder_stl(WHEEL[0], WHEEL[1], 0.115))


def build_case():
    case = {
        "spacing": 0.005,
        "domain": {"min": [-0.45, Y0, -0.05], "max": [0.70, Y1, 0.90]},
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

    # slab walls at the thin-slab ends
    box_part("slab_back",  [[-0.45, Y0, -0.05, 0.70, YW0, 0.90]])
    box_part("slab_front", [[-0.45, YW1, -0.05, 0.70, Y1, 0.90]])

    # runner (itype -3; SPH_ROTOR_FREE spins it up from rest)
    stl_part("runner_hub", "hub.stl", itype=-3, seal=1)
    for k in range(18):
        stl_part("bucket_%02d" % k, "bucket_%02d.stl" % k, itype=-3)

    # channel floor
    box_part("floor", [slab_box(-0.45, -0.05, 0.70, -0.04)])

    # upstream pool (inlet side): left wall, right wall with the inlet port
    box_part("pool_left",   [slab_box(-0.45, -0.04, -0.44, 0.90)])
    box_part("pool_right",  [slab_box(-0.16, -0.01, -0.15, 0.90)])
    #   -> the inlet port is the opening z = -0.04..-0.01 in pool_right

    # downstream pool (outlet side): port wall + right wall
    box_part("outlet_wall", [slab_box(0.46, 0.01, 0.47, 0.90)])
    box_part("pool_end",    [slab_box(0.69, -0.04, 0.70, 0.90)])
    #   -> the outlet port is the opening z = -0.04..0.01 in outlet_wall

    # water: upstream pool column, free surface at z = 0.80
    box_part("water_upstream", [water_box(-0.44, -0.03, -0.16, 0.80)], role="fluid")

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
    nrot = int(sum(p["mask"].sum() for p in parts
                   if p["role"] == "rigid" and p["itype"] == -3))
    print("total %d particles: fluid %d, wall %d, rotor(itype -3) %d"
          % (n, report["fluid"]["n"], report["rigid"]["n"], nrot))
    print()
    print("run (15 s, 3000000 steps; free runner from rest):")
    print("  set SPH_ROTOR=0.18,0.03,0.15,0,1,0,0")
    print("  set SPH_ROTOR_FREE=1")
    print("  set SPH_ROTOR_FRICTION=0.004")
    print("  set SPH_ROTOR_TAG=-3")
    print("  set SPH_MAXSTEP=3000000 & set SPH_OUTCADENCE=2000 & set SPH_OUT_F32=1")
    print("  set SPH_STEPTIME=1 & set SPH_SOLDBOX=off")
    print("  _local\\vid\\build-fine2\\sph_cuda.exe input.sphbin --fp32")


if __name__ == "__main__":
    main()
