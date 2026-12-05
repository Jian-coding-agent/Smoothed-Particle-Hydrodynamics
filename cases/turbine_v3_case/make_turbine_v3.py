#!/usr/bin/env python3
"""Pelton turbine v3 -- inlet/outlet at the computational boundary.

Flow topology (what the user asked for):
    [inlet piston] -> upstream water -> PELTON RUNNER -> gate (bottom
    sluice opening) -> tailwater pool -> [right wall = downstream edge]

  * the inlet is the LEFT computational boundary: a piston wall with a deck
    velocity (+x) that pushes the upstream water into the domain (the only
    "incoming flow" boundary this solver has without new particle-injection
    code);
  * the runner sits UPSTREAM of the gate; the gate is a wall from above with
    a bottom opening, so the flow leaves through the sluice opening;
  * the runner is free (SPH_ROTOR_FREE): starts from rest, spins up with the
    incoming flow, coasts down on bearing friction when the inflow stops;
  * the buckets are real Pelton cup sections: an arc shell (annular sector,
    +-100 deg around the bucket's back direction) opening toward the jet,
    plus a radial strut to the hub.

Design sources: see cases/turbine_case/README.md (Nigussie 2017 Pelton
paper DOI 10.1155/2017/3030217, Thake manual, SEIAPI guidelines).

Everything is in the x-z plane (gravity is -z), thin slab along y.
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

WHEEL = (0.45, 0.17)      # runner centre in x, z (raised: floor clearance 7 cells)
PITCH_R = 0.15            # bucket pitch radius
N_BUCKETS = 18
CUP_R0, CUP_R1 = 0.012, 0.022   # cup shell radii around the pitch point
CUP_SPAN = 100.0          # half angular span of the cup (deg)
GATE_X0, GATE_X1 = 0.72, 0.73
GATE_Z0 = 0.04            # gate hangs from above, open below this z
INLET_VX = 0.25           # piston deck velocity (incoming flow)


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
        ((0, 2, 6, 4), (0, -1, 0)),
        ((1, 5, 7, 3), (0, +1, 0)),
        ((0, 4, 5, 1), (0, 0, -1)),
        ((2, 3, 7, 6), (0, 0, +1)),
        ((0, 1, 3, 2), (-1, 0, 0)),
        ((4, 6, 7, 5), (+1, 0, 0)),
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


def ann_sector_stl(cx, cz, r0, r1, a0, a1, n=20):
    """Closed annular sector in the x-z plane (a0..a1 deg CCW), outward."""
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


def pelton_cup_stl(bucket_angle_deg):
    """One Pelton cup: arc shell opening toward -tangent (the jet side).

    The cup is an annular sector of the circle centred on the pitch point,
    spanning bucket_angle+90 +- CUP_SPAN.  That leaves a 180-2*CUP_SPAN gap
    on the jet side = the cup mouth.
    """
    th = math.radians(bucket_angle_deg)
    qx = WHEEL[0] + PITCH_R * math.cos(th)
    qz = WHEEL[1] + PITCH_R * math.sin(th)
    back = bucket_angle_deg + 90.0      # direction from the pitch point to the bowl
    return ann_sector_stl(qx, qz, CUP_R0, CUP_R1,
                          back - CUP_SPAN, back + CUP_SPAN, n=20)


def make_geometry():
    os.makedirs(GEOM, exist_ok=True)
    write_stl(os.path.join(GEOM, "hub.stl"), cylinder_stl(WHEEL[0], WHEEL[1], 0.115))
    for k in range(N_BUCKETS):
        ang = 20.0 * k
        write_stl(os.path.join(GEOM, "cup_%02d.stl" % k), pelton_cup_stl(ang))


def build_case():
    case = {
        "spacing": 0.005,
        "domain": {"min": [-0.55, Y0, -0.06], "max": [1.15, Y1, 0.80]},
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

    # slab walls
    box_part("slab_back",  [[-0.55, Y0, -0.06, 1.15, YW0, 0.80]])
    box_part("slab_front", [[-0.55, YW1, -0.06, 1.15, Y1, 0.80]])

    # inlet piston: the left computational boundary, driven at +x
    # inlet: the left boundary.  A static backstop plus a PRESCRIBED inflow
    # velocity on the upstream water (a driven piston squeezes slow particles
    # into the wall and blows up).
    box_part("wall_left", [slab_box(-0.55, -0.05, -0.54, 0.78)])

    # runner: hub + Pelton cups + radial struts (all rotor-tagged)
    stl_part("runner_hub", "hub.stl", itype=-3, seal=1)
    for k in range(N_BUCKETS):
        stl_part("cup_%02d" % k, "cup_%02d.stl" % k, itype=-3)
        stl_part("strut_%02d" % k, "strut_%02d.stl" % k, itype=-3)

    # channel floor, gate (bottom sluice opening below GATE_Z0), right wall,
    # ceiling: the domain must be closed on top, otherwise splashing water
    # escapes, stretches the uniform grid and the step time explodes
    box_part("floor",      [slab_box(-0.55, -0.06, 1.15, -0.05)])
    box_part("ceiling",    [slab_box(-0.55, 0.78, 1.15, 0.80)])
    box_part("gate",       [slab_box(GATE_X0, GATE_Z0, GATE_X1, 0.78)])
    box_part("wall_right", [slab_box(1.14, -0.05, 1.15, 0.78)])

    # water: upstream column only; the piston pushes it through the runner
    # and under the gate into the tailwater
    box_part("water_upstream", [water_box(-0.54, -0.05, 0.26, 0.42)], role="fluid",
             velocity=[INLET_VX, 0.0, 0.0])

    return case


def main():
    make_geometry()
    # struts: radial boxes from the hub through the pitch point into the cup.
    # box_stl rotates about (cx, cz), so the box must start at the wheel
    # centre + the radial extent (unrotated, pointing +x).
    for k in range(N_BUCKETS):
        tris = box_stl(WHEEL[0] + 0.115, WHEEL[0] + 0.165,
                       WHEEL[1] - 0.005, WHEEL[1] + 0.005,
                       rot_deg=20.0 * k, cx=WHEEL[0], cz=WHEEL[1])
        write_stl(os.path.join(GEOM, "strut_%02d.stl" % k), tris)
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
    print("run (12 s, 2400000 steps; free runner from rest):")
    print("  set SPH_ROTOR=0.45,0.03,0.17,0,1,0,0   # pivot z must match WHEEL[1]")
    print("  set SPH_ROTOR_FREE=1")
    print("  set SPH_ROTOR_FRICTION=0.004")
    print("  set SPH_ROTOR_TAG=-3")
    print("  set SPH_MAXSTEP=2400000 & set SPH_OUTCADENCE=2000 & set SPH_OUT_F32=1")
    print("  set SPH_STEPTIME=1 & set SPH_SOLDBOX=off")
    print("  _local\\vid\\build-fine2\\sph_cuda.exe input.sphbin --fp32")


if __name__ == "__main__":
    main()
