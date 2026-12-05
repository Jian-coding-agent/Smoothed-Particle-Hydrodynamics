#!/usr/bin/env python3
"""Small centrifugal pump case -- generator.

Design sources
--------------
* IS50-32-125A(2900) single-stage centrifugal pump (real product):
  Q = 11.2 m3/h, H = 16 m, n = 2900 rpm, impeller OD = 116 mm,
  inlet DN50, outlet DN32, eta = 58 %.
  https://www.zlpumps.com/news/zixun-p28346.html
* Impeller hydraulic-design formulas + a worked example with dimensions
  (D2 = 0.3 m, b2 = 0.013 m, beta2 = 24 deg, wrap angle 160 deg,
  D1 = 0.125 m, D0 = 0.068 m): patent CN110030209A (Jiangsu University).
  https://patents.google.com/patent/CN110030209A/zh

Orientation
-----------
The solver's gravity acts along -z, so the pump lives in the x-z plane:
rotation axis = +y, the thin slab is along y (4 wall layers + 6 water
layers + 4 wall layers), and the closed circuit runs in the x-z plane.
The impeller therefore lifts water up the outlet leg against gravity.

  impeller  D2 = 0.21 m (blade tips), 6 straight blades with 30 deg
            backward lean, blade 0.015 m thick, hub 0.04 m square
  casing    circular cavity R = 0.14 m, annular ring R = 0.115..0.20 m
            with an inlet gap at the bottom and an outlet gap at the top
  circuit   two vertical ducts (0.03 m wide) through the block + four
            0.025 m channels around it, all filled with water (closed loop)
  drive     SPH_ROTOR="0,0.03,0,0,1,0,80"  -> omega = 80 rad/s ~ 764 rpm
            about +y (tip speed 8.4 m/s at R = 0.105 m; the real pump's
            tip speed is pi*0.116*2900/60 = 17.6 m/s, we run at about half)

The rotor particles carry itype -3 (wall class, like -2 but tagged); the
solver's SPH_ROTOR mechanism prescribes v = omega x (x - center) on them
every step and rotates their surface normals with them (the normals would
otherwise stay frozen at their initial orientation, killing the tangential
drive).  The fluid torque on the rotor is reported every window.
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

# slab layout along y (the rotation axis): 4 wall layers, 6 water layers,
# 4 wall layers
Y0, Y1 = -0.005, 0.065
YW0, YW1 = 0.015, 0.045
YC = 0.03  # rotor axis y


# --------------------------------------------------------------------------
# small STL helpers.  Geometry is built in the (x, z) plane; the helpers
# write triangles with the slab extent along y.
# --------------------------------------------------------------------------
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


def ann_sector_stl(cx, cz, r0, r1, a0, a1, n=16):
    """Closed annular sector in the x-z plane (a0..a1 CCW deg), outward."""
    th = np.linspace(math.radians(a0), math.radians(a1), n)
    def ring(r, y):
        return np.column_stack([cx + r * np.cos(th), np.full(n, y),
                                cz + r * np.sin(th)])
    po0, po1 = ring(r1, Y0), ring(r1, Y1)   # outer
    pi0, pi1 = ring(r0, Y0), ring(r0, Y1)   # inner
    tris = []
    for i in range(n - 1):
        j = i + 1
        out = po1[i] - np.array([cx, Y1, cz]); out[1] = 0.0
        out /= np.linalg.norm(out)
        tris.extend(_tris_for_quad(po1[i], po0[i], po1[j], po0[j], out))      # outer +rhat
        tris.extend(_tris_for_quad(pi1[i], pi1[j], pi0[j], pi0[i], -out))     # inner -rhat
        tris.extend(_tris_for_quad(po1[i], po1[j], pi1[j], pi1[i],
                                    np.array([0.0, 1.0, 0.0])))                # +y
        tris.extend(_tris_for_quad(po0[i], pi0[j], po0[j], pi0[i],
                                    np.array([0.0, -1.0, 0.0])))               # -y
    for k, idx in ((0, 0), (1, -1)):
        t = th[idx]
        az = np.array([-math.sin(t), 0.0, math.cos(t)]) * (-1 if k == 0 else 1)
        tris.extend(_tris_for_quad(po0[idx], po1[idx], pi1[idx], pi0[idx], az))
    return np.asarray(tris)


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def make_geometry():
    os.makedirs(GEOM, exist_ok=True)

    # 6 impeller blades: 0.015 m thick, R = 0.03..0.105, 30 deg backward lean
    for k in range(6):
        ang = 60.0 * k - 30.0
        tris = box_stl(0.03, 0.105, -0.0075, 0.0075, rot_deg=ang)
        write_stl(os.path.join(GEOM, "blade_%d.stl" % k), tris)

    # casing ring: annulus R = 0.115..0.20 with a bottom and a top gap (+/-11 deg)
    parts = [
        ann_sector_stl(0.0, 0.0, 0.115, 0.20, -79.0, 79.0, n=40),
        ann_sector_stl(0.0, 0.0, 0.115, 0.20, 101.0, 259.0, n=40),
    ]
    write_stl(os.path.join(GEOM, "ring.stl"), np.concatenate(parts))

    # cavity fluid volume: cylinder R = 0.14 through the water slab
    write_stl(os.path.join(GEOM, "cavity.stl"), cylinder_stl(0.0, 0.0, 0.14))


def build_case():
    case = {
        "spacing": 0.005,
        "domain": {"min": [-0.30, Y0, -0.30], "max": [0.30, Y1, 0.30]},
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

    # slab walls: 4 wall layers at each end of the thin-slab domain
    box_part("slab_back",  [[-0.30, Y0, -0.30, 0.30, YW0, 0.30]])
    box_part("slab_front", [[-0.30, YW1, -0.30, 0.30, Y1, 0.30]])

    # rotor (tagged wall class itype -3, driven by SPH_ROTOR)
    box_part("rotor_hub", [slab_box(-0.02, -0.02, 0.02, 0.02)], itype=-3)
    for k in range(6):
        stl_part("blade_%d" % k, "blade_%d.stl" % k, itype=-3)

    # casing: the inner block (4 strips) + the ring with the two gaps.
    # The ring's flood fill needs seal=1 at this spacing -- the rasterised
    # surface band of a curved mesh has 6-connectivity gaps.
    box_part("block_top",    [slab_box(-0.26, 0.20, 0.26, 0.26)])
    box_part("block_bottom", [slab_box(-0.26, -0.26, 0.26, -0.20)])
    box_part("block_left",   [slab_box(-0.26, -0.20, -0.20, 0.20)])
    box_part("block_right",  [slab_box(0.20, -0.20, 0.26, 0.20)])
    stl_part("ring", "ring.stl", seal=1)

    # inlet / outlet ducts through the block (0.03 m wide, 3-cell walls)
    box_part("duct_in_walls",  [slab_box(-0.03, -0.26, -0.015, -0.20),
                                slab_box(0.015, -0.26, 0.03, -0.20)])
    box_part("duct_out_walls", [slab_box(-0.03, 0.20, -0.015, 0.26),
                                slab_box(0.015, 0.20, 0.03, 0.26)])

    # outer circuit walls (3 cells thick)
    box_part("wall_left",   [slab_box(-0.30, -0.30, -0.285, 0.30)])
    box_part("wall_right",  [slab_box(0.285, -0.30, 0.30, 0.30)])
    box_part("wall_bottom", [slab_box(-0.30, -0.30, 0.30, -0.285)])
    box_part("wall_top",    [slab_box(-0.30, 0.285, 0.30, 0.30)])

    # water: cavity + ducts + the four circuit channels
    stl_part("water_cavity", "cavity.stl", role="fluid", seal=1)
    box_part("water_duct_in",  [water_box(-0.015, -0.26, 0.015, -0.115)], role="fluid")
    box_part("water_duct_out", [water_box(-0.015, 0.115, 0.015, 0.26)], role="fluid")
    box_part("water_ch_left",  [water_box(-0.285, -0.285, -0.26, 0.285)], role="fluid")
    box_part("water_ch_right", [water_box(0.26, -0.285, 0.285, 0.285)], role="fluid")
    box_part("water_ch_top",   [water_box(-0.26, 0.26, 0.26, 0.285)], role="fluid")
    box_part("water_ch_bot",   [water_box(-0.26, -0.285, 0.26, -0.26)], role="fluid")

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
    print("run (0.2 s, 40000 steps):")
    print("  set SPH_ROTOR=0,0.03,0,0,1,0,80")
    print("  set SPH_ROTOR_TAG=-3")
    print("  set SPH_MAXSTEP=40000 & set SPH_OUTCADENCE=500 & set SPH_OUT_F32=1")
    print("  set SPH_STEPTIME=1")
    print("  _local\\vid\\build-fine\\sph_cuda.exe input.sphbin --fp32")


if __name__ == "__main__":
    main()
