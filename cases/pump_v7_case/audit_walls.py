# -*- coding: utf-8 -*-
"""Wall-thickness audit of a pump case, measured along the surface normal.

    python cases/pump_v7_case/audit_walls.py [case_dir]

For every wetted wall face (a fluid cell with a solid cell next to it along
+x/-x/+y/-y/+z/-z) the audit marches from the solid cell *along the surface
normal, away from the water*, and counts how many lattice cells of solid it
crosses before reaching a non-solid cell.  That is the number the boundary
condition cares about; counting along the coordinate axes instead would
under-read a curved wall wherever the ray grazes it.

Prints the global distribution, the number of faces below four cells, and a
per-part table so the thin parts can be named.
"""
import os
import sys

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
from tools import geom2deck as g2d  # noqa: E402

CASE = sys.argv[1] if len(sys.argv) > 1 else HERE
if CASE != HERE:
    sys.path.insert(0, os.path.dirname(CASE))
MOD = os.path.basename(CASE.rstrip("\\/")).replace("_case", "")
maker = __import__("make_" + MOD)

MIN_CELLS = 4
MIN_TH = MIN_CELLS - 0.5      # a 4-cell wall reads ~3.9 along the normal


def normal_thickness(solid, liq):
    """(face mask, thickness in cells along the outward normal)."""
    s = ndimage.uniform_filter(solid.astype(np.float32), size=3, mode="nearest")
    gz, gy, gx = np.gradient(s)
    shape = solid.shape
    faces = []
    for axis in range(3):
        for sign in (+1, -1):
            src = [slice(None)] * 3
            dst = [slice(None)] * 3
            if sign > 0:
                src[axis], dst[axis] = slice(0, -1), slice(1, None)
            else:
                src[axis], dst[axis] = slice(1, None), slice(0, -1)
            m = np.zeros(shape, dtype=bool)
            # fluid at src, solid at dst
            m[tuple(dst)] = liq[tuple(src)] & solid[tuple(dst)]
            faces.append(np.argwhere(m))
    idx = np.concatenate(faces, axis=0)
    vals = []
    s32 = s.astype(np.float32)
    for p in idx:
        k, j, i = int(p[0]), int(p[1]), int(p[2])
        n = np.array([gx[k, j, i], gy[k, j, i], gz[k, j, i]], dtype=np.float64)
        ln = np.linalg.norm(n)
        if ln < 1e-6:
            vals.append(1.0)
            continue
        n /= ln
        # gradient points into the solid; march that way until we leave it
        q0 = np.array([k, j, i], dtype=np.float64)
        dn = np.array([n[2], n[1], n[0]], dtype=np.float64)
        d = 0.0
        while d < 12.0:
            q = q0 + dn * (d + 0.2)
            if not (0 <= q[0] < shape[0] and 0 <= q[1] < shape[1]
                    and 0 <= q[2] < shape[2]):
                break
            if ndimage.map_coordinates(s32, q.reshape(3, 1), order=0,
                                       mode="nearest")[0] < 0.5:
                break
            d += 0.2
        vals.append(d + 0.5)      # half a cell behind the starting face
    return idx, np.asarray(vals)


def main():
    maker.make_geometry()
    case = maker.build_case()
    grid, parts = g2d.build(case, CASE, verbose=False)
    maker.prune_fluid(parts, grid)

    solid = np.zeros(grid.shape, dtype=bool)
    owner = np.full(grid.shape, -1, dtype=np.int16)
    for k, p in enumerate(parts):
        if p["role"] == "fluid":
            continue
        m = p["mask"] & ~solid
        owner[m] = k
        solid |= m
    liq = np.zeros(grid.shape, dtype=bool)
    for p in parts:
        if p["role"] == "fluid":
            liq |= p["mask"]

    idx, th = normal_thickness(solid, liq)
    print("wetted wall faces: %s" % f"{len(idx):,}")
    for k in (2, 3, 4, 5):
        print("  normal thickness >= %d cells: %5.1f%%"
              % (k, 100.0 * float((th >= k - 0.5).mean())))
    thin = th < MIN_TH
    print("faces below %d cells: %s (%.1f%%)"
          % (MIN_CELLS, f"{int(thin.sum()):,}",
             100.0 * float(thin.mean())))

    own = owner[idx[:, 0], idx[:, 1], idx[:, 2]]
    names = [p["name"] for p in parts]
    rows = []
    for k in np.unique(own):
        if k < 0:
            continue
        sel = own == k
        rows.append((100.0 * float((th[sel] < MIN_TH).mean()),
                     float(th[sel].mean()), int(sel.sum()), names[k]))
    rows.sort(key=lambda r: -r[0])
    print("\nper part:")
    print("  %-22s %7s %8s %8s" % ("part", "faces", "thin %", "mean"))
    for pct, mean, n, name in rows:
        if pct > 0.5 or mean < MIN_CELLS:
            print("  %-22s %7d %7.1f%% %8.2f  <--" % (name, n, pct, mean))
    print("  (parts not listed are >= 4 cells everywhere)")

    if thin.any():
        pos = grid.x0 + idx[thin][:, ::-1] * grid.dx
        key = np.floor((pos - grid.x0) / 0.02).astype(int)
        uniq, cnt = np.unique(key, axis=0, return_counts=True)
        order = np.argsort(-cnt)[:8]
        print("\nlargest thin clusters (2 cm boxes):")
        for o in order:
            c = grid.x0 + (uniq[o] + 0.5) * 0.02
            print("    %5d faces near (%.2f, %.2f, %.2f)" % (cnt[o], *c))


if __name__ == "__main__":
    main()

