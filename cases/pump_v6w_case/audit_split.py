"""Split the wall-depth audit by solid type: casing/tank/pipe walls vs impeller.

`cases/pump_v7_case/check_deck.py` lumps every itype < 0 particle into one solid
mask, so the thin impeller (8-9 mm = 1.6-1.8 cells at dx = 5 mm) drags the
statistics down together with the walls.  This script keeps them apart: a wetted
face whose solid neighbour is the rotor is scored separately from one backed by
casing / tank / pipe wall.

    python cases/pump_v6w_case/audit_split.py <deck.sphbin>
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tools import geom2deck as g2d  # noqa: E402

DECK = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "input_3p.sphbin")
a = g2d.load_deck(DECK)
it = a[:, 9]
dx = 0.005
lo = a[:, 0:3].min(0)
n = np.rint((a[:, 0:3].max(0) - lo) / dx).astype(np.int64) + 1
idx = np.rint((a[:, 0:3] - lo) / dx).astype(np.int64)
shape = tuple(int(v) for v in n[::-1])            # (nz, ny, nx)

fluid = it > 0
rotor = it == -3.0
wall = (it < 0) & ~rotor
liq = np.zeros(shape, bool)
liq[idx[fluid, 2], idx[fluid, 1], idx[fluid, 0]] = True
mwall = np.zeros(shape, bool)
mrot = np.zeros(shape, bool)
mwall[idx[wall, 2], idx[wall, 1], idx[wall, 0]] = True
mrot[idx[rotor, 2], idx[rotor, 1], idx[rotor, 0]] = True


def fwd_runs(mask, axis, sign):
    m = mask if sign > 0 else np.flip(mask, axis=axis)
    out = np.zeros(m.shape, np.int16)
    n_ax = m.shape[axis]
    for i in range(n_ax - 1, -1, -1):
        cur = [slice(None)] * 3
        cur[axis] = i
        if i == n_ax - 1:
            out[tuple(cur)] = m[tuple(cur)]
            continue
        nxt = [slice(None)] * 3
        nxt[axis] = i + 1
        out[tuple(cur)] = np.where(m[tuple(cur)], out[tuple(nxt)] + 1, 0)
    return out if sign > 0 else np.flip(out, axis=axis)


def depth_of(mask):
    d = np.full(shape, 99, np.int16)
    for axis in range(3):
        for sign in (+1, -1):
            fr = fwd_runs(mask, axis, sign)
            src = [slice(None)] * 3
            dst = [slice(None)] * 3
            if sign > 0:
                src[axis], dst[axis] = slice(0, -1), slice(1, None)
            else:
                src[axis], dst[axis] = slice(1, None), slice(0, -1)
            face = np.zeros(shape, bool)
            face[tuple(dst)] = mask[tuple(dst)] & liq[tuple(src)]
            d = np.minimum(d, np.where(face, fr, 99).astype(np.int16))
    return d


dw = depth_of(mwall)
dr = depth_of(mrot)
fw = dw < 99
fr = dr < 99
print("deck %s" % os.path.basename(DECK))
for tag, d, f in (("casing/tank/pipe walls", dw, fw), ("impeller (rotor)", dr, fr)):
    if not f.any():
        continue
    v = d[f]
    print("  %-22s faces %7d  min %d  median %d  >=3 %.1f%%  >=4 %.1f%%"
          % (tag, int(f.sum()), int(v.min()), int(np.median(v)),
             100.0 * (v >= 3).mean(), 100.0 * (v >= 4).mean()))
