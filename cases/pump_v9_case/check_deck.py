# -*- coding: utf-8 -*-
"""Quality checks for a pump deck: wall depth and section pictures.

    python cases/pump_v7_case/check_deck.py [deck.sphbin] [outdir]

"Wall depth" is how many solid cells sit behind a wetted wall face.  The kernel
support is 3 hsml = 3 lattice cells, so a face with fewer than 3 cells behind it
is under-supported; docs/pump_v6_findings.md and review C34/C36/C37 are the
consequences of 1-2 cell walls.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from tools import geom2deck as g2d  # noqa: E402

DECK = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "input.sphbin")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "deck_check")
os.makedirs(OUT, exist_ok=True)

a = g2d.load_deck(DECK)
x, y, z, it = a[:, 0], a[:, 1], a[:, 2], a[:, 9]
fluid = it > 0
rotor = it == -3.0
wall = (it < 0) & ~rotor
print("deck %s: fluid %s, wall %s, rotor %s"
      % (os.path.basename(DECK), f"{fluid.sum():,}", f"{wall.sum():,}",
         f"{rotor.sum():,}"))

PX, PY, PZ = 0.02, 0.20, -0.36
dx = 0.005
lo = a[:, 0:3].min(0)
n = np.rint((a[:, 0:3].max(0) - lo) / dx).astype(np.int64) + 1
idx = np.rint((a[:, 0:3] - lo) / dx).astype(np.int64)
shape = tuple(int(v) for v in n[::-1])          # (nz, ny, nx)
solid = np.zeros(shape, dtype=bool)
liq = np.zeros(shape, dtype=bool)
solid[idx[it < 0, 2], idx[it < 0, 1], idx[it < 0, 0]] = True
liq[idx[fluid, 2], idx[fluid, 1], idx[fluid, 0]] = True


def fwd_runs(mask, axis, sign):
    """How many True cells start at each cell and continue towards `sign`."""
    m = mask if sign > 0 else np.flip(mask, axis=axis)
    out = np.zeros(m.shape, dtype=np.int16)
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


depth = np.full(shape, 99, dtype=np.int16)
for axis in range(3):
    for sign in (+1, -1):
        fr = fwd_runs(solid, axis, sign)
        src = [slice(None)] * 3
        dst = [slice(None)] * 3
        if sign > 0:
            src[axis], dst[axis] = slice(0, -1), slice(1, None)
        else:
            src[axis], dst[axis] = slice(1, None), slice(0, -1)
        face = np.zeros(shape, dtype=bool)
        face[tuple(dst)] = solid[tuple(dst)] & liq[tuple(src)]
        depth = np.minimum(depth, np.where(face, fr, 99).astype(np.int16))

wetted = depth < 99
print("wetted wall faces: %s" % f"{int(wetted.sum()):,}")
for k in (1, 2, 3, 4, 5):
    print("  faces with >= %d cells of solid behind: %5.1f%%"
          % (k, 100.0 * float((depth[wetted] >= k).mean())))
print("  all faces   : min %d, median %d" % (int(depth[wetted].min()),
                                             int(np.median(depth[wetted]))))
r2 = np.hypot(x - PX, z - PZ)
pump = (r2 < 0.18) & (np.abs(y - PY) < 0.07)
pm = np.zeros(shape, dtype=bool)
pk = idx[pump]
pm[pk[:, 2], pk[:, 1], pk[:, 0]] = True
selp = wetted & pm
if selp.any():
    print("  pump faces  : min %d, median %d, >=3 cells %.1f%%"
          % (int(depth[selp].min()), int(np.median(depth[selp])),
             100.0 * float((depth[selp] >= 3).mean())))

# ---------------- pictures ----------------
fig, axes = plt.subplots(1, 2, figsize=(20, 7.6), dpi=150)
m = np.abs(x - PX) < 2.6e-3
ax = axes[0]
ax.set_aspect("equal")
for mask, c in ((fluid, "#2b8cbe"), (wall, "#9e9e9e"), (rotor, "#e6550d")):
    ax.scatter(y[m & mask], z[m & mask], s=13, c=c, marker="s", linewidths=0)
ax.set_xlim(0.13, 0.27)
ax.set_ylim(-0.53, -0.19)
ax.set_xlabel("y (m)")
ax.set_ylabel("z (m)")
ax.set_title("section x = PX (through the shaft)")

m = np.abs(y - 0.2) < 2.6e-3
ax = axes[1]
ax.set_aspect("equal")
for mask, c in ((fluid, "#2b8cbe"), (wall, "#9e9e9e"), (rotor, "#e6550d")):
    ax.scatter(x[m & mask], z[m & mask], s=7, c=c, marker="s", linewidths=0)
ax.set_xlim(-0.16, 0.20)
ax.set_ylim(-0.53, -0.19)
ax.set_xlabel("x (m)")
ax.set_title("section y = 0.200 (passage)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "sections.png"))
print("wrote %s" % os.path.join(OUT, "sections.png"))


