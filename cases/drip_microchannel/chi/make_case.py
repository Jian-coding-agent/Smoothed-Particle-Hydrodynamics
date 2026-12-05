#!/usr/bin/env python3
"""Build a runnable SPH deck from the chi.stp channel volume.

The STEP part is the *flow passage* itself: a 0.7 mm deep groove, 0.8 mm wide,
28.3 mm long, with eight 1.8 mm side cavities.  ``tools/geom2deck.py`` already
voxelised it (``chi.sbin``); this script adds what a *case* needs and the
box-based generator cannot express:

    * an inlet tank at the upstream end (water column of ``--head``),
    * an open outlet tray at the downstream end -- the channel must discharge
      to a free surface, otherwise the tank + channel + sump form a closed
      vessel and nothing flows,
    * a 4-particle wall shell grown around the wetted volume (the passage is
      curved and toothed, so no box can enclose it),
    * the 14-column deck ordered fluid | solid | wall.

    python cases/drip_microchannel/chi/make_case.py [--head 0.020 --wall 4]

Outputs ``flow_deck.sphbin`` next to this script.  Run it with the micro build
(``cuda\\build_micro.bat``), SPH_ETA=0,0, SPH_NU=1e-6, SPH_WALL_BC=adami and
SPH_GRID_MARGIN=0.002, like the straight micro-channel case.
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import geom2deck as g  # noqa: E402

DP = 1.0e-4
RHO = 1000.0
MASS = RHO * DP ** 3
ORIG = np.array([-0.0160, 0.0080, 0.0000])
SHAPE = (400, 60, 320)                       # 40 x 6 x 32 mm lattice


def idx(lo, hi):
    i0 = np.round((np.array(lo) - ORIG) / DP).astype(int)
    i1 = np.round((np.array(hi) - ORIG) / DP).astype(int)
    return i0, i1


def box(mask, lo, hi, value=True):
    i0, i1 = idx(lo, hi)
    mask[i0[0]:i1[0] + 1, i0[1]:i1[1] + 1, i0[2]:i1[2] + 1] = value
    return mask


def dilate(mask, n):
    for _ in range(n):
        d = mask.copy()
        d[1:, :, :] |= mask[:-1, :, :]
        d[:-1, :, :] |= mask[1:, :, :]
        d[:, 1:, :] |= mask[:, :-1, :]
        d[:, :-1, :] |= mask[:, 1:, :]
        d[:, :, 1:] |= mask[:, :, :-1]
        d[:, :, :-1] |= mask[:, :, 1:]
        mask = d
    return mask


def connected(mask, seed):
    seen = np.zeros_like(mask)
    if not mask[seed]:
        return seen, 0
    seen[seed] = True
    stack = [seed]
    n = 0
    while stack:
        i, j, k = stack.pop()
        n += 1
        for di, dj, dk in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            a, b, c = i + di, j + dj, k + dk
            if 0 <= a < mask.shape[0] and 0 <= b < mask.shape[1] and 0 <= c < mask.shape[2] \
                    and mask[a, b, c] and not seen[a, b, c]:
                seen[a, b, c] = True
                stack.append((a, b, c))
    return seen, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", type=float, default=0.020, help="tank water depth [m]")
    ap.add_argument("--tank", type=float, default=0.0020, help="tank inner width [m]")
    ap.add_argument("--wall", type=int, default=4, help="wall layers")
    ap.add_argument("--out", default=os.path.join(HERE, "flow_deck.sphbin"))
    a = ap.parse_args()

    # ---- the channel, straight out of the STEP voxelisation ----------------
    deck = g.load_deck(os.path.join(HERE, "chi.sphbin"))
    ch = np.rint((deck[:, 0:3] - ORIG) / DP).astype(int)
    fluid = np.zeros(SHAPE, dtype=bool)
    ok = np.all((ch >= 0) & (ch < np.array(SHAPE)), axis=1)
    fluid[ch[ok, 0], ch[ok, 1], ch[ok, 2]] = True
    x0, x1 = ch[ok, 0].min(), ch[ok, 0].max()
    y0, y1 = ch[ok, 1].min(), ch[ok, 1].max()
    z0 = ch[ok, 2].min()
    print("channel            : %d cells, x %.1f..%.1f mm, z at %.2f mm"
          % (fluid.sum(), (ORIG[0] + x0 * DP) * 1e3, (ORIG[0] + x1 * DP) * 1e3,
             (ORIG[2] + z0 * DP) * 1e3))

    # ---- inlet tank --------------------------------------------------------
    yc = ORIG[1] + 0.5 * (y0 + y1) * DP
    half = a.tank / 2.0
    zt = ORIG[2] + z0 * DP
    tank_lo = [ORIG[0] + (x0 - 1 - round(a.tank / DP)) * DP, yc - half, zt]
    tank_hi = [ORIG[0] + (x0 - 1) * DP, yc + half, zt + a.head]
    box(fluid, tank_lo, tank_hi)
    print("tank               : %s .. %s" % (np.round(tank_lo, 4), np.round(tank_hi, 4)))

    # ---- walls around the wetted volume -----------------------------------
    walls = dilate(fluid, a.wall) & ~fluid

    # open the tank top: a free surface needs somewhere to expand into
    wipe = np.zeros(SHAPE, dtype=bool)
    pad = 0.0008
    box(wipe, [tank_lo[0] - pad, tank_lo[1] - pad, tank_hi[2] + DP],
        [tank_hi[0] + pad, tank_hi[1] + pad, ORIG[2] + (SHAPE[2] - 1) * DP])
    walls &= ~wipe

    # ---- open outlet tray --------------------------------------------------
    xt0 = ORIG[0] + (x1 + 1) * DP
    tray = dict(x0=xt0, x1=xt0 + 4.6e-3, y0=yc - 1.4e-3, y1=yc + 1.4e-3,
                z0=zt, z1=zt + 7.0e-3)
    void = np.zeros(SHAPE, dtype=bool)
    box(void, [tray["x0"], tray["y0"], tray["z0"]], [tray["x1"], tray["y1"], tray["z1"]])
    walls &= ~void
    # ... and put a floor / far wall / two side walls around it
    box(walls, [tray["x0"], tray["y0"], tray["z0"] - 5 * DP],
        [tray["x1"], tray["y1"], tray["z0"] - 1 * DP])
    box(walls, [tray["x1"] + DP, tray["y0"], tray["z0"]],
        [tray["x1"] + 4 * DP, tray["y1"], tray["z1"]])
    box(walls, [tray["x0"], tray["y0"] - 4 * DP, tray["z0"]],
        [tray["x1"], tray["y0"] - DP, tray["z1"]])
    box(walls, [tray["x0"], tray["y1"] + DP, tray["z0"]],
        [tray["x1"], tray["y1"] + 4 * DP, tray["z1"]])

    # ---- report ------------------------------------------------------------
    seed = tuple(int(v) for v in np.argwhere(fluid)[0])
    seen, n = connected(fluid, seed)
    print("fluid particles    : %d  (connected %d)" % (fluid.sum(), n))
    print("wall particles     : %d (%d layers)" % (walls.sum(), a.wall))
    print("total              : %d" % (fluid.sum() + walls.sum()))
    if n != fluid.sum():
        print("  WARNING: fluid is not one connected volume")

    def rows(mask, itype):
        idxs = np.argwhere(mask)
        r = np.zeros((len(idxs), 14))
        pos = ORIG + idxs * DP
        r[:, 0:3] = pos
        r[:, 7] = RHO
        r[:, 8] = MASS
        r[:, 9] = itype
        r[:, 10:13] = pos
        r[:, 13] = RHO
        return r

    g.write_sphbin(a.out, [rows(fluid, 2.0), np.zeros((0, 14)), rows(walls, -2.0)],
                   DP, 2.0e-6)
    print("wrote %s" % a.out)


if __name__ == "__main__":
    sys.exit(main())
