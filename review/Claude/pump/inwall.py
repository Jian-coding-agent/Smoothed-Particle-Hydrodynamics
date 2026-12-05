#!/usr/bin/env python3
"""Fluid particles inside walls: put there by the deck (review C36), or
entering during a run (C37).

On the deck's lattice (spacing DX), fluid sites are grouped by face
connectivity.  Every group except the largest (the water) is reported: on
pump_v6 each such site is sandwiched wall-fluid-wall along some axis, i.e. it
sits between two wall layers.  With run directories, also prints
  - what those particles do: how many moved more than 1 dx / 5 dx, their
    pressure, and how many of the particles that left the box (pumpstat.BOX)
    were born in a wall;
  - C37: the water particles (not born in a wall) that are ever seen deep
    inside a static wall (itype -2): on a deck wall site whose six face
    neighbours are wall sites too.  Every second frame is checked.  The rotor
    (itype -3) moves and is left out.

usage: inwall.py <deck.sphbin> [<rundir> ...]
       inwall.py <deck.sphbin> --xyz x,y,z      nearest in-wall and water sites
       inwall.py <deck.sphbin> --series <rundir> <K> <S>
           C37 over time: every K-th frame is checked; every S seconds prints the
           water particles that have ever been deep in a static wall, those in
           one now, and the particles out of the box (born in a wall).  The
           count depends on the sampling: a particle that enters and leaves
           between two checked frames is missed."""
import os, struct, sys
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

DX = 0.005


def classify(deck):
    b = open(deck, 'rb').read()
    n, nt, sol, nf = struct.unpack('<4I', b[16:32])
    a = np.frombuffer(b[128:128 + 8 * n * nf], np.float64).reshape(n, nf)
    ijk = np.round(a[:, :3] / DX).astype(int)
    lo = ijk.min(0) - 3
    ijk -= lo
    shape = ijk.max(0) + 4
    occ = np.zeros(shape, np.int8)
    occ[tuple(ijk[nt:].T)] = 2
    occ[tuple(ijk[:nt].T)] = 1
    lab, _ = nd.label(occ == 1, structure=nd.generate_binary_structure(3, 1))
    sz = np.bincount(lab.ravel())
    main = np.argmax(sz[1:]) + 1
    inwall = lab[tuple(ijk[:nt].T)] != main
    wall = occ == 2
    sand = np.zeros(occ.shape, bool)
    for ax in range(3):
        sand |= np.roll(wall, 1, ax) & np.roll(wall, -1, ax)
    sandwiched = sand[tuple(ijk[:nt].T)]
    return a, nt, inwall, sandwiched


def static_deep(a, nt):
    """deep[] over the static-wall lattice, and its origin and shape"""
    st = a[nt:][a[nt:, 9] == -2.0]
    W = np.round(st[:, :3] / DX).astype(int)
    lo = W.min(0) - 3
    shp = W.max(0) - lo + 4
    wall = np.zeros(shp, bool)
    wall[tuple((W - lo).T)] = True
    deep = wall.copy()
    for ax in range(3):
        deep &= np.roll(wall, 1, ax) & np.roll(wall, -1, ax)
    return deep, lo, shp


def entries(ps, run, a, nt, inwall):
    deep, lo, shp = static_deep(a, nt)
    fs = ps.frames(run)
    seen = np.zeros(nt, bool)
    first = []
    for f in fs[::2]:
        s, dt, x = ps.load(f)
        c = np.round(x[:, :3] / DX).astype(int) - lo
        ok = np.all((c >= 0) & (c < shp), axis=1)
        dp = np.zeros(len(x), bool)
        dp[ok] = deep[tuple(c[ok].T)]
        new = dp & ~inwall & ~seen
        first += [x[i, :4] for i in np.where(new)[0]]
        seen |= dp & ~inwall
    print('%s t=%.2f: %d water particles entered a static wall' % (run, s * dt, seen.sum()))
    if not first:
        return
    v = np.array(first)
    R = np.hypot(v[:, 0] - 0.02, v[:, 2] + 0.36)
    reg = np.where(v[:, 1] > 0.233, 'casing back wall (y > 0.233)',
          np.where(v[:, 1] < 0.167, 'casing front wall (y < 0.167)',
          np.where(R > 0.12, 'volute outer wall (R > 0.12)', 'tongue / other')))
    for r in np.unique(reg):
        m = reg == r
        print('   %-30s %4d  x %.3f..%.3f  z %.3f..%.3f  p50 at entry %.1f kPa'
              % (r, m.sum(), v[m, 0].min(), v[m, 0].max(), v[m, 2].min(), v[m, 2].max(),
                 np.median(v[m, 3]) / 1e3))


def series(deck, a, nt, inwall, run, K, S):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pumpstat as ps
    deep, lo, shp = static_deep(a, nt)
    B = ps.BOX
    seen = np.zeros(nt, bool)
    nxt = S
    for f in ps.frames(run)[::K]:
        s, dt, x = ps.load(f)
        c = np.round(x[:, :3] / DX).astype(int) - lo
        ok = np.all((c >= 0) & (c < shp), axis=1)
        dp = np.zeros(len(x), bool)
        dp[ok] = deep[tuple(c[ok].T)]
        now = dp & ~inwall
        seen |= now
        t = s * dt
        if t >= nxt - 1e-9:
            X, Y, Z = x[:, 0], x[:, 1], x[:, 2]
            out = ~((X >= B[0][0]) & (X <= B[0][1]) & (Y >= B[1][0]) & (Y <= B[1][1]) & (Z >= B[2][0]) & (Z <= B[2][1]))
            print('t=%6.2f  ever entered a static wall %5d  in one now %4d  out of the box %5d (born in a wall %d)'
                  % (t, seen.sum(), now.sum(), out.sum(), (out & inwall).sum()))
            nxt += S


def main():
    deck = sys.argv[1]
    a, nt, inwall, sandwiched = classify(deck)
    xyz = a[:nt, :3]
    print('deck %s: %d fluid sites, %d not face-connected to the water (%.1f %%), '
          '%d of those sandwiched wall-fluid-wall'
          % (os.path.basename(deck), nt, inwall.sum(), 100.0 * inwall.mean(), (inwall & sandwiched).sum()))
    w = xyz[inwall]
    R = np.hypot(w[:, 0] - 0.02, w[:, 2] + 0.36)          # pump_v6 regions
    reg = np.where(w[:, 2] > -0.16, 'riser, out pipe, upper tank',
          np.where(w[:, 0] < -0.10, 'suction pipe (straight)',
          np.where((R < 0.20) & (w[:, 1] >= 0.145), 'casing, volute', 'suction bend')))
    for r in np.unique(reg):
        m = reg == r
        print('   %-28s %5d' % (r, m.sum()))
    args = sys.argv[2:]
    if args[:1] == ['--series']:
        series(deck, a, nt, inwall, args[1], int(args[2]), float(args[3]))
        return
    if args[:1] == ['--xyz']:
        q = np.array([float(v) for v in args[1].split(',')])
        d1, i1 = cKDTree(w).query(q)
        d2, _ = cKDTree(xyz[~inwall]).query(q)
        print('(%s): nearest in-wall site %.1f mm at (%.3f %.3f %.3f); nearest water site %.1f mm'
              % (args[1], d1 * 1e3, *w[i1], d2 * 1e3))
        return
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pumpstat as ps
    B = ps.BOX
    for run in args:
        fs = ps.frames(run)
        _, _, a0 = ps.load(fs[0])
        s, dt, x = ps.load(fs[-1])
        disp = np.linalg.norm(x[:, :3] - a0[:, :3], axis=1)
        X, Y, Z, p = x.T
        out = ~((X >= B[0][0]) & (X <= B[0][1]) & (Y >= B[1][0]) & (Y <= B[1][1]) & (Z >= B[2][0]) & (Z <= B[2][1]))
        t = inwall
        print('%s t=%.2f: in-wall particles moved >1 dx %d, >5 dx %d; p50 %.1f kPa, max %.0f kPa; '
              'left the box %d, of which born in a wall %d'
              % (run, s * dt, (disp[t] > DX).sum(), (disp[t] > 5 * DX).sum(), np.median(p[t]) / 1e3,
                 p[t].max() / 1e3, out.sum(), (out & t).sum()))
        entries(ps, run, a, nt, inwall)


if __name__ == '__main__':
    main()
