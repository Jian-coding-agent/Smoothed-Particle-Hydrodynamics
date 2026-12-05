#!/usr/bin/env python3
"""Every particle that left the pump_v6 box (pumpstat.BOX) during a run, by route:
  C36 in-wall  born on a fluid site inside a wall (inwall.classify), wherever it left
  C34 gap      last inside the upper tank, and left it through the gap above the
               return pipe in the tank's left wall (within 5 cm of the pipe inlet,
               outside its bore)
  other        everything else: where it was in the frame before it left the box
Also the time each one left.  Frames are read in order, so the route is found
from positions only.  usage: escapes.py <deck.sphbin> <rundir>"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pumpstat as ps
import inwall as iw

A0 = np.array([-0.125, 0.12, 0.28])              # return pipe inlet (make_pump_v6.RET)
A1 = np.array([-0.49, 0.12, -0.085])
U = (A1 - A0) / np.linalg.norm(A1 - A0)


def inbox(a):
    B = ps.BOX
    return np.all([(a[:, i] >= B[i][0]) & (a[:, i] <= B[i][1]) for i in range(3)], axis=0)


def in_upper(a):
    x, y, z = a[:, 0], a[:, 1], a[:, 2]
    return (x > -0.125) & (x < 0.225) & (y > 0.035) & (y < 0.265) & (z > 0.075) & (z < 0.305)


def main():
    deck, run = sys.argv[1], sys.argv[2]
    _, nt, inwall, _ = iw.classify(deck)
    fs = ps.frames(run)
    last_up = np.full(nt, -1)                   # frame index last seen in the upper tank
    gap = np.zeros(nt, bool)                    # seen outside the bore near the inlet after that
    left_t = np.full(nt, np.nan)
    before = np.zeros((nt, 3))
    prev_in = None
    for k, f in enumerate(fs):
        s, dt, a = ps.load(f)
        x = a[:, :3]
        up = in_upper(x)
        last_up[up] = k
        gap[up] = False
        d = x - A0
        sa = d @ U
        rad = np.linalg.norm(d - np.outer(sa, U), axis=1)
        near = (sa > -0.03) & (sa < 0.05) & (rad > 0.025) & ~up & (last_up >= 0)
        gap |= near
        cur_in = inbox(x)
        if prev_in is not None:
            new = prev_in & ~cur_in & np.isnan(left_t)
            left_t[new] = s * dt
            before[new] = prev_x[new]
        prev_in, prev_x = cur_in, x
    out = ~np.isnan(left_t)
    route = np.where(inwall & out, 'C36 in-wall', np.where(out & gap, 'C34 gap', np.where(out, 'other', '')))
    t_end = ps.load(fs[-1])[0] * ps.load(fs[-1])[1]
    print('%s: %d particles left the box by t = %.2f' % (run, out.sum(), t_end))
    for r in ['C36 in-wall', 'C34 gap', 'other']:
        m = route == r
        if not m.any():
            continue
        tt = left_t[m]
        print('  %-12s %5d   left between %.2f and %.2f s; per 5 s: %s'
              % (r, m.sum(), tt.min(), tt.max(),
                 ' '.join('%d' % v for v in np.histogram(tt, bins=np.arange(0, t_end + 5, 5))[0])))
        if r == 'other':
            b = before[m]
            R = np.hypot(b[:, 0] - 0.02, b[:, 2] + 0.36)
            where = np.where(b[:, 1] > 0.233, 'behind the casing (y > 0.233)',
                    np.where(b[:, 2] > 0.0, 'above z = 0', np.where(R < 0.25, 'near the pump', 'elsewhere')))
            for w in np.unique(where):
                print('      %-32s %4d' % (w, (where == w).sum()))


if __name__ == '__main__':
    main()
