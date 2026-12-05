#!/usr/bin/env python3
"""One row per (run, time): the pump_v6 metrics that matter, plus the torque.
usage: table.py t1,t2,... run1 run2 ...   (times in s; the frame nearest each)
Q_suc: suction-pipe flow from the mean x-velocity of the straight section to
the next frame (bore 60 mm); torque: mean of the "[rotor] mean torque" prints
(one per 500 steps, after each "T=" line) in the 0.1 s before t."""
import sys, os, re, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pumpstat as ps
from scipy.spatial import cKDTree
A_BORE = np.pi * 0.03 ** 2
times = [float(v) for v in sys.argv[1].split(',')]
runs = sys.argv[2:]
def torque(run, t, dt):
    tq, k = [], 0
    for line in open(os.path.join(run, 'log.txt')):
        m = re.match(r'T=\s*(\d+)', line)
        if m: k = int(m.group(1)); continue
        m = re.match(r'\[rotor\] mean torque=(\S+)', line)
        if m and t - 0.1 < k * 500 * dt <= t + 1e-9: tq.append(float(m.group(1)))
    return np.mean(tq) if tq else np.nan
print('%-9s %5s %8s %8s %7s %7s %8s %8s %8s %7s %6s %6s %7s' % ('run', 't', 'L_pump', 'n_casing', 'eye_p10', 'eye_p50',
      'Q_suc', 'dL_upper', 'dL_lower', 'torque', 'n_out', 'orphan', 'casing'))
for run in runs:
    fs = ps.frames(run)
    steps = [int(os.path.basename(f)[6:-7]) for f in fs]
    _, _, a0 = ps.load(fs[0]); r0 = ps.regions(*a0[:, :3].T)
    for t in times:
        s, dt, _ = ps.load(fs[1])
        k = int(round(t / ((s * dt) if s else 0.01)))
        if k >= len(fs) - 1: continue
        step, dt, a = ps.load(fs[k]); _, _, b = ps.load(fs[k + 1]); st2 = ps.load(fs[k + 1])[0]
        x, y, z, p = a.T; r = ps.regions(x, y, z)
        m = r['suc_straight']; vx = np.mean((b[m, 0] - x[m]) / ((st2 - step) * dt)) if m.any() else np.nan
        tree = cKDTree(a[:, :3]); cnt = tree.query_ball_point(a[:, :3], 3 * ps.DXP, return_length=True)
        out = ~((x >= ps.BOX[0][0]) & (x <= ps.BOX[0][1]) & (y >= ps.BOX[1][0]) & (y <= ps.BOX[1][1]) & (z >= ps.BOX[2][0]) & (z <= ps.BOX[2][1]))
        print('%-9s %5.2f %8.3f %8d %7.1f %7.1f %8.2f %8.3f %8.3f %7.2f %6d %6d %7.1f' % (os.path.basename(run.rstrip('/')), step * dt,
              r['pump'].sum() * ps.VOL_L, r['casing'].sum(), ps.pct(p[r['eye']], 10), ps.pct(p[r['eye']], 50),
              vx * A_BORE * 1000, (r['upper'].sum() - r0['upper'].sum()) * ps.VOL_L, (r['lower'].sum() - r0['lower'].sum()) * ps.VOL_L,
              torque(run, step * dt, dt), out.sum(), (cnt <= 1).sum(), ps.pct(p[r['casing']], 50)))
