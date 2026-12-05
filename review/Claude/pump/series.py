#!/usr/bin/env python3
"""Per-frame time series of a pump_v6 run, for long runs: the pumpstat regions
plus both pool levels, the vapour volume of the [cav] reports and the torque.

Pool level: median over 1 cm x-y columns of the highest particle in each
column (lower tank away from the suction stub, upper tank interior), so a
few splashes do not move it.

Flows (L/s, net, over the interval since the previous row; every frame is read
so that no crossing is missed, and records keep their order, so index =
identity): q_mouth from the lower tank into the suction stub, q_riser from the
pump into the upper tank, q_return into the lower tank from the return pipe.
surf_mouth: 98th percentile of z over the mouth (x -0.335..-0.30, y over the
bore); the bore top is z = -0.330.  bore_npct: particles in the straight bore
(x -0.25..-0.06, r < 0.027) as % of t = 0, i.e. the number density there.
dense_lower: top of the dense water in the lower pool (x -0.545..-0.30): the
highest 1 cm layer whose particles average >= 30 neighbours within 1 cm (33 in
bulk water).  Under a clean surface it runs ~2.5 cm below the surface; a loose
layer on the pool (review C38) shows as a larger gap.

usage: series.py <rundir> <out.csv> [--every K]"""
import csv, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pumpstat as ps
from scipy.spatial import cKDTree


def top_level(x, y, z, sel, cell=0.01):
    if not sel.any():
        return np.nan
    ix = np.floor(x[sel] / cell).astype(int)
    iy = np.floor(y[sel] / cell).astype(int)
    key = ix * 100000 + iy
    order = np.lexsort((z[sel], key))
    k, zz = key[order], z[sel][order]
    last = np.r_[k[1:] != k[:-1], True]
    return float(np.median(zz[last]))


def flow_sets(x, y, z):
    rp = np.hypot(y - 0.075, z + 0.36)
    pipe = (((x >= -0.29) & (x < 0.06) & (rp < 0.03))
            | ((x >= -0.18) & (x < 0.06) & (y < 0.145) & (z < -0.25)))
    R = np.hypot(x - 0.02, z + 0.36)
    pump = (((R < 0.20) & (y >= 0.145) & (z < -0.16))
            | ((x > 0.045) & (x < 0.145) & (z >= -0.16) & (z < 0.06)))
    upper = (x > -0.14) & (x < 0.24) & (z > 0.06)
    lower = (x < -0.18) & (z < 0.0) & ~pipe
    return pipe, pump, upper, lower


def dense_top(a):
    x, y, z = a[:, 0], a[:, 1], a[:, 2]
    m = (x > -0.545) & (x < -0.30) & (y > 0.04) & (y < 0.26) & (z > -0.45) & (z < -0.20)
    if m.sum() < 100:
        return np.nan
    nb = cKDTree(a[:, :3]).query_ball_point(a[m, :3], 0.0101, return_length=True)
    o = np.argsort(z[m])
    zz, cs = z[m][o], np.r_[0, np.cumsum(nb[o])]
    zc = np.arange(-0.44, -0.20, 0.001)                 # 1 cm layers [zc, zc + 0.01), 1 mm apart
    lo, hi = np.searchsorted(zz, zc), np.searchsorted(zz, zc + 0.01)
    n = hi - lo
    mean = np.where(n > 10, (cs[hi] - cs[lo]) / np.maximum(n, 1), 0.0)
    ok = np.where(mean >= 30)[0]
    return float(zc[ok[-1]] + 0.01) if ok.size else np.nan


def log_series(path):
    cav, tq, k = [], [], 0
    for l in open(path):
        m = re.match(r'\[cav\] step (\d+):.* ([\d.]+) vapour \(([\d.]+) L\)', l)
        if m:
            cav.append((int(m.group(1)), float(m.group(3))))
        m = re.match(r'T=\s*(\d+)', l)
        if m:
            k = int(m.group(1))
        m = re.match(r'\[rotor\] mean torque=(\S+)', l)
        if m:
            tq.append((k * 500, float(m.group(1))))
    return cav, tq


def main():
    d, out = sys.argv[1], sys.argv[2]
    every = int(sys.argv[sys.argv.index('--every') + 1]) if '--every' in sys.argv else 1
    fs = ps.frames(d)
    cav, tq = log_series(os.path.join(d, 'log.txt'))
    cs = np.array([c[0] for c in cav]) if cav else np.zeros(0)
    ts = np.array([q[0] for q in tq]) if tq else np.zeros(0)
    _, _, a0 = ps.load(fs[0])
    r0 = ps.regions(*a0[:, :3].T)
    n0 = r0['casing'].sum()
    x0, y0, z0 = a0[:, 0], a0[:, 1], a0[:, 2]
    bore = lambda x, y, z: (x > -0.25) & (x < -0.06) & (np.hypot(y - 0.075, z + 0.36) < 0.027)
    nb0 = bore(x0, y0, z0).sum()
    B = ps.BOX
    rows = []
    prev = None
    sets_prev, acc, t_acc = None, np.zeros(3), 0.0
    for kf, f in enumerate(fs):
        step, dt, a = ps.load(f)
        x, y, z, p = a.T
        sets = flow_sets(x, y, z)
        if sets_prev is not None:
            pp, pu, up, lo = sets_prev
            cp, cu, cu2, cl = sets
            acc += [(cp & lo).sum() - (pp & cl).sum(),
                    (cu2 & pu).sum() - (up & cu).sum(),
                    (cl & ~lo & ~pp).sum() - (lo & ~cl & ~cp).sum()]
            t_acc += (step - step_prev) * dt
        sets_prev, step_prev = sets, step
        if kf % every:
            continue
        r = ps.regions(x, y, z)
        out_ = ~((x >= B[0][0]) & (x <= B[0][1]) & (y >= B[1][0]) & (y <= B[1][1]) & (z >= B[2][0]) & (z <= B[2][1]))
        low = (x > -0.53) & (x < -0.32) & (y > 0.04) & (y < 0.26) & (z < -0.05) & (z > -0.47)
        upp = (x > -0.12) & (x < 0.22) & (y > 0.04) & (y < 0.26) & (z > 0.075) & (z < 0.32)
        i = np.searchsorted(cs, step, side='right') - 1
        vap = cav[i][1] if i >= 0 else np.nan
        # torque: mean of the prints since the previous frame
        lo = prev if prev is not None else -1
        m = (ts > lo) & (ts <= step)
        tqm = float(np.mean([tq[j][1] for j in np.where(m)[0]])) if m.any() else np.nan
        rows.append(dict(t=step * dt, impeller_pct=100.0 * r['casing'].sum() / n0,
                         eye_p10=ps.pct(p[r['eye']], 10), eye_p50=ps.pct(p[r['eye']], 50),
                         L_lower=r['lower'].sum() * ps.VOL_L, L_upper=r['upper'].sum() * ps.VOL_L,
                         L_suction=r['suction'].sum() * ps.VOL_L, L_pump=r['pump'].sum() * ps.VOL_L,
                         L_riser=r['riser'].sum() * ps.VOL_L,
                         level_lower=top_level(x, y, z, low), level_upper=top_level(x, y, z, upp),
                         vapour_L=vap, torque=tqm, n_out=int(out_.sum()), pmax_kPa=p.max() / 1e3))
        q = acc * ps.VOL_L / t_acc if t_acc > 0 else np.full(3, np.nan)
        w = (x > -0.335) & (x < -0.30) & (y > 0.045) & (y < 0.105) & (z > -0.40) & (z < -0.15)
        rows[-1].update(q_mouth=float(q[0]), q_riser=float(q[1]), q_return=float(q[2]),
                        surf_mouth=float(np.percentile(z[w], 98)) if w.sum() > 20 else np.nan,
                        bore_npct=100.0 * bore(x, y, z).sum() / nb0,
                        dense_lower=dense_top(a))
        acc, t_acc = np.zeros(3), 0.0
        prev = step
    with open(out, 'w', newline='') as g:
        w = csv.DictWriter(g, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: (('%.6g' % v) if isinstance(v, float) else v) for k, v in row.items()})


if __name__ == '__main__':
    main()
