#!/usr/bin/env python3
"""Settling height and cavity pressure of the barometer column (the -2 kPa runs).

usage: fit_heq.py <p_cav [Pa]> <rundir> [<rundir> ...]

h(t)   column top above the pool surface: the 99th percentile z of the tube
       fluid minus that of the pool away from the tube (x < 0.255 or x > 0.545),
       so both are the top particle layer and the half-layer offsets cancel.
       Particle counts are not used: a column can hold sparse patches
       (continuity density does not see the spacing), which would read as
       missing height.
fit    h_eq + A exp(-t/tau) cos(w t + phi) for t >= 0.4 s; h_eq is compared with
       |p_cav| / (rho g), g = 9.8 as in the solver.
p_int  the cavity pressure seen by the column: a straight line fitted to p(z) in
       the core of the column (0.15 < z < top - 0.03; the slope absorbs the
       column's acceleration) and evaluated half a layer above the top; mean
       and standard deviation over t >= 1 s.
"""
import glob, os, struct, sys
import numpy as np
from scipy.optimize import curve_fit


def load(path):
    with open(path, "rb") as f:
        b = f.read()
    num, nt, sol, nf, step, flags = struct.unpack("<6I", b[16:40])
    a = np.frombuffer(b[128:], dtype=np.float32 if flags & 4 else np.float64).reshape(num, nf)
    return step, a[:nt].astype(np.float64)


def series(d):
    files = sorted(glob.glob(os.path.join(d, "result*.sphbin")),
                   key=lambda f: int(os.path.basename(f)[6:-7]))
    t, h, pi = [], [], []
    for f in files:
        step, a = load(f)
        x, y, z, p = a.T
        tube = (x >= 0.355) & (x <= 0.445) & (z >= 0.10)
        far = (x < 0.255) | (x > 0.545)
        zt, zp = np.percentile(z[tube], 99), np.percentile(z[far], 99)
        core = tube & (x > 0.365) & (x < 0.435) & (z > 0.15) & (z < zt - 0.03)
        pi.append(np.polyval(np.polyfit(z[core], p[core], 1), zt + 0.005) if core.sum() > 50 else np.nan)
        t.append(step * 1e-5)
        h.append(zt - zp)
    return np.array(t), np.array(h), np.array(pi)


def fit(t, h):
    f = lambda t, he, A, tau, w, ph: he + A * np.exp(-t / tau) * np.cos(w * t + ph)
    m = t >= 0.4
    best = None
    for ph0 in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        try:
            p, c = curve_fit(f, t[m], h[m], p0=(h[m].mean(), 0.1, 1.5, 2 * np.pi / 1.45, ph0),
                             maxfev=20000)
        except RuntimeError:
            continue
        r = ((f(t[m], *p) - h[m]) ** 2).sum()
        if best is None or r < best[0]:
            best = (r, p, np.sqrt(np.diag(c)))
    return best[1], best[2]


if __name__ == "__main__":
    pcav = float(sys.argv[1])
    heq = -pcav / (1000.0 * 9.8)
    for d in sys.argv[2:]:
        t, h, pi = series(d)
        p, e = fit(t, h)
        late = t >= 1.0
        print("%-10s h_eq %.4f +- %.4f m (theory %.4f, %+.1f %%), amplitude %.3f m, decay %.2f s, "
              "period %.2f s | p_int %.0f +- %.0f Pa (p_cav %.0f)"
              % (os.path.basename(d.rstrip("/")), p[0], e[0], heq, 100 * (p[0] / heq - 1), abs(p[1]),
                 p[2], 2 * np.pi / p[3], np.nanmean(pi[late]), np.nanstd(pi[late]), pcav))
