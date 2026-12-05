#!/usr/bin/env python3
"""Report the piston-driven high-pressure runs (chi scaled to the paper's size).

    python cases/drip_microchannel/chi/post_hi.py _runs/hi_base _runs/hi_narrow ...

For each run: discharge from the section flux, pressure drop from the plenum to
the channel exit, loss coefficient K = 2 dp / (rho U^2), and the discharge the
same geometry would pass at 100 kPa (dp ~ Q^2, the regime the manuscript's
depth-averaged model assumes).
"""

import glob
import os
import re
import struct
import sys

import numpy as np

RHO = 1000.0
L = 24.5e-3


def load(path):
    with open(path, "rb") as f:
        head = f.read(128)
        num, ntotal, solnum, nf, step, flags = struct.unpack("<6I", head[16:40])
        hsml, dt = struct.unpack("<2d", head[40:56])
        body = np.frombuffer(f.read(), dtype="<f4" if flags & 4 else "<f8", count=num * 4)
    return body.reshape(num, 4).astype(np.float64), ntotal, step, dt


def frames(run):
    out = []
    for p in glob.glob(os.path.join(run, "result*.sphbin")):
        m = re.search(r"result(\d+)\.sphbin$", os.path.basename(p))
        if m:
            out.append((int(m.group(1)), p))
    out.sort()
    return [p for _, p in out]


def measure(run, xs=0.012):
    fs = frames(run)
    a1, nt, s1, dt = load(fs[-1])
    a0, _, s0, _ = load(fs[-2])
    f, f0 = a1[:nt], a0[:nt]
    vx = (f[:, 0] - f0[:, 0]) / ((s1 - s0) * dt)
    duct = (np.abs(f[:, 1]) < 0.00045) & (f[:, 2] > -0.5e-4) & (f[:, 2] < 0.7e-3)
    m = duct & (np.abs(f[:, 0] - xs) < 0.55e-4)
    ncell = max(int(m.sum()), 1)
    Q = float((vx[m] * 1e-12).sum() / 1e-4)
    area = ncell * 1e-8                       # cell cross-section
    U = Q / area if area > 0 else np.nan
    p_in = f[(f[:, 0] < -0.001), 3].mean()
    p_out = f[duct & (f[:, 0] > L - 1.5e-3), 3].mean()
    dp = p_in - p_out
    K = 2 * dp / (RHO * U * U) if U > 0 else np.nan
    q100 = Q * np.sqrt(1e5 / dp) if dp > 0 else np.nan
    return dict(run=run, t=s1 * dt, Q=Q, U=U, area=area, p_in=p_in, p_out=p_out,
                dp=dp, K=K, q100=q100, p_max=f[:, 3].max(), ncell=ncell)


def main():
    runs = sys.argv[1:] or ["_runs/hi_base"]
    rows = [measure(r) for r in runs]
    print("%-16s %7s %8s %8s %9s %9s %9s %8s" %
          ("run", "t [ms]", "Q [uL/s]", "U [m/s]", "dp [kPa]", "K", "Q@100k", "pmax"))
    for r in rows:
        print("%-16s %7.2f %8.2f %8.3f %9.1f %9.0f %9.2f %8.0f" %
              (os.path.basename(r["run"]), r["t"] * 1e3, r["Q"] * 1e9, r["U"],
               r["dp"] / 1e3, r["K"], r["q100"] * 1e9, r["p_max"] / 1e3))
    if len(rows) > 1:
        base = rows[0]
        print("\n%-16s %10s %10s" % ("run", "Q/Q_base", "K/K_base"))
        for r in rows:
            print("%-16s %10.3f %10.3f" %
                  (os.path.basename(r["run"]), r["Q"] / base["Q"], r["K"] / base["K"]))


if __name__ == "__main__":
    main()
