#!/usr/bin/env python3
"""Post-processing for the chi (toothed micro-channel) case.

    python cases/drip_microchannel/chi/post.py _runs/chi_flow --png out.png

Reports the discharge from the tank volume, the head, the pressure along the
channel and the velocity field, and compares the measured resistance with the
*smooth* rectangular duct of the same 0.8 x 0.7 mm section -- the difference is
what the eight side cavities add.
"""

import argparse
import glob
import math
import os
import re
import struct
import sys

import numpy as np

DP = 1e-4
RHO = 1000.0
MU = 1e-3
G = 9.8
A_DUCT = 0.8e-3          # y width
B_DUCT = 0.55e-3         # z depth (the STEP part is 0.55 mm thick)
L_DUCT = 28.3e-3
X0, X1 = -0.0133, 0.0150
X_TANK = -0.0134
X_TRAY = 0.0151


def smooth_duct_Q_factor(a, b, nmax=199):
    """Q = K * (dp/dx) / mu for a rectangular duct (a >= b)."""
    if b > a:
        a, b = b, a
    s = sum(math.tanh(n * math.pi * a / (2 * b)) / n ** 5
            for n in range(1, nmax + 1, 2))
    return a * b ** 3 / 12.0 * (1.0 - 192.0 * b / (math.pi ** 5 * a) * s)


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


def duct_mask(f):
    return ((f[:, 0] > X0 - 0.5 * DP) & (f[:, 0] < X1 + 0.5 * DP)
            & (f[:, 1] > 0.0103) & (f[:, 1] < 0.0125) & (f[:, 2] < 0.0032))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--png", default=None)
    ap.add_argument("--discard", type=float, default=0.10)
    a = ap.parse_args()

    K = smooth_duct_Q_factor(A_DUCT, B_DUCT)
    R_smooth = MU * L_DUCT / K
    print("smooth 0.8 x 0.55 mm duct : K = %.4e m^4/Pa/s, R = %.3e Pa.s/m3"
          % (K, R_smooth))

    fs = frames(a.run)
    t, h, Q, nch, pt = [], [], [], [], []
    px, pp = [], []
    prev = None
    for p in fs:
        arr, nt, step, dt = load(p)
        f = arr[:nt]
        tank = f[f[:, 0] < X_TANK + 0.5 * DP]
        du = f[duct_mask(f)]
        t.append(step * dt)
        h.append(len(tank) * DP ** 3 / (2.0e-3 ** 2))
        nch.append(len(du))
        if len(du) > 100:
            xb = np.arange(math.floor(X0 / 1e-3), math.ceil(X1 / 1e-3)) * 1e-3
            xs = 0.5 * (xb[1:] + xb[:-1])
            pm = [du[(du[:, 0] >= xb[i]) & (du[:, 0] < xb[i + 1]), 3].mean()
                  for i in range(len(xs))]
            px.append(xs)
            pp.append(pm)
            pt.append(np.mean(du[:, 3]))
        else:
            px.append(None)
            pp.append(None)
            pt.append(np.nan)
        if prev is not None:
            v = (f[:nt, 0] - prev[0][:nt, 0]) / ((step - prev[2]) * dt)
            Q.append(float(np.median(v[duct_mask(f)])) if len(du) else np.nan)
        else:
            Q.append(np.nan)
        prev = (arr, nt, step)

    t = np.asarray(t); h = np.asarray(h); Q = np.asarray(Q)
    # Q from the tank volume is cleaner than from the instantaneous velocity
    V = np.asarray(h) * (2.0e-3 ** 2)
    Qt = np.full_like(t, np.nan)
    Qt[1:-1] = -(V[2:] - V[:-2]) / (t[2:] - t[:-2])
    keep = t >= a.discard

    print("\n   t [s]    h [mm]   Q [uL/s]   Q/Q_smooth   p_in [Pa]  dp/dx [Pa/mm]")
    for i in range(len(t)):
        if not keep[i] or not np.isfinite(Qt[i]):
            continue
        Qs = h[i] * RHO * G / R_smooth
        g = (pp[i][2] - pp[i][-3]) / (px[i][-3] - px[i][2]) if pp[i] else np.nan
        print("%8.3f  %8.2f  %9.2f  %11.3f  %9.1f  %11.2f"
              % (t[i], h[i] * 1e3, Qt[i] * 1e9, Qt[i] / Qs, pt[i], -g / 1e3))

    ok = keep & np.isfinite(Qt)
    if ok.sum():
        print("\nlate mean: h = %.2f mm, Q = %.1f uL/s, Q/Q_smooth = %.2f"
              % (h[ok].mean() * 1e3, Qt[ok].mean() * 1e9,
                 (Qt[ok] / (h[ok] * RHO * G / R_smooth)).mean()))

    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
        ax[0].plot(t[ok], Qt[ok] * 1e9, "o-", ms=3)
        ax[0].set_xlabel("t [s]"); ax[0].set_ylabel("Q [uL/s]")
        ax[0].set_title("discharge (from the tank)")
        ax[0].grid(alpha=.3)
        i = int(np.argmax(keep))
        ax[1].plot(px[-1] * 1e3, pp[-1], "o-", ms=3)
        ax[1].set_xlabel("x [mm]"); ax[1].set_ylabel("p [Pa]")
        ax[1].set_title("pressure along the channel, t = %.2f s" % t[-1])
        ax[1].grid(alpha=.3)
        arr, nt, step, dt = load(fs[-1])
        f = arr[:nt]
        ax[2].scatter(f[duct_mask(f), 0] * 1e3, f[duct_mask(f), 1] * 1e3,
                      c=f[duct_mask(f), 3], s=1.0, cmap="viridis")
        ax[2].set_aspect("equal"); ax[2].set_xlabel("x [mm]"); ax[2].set_ylabel("y [mm]")
        ax[2].set_title("plan view, coloured by p")
        fig.tight_layout(); fig.savefig(a.png, dpi=140)
        print("wrote %s" % a.png)


if __name__ == "__main__":
    sys.exit(main())
