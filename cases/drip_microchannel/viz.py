#!/usr/bin/env python3
"""Field views of the drip-micro-channel run (matplotlib only).

    python cases/drip_microchannel/viz.py <run-dir> --png figs/field.png

(a) x-z slice through the middle of the model, coloured by pressure -- the
    hydrostatic column above the inlet chamber and the linear drop along the
    duct.
(b) y-z cross-section of the duct, coloured by the streamwise velocity taken
    from two frames.
(c) p(x) along the duct with the least-squares fit that post.py reports.
"""

import argparse
import glob
import os
import re
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import post as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--png", required=True)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fs = P.frame_files(a.run)
    last, nt, step, dt = P.load_frame(fs[-1])
    prev, _, step0, _ = P.load_frame(fs[-3])
    f = last[:nt]
    vx = (f[:, 0] - prev[:nt, 0]) / ((step - step0) * dt)

    fig = plt.figure(figsize=(14.0, 4.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.45, 1.0], height_ratios=[1, 1])
    ax0 = fig.add_subplot(gs[:, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 1])

    # ---- (a) x-z slice at mid-width ---------------------------------------
    s = np.abs(f[:, 1] - 0.0010) < 0.4 * P.DP
    vmax = np.percentile(f[s, 3], 99.0)
    ax0.scatter(f[s, 0] * 1e3, f[s, 2] * 1e3, c=np.clip(f[s, 3], 0, vmax), s=3.0,
                cmap="viridis", linewidths=0, vmin=0, vmax=vmax)
    ax0.set_aspect("equal")
    ax0.set_xlabel("x [mm]")
    ax0.set_ylabel("z [mm]")
    ax0.set_title("(a) x-z slice at y = 1.0 mm,  t = %.3f s,  coloured by pressure"
                  % (step * dt))
    im = plt.cm.ScalarMappable(cmap="viridis",
                               norm=plt.Normalize(0, vmax))
    cb = fig.colorbar(im, ax=ax0, shrink=0.8)
    cb.set_label("p [Pa]")

    # ---- (b) cross-section ------------------------------------------------
    s = (np.abs(f[:, 0] - 0.0090) < 0.55 * P.DP) & (f[:, 2] < P.Z_DUCT1 + 0.5 * P.DP) \
        & (f[:, 1] > P.Y_DUCT0 - 0.5 * P.DP) & (f[:, 1] < P.Y_DUCT1 + 0.5 * P.DP)
    sc = ax1.scatter(f[s, 1] * 1e3, f[s, 2] * 1e3, c=vx[s], s=60,
                     cmap="inferno", marker="s", edgecolors="none")
    ax1.set_aspect("equal")
    ax1.set_xlabel("y [mm]")
    ax1.set_ylabel("z [mm]")
    ax1.set_title("(b) cross-section at x = 9 mm")
    cb = fig.colorbar(sc, ax=ax1, shrink=0.9)
    cb.set_label("$u_x$ [m/s]")

    # ---- (c) p(x) ---------------------------------------------------------
    d = f[P.duct_mask(f)]
    m = (d[:, 0] > 0.005) & (d[:, 0] < 0.0125)
    k, b = np.polyfit(d[m, 0], d[m, 3], 1)
    ax2.plot(d[:, 0] * 1e3, d[:, 3], ".", ms=1.2, alpha=0.25, color="tab:blue")
    xs = np.array([P.X_DUCT0, P.X_DUCT1])
    ax2.plot(xs * 1e3, k * xs + b, "r-", lw=1.2,
             label="fit %.2f Pa/mm" % (-k / 1e3))
    ax2.set_xlabel("x [mm]")
    ax2.set_ylabel("p [Pa]")
    ax2.set_title("(c) pressure along the duct")
    ax2.legend(fontsize=7, loc="upper right")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(a.png, dpi=150)
    print("wrote %s  (dp/dx = %.2f Pa/mm)" % (a.png, -k / 1e3))


if __name__ == "__main__":
    sys.exit(main())
