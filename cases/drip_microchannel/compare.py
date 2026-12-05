#!/usr/bin/env python3
"""Compare the wall-BC variants of the drip micro-channel case.

    python cases/drip_microchannel/compare.py <adami-run> <legacy-run> --png out.png

Left : time-averaged u(z) in the duct against the square-duct parabola.
Right: Q against the driving head, against the ideal square-duct line.
"""

import argparse
import glob
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import post as P  # noqa: E402


def frames(run_dir):
    out = []
    for p in glob.glob(os.path.join(run_dir, "result*.sphbin")):
        m = re.search(r"result(\d+)\.sphbin$", os.path.basename(p))
        if m:
            out.append((int(m.group(1)), p))
    out.sort()
    return [p for _, p in out]


def avg_profile(run_dir, t_min=0.15, nb=8):
    """Average u_z(z) (and u by symmetry u_y(y)) over all frame pairs after t_min."""
    fs = frames(run_dir)
    acc_z = [[] for _ in range(nb + 1)]
    acc_y = [[] for _ in range(nb + 1)]
    dt = None
    for i in range(len(fs) - 1):
        a0, nt0, s0, dt = P.load_frame(fs[i])
        a1, nt1, s1, _ = P.load_frame(fs[i + 1])
        if s0 * dt < t_min:
            continue
        f0, f1 = a0[:nt0], a1[:nt1]
        vx = (f1[:, 0] - f0[:, 0]) / ((s1 - s0) * dt)
        m = P.duct_mask(f1)
        iz = np.rint((f1[m, 2] - P.Z_DUCT0) / P.DP).astype(int)
        iy = np.rint((f1[m, 1] - P.Y_DUCT0) / P.DP).astype(int)
        for k, v in zip(iz, vx[m]):
            if 0 <= k <= nb:
                acc_z[k].append(v)
        for k, v in zip(iy, vx[m]):
            if 0 <= k <= nb:
                acc_y[k].append(v)
    uz = np.array([np.mean(v) if v else np.nan for v in acc_z])
    uy = np.array([np.mean(v) if v else np.nan for v in acc_y])
    return uz, uy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adami")
    ap.add_argument("legacy")
    ap.add_argument("--png", required=True)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    uz_a, uy_a = avg_profile(a.adami)
    uz_l, uy_l = avg_profile(a.legacy)
    res_a = P.analyse(a.adami, 0.12)
    res_l = P.analyse(a.legacy, 0.12)

    nb = len(uz_a) - 1
    s = np.arange(nb + 1) / nb

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))

    # ---- profile ----
    b = ax[0]
    b.plot(s, uz_a / np.nanmean(uz_a), "o-", ms=5, label="adami (no-slip ghost)")
    b.plot(s, uz_l / np.nanmean(uz_l), "s-", ms=5, label="legacy (mirror)")
    zz = np.linspace(0, 1, 80)
    # exact shape along the mid-height cut, normalised by its own mean
    yy = np.linspace(P.Y_DUCT0, P.Y_DUCT1, 80)
    ex = P.duct_profile(np.full_like(zz, 0.5 * (P.Y_DUCT0 + P.Y_DUCT1)),
                        P.Z_DUCT0 + zz * (P.Z_DUCT1 - P.Z_DUCT0), 1.0)
    b.plot(zz, ex / ex.mean(), "k--", lw=1.4, label="square duct (exact)")
    b.set_xlabel("wall-normal distance / a")
    b.set_ylabel("$u / u_{mean}$")
    b.set_title("(a) time-averaged velocity profile")
    b.legend(fontsize=8)
    b.grid(alpha=0.3)

    # ---- Q vs head ----
    b = ax[1]
    hh = np.linspace(0, 13, 50) * 1e-3
    qq = P.DUCT_C * P.A_DUCT ** 4 * (P.RHO0 * P.G * hh / P.L_DUCT) / P.MU
    b.plot(hh * 1e3, qq * 1e9, "k--", lw=1.4, label="ideal square duct $\\rho g h/L$")
    for res, lab, mk in ((res_a, "adami", "o"), (res_l, "legacy", "s")):
        k = res["keep"] & np.isfinite(res["Q"])
        b.plot(res["h"][k] * 1e3, res["Q"][k] * 1e9, mk + "-", ms=3, lw=0.9, label=lab)
    b.set_xlabel("head h [mm]")
    b.set_ylabel("Q [uL/s]")
    b.set_title("(b) discharge characteristic")
    b.legend(fontsize=8)
    b.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(a.png, dpi=140)
    print("wrote %s" % a.png)
    for res, lab in ((res_a, "adami"), (res_l, "legacy")):
        k = res["keep"] & np.isfinite(res["Q"]) & np.isfinite(res["dpdx"])
        g_th = res["Q"][k] * P.MU / (P.DUCT_C * P.A_DUCT ** 4)
        print("%-7s Q/Q_th median %.2f | u_wall/u_mean %.2f | frames %d"
              % (lab, np.median(res["Q"][k] / res["phi"][k]),
                 (uz_a if lab == "adami" else uz_l)[0] /
                 (uz_a if lab == "adami" else uz_l).mean(), k.sum()))


if __name__ == "__main__":
    sys.exit(main())
