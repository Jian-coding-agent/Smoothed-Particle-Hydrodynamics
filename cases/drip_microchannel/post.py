#!/usr/bin/env python3
"""Post-processing for the drip-irrigation micro-channel case.

Reads the 4-field CUDA result frames (x, y, z, p) written by a run of
``cases/drip_microchannel/case.json`` and reports the hydraulic characteristic
of the duct:

    * Q(t)      from the inlet-chamber volume (mass conserving, no local noise)
    * h(t)      the driving head (volume / chamber area)
    * dp/dx     least-squares slope of p(x) over the developed part of the duct
    * u(y,z)    from two frames (the solver writes no velocity)
    * the ratio Q / Q_theory(dpdx) and the implied effective viscosity

usage:
    python cases/drip_microchannel/post.py _runs/drip_microchannel
    python cases/drip_microchannel/post.py <run> --discard 0.10 --png out.png

The result container is the CUDA solver's 4-field SPHBIN: a 128-byte header
(num, ntotal, solnum, nfields, step, flags, hsml, dt, grid) followed by
num * (x, y, z, p), float32 when flags & 4.
"""

import argparse
import glob
import math
import os
import re
import struct
import sys

import numpy as np

# ---------------------------------------------------------------- geometry --
# Keep in sync with cases/drip_microchannel/case.json.
DP = 1.0e-4                     # particle spacing [m]
A_DUCT = 0.8e-3                 # duct side [m]
X_DUCT0, X_DUCT1 = 0.0025, 0.0145
Y_DUCT0, Y_DUCT1 = 0.0006, 0.0014
Z_DUCT0, Z_DUCT1 = 0.0, 0.0008
X_CHAMBER = 0.0020              # chamber inner size (x and y)
A_CHAMBER = (X_CHAMBER + DP) ** 2   # particle-covered area; the lattice spans 21 dp
L_DUCT = X_DUCT1 - X_DUCT0
RHO0 = 1000.0
MU = 1.0e-3                     # water at 20 C [Pa s]
NU = MU / RHO0
G = 9.8


def square_duct_series(nmax=301):
    """(C, u_max/u_mean) of the square duct: Q = C a^4 (dp/dx) / mu."""
    s = 0.0
    umax = 0.0
    for m in range(1, nmax + 1, 2):
        for n in range(1, nmax + 1, 2):
            s += 1.0 / (m * m * n * n * (m * m + n * n))
            umax += ((-1) ** ((m - 1) // 2)) * ((-1) ** ((n - 1) // 2)) / (
                m * n * (m * m + n * n)
            )
    C = 64.0 / math.pi ** 6 * s
    umax *= 16.0 / math.pi ** 4
    return C, umax / C


DUCT_C, DUCT_RATIO = square_duct_series()


def duct_profile(y, z, G_over_mu):
    """Analytical square-duct velocity at (y, z) for a unit pressure gradient."""
    a = A_DUCT
    yy = (np.asarray(y) - Y_DUCT0) / a
    zz = (np.asarray(z) - Z_DUCT0) / a
    u = np.zeros(np.broadcast(yy, zz).shape)
    for m in range(1, 101, 2):
        for n in range(1, 101, 2):
            b = 16.0 / (math.pi ** 4 * m * n * (m * m + n * n))
            u += b * np.sin(m * math.pi * yy) * np.sin(n * math.pi * zz)
    return u * G_over_mu * a * a


# ------------------------------------------------------------------- frames --
def load_frame(path):
    with open(path, "rb") as f:
        head = f.read(128)
        if head[:6] != b"SPHBIN":
            raise ValueError("%s: not a SPHBIN result file" % path)
        num, ntotal, solnum, nf, step, flags = struct.unpack("<6I", head[16:40])
        if nf != 4 or num == 0:
            raise ValueError("%s: %d fields / %d rows, expected 4" % (path, nf, num))
        hsml, dt = struct.unpack("<2d", head[40:56])
        body = np.frombuffer(f.read(), dtype="<f4" if flags & 4 else "<f8",
                             count=num * 4)
    return body.reshape(num, 4).astype(np.float64), ntotal, step, dt


def frame_files(run_dir):
    out = []
    for p in glob.glob(os.path.join(run_dir, "result*.sphbin")):
        m = re.search(r"result(\d+)\.sphbin$", os.path.basename(p))
        if m:
            out.append((int(m.group(1)), p))
    out.sort()
    return [p for _, p in out]


def duct_mask(a):
    return ((a[:, 0] > X_DUCT0 - 0.5 * DP) & (a[:, 0] < X_DUCT1 + 0.5 * DP)
            & (a[:, 1] > Y_DUCT0 - 0.5 * DP) & (a[:, 1] < Y_DUCT1 + 0.5 * DP)
            & (a[:, 2] > Z_DUCT0 - 0.5 * DP) & (a[:, 2] < Z_DUCT1 + 0.5 * DP))


def chamber_mask(a):
    return (a[:, 0] < X_CHAMBER + 0.5 * DP) & (a[:, 2] >= -0.5 * DP)


# ---------------------------------------------------------------- analysis --
def analyse(run_dir, discard=0.0, fit_lo=0.0050, fit_hi=0.0125):
    files = frame_files(run_dir)
    if len(files) < 2:
        sys.exit("need at least two frames in %s" % run_dir)

    t, h, Q, dpdx, pin, pout = [], [], [], [], [], []
    vol = []
    dt_step = None
    for p in files:
        a, ntotal, step, dt = load_frame(p)
        dt_step = dt
        f = a[:ntotal]
        ch = chamber_mask(f)
        du = duct_mask(f)
        v = DP ** 3 * np.ones(len(f))          # m = rho0 dp^3, rho ~ rho0
        vol.append(v[ch].sum())
        t.append(step * dt)
        d = f[du]
        rows = d[(d[:, 0] >= X_DUCT0) & (d[:, 0] <= X_DUCT1)]
        if len(rows) >= 20:
            m = (rows[:, 0] > fit_lo) & (rows[:, 0] < fit_hi)
            if m.sum() >= 10:
                k, b = np.polyfit(rows[m, 0], rows[m, 3], 1)
                dpdx.append(-k)
            else:
                dpdx.append(np.nan)
            pin.append(np.mean(rows[rows[:, 0] < X_DUCT0 + 1.5e-3, 3]))
            pout.append(np.mean(rows[rows[:, 0] > X_DUCT1 - 1.5e-3, 3]))
        else:
            dpdx.append(np.nan)
            pin.append(np.nan)
            pout.append(np.nan)
        h.append(vol[-1] / A_CHAMBER)

    t = np.asarray(t)
    h = np.asarray(h)
    dpdx = np.asarray(dpdx)
    vol = np.asarray(vol)
    Q = np.full(len(t), np.nan)
    Q[1:-1] = -(vol[2:] - vol[:-2]) / (t[2:] - t[:-2])
    if len(t) > 2:
        Q[0] = Q[1]
        Q[-1] = Q[-2]
    phi = DUCT_C * A_DUCT ** 4 * dpdx / MU
    keep = t >= discard
    if keep.sum() < 2:                      # short run / wrong --discard
        keep = np.ones(len(t), dtype=bool)
    return dict(t=t, h=h, Q=Q, dpdx=dpdx, phi=phi, pin=np.asarray(pin),
                pout=np.asarray(pout), keep=keep, files=files, dt=dt_step)


def profile(run_dir, files, i0=-3, i1=-1):
    """u(y,z) in the duct from two frames (indices into the frame list)."""
    a0, nt0, s0, dt = load_frame(files[i0])
    a1, nt1, s1, _ = load_frame(files[i1])
    f0, f1 = a0[:nt0], a1[:nt1]
    dv = (s1 - s0) * dt
    vx = (f1[:, 0] - f0[:, 0]) / dv
    m = duct_mask(f1)
    return f1[m, 1], f1[m, 2], vx[m], dv


def report(res, run_dir):
    t, h, Q, dpdx, phi = res["t"], res["h"], res["Q"], res["dpdx"], res["phi"]
    keep = res["keep"]
    print("run      : %s" % run_dir)
    print("frames   : %d,  t = %.4f .. %.4f s,  dt = %g s"
          % (len(t), t[0], t[-1], res["dt"]))
    print("theory   : Q = %.5f a^4 (dp/dx)/mu ;  u_max/u_mean = %.3f"
          % (DUCT_C, DUCT_RATIO))
    print("duct     : %.1f x %.1f mm,  L = %.1f mm,  dp = %.4f mm" %
          (A_DUCT * 1e3, A_DUCT * 1e3, L_DUCT * 1e3, DP * 1e3))
    print()
    print("   t [s]   h [mm]  Q [uL/s]  Q_th   Q/Q_th   dp/dx[Pa/mm]  dP_th   nu_eff/nu"
          "      Re")
    for i in range(len(t)):
        if not keep[i]:
            continue
        qt = phi[i]
        ratio = Q[i] / qt if (np.isfinite(qt) and qt > 0) else np.nan
        u = Q[i] / A_DUCT ** 2
        re = RHO0 * u * A_DUCT / MU
        # gradient the model should have produced at the measured Q
        g_th = Q[i] * MU / (DUCT_C * A_DUCT ** 4)
        nue = (g_th / dpdx[i]) * NU if (np.isfinite(dpdx[i]) and dpdx[i] > 0) else np.nan
        print("%8.4f %8.3f %9.2f %9.2f %7.3f  %11.2f %8.2f  %10.2f %7.1f"
              % (t[i], h[i] * 1e3, Q[i] * 1e9, qt * 1e9, ratio,
                 dpdx[i] / 1e3, g_th / 1e3, nue / NU, re))
    late = keep & np.isfinite(dpdx)
    if late.sum() > 3:
        print()
        print("[late-time summary, t >= %.3f s, %d frames]" % (t[keep][0], late.sum()))
        print("  measured Q      : %.1f .. %.1f uL/s" % (Q[late].min() * 1e9, Q[late].max() * 1e9))
        print("  Q / Q_theory    : median %.3f  (range %.3f .. %.3f)"
              % (np.nanmedian(Q[late] / phi[late]),
                 np.nanmin(Q[late] / phi[late]), np.nanmax(Q[late] / phi[late])))
        g_th = Q[late] * MU / (DUCT_C * A_DUCT ** 4)
        print("  nu_eff / nu     : median %.2f  (range %.2f .. %.2f)"
              % (np.nanmedian(g_th / dpdx[late]),
                 np.nanmin(g_th / dpdx[late]), np.nanmax(g_th / dpdx[late])))


def avg_profile(run_dir, files, t_min=0.15, nb=8):
    """Time-averaged u_z(z) in the duct, binned on the particle lattice."""
    acc = [[] for _ in range(nb + 1)]
    dt = None
    for i in range(len(files) - 1):
        a0, nt0, s0, dt = load_frame(files[i])
        a1, nt1, s1, _ = load_frame(files[i + 1])
        if s0 * dt < t_min:
            continue
        f0, f1 = a0[:nt0], a1[:nt1]
        vx = (f1[:, 0] - f0[:, 0]) / ((s1 - s0) * dt)
        m = duct_mask(f1)
        iz = np.rint((f1[m, 2] - Z_DUCT0) / DP).astype(int)
        for k, v in zip(iz, vx[m]):
            if 0 <= k <= nb:
                acc[k].append(v)
    return np.array([np.mean(v) if v else np.nan for v in acc])


def make_png(res, run_dir, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, h, Q, dpdx, phi, keep = (res["t"], res["h"], res["Q"], res["dpdx"],
                                res["phi"], res["keep"])

    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))

    # (a) discharge characteristic
    a = ax[0, 0]
    a.plot(phi[keep] * 1e9, Q[keep] * 1e9, "o-", ms=3, lw=0.8,
           label="SPH (Q from the chamber)")
    lim = np.array([0, np.nanmax(phi[keep]) * 1.05e9])
    a.plot(lim, lim, "k--", lw=1, label="square-duct Poiseuille")
    a.set_xlabel("Q implied by the measured $dp/dx$  [uL/s]")
    a.set_ylabel("Q from the chamber volume  [uL/s]")
    a.set_title("(a) discharge vs friction gradient")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)

    # (b) Q against the head
    a = ax[0, 1]
    a.plot(t[keep], h[keep] * 1e3, "b-", label="head $h$")
    a.set_xlabel("t [s]")
    a.set_ylabel("head [mm]", color="b")
    a2 = a.twinx()
    a2.plot(t[keep], Q[keep] * 1e9, "r-", label="Q")
    a2.set_ylabel("Q [uL/s]", color="r")
    a.set_title("(b) draining head and discharge")
    a.grid(alpha=0.3)

    # (c) dp/dx
    a = ax[1, 0]
    a.plot(t[keep], dpdx[keep] / 1e3, "o-", ms=3, label="measured")
    a.plot(t[keep], phi[keep] * MU / (DUCT_C * A_DUCT ** 4) / 1e3, "k--",
           label="Poiseuille at the measured Q")
    a.set_xlabel("t [s]")
    a.set_ylabel("$dp/dx$ [Pa/mm]")
    a.set_title("(c) streamwise pressure gradient")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)

    # (d) profile
    a = ax[1, 1]
    uz = avg_profile(run_dir, res["files"], t_min=max(0.15, t[keep][0]))
    s = np.arange(len(uz)) / (len(uz) - 1)
    vmean = np.nanmean(uz)
    a.plot(s, uz / vmean, "o-", ms=5, label="SPH (time-averaged)")
    W = A_DUCT
    G_over_mu = np.nanmean(dpdx[keep][-3:]) / MU
    zz = np.linspace(Z_DUCT0, Z_DUCT1, 60)
    ua = duct_profile(np.full_like(zz, 0.5 * (Y_DUCT0 + Y_DUCT1)), zz, G_over_mu)
    a.plot((zz - Z_DUCT0) / W, ua / np.nanmean(ua), "k--", lw=1.5,
           label="square duct (exact)")
    a.set_xlabel("wall-normal distance / a")
    a.set_ylabel("$u / u_{mean}$")
    a.set_title("(d) velocity profile across the duct")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(png, dpi=130)
    print("\nwrote %s" % png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--discard", type=float, default=0.0,
                    help="ignore frames before this time (startup transient)")
    ap.add_argument("--png", default=None)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    res = analyse(a.run, a.discard)
    report(res, a.run)
    if a.csv:
        np.savetxt(a.csv, np.column_stack([res["t"], res["h"], res["Q"],
                                           res["dpdx"], res["phi"]]),
                   delimiter=",", header="t,h,Q,dpdx,Q_theory", comments="")
        print("wrote %s" % a.csv)
    if a.png:
        make_png(res, a.run, a.png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
