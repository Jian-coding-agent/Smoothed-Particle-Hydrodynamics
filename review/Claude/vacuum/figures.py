#!/usr/bin/env python3
"""Figures for the vacuum note (barometer-tube runs, see make_barometer.py).

usage: figures.py <runs-dir> <out-dir> <A_head> <A_floor> <A_fix> <S_floor> <S_fixA> <S_fixB>

  A_*   deck A_hold, p_cav = -99 kPa: HEAD, mode 1 (floor only), mode 2 (fix)
  S_*   p_cav = -2 kPa (h_eq = 0.204 m): mode 1 on A_hold, mode 2 on A_hold
        and on B_lift
(run directory names under <runs-dir>)
"""
import glob, os, struct, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
C_HEAD, C_FLOOR, C_FIX = "#257de0", "#f47230", "#00b894"
DX, DT, AREA, G = 0.01, 1e-5, 0.09 * 0.11, 9.8

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.titlecolor": INK})


def load(path):
    with open(path, "rb") as f:
        b = f.read()
    num, nt, sol, nf, step, flags = struct.unpack("<6I", b[16:40])
    dt = np.float32 if flags & 4 else np.float64
    a = np.frombuffer(b[128:], dtype=dt).reshape(num, nf).astype(np.float64)
    return step, a[:nt], a[nt:]


def frames(d):
    return sorted(glob.glob(os.path.join(d, "result*.sphbin")),
                  key=lambda f: int(os.path.basename(f)[6:-7]))


def series(d):
    """t, col_h (water in the tube above z = 0.305), h (column top above the pool
    surface: 99th percentile z of the tube minus that of the pool away from the
    tube, as in analyze.py and fit_heq.py)"""
    t, ch, h = [], [], []
    for f in frames(d):
        step, a, _ = load(f)
        x, z = a[:, 0], a[:, 2]
        tube = (x >= 0.355) & (x <= 0.445) & (z >= 0.10)
        pool = (x < 0.255) | (x > 0.545)
        t.append(step * DT)
        ch.append((tube & (z >= 0.305)).sum() * DX ** 3 / AREA)
        h.append(np.percentile(z[tube], 99) - np.percentile(z[pool], 99))
    return np.array(t), np.array(ch), np.array(h)


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def label_end(ax, t, y, text, dy=6):
    ax.annotate(text, (t[-1], y[-1]), xytext=(-4, dy), textcoords="offset points",
                ha="right", va="bottom" if dy >= 0 else "top", fontsize=9, color=INK)


def fig_hold(runs, out, names):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.axhline(0.30, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(0.005, 0.305, "tube full (real water stays up: top at -2.9 kPa)", color=INK2,
            ha="left", va="bottom", fontsize=9, transform=ax.get_yaxis_transform())
    for run, color, text in zip(names, (C_HEAD, C_FLOOR, C_FIX),
                                ("HEAD (p >= 0)", "floor only (p >= p_vap)", "fix: floor + vapour void")):
        t, ch, _ = series(os.path.join(runs, run))
        ax.plot(t, ch, color=color, lw=2, solid_capstyle="round", label=text)
        label_end(ax, t, ch, text, dy=-6 if ch[-1] > 0.2 else 6)
    ax.set_title("Barometer tube A, p_cav = -99 kPa: does the liquid hold tension?",
                 fontsize=10, loc="left")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("water in the tube above pool level [m]")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.01, 0.34)
    style(ax)
    ax.legend(loc="center right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=110)


def fig_settle(runs, out, names, p_cav=-2000.0):
    heq = -p_cav / (1000.0 * G)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.axhline(heq, color=INK2, lw=1, ls=(0, (4, 3)))
    spec = ((names[0], C_FLOOR, "-", "floor only, starts full"),
            (names[1], C_FIX, "-", "fix, starts full (A)"),
            (names[2], C_FIX, (0, (5, 2)), "fix, starts empty (B)"))
    ends, tmax = [], 0.0
    for run, color, ls, text in spec:
        t, _, h = series(os.path.join(runs, run))
        ax.plot(t, h, color=color, lw=2, ls=ls, label=text)
        ends.append((h[-1], text, INK))
        tmax = max(tmax, t[-1])
    # labels in the right margin, at each curve's last value, pushed apart where they
    # would overlap; the reference line's label goes there too (above the A label)
    ends.append((heq + 1e-6, "|p_cav| / (rho g) = %.3f m" % heq, INK2))
    ends.sort()
    y = [e[0] for e in ends]
    for k in range(1, len(y)):
        y[k] = max(y[k], y[k - 1] + 0.024)
    for (_, text, color), yk in zip(ends, y):
        ax.annotate(text, (tmax, yk), xytext=(8, 0), textcoords="offset points", ha="left",
                    va="center", fontsize=9, color=color, annotation_clip=False)
    ax.set_title("p_cav = -2 kPa: the column settles where the vapour pressure puts it",
                 fontsize=10, loc="left")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("column top above the pool surface [m]")
    ax.set_xlim(0, tmax)
    ax.set_ylim(-0.08, 0.35)
    style(ax)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=110, bbox_inches="tight")


def fig_snap(runs, out, panels, vmax=4.0):
    cmap = LinearSegmentedColormap.from_list("div", ["#1b64be", "#84b9f3", "#d9d9d9", "#f39a9b", "#c93233"])
    fig, axs = plt.subplots(1, len(panels), figsize=(2.9 * len(panels) + 1.2, 5.6))
    for ax, (run, k, title) in zip(axs, panels):
        fr = frames(os.path.join(runs, run))
        step, a, w = load(fr[k if k >= 0 else len(fr) + k])
        sl = (a[:, 1] > 0.045) & (a[:, 1] < 0.055)
        sw = (w[:, 1] > 0.045) & (w[:, 1] < 0.055)
        ax.scatter(w[sw, 0], w[sw, 2], s=2.5, c=INK2, linewidths=0)
        sc = ax.scatter(a[sl, 0], a[sl, 2], s=7, c=a[sl, 3] / 1e3, cmap=cmap, vmin=-vmax, vmax=vmax,
                        linewidths=0)
        ax.set_xlim(0.22, 0.58)
        ax.set_ylim(0.0, 0.66)
        ax.set_aspect("equal")
        ax.set_title("%s\nt = %.2f s" % (title, step * DT), fontsize=9.5, loc="left")
        ax.set_xticks([0.3, 0.4, 0.5])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("z [m]")
    cb = fig.colorbar(sc, ax=axs, fraction=0.025, pad=0.02, extend="both")
    cb.set_label("p [kPa gauge]  (grey dots: wall particles)", color=INK2)
    cb.outline.set_edgecolor(AXIS)
    fig.savefig(out, dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    runs, outd = sys.argv[1], sys.argv[2]
    a_head, a_floor, a_fix, s_floor, s_fixa, s_fixb = sys.argv[3:9]
    os.makedirs(outd, exist_ok=True)
    fig_hold(runs, os.path.join(outd, "barometer_hold.png"), (a_head, a_floor, a_fix))
    fig_settle(runs, os.path.join(outd, "barometer_settle.png"), (s_floor, s_fixa, s_fixb))
    fig_snap(runs, os.path.join(outd, "barometer_snapshots.png"),
             [(a_head, 25, "A, -99 kPa, HEAD"), (a_floor, 25, "A, -99 kPa, floor only"),
              (a_fix, -1, "A, -99 kPa, fix"), (s_fixa, -1, "A, -2 kPa, fix"),
              (s_fixb, -1, "B, -2 kPa, fix")])
