#!/usr/bin/env python3
"""Figures for the two-phase dam-break case.

    python cases/dambreak_2p/report.py figures \
        --deck cases/dambreak_2p/input.sphbin \
        --two _local/dam2p/run2 --one _local/dam1p/run_full \
        --out _local/dam2p/fig

Produces

    front.png      water front x(t), two-phase vs single-phase
    metrics.png    4 panels: run-up, max pressure, gas at the floor, counts
    shape.png      6 x-z snapshots of the two-phase run (air grey, water
                   coloured by pressure)
    summary.txt    the numbers quoted in the report
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from analyze import read_deck, read_frame
except ImportError:                                    # run from another cwd
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from analyze import read_deck, read_frame


def load_csv(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    return d


def fig_front(d2, d1, out):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(d1["t"], d1["front"] - 0.2, "k--", lw=1.6, label="single-phase (no air)")
    ax.plot(d2["t"], d2["front"] - 0.2, "C0-", lw=1.8, label="two-phase (water + air)")
    ax.axhline(0.395, color="0.5", lw=1, ls=":", label="tank wall (x = 0.60 m)")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("front position from the dam [m]")
    ax.set_title("Dam break: water front (H=0.40 m, W=0.20 m)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "front.png"), dpi=140)
    plt.close(fig)


def fig_metrics(d2, d1, out):
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.6), sharex=True)
    ax = axs[0, 0]
    ax.plot(d1["t"], d1["runup"], "k--", lw=1.2, label="single")
    ax.plot(d2["t"], d2["runup"], "C0-", lw=1.5, label="two-phase")
    ax.set_ylabel("max water z [m]")
    ax.grid(alpha=0.3); ax.legend()
    ax.set_title("run-up / splash height")

    ax = axs[0, 1]
    ax.plot(d1["t"], d1["p_water_max"], "k--", lw=1.0, label="single")
    ax.plot(d2["t"], d2["p_water_max"], "C0-", lw=1.2, label="two-phase")
    ax.set_ylabel("max water pressure [Pa]")
    ax.set_yscale("symlog", linthresh=100)
    ax.grid(alpha=0.3); ax.legend()
    ax.set_title("water pressure (symlog)")

    ax = axs[1, 0]
    ax.plot(d2["t"], d2["air_bottom"], "C3-", lw=1.2)
    ax.set_ylabel("gas particles with z < 3 cm")
    ax.grid(alpha=0.3)
    ax.set_title("air left under the water")

    ax = axs[1, 1]
    ax.plot(d2["t"], d2["n_water"] - d2["n_water"][0], "C0-", lw=1.2,
            label="water")
    ax.plot(d2["t"], (d2["n_air"] - d2["n_air"][0]) * 10, "C1-", lw=1.2,
            label="air (x10)")
    ax.set_ylabel("particle count change")
    ax.set_xlabel("t [s]")
    ax.grid(alpha=0.3); ax.legend()
    ax.set_title("particles inside the tank")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "metrics.png"), dpi=140)
    plt.close(fig)


def fig_shape(deck, rundir, out, times, frames_per_s=200.0):
    dh, dk = read_deck(deck)
    it = dk[:, 9]
    water = (it > 0.0) & (it <= 2.5)
    gas = it > 2.5
    tmax = 1.0
    idxs = [int(round(t * frames_per_s)) for t in times]
    fig, axs = plt.subplots(2, 3, figsize=(13.2, 7.2), sharex=True, sharey=True)
    for ax, k, tt in zip(axs.ravel(), idxs, times):
        path = os.path.join(rundir, "result%d.sphbin" % min(k, idxs[-1]))
        if not os.path.exists(path):
            # fall back: last frame
            av = sorted(int("".join(c for c in os.path.basename(p) if c.isdigit()))
                        for p in os.listdir(rundir) if p.startswith("result"))
            path = os.path.join(rundir, "result%d.sphbin" % av[-1])
        h, x, y, z, p = read_frame(path)
        g = np.flatnonzero(gas & (y < 0.022))[::3]
        w = water & (y < 0.022)
        ax.scatter(x[g], z[g], c="0.80", s=1.2, lw=0, zorder=1)
        sc = ax.scatter(x[w], z[w], c=p[w], s=2.4, lw=0, cmap="turbo",
                        vmin=0, vmax=3000, zorder=2)
        ax.set_title("t = %.2f s" % (h["step"] * h["dt"]))
        ax.set_aspect("equal")
        ax.set_xlim(0.0, 0.6)
        ax.set_ylim(0.0, 0.6)
        ax.grid(alpha=0.15)
    fig.colorbar(sc, ax=axs, shrink=0.7, label="water pressure [Pa]")
    fig.savefig(os.path.join(out, "shape.png"), dpi=140)
    plt.close(fig)


def fig_wall(deck2, run2, deck1, run1, out):
    """Contact pressure on the far wall (the 4th value of a wall particle is
    the solver's Adami/legacy contact-pressure diagnostic)."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for deck, run, tag, style in ((deck1, run1, "single-phase", "k--"),
                                  (deck2, run2, "two-phase", "C0-")):
        dh, dk = read_deck(deck)
        it = dk[:, 9]
        wall = it < 0
        sel = wall & (dk[:, 0] > 0.5995) & (dk[:, 2] > 0.02) & (dk[:, 2] < 0.10)
        ts, ps = [], []
        for name in sorted(os.listdir(run)):
            if not name.startswith("result"):
                continue
            h, x, y, z, p = read_frame(os.path.join(run, name))
            if sel.sum():
                ts.append(h["step"] * h["dt"])
                ps.append(float(np.mean(p[sel])))
        order = np.argsort(ts)
        ax.plot(np.array(ts)[order], np.array(ps)[order], style, lw=1.3, label=tag)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("mean wall contact pressure [Pa]")
    ax.set_title("far-wall impact pressure (x = 0.60 m, z = 0.02..0.10 m)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "wall_pressure.png"), dpi=140)
    plt.close(fig)


def fig_compare(deck1, run1, deck2, run2, out, times, frames_per_s=200.0):
    """Two rows: single-phase (top) and two-phase (bottom), same times."""
    fig, axs = plt.subplots(2, len(times), figsize=(3.1 * len(times), 4.2),
                            sharex=True, sharey=True)
    for row, (deck, rundir, tag) in enumerate((
            (deck1, run1, "single-phase"), (deck2, run2, "two-phase"))):
        dh, dk = read_deck(deck)
        it = dk[:, 9]
        water = (it > 0.0) & (it <= 2.5)
        for col, tt in enumerate(times):
            k = int(round(tt * frames_per_s))
            path = os.path.join(rundir, "result%d.sphbin" % k)
            if not os.path.exists(path):
                av = sorted(int("".join(c for c in os.path.basename(p) if c.isdigit()))
                            for p in os.listdir(rundir) if p.startswith("result"))
                path = os.path.join(rundir, "result%d.sphbin" % av[-1])
            h, x, y, z, p = read_frame(path)
            w = water & (y < 0.022)
            ax = axs[row, col]
            ax.scatter(x[w], z[w], c=p[w], s=2.2, lw=0, cmap="turbo",
                       vmin=0, vmax=3000)
            ax.set_aspect("equal")
            ax.set_xlim(0, 0.6)
            ax.set_ylim(0, 0.6)
            ax.grid(alpha=0.15)
            if row == 0:
                ax.set_title("t = %.2f s" % tt)
            if col == 0:
                ax.set_ylabel(tag + "\nz [m]")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "compare.png"), dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("figures",))
    ap.add_argument("--deck", required=True)
    ap.add_argument("--deck1", default=None,
                    help="single-phase deck (defaults to --deck)")
    ap.add_argument("--two", required=True)
    ap.add_argument("--one", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    d2 = load_csv(os.path.join(args.two, "metrics.csv"))
    d1 = load_csv(os.path.join(args.one, "metrics.csv"))

    fig_front(d2, d1, args.out)
    fig_metrics(d2, d1, args.out)
    fig_shape(args.deck, args.two, args.out, [0.0, 0.1, 0.2, 0.4, 0.6, 0.95])
    fig_compare(args.deck1 or args.deck, args.one, args.deck, args.two,
                args.out, [0.2, 0.4, 0.6, 0.8])
    fig_wall(args.deck, args.two, args.deck1 or args.deck, args.one, args.out)

    # numbers -----------------------------------------------------------
    t = d2["t"]
    common = (t >= 0.05) & (t <= min(t[-1], d1["t"][-1]))
    f2 = d2["front"][common] - 0.2
    f1 = d1["front"][common] - 0.2
    rel = np.abs(f2 - f1) / np.maximum(f1, 1e-6)
    lines = []
    lines.append("frames: two-phase %d, single-phase %d"
                 % (len(d2["t"]), len(d1["t"])))
    lines.append("front(t) relative difference, t >= 0.05 s: mean %.1f %%  max %.1f %%"
                 % (100 * np.nanmean(rel), 100 * np.nanmax(rel)))
    lines.append("front at t = %.2f s: two %.3f m, single %.3f m"
                 % (t[-1], f2[-1], f1[-1]))
    lines.append("water count: first %d, last %d"
                 % (d2["n_water"][0], d2["n_water"][-1]))
    lines.append("air count:   first %d, last %d"
                 % (d2["n_air"][0], d2["n_air"][-1]))
    lines.append("water particles outside the tank: max %d"
                 % d2["water_out"].max())
    lines.append("max water pressure over the run: %.0f Pa"
                 % d2["p_water_max"].max())
    lines.append("max air pressure over the run:   %.0f Pa"
                 % d2["p_air_max"].max())
    lines.append("gas at the floor (z<3 cm): first %d, last %d, max %d"
                 % (d2["air_bottom"][0], d2["air_bottom"][-1],
                    d2["air_bottom"].max()))
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
