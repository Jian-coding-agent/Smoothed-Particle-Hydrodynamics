#!/usr/bin/env python3
"""Where the gas is, and what leaves the tank.

Two figures for the question "the video shows no gas and some particles sit
outside the box":

    gas_where.png   6 x-z snapshots, gas grey + water coloured by pressure
    leak_zoom.png   bottom-right corner close-up: wall lattice (squares),
                    gas (light blue), water (turbo); the in-wall particles are
                    marked

Usage:
    python cases/dambreak_2p/where_gas.py --deck cases/dambreak_2p/input_full.sphbin \
        --dir _local/dam2p/run3 --out _local/dam2p/gasfig
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze import read_deck, read_frame

WALL = ((0.0, 0.6), (0.0, 0.6))          # fluid-side planes of the tank shell


def fig_gas(deck, run, out):
    dh, dk = read_deck(deck)
    it = dk[:, 9]
    water = (it > 0.0) & (it <= 2.5)
    gas = it > 2.5
    fig, axs = plt.subplots(2, 3, figsize=(13.2, 7.6), sharex=True, sharey=True)
    for ax, k in zip(axs.ravel(), (0, 40, 80, 120, 160, 199)):
        h, x, y, z, p = read_frame(os.path.join(run, "result%d.sphbin" % k))
        g = np.flatnonzero(gas & (y < 0.022))[::2]       # every other layer
        w = water & (y < 0.022)
        ax.scatter(x[g], z[g], c="#9ec9e2", s=1.6, lw=0, zorder=1,
                   label="gas (air)")
        ax.scatter(x[w], z[w], c=p[w], s=2.4, lw=0, cmap="turbo",
                   vmin=0, vmax=3000, zorder=2, label="water, p")
        ax.add_patch(plt.Rectangle((0, 0), 0.6, 0.6, fill=False, ec="0.3", lw=1.2))
        ax.set_title("t = %.2f s" % (h["step"] * h["dt"]))
        ax.set_aspect("equal")
        ax.set_xlim(-0.02, 0.62)
        ax.set_ylim(-0.02, 0.62)
        ax.grid(alpha=0.12)
        if k == 199:
            ax.text(0.015, 0.57, "gas: %d particles, %.1f L" % (gas.sum(), gas.sum() * 1.25e-7 * 1e3),
                    fontsize=9, color="#2b6f96")
    axs[0, 0].legend(loc="upper right", fontsize=9, markerscale=4)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "gas_where.png"), dpi=140)
    plt.close(fig)


def fig_leak(deck, run, out):
    dh, dk = read_deck(deck)
    it = dk[:, 9]
    water = (it > 0.0) & (it <= 2.5)
    gas = it > 2.5
    wall = it < 0
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.8), sharex=True, sharey=True)
    for ax, k in zip(axs, (80, 160, 199)):
        h, x, y, z, p = read_frame(os.path.join(run, "result%d.sphbin" % k))
        sel = (y > 0.004) & (y < 0.036) & (x > 0.54) & (x < 0.632) & (z > -0.03) & (z < 0.17)
        ax.scatter(x[sel & wall], z[sel & wall], c="0.65", s=7, marker="s", lw=0,
                   label="wall")
        ax.scatter(x[sel & gas], z[sel & gas], c="#5fa8d3", s=6, lw=0, label="gas")
        sc = ax.scatter(x[sel & water], z[sel & water], c=p[sel & water], s=7, lw=0,
                        cmap="turbo", vmin=0, vmax=2000, label="water")
        ax.axvline(0.600, color="k", lw=1, ls="--")
        ax.set_title("t = %.2f s" % (h["step"] * h["dt"]))
        ax.set_aspect("equal")
        ax.grid(alpha=0.15)
        if k == 80:
            ax.legend(loc="upper left", fontsize=8)
    fig.colorbar(sc, ax=axs, shrink=0.8, label="water p [Pa]")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "leak_zoom.png"), dpi=140)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    fig_gas(args.deck, args.dir, args.out)
    fig_leak(args.deck, args.dir, args.out)
    print("wrote", os.path.join(args.out, "gas_where.png"),
          "and leak_zoom.png")


if __name__ == "__main__":
    main()
