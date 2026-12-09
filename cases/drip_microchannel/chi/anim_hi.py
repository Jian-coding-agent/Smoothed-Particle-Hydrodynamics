#!/usr/bin/env python3
"""Render a plan-view animation of one or two chi runs and encode it with ffmpeg.

    python cases/drip_microchannel/chi/anim_hi.py --out figs/hi_flow.mp4 \
        _runs/hi_base2:base_D0.60 _runs/hi_shallow:shallow_D0.40

Each panel: the channel in plan view, coloured by the streamwise velocity from
two consecutive frames.  y is stretched (the channel is 0.6 mm deep against
25 mm long), so the plot is a diagram, not a to-scale view.
"""

import argparse
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import post_hi as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="dir[:label]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--vmax", type=float, default=0.9)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = []
    for spec in a.runs:
        d, _, lab = spec.partition(":")
        panels.append((d, lab or os.path.basename(d)))

    fig, axes = plt.subplots(1, len(panels), figsize=(6.6 * len(panels), 3.4),
                             layout="constrained")
    if len(panels) == 1:
        axes = np.array([axes])

    tmp = os.path.join(os.path.dirname(os.path.abspath(a.out)), "_frames")
    os.makedirs(tmp, exist_ok=True)

    nfr = min(len(P.frames(d)) for d, _ in panels)
    sc = None
    for i in range(1, nfr):
        for ax, (d, lab) in zip(axes, panels):
            fs = P.frames(d)
            a1, nt, s1, dt = P.load(fs[i])
            a0, _, s0, _ = P.load(fs[i - 1])
            f, f0 = a1[:nt], a0[:nt]
            vx = (f[:, 0] - f0[:, 0]) / ((s1 - s0) * dt)
            m = (f[:, 0] > -0.0005) & (f[:, 0] < 0.0250) & (np.abs(f[:, 1]) < 0.9e-3) \
                & (f[:, 2] > -0.5e-4) & (f[:, 2] < 0.8e-3)
            ax.clear()
            sc = ax.scatter(f[m, 0] * 1e3, f[m, 1] * 1e3, c=np.clip(vx[m], 0, a.vmax),
                            s=1.6, cmap="inferno", vmin=0, vmax=a.vmax, linewidths=0)
            ax.set_xlim(-0.4, 25.2)
            ax.set_ylim(-0.85, 0.85)
            ax.set_xlabel("x [mm]")
            ax.set_ylabel("y [mm]  (stretched)")
            ax.set_title("%s    t = %.1f ms" % (lab, s1 * dt * 1e3), fontsize=9)
        fig.savefig(os.path.join(tmp, "f%04d.png" % i), dpi=120)

    fig.colorbar(sc, ax=list(axes), orientation="horizontal", shrink=0.55,
                 pad=0.03, label="$u_x$ [m/s]")
    fig.savefig(os.path.join(tmp, "f0000.png"), dpi=120)
    plt.close(fig)

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps),
           "-start_number", "1", "-i", os.path.join(tmp, "f%04d.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.out]
    subprocess.run(cmd, check=True)
    print("wrote %s  (%d frames)" % (a.out, nfr - 1))


if __name__ == "__main__":
    sys.exit(main())
