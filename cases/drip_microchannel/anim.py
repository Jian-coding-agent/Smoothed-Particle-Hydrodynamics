#!/usr/bin/env python3
"""Render an x-z slice animation of a drip-micro-channel run and encode it.

    python cases/drip_microchannel/anim.py <run-dir> --out figs/flow.mp4 [--fps 8]

Needs ffmpeg on PATH.  The colour scale is fixed over the whole run so the
drainage is visible; the title carries t, head and the discharge.
"""

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import post as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--vmax", type=float, default=0.0)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = P.frame_files(a.run)
    res = P.analyse(a.run, 0.0)
    vmax = a.vmax or float(np.nanpercentile(res["h"], 100) * 9.8 * 1000 * 0.9 + 10)

    frames = []
    for p in files:
        arr, nt, step, dt = P.load_frame(p)
        frames.append((arr[:nt], step * dt))

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    tmp = os.path.join(os.path.dirname(os.path.abspath(a.out)), "_frames")
    os.makedirs(tmp, exist_ok=True)
    for i, (f, t) in enumerate(frames):
        ax.clear()
        s = np.abs(f[:, 1] - 0.0010) < 0.4 * P.DP
        sc = ax.scatter(f[s, 0] * 1e3, f[s, 2] * 1e3, c=np.clip(f[s, 3], 0, vmax),
                        s=2.2, cmap="viridis", vmin=0, vmax=vmax, linewidths=0)
        ax.set_aspect("equal")
        ax.set_xlim(-0.6, 20.4)
        ax.set_ylim(-0.6, 12.6)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("z [mm]")
        ax.set_title("drip micro-channel   t = %.3f s" % t, fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(tmp, "f%04d.png" % i), dpi=110)
        if i % 10 == 0:
            print("  frame %d/%d" % (i, len(frames)))
    plt.close(fig)

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps),
           "-i", os.path.join(tmp, "f%04d.png"), "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", "22", a.out]
    subprocess.run(cmd, check=True)
    print("wrote %s" % a.out)


if __name__ == "__main__":
    sys.exit(main())
