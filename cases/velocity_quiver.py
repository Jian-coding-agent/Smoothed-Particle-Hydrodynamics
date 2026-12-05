#!/usr/bin/env python3
"""Velocity field quiver for the thin-slab cases (x-z plane, fluid only)."""
import os
import struct
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_sphbin(path):
    with open(path, "rb") as f:
        data = f.read()
    num = struct.unpack("<I", data[16:20])[0]
    nf = struct.unpack("<I", data[20:24])[0]
    return np.frombuffer(data, dtype="<f4", offset=128).reshape(-1, 4)[:num], nf


def main():
    f0, f1, out = sys.argv[1], sys.argv[2], sys.argv[3]
    step = int(sys.argv[4]) if len(sys.argv) > 4 else 39500
    t = step * 5e-6
    a0, nf = load_sphbin(f0)
    a1, _ = load_sphbin(f1)
    vx = (a1[:nf, 0] - a0[:nf, 0]) / t
    vz = (a1[:nf, 2] - a0[:nf, 2]) / t
    x, z = a1[:nf, 0], a1[:nf, 2]
    dx = 0.01
    nx = int(round((x.max() - x.min()) / dx)) + 2
    nz = int(round((z.max() - z.min()) / dx)) + 2
    ix = np.clip(np.rint((x - x.min()) / dx).astype(np.int64), 0, nx - 1)
    iz = np.clip(np.rint((z - z.min()) / dx).astype(np.int64), 0, nz - 1)
    vxb = np.zeros(nz * nx); vzb = np.zeros(nz * nx); c = np.zeros(nz * nx, np.int64)
    np.add.at(vxb, iz * nx + ix, vx)
    np.add.at(vzb, iz * nx + ix, vz)
    np.add.at(c, iz * nx + ix, 1)
    m = c > 0
    vxb[m] /= c[m]; vzb[m] /= c[m]
    vxb = vxb.reshape(nz, nx); vzb = vzb.reshape(nz, nx)
    X = x.min() + (np.arange(nx) + 0.5) * dx
    Z = z.min() + (np.arange(nz) + 0.5) * dx
    speed = np.hypot(vxb, vzb)
    m2 = m.reshape(nz, nx)
    fig, ax = plt.subplots(figsize=(10, 8), dpi=110)
    ax.imshow(np.ma.masked_where(~m2, speed), origin="lower",
              cmap="viridis", extent=[x.min(), x.max(), z.min(), z.max()],
              vmin=0, vmax=2.0, aspect="equal")
    ax.quiver(X[::2], Z[::2], vxb[::2, ::2], vzb[::2, ::2],
              color="white", scale=12, width=0.004, alpha=0.9)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.set_title(os.path.basename(f1) + "  mean |v| %.2f m/s" % speed[m2].mean())
    fig.tight_layout()
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
