#!/usr/bin/env python3
"""Quick x-z pressure slice for the thin-slab pump / turbine cases."""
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
    a = np.frombuffer(data, dtype="<f4", offset=128).reshape(-1, 4)
    return a[:num]


def main():
    frame = sys.argv[1]
    out = sys.argv[2]
    vmax = float(sys.argv[3]) if len(sys.argv) > 3 else 20000.0
    a = load_sphbin(frame)
    x, z, p = a[:, 0], a[:, 2], a[:, 3]
    nx = int(round((x.max() - x.min()) / 0.005)) + 2
    nz = int(round((z.max() - z.min()) / 0.005)) + 2
    ix = np.clip(np.rint((x - x.min()) / 0.005).astype(np.int64), 0, nx - 1)
    iz = np.clip(np.rint((z - z.min()) / 0.005).astype(np.int64), 0, nz - 1)
    img = np.zeros((nz, nx))
    cnt = np.zeros((nz, nx), np.int64)
    np.add.at(img.ravel(), iz * nx + ix, np.minimum(p, 1e6))
    np.add.at(cnt.ravel(), iz * nx + ix, 1)
    m = cnt > 0
    img[m] /= cnt[m]
    img[~m] = np.nan
    fig, ax = plt.subplots(figsize=(10, 8), dpi=110)
    pc = ax.imshow(img, origin="lower", cmap="turbo", vmin=0, vmax=vmax,
                   extent=[x.min(), x.max(), z.min(), z.max()], aspect="equal")
    fig.colorbar(pc, ax=ax, label="p [Pa]")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.set_title(os.path.basename(frame))
    fig.tight_layout()
    fig.savefig(out)
    print("wrote", out, "p99 %.0f Pa, p max %.0f Pa"
          % (np.percentile(p, 99), p.max()))


if __name__ == "__main__":
    main()
