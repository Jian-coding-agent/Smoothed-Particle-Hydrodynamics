#!/usr/bin/env python3
"""Batch-render x-z slice frames for the pump / turbine videos.

Fluid (first `ntotal` rows of each result frame) is coloured by pressure;
walls/rotor are drawn in grey, so the impeller / runner rotation is visible.
A light quiver layer shows the fluid velocity (finite difference against the
frame two cadence steps ahead).

usage: render_frames.py CASE_DIR OUT_DIR VMIN VMAX X0 X1 Z0 Z1 [--from N] [--to N]
"""
import os
import struct
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DT = 5e-6
DX = 0.005


def load_sphbin(path):
    with open(path, "rb") as f:
        data = f.read()
    num = struct.unpack("<I", data[16:20])[0]
    nf = struct.unpack("<I", data[20:24])[0]
    step = struct.unpack("<q", data[40:48])[0]
    a = np.frombuffer(data, dtype="<f4", offset=128).reshape(-1, 4)
    return a[:num], nf, step


def main():
    case_dir, out_dir = sys.argv[1], sys.argv[2]
    vmin, vmax = float(sys.argv[3]), float(sys.argv[4])
    x0, x1, z0, z1 = (float(v) for v in sys.argv[5:9])
    f_from, f_to = 0, 10 ** 9
    a = sys.argv[9:]
    for i, tok in enumerate(a):
        if tok == "--from" and i + 1 < len(a):
            f_from = int(a[i + 1])
        if tok == "--to" and i + 1 < len(a):
            f_to = int(a[i + 1])

    os.makedirs(out_dir, exist_ok=True)
    frames = sorted(n for n in range(f_from, f_to + 1)
                    if os.path.exists(os.path.join(case_dir, "result%d.sphbin" % n)))
    if not frames:
        print("no frames in", case_dir)
        return

    nx = int(round((x1 - x0) / DX)) + 2
    nz = int(round((z1 - z0) / DX)) + 2
    # figure aspect matched to the domain, so the slice fills the frame
    fig_w = 9.6 * (x1 - x0) / (z1 - z0)

    for n in frames:
        a, nf, step = load_sphbin(os.path.join(case_dir, "result%d.sphbin" % n))
        x, z, p = a[:, 0], a[:, 2], a[:, 3]
        ix = np.clip(np.rint((x - x0) / DX).astype(np.int64), 0, nx - 1)
        iz = np.clip(np.rint((z - z0) / DX).astype(np.int64), 0, nz - 1)

        fig, ax = plt.subplots(figsize=(fig_w, 9.6), dpi=120)
        fig.subplots_adjust(left=0.005, right=0.905, top=0.955, bottom=0.005)
        # white background, walls / rotor in grey
        base = np.full((nz, nx), 1.0)
        wm = np.zeros((nz, nx), bool)
        wm[iz[nf:], ix[nf:]] = True
        base[wm] = 0.52
        ax.imshow(base, origin="lower", cmap="Greys", vmin=0.0, vmax=1.0,
                  extent=[x0, x1, z0, z1], aspect="equal")

        # fluid pressure
        img = np.zeros((nz, nx))
        cnt = np.zeros((nz, nx), np.int64)
        np.add.at(img.ravel(), iz[:nf] * nx + ix[:nf], np.minimum(p[:nf], vmax * 4))
        np.add.at(cnt.ravel(), iz[:nf] * nx + ix[:nf], 1)
        m = cnt > 0
        img[m] /= cnt[m]
        img[~m] = np.nan
        pc = ax.imshow(img, origin="lower", cmap="turbo", vmin=vmin, vmax=vmax,
                       extent=[x0, x1, z0, z1], aspect="equal")
        cbar = fig.colorbar(pc, ax=ax, fraction=0.035, pad=0.02)
        cbar.set_label("p (Pa)")

        # velocity arrows (fluid only, vs the frame two cadence steps ahead)
        refp = os.path.join(case_dir, "result%d.sphbin" % (n + 2))
        if os.path.exists(refp):
            a2, _, step2 = load_sphbin(refp)
            dtv = max((step2 - step) * DT, 1e-9)
            vx = (a2[:nf, 0] - x[:nf]) / dtv
            vz = (a2[:nf, 2] - z[:nf]) / dtv
            sb = 6
            nxb = (nx + sb - 1) // sb
            nzb = (nz + sb - 1) // sb
            ixs = ix[:nf] // sb
            izs = iz[:nf] // sb
            vb = np.zeros((nzb, nxb))
            wb = np.zeros((nzb, nxb))
            c2 = np.zeros((nzb, nxb), np.int64)
            np.add.at(vb.ravel(), izs * nxb + ixs, vx)
            np.add.at(wb.ravel(), izs * nxb + ixs, vz)
            np.add.at(c2.ravel(), izs * nxb + ixs, 1)
            ok = c2 > 0
            vb[ok] /= c2[ok]
            wb[ok] /= c2[ok]
            fast = np.hypot(vb, wb) > 0.3
            Xq = x0 + (np.arange(nxb) + 0.5) * DX * sb
            Zq = z0 + (np.arange(nzb) + 0.5) * DX * sb
            XX, ZZ = np.meshgrid(Xq, Zq)
            ax.quiver(XX[fast], ZZ[fast], vb[fast], wb[fast], color="white",
                      scale=6.0, width=0.003, alpha=0.9, pivot="mid",
                      headwidth=2.6, headlength=3.0)

        ax.set_xlim(x0, x1)
        ax.set_ylim(z0, z1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("%s   t = %.3f s" % (os.path.basename(case_dir), step * DT))
        fig.savefig(os.path.join(out_dir, "f%03d.png" % n))
        plt.close(fig)
    print("rendered %d frames -> %s" % (len(frames), out_dir))


if __name__ == "__main__":
    main()
