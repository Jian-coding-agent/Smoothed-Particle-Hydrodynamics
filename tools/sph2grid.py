#!/usr/bin/env python3
"""Coarse-grain SPH result frames onto a fixed Eulerian grid.

Operator learning (FNO / DeepONet) needs one dense, fixed-shape field per frame,
not 36 M Lagrangian points.  This tool bins `result<N>.sphbin` into a uniform
cell grid and writes a memmap-able array:

    fields.npy   (T, 5, nz, ny, nx) float32   alpha, p, vx, vy, vz
    static.npy   (2, nz, ny, nx)    float32   solid / wall occupancy at t = 0
    meta.json    origin, dx, dims, times, counts, per-frame diagnostics

Conventions
-----------
* `alpha` is the fluid volume fraction: sum of particle volumes over fluid
  particles in a cell / cell volume, clipped to [0, 1].  At the lattice spacing
  (0.01 m) a fully packed dx = 0.05 cell holds exactly 125 particles, so alpha
  is 1.0 in the bulk and the free surface falls out of it.
* `p` is the volume-weighted mean fluid pressure (Pa); 0 in empty cells.
* `vx, vy, vz` are the volume-weighted mean fluid velocity.  Result frames
  carry only `x y z p` (see cuda/docs/BINARY_IO.md), so the velocity is a
  finite difference of two frames' positions -- pass a stride that keeps the
  displacement well above the particle spacing (0.05 s = 10 frames is plenty:
  the flow moves ~5-15 cm in that time).
* Solid and wall particles are **not** mixed into the fluid fields.  Their
  block split comes from the result header (`ntotal`, `solnum`; the record order
  is fluid | solid | wall) and their t = 0 occupancy goes into `static.npy`,
  which is the geometry input channel for the network.

Usage
-----
    python tools\\sph2grid.py --dir _local\\bigdeck95\\run_3s --dx 0.05 ^
        --stride 10 --out _local\\sp2g\\dam36 --plot _local\\sp2g\\dam36.png

A grid can also be fixed by its shape instead of its cell size:

    python tools\\sph2grid.py ... --n 16,128,128
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cuda", "tools"))
from sphbin import read_header   # the canonical 128-byte container header

FRAME_RE = re.compile(r"result(\d+)\.sphbin$")

# column layout of a result frame
F_NFIELDS = 4

# default particle volume: mass 0.001 kg / rho0 1000 kg/m^3
VP_DEFAULT = 1.0e-6

# alpha, p, vx, vy, vz
NCH = 5
CHANNELS = ["alpha", "p", "vx", "vy", "vz"]


# ---------------------------------------------------------------------------
# frames
# ---------------------------------------------------------------------------
def list_frames(d):
    out = []
    for p in glob.glob(os.path.join(d, "result*.sphbin")):
        m = FRAME_RE.search(p)
        if m:
            out.append((int(m.group(1)), p))
    out.sort()
    if not out:
        raise SystemExit(f"{d}: no result*.sphbin")
    return out


def read_frame(path):
    """Header dict + the (num, 4) payload, float32 or float64 by the header flag."""
    with open(path, "rb") as f:
        h = read_header(f)
        if h["nfields"] != F_NFIELDS:
            raise SystemExit(f"{path}: nfields {h['nfields']}, expected {F_NFIELDS}")
        dt = np.dtype("<f4") if (h["flags"] & 4) else np.dtype("<f8")
        a = np.fromfile(f, dtype=dt, count=h["num"] * F_NFIELDS)
    if a.size != h["num"] * F_NFIELDS:
        raise SystemExit(f"{path}: truncated ({a.size} values)")
    return h, a.reshape(h["num"], F_NFIELDS)


# ---------------------------------------------------------------------------
# grid
# ---------------------------------------------------------------------------
def make_grid(lo, hi, dx=None, n=None):
    """origin, dims from a cell size or an explicit shape."""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    if n is not None:
        dims = np.asarray(n, dtype=np.int64)
        dx = float(np.max((hi - lo) / dims))
        return lo, dx, dims
    dims = np.maximum(np.ceil((hi - lo) / dx - 1e-9).astype(np.int64), 1)
    return lo, float(dx), dims


def deposit_cic(xyz, vals, lo, dx, dims):
    """Trilinear (cloud-in-cell) deposit of per-particle values.

    Returns (wsum, sums, outside).  Each fully-inside particle contributes 1 to
    `wsum`, spread over the 8 cells around it; `sums[k]` is the deposit of
    `vals[k] * w`.

    Nearest-cell binning is almost unusable here: with the lattice spacing
    0.01 m and dx = 0.1 m a cell holds 10 or 11 layers per axis depending on
    where its face falls, so bulk water `alpha` swings between 0.73 and 1.33
    and the free surface is buried in checkerboard.  CIC is phase-insensitive
    and mass-conserving, which is what a training field needs.
    """
    nx, ny, nz = (int(v) for v in dims)
    ncell = nx * ny * nz
    f = (xyz - lo) * (1.0 / dx)
    outside = int(((f[:, 0] < 0.0) | (f[:, 0] > nx) | (f[:, 1] < 0.0) | (f[:, 1] > ny)
                   | (f[:, 2] < 0.0) | (f[:, 2] > nz)).sum())
    i0 = np.floor(f).astype(np.int32)
    np.clip(i0[:, 0], 0, nx - 2, out=i0[:, 0])
    np.clip(i0[:, 1], 0, ny - 2, out=i0[:, 1])
    np.clip(i0[:, 2], 0, nz - 2, out=i0[:, 2])
    fr = np.clip(f - i0, 0.0, 1.0)
    base = i0[:, 0] + nx * (i0[:, 1] + ny * i0[:, 2])
    wx = (1.0 - fr[:, 0], fr[:, 0])
    wy = (1.0 - fr[:, 1], fr[:, 1])
    wz = (1.0 - fr[:, 2], fr[:, 2])
    wsum = np.zeros(ncell, dtype=np.float64)
    sums = [np.zeros(ncell, dtype=np.float64) for _ in vals]
    for a in range(2):
        for b in range(2):
            for c in range(2):
                idx = base + np.int32(a + nx * (b + ny * c))
                w = (wx[a] * wy[b] * wz[c]).astype(np.float32, copy=False)
                wsum += np.bincount(idx, weights=w, minlength=ncell)
                for k, v in enumerate(vals):
                    sums[k] += np.bincount(idx, weights=w * v, minlength=ncell)
    return (wsum.astype(np.float32), [s.astype(np.float32) for s in sums], outside)


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------
def convert(args):
    frames = list_frames(args.dir)
    sel = frames[args.start:args.stop:args.stride]
    if not sel:
        raise SystemExit("empty frame selection")
    if args.vel and len(sel) < 2:
        raise SystemExit("--vel needs at least two frames")

    h0, a0 = read_frame(sel[0][1])
    num, ntotal, solnum = h0["num"], h0["ntotal"], h0["solnum"]
    nfluid, nsolid = ntotal, solnum
    nwall = num - nfluid - nsolid
    dt_solver = h0["dt"]
    print(f"[grid] {os.path.basename(os.path.normpath(args.dir))}: {len(sel)} of "
          f"{len(frames)} frames, {num} particles "
          f"({nfluid} fluid / {nsolid} solid / {nwall} wall), dt={dt_solver:g}")

    lo = a0[:, :3].min(axis=0).astype(np.float64) - args.pad * args.dx
    hi = a0[:, :3].max(axis=0).astype(np.float64) + args.pad * args.dx
    n = None if not args.n else [int(v) for v in args.n.split(",")]
    if n is not None:
        if len(n) != 3:
            raise SystemExit("--n wants nx,ny,nz")
        # the grid is indexed (nx, ny, nz); --n is given (nx, ny, nz)
        lo, dx, dims = make_grid(lo, hi, n=n)
    else:
        lo, dx, dims = make_grid(lo, hi, dx=args.dx)
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    ncell = nx * ny * nz
    vcell = dx ** 3
    print(f"[grid] dims {nx}x{ny}x{nz} = {ncell} cells, dx={dx:.5f} m, "
          f"vcell={vcell:.3e} m^3, origin={lo.round(4).tolist()}")

    os.makedirs(args.out, exist_ok=True)
    T = len(sel)
    fields_path = os.path.join(args.out, "fields.npy")
    fmm = np.lib.format.open_memmap(fields_path, mode="w+", dtype="<f4",
                                    shape=(T, NCH, nz, ny, nx))

    # static occupancy of the two non-fluid blocks at t = 0
    static = np.zeros((2, nz, ny, nx), dtype="<f4")
    for k, (lo_i, hi_i) in enumerate([(nfluid, nfluid + nsolid),
                                      (nfluid + nsolid, num)]):
        if hi_i > lo_i:
            ws, _, _ = deposit_cic(a0[lo_i:hi_i, :3], [], lo, dx, dims)
            static[k] = np.clip(ws * (args.vp / vcell), 0.0, 1.0).reshape(nz, ny, nx)

    times, diag = [], []
    cur_h, cur_a = h0, a0
    prev_x, prev_dt = None, 0.0
    t_start = time.time()

    for i, (fnum, path) in enumerate(sel):
        h, a = cur_h, cur_a
        step = h["step"]

        # A frame is written every SPH_OUTCADENCE solver steps (500 here), so the
        # spacing comes from the header step numbers -- never from the frame index.
        xf_now = a[:nfluid, :3]
        dt_frame = prev_dt
        if args.vel and i + 1 < T:
            nh, na = read_frame(sel[i + 1][1])
            dt_frame = (nh["step"] - step) * dt_solver
            vf = ((na[:nfluid, :3] - xf_now) / dt_frame).astype(np.float32)
            cur_h, cur_a = nh, na
        elif args.vel and prev_x is not None:
            vf = ((xf_now - prev_x) / prev_dt).astype(np.float32)   # last frame: backward
        else:
            vf = np.zeros((nfluid, 3), dtype=np.float32)

        pf = a[:nfluid, 3]
        ws, sums, nout = deposit_cic(xf_now, [pf, vf[:, 0], vf[:, 1], vf[:, 2]],
                                     lo, dx, dims)
        occ = ws > 0.0
        safe = np.maximum(ws, 1.0e-6)
        alpha = np.clip(ws * (args.vp / vcell), 0.0, 1.0)
        pbar = np.where(occ, sums[0] / safe, 0.0)
        vbar = [np.where(occ, s / safe, 0.0) for s in sums[1:]]
        fmm[i] = np.stack([alpha, pbar, *vbar]).reshape(NCH, nz, ny, nx)
        fmm.flush()

        diag.append(dict(frame=fnum, step=int(step), t=step * dt_solver,
                         dt_frame=dt_frame, outside=int(nout),
                         alpha_volume=float(alpha.astype(np.float64).sum() * vcell),
                         p_max=float(pbar.max()), p_min=float(pbar.min())))
        times.append(step * dt_solver)
        prev_x, prev_dt = xf_now, dt_frame
        if i == 0 or (i + 1) % max(1, T // 10) == 0 or i == T - 1:
            elapsed = time.time() - t_start
            print(f"[grid] {i + 1}/{T}  frame {fnum}  t={step * dt_solver:.3f}s  "
                  f"vol={diag[-1]['alpha_volume']:.3f} m^3  p_max={diag[-1]['p_max']:.0f} Pa  "
                  f"({elapsed / (i + 1):.2f} s/frame)")

    fl_p = os.path.join(args.out, "fields.npy")
    fmm.flush()
    del fmm
    np.save(os.path.join(args.out, "static.npy"), static)

    meta = dict(dir=os.path.abspath(args.dir), out=os.path.abspath(args.out),
                dims=[nx, ny, nz], origin=lo.tolist(), dx=dx, vcell=vcell,
                vp=args.vp, dt_solver=dt_solver,
                particles=dict(num=num, fluid=nfluid, solid=nsolid, wall=nwall),
                channels=CHANNELS,
                frames=[d["frame"] for d in diag], times=times,
                stride=args.stride, diagnostics=diag)
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)

    gb = os.path.getsize(fields_path) / 1073741824
    vol = np.mean([d["alpha_volume"] for d in diag])
    print(f"[grid] wrote {fields_path}  {gb:.2f} GiB  ({T} x {NCH} x {nz} x {ny} x {nx}) "
          f"in {time.time() - t_start:.0f} s")
    print(f"[grid] fluid volume from alpha: mean {vol:.3f} m^3 "
          f"(lattice {nfluid * args.vp:.3f} m^3), outside particles "
          f"{sum(d['outside'] for d in diag)}")
    return 0


# ---------------------------------------------------------------------------
# check figure
# ---------------------------------------------------------------------------
def plot(out_dir, png, y_frac=0.5, times=(0.0, 1.0, 3.0, 6.0)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = json.load(open(os.path.join(out_dir, "meta.json"), encoding="utf-8"))
    fields = np.load(os.path.join(out_dir, "fields.npy"), mmap_mode="r")
    static = np.load(os.path.join(out_dir, "static.npy"))
    nx, ny, nz = meta["dims"]
    ox, oy, oz = meta["origin"]
    dx = meta["dx"]
    jy = int(ny * y_frac)

    tt = np.array(meta["times"])
    pick = []
    for t in times:
        k = int(np.argmin(np.abs(tt - t)))
        if k not in [p[1] for p in pick]:
            pick.append((meta["frames"][k], k))
    while len(pick) < 4:
        pick.append(pick[-1])

    xc = ox + (np.arange(nx) + 0.5) * dx
    zc = oz + (np.arange(nz) + 0.5) * dx
    ext = [ox, ox + nx * dx, oz, oz + nz * dx]
    # presence, not occupancy: the solid here is 30 one-spacing sheets inside a
    # 0.05 m cell, so its volume fraction is only ~0.2 even where it is present
    geo = ((static[0] + static[1])[:, jy, :] > 0.02).astype(np.float64)

    fig, axes = plt.subplots(2, 3, figsize=(15, 6.5), constrained_layout=True)
    for ax, (fn, k) in zip(axes[0, :3], pick[:3]):
        ax.imshow(fields[k, 0, :, jy, :], origin="lower", extent=ext, aspect="auto",
                  cmap="Blues", vmin=0, vmax=1)
        ax.contour(xc, zc, geo, levels=[0.5], colors="k", linewidths=0.6)
        ax.set_title(f"alpha  frame {fn}  t={meta['times'][k]:.2f} s")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("z [m]")
    for ax, (fn, k) in zip(axes[1, :2], pick[2:4]):
        pm = fields[k, 1, :, jy, :]
        v = np.percentile(pm[pm > 0], 99) if (pm > 0).any() else 1.0
        im = ax.imshow(pm, origin="lower", extent=ext, aspect="auto", cmap="inferno",
                       vmin=0, vmax=max(v, 1.0))
        ax.contour(xc, zc, geo, levels=[0.5], colors="w", linewidths=0.6)
        ax.set_title(f"p  frame {fn}  t={meta['times'][k]:.2f} s  (vmax = p99 {v:.0f} Pa)")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("z [m]")
        fig.colorbar(im, ax=ax)
    ax = axes[1, 2]
    k = pick[-1][1]
    ax.imshow(fields[k, 0].max(axis=0), origin="lower",
              extent=[ox, ox + nx * dx, oy, oy + ny * dx], aspect="equal",
              cmap="Blues", vmin=0, vmax=1)
    ax.set_title(f"alpha, frame {pick[-1][0]}, plan view (max over z)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    fig.suptitle(f"{os.path.basename(os.path.normpath(out_dir))}: "
                 f"{nx}x{ny}x{nz} cells, dx={dx:.3f} m, slice y={oy + jy * dx:.2f} m")
    fig.savefig(png, dpi=110)
    print(f"[grid] {png}")
    return 0


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=False, help="directory of result*.sphbin")
    ap.add_argument("--out", help="output directory")
    ap.add_argument("--dx", type=float, default=0.05, help="cell size [m] (default 0.05)")
    ap.add_argument("--n", help="grid shape nx,ny,nz instead of --dx")
    ap.add_argument("--pad", type=float, default=1.0, help="pad the bbox by this many cells")
    ap.add_argument("--start", type=int, default=0, help="first frame index")
    ap.add_argument("--stop", type=int, default=10 ** 9, help="last frame index (exclusive)")
    ap.add_argument("--stride", type=int, default=1, help="frame stride")
    ap.add_argument("--vp", type=float, default=VP_DEFAULT, help="particle volume [m^3]")
    ap.add_argument("--vel", type=int, default=1, help="1 = velocity from frame differencing")
    ap.add_argument("--plot", help="render a check PNG after the conversion")
    ap.add_argument("--only-plot", action="store_true")
    args = ap.parse_args(argv)

    if args.only_plot:
        return plot(args.out, args.plot or os.path.join(args.out, "check.png"))
    if not args.dir or not args.out:
        ap.error("--dir and --out are required")
    rc = convert(args)
    if args.plot:
        plot(args.out, args.plot)
    return rc


if __name__ == "__main__":
    sys.exit(main())
