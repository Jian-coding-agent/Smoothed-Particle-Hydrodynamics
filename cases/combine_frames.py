#!/usr/bin/env python3
"""Dual-metric frames: fluid by velocity, rotor by (projected) contact pressure.

The solver writes only x y z p, and rigid walls carry p = 0, so the pressure
ACTING ON the rotor is taken from the nearby fluid cells (a contact-load
projection).  Both quantities are normalised to [0,1] with their own scale:

    fluid (first ntotal rows): |v| / vmax
    rotor (itype -3 rows)    : p_contact / pmax_frame

usage: combine_frames.py CASE_DIR OUT_DIR DT VMAX [--from N] [--to N]
"""
import os
import struct
import sys

import numpy as np

DX = 0.005


def load(path):
    data = open(path, "rb").read()
    num = struct.unpack("<I", data[16:20])[0]
    a = np.frombuffer(data, dtype="<f4", offset=128).reshape(-1, 4)[:num]
    return a, data[:128]


def main():
    case_dir, out_dir, dt, vmax = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    f_from, f_to = 0, 10 ** 9
    f_band, r_lo, r_hi = 1.0, 0.0, 1.0
    a = sys.argv[5:]
    for i, tok in enumerate(a):
        if tok == "--from" and i + 1 < len(a):
            f_from = int(a[i + 1])
        if tok == "--to" and i + 1 < len(a):
            f_to = int(a[i + 1])
        if tok == "--fmax" and i + 1 < len(a):
            f_band = float(a[i + 1])
        if tok == "--rlo" and i + 1 < len(a):
            r_lo = float(a[i + 1])
        if tok == "--rhi" and i + 1 < len(a):
            r_hi = float(a[i + 1])

    deck = np.fromfile(os.path.join(case_dir, "input.sphbin"), dtype="<f8", offset=128).reshape(-1, 14)
    nf = int((deck[:, 9] > 0).sum())
    rot = np.flatnonzero(deck[:, 9] == -3)
    keep = np.sort(np.concatenate([np.arange(nf), rot]))
    # fixed lattice bounds from the deck (escaped particles must not stretch it)
    lo = deck[:nf, :3].min(axis=0)
    hi = deck[:nf, :3].max(axis=0)
    if f_from == 0 and f_to >= 10 ** 9:
        pass
    os.makedirs(out_dir, exist_ok=True)
    frames = sorted(n for n in range(f_from, min(f_to, 100000) + 1)
                    if os.path.exists(os.path.join(case_dir, "result%d.sphbin" % n)))
    if not frames:
        print("no frames in", case_dir)
        return

    for idx, n in enumerate(frames):
        cur, hdr = load(os.path.join(case_dir, "result%d.sphbin" % n))
        if idx + 1 < len(frames):
            nxt, _ = load(os.path.join(case_dir, "result%d.sphbin" % frames[idx + 1]))
            d0 = (nxt[:, 0] - cur[:, 0]).astype(np.float64)
            d1 = (nxt[:, 1] - cur[:, 1]).astype(np.float64)
            d2 = (nxt[:, 2] - cur[:, 2]).astype(np.float64)
            v = np.sqrt(d0 * d0 + d1 * d1 + d2 * d2) / dt
        else:
            v = np.zeros(len(cur))
        # fluid lattice: mean pressure per 0.005 cell (fixed deck bounds)
        fx, fy, fz = cur[:nf, 0], cur[:nf, 1], cur[:nf, 2]
        fp = cur[:nf, 3].astype(np.float64)
        mn = lo - 4 * DX
        nx = int((hi[0] - lo[0]) / DX) + 9
        ny = int((hi[1] - lo[1]) / DX) + 9
        nz = int((hi[2] - lo[2]) / DX) + 9
        ix = np.clip(np.rint((fx - mn[0]) / DX).astype(np.int64), 0, nx - 1)
        iy = np.clip(np.rint((fy - mn[1]) / DX).astype(np.int64), 0, ny - 1)
        iz = np.clip(np.rint((fz - mn[2]) / DX).astype(np.int64), 0, nz - 1)
        inside = (fx > lo[0] - DX) & (fx < hi[0] + DX) & (fy > lo[1] - DX) & (fy < hi[1] + DX) & (fz > lo[2] - DX) & (fz < hi[2] + DX)
        acc = np.zeros((nz, ny, nx))
        cnt = np.zeros((nz, ny, nx), np.int64)
        np.add.at(acc, (iz[inside], iy[inside], ix[inside]), fp[inside])
        np.add.at(cnt, (iz[inside], iy[inside], ix[inside]), 1)
        occ = cnt > 0
        pm = np.zeros_like(acc)
        pm[occ] = acc[occ] / cnt[occ]
        pmax = np.percentile(fp[inside], 99.5) if inside.any() else 1.0
        if not np.isfinite(pmax) or pmax <= 0:
            pmax = 1.0
        # contact pressure for each rotor particle: mean p of occupied fluid
        # cells within +-2 cells (5x5x5 box), vectorised over all rotors
        rx = cur[rot, 0]
        ry = cur[rot, 1]
        rz = cur[rot, 2]
        cx = np.clip(np.rint((rx - mn[0]) / DX).astype(np.int64), 0, nx - 1)
        cy = np.clip(np.rint((ry - mn[1]) / DX).astype(np.int64), 0, ny - 1)
        cz = np.clip(np.rint((rz - mn[2]) / DX).astype(np.int64), 0, nz - 1)
        acc_r = np.zeros(len(rot))
        cnt_r = np.zeros(len(rot), np.int64)
        for dz in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                for dx in (-2, -1, 0, 1, 2):
                    jx = cx + dx
                    jy = cy + dy
                    jz = cz + dz
                    ok = (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny) & (jz >= 0) & (jz < nz)
                    vals_b = np.zeros(len(rot))
                    idxb = ok
                    vals_b[idxb] = pm[jz[idxb], jy[idxb], jx[idxb]]
                    m2 = vals_b > 0
                    acc_r[m2] += vals_b[m2]
                    cnt_r[m2] += 1
        rr = np.where(cnt_r > 0, acc_r / np.maximum(cnt_r, 1), 0.0)
        out = np.empty((len(keep), 4), dtype="<f4")
        out[:, :3] = cur[keep, :3]
        vals = np.empty(len(keep), dtype=np.float32)
        vals[:nf] = np.clip(v[:nf] / vmax, 0.0, 1.0) * f_band
        vals[nf:] = r_lo + np.clip(rr / pmax, 0.0, 1.0) * (r_hi - r_lo)
        out[:, 3] = vals
        # the header must describe the FILTERED row set (num = ntotal = keep,
        # solnum = 0), otherwise the viewer's keep auto reads the wrong length
        hdr2 = bytearray(hdr)
        struct.pack_into("<I", hdr2, 16, len(keep))
        struct.pack_into("<I", hdr2, 20, len(keep))
        struct.pack_into("<I", hdr2, 24, 0)
        with open(os.path.join(out_dir, "result%d.sphbin" % n), "wb") as f:
            f.write(hdr2)
            f.write(np.ascontiguousarray(out).tobytes())
        if idx % 100 == 0:
            print("frame %d/%d (t=%.2f s)" % (idx, len(frames), n * dt * 2000 / 2000), flush=True)
    print("wrote %d dual-metric frames to %s (vmax=%.3g m/s, pmax per frame)"
          % (len(frames), out_dir, vmax))


if __name__ == "__main__":
    main()
