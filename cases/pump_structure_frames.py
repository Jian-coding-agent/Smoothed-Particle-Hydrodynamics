#!/usr/bin/env python3
"""Render frames with the STRUCTURE visible and colour-separated.

Three groups -> three segments of the single rainbow scale (vmin 0 .. vmax 1):

    fluid            |v| / vmax          -> 0.00 .. 0.70   (blue .. yellow)
    rotor (itype -3) p_contact / pmax    -> 0.70 .. 0.88   (orange)
    structural walls 0.96                                 (dark red)

The slab front/back walls (the only particles outside the mid-y band) are
dropped -- they would hide the pump interior.

usage: pump_structure_frames.py CASE_DIR OUT_DIR DT VMAX
"""
import os
import struct
import sys

import numpy as np

DX = 0.005
V_FLUID = 0.70
V_ROTOR0, V_ROTOR1 = 0.70, 0.88
V_WALL = 0.96


def load(path):
    data = open(path, "rb").read()
    num = struct.unpack("<I", data[16:20])[0]
    a = np.frombuffer(data, dtype="<f4", offset=128).reshape(-1, 4)[:num]
    return a, data[:128]


def main():
    case_dir, out_dir, dt, vmax = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    deck = np.fromfile(os.path.join(case_dir, "input.sphbin"), dtype="<f8", offset=128).reshape(-1, 14)
    it = deck[:, 9]
    y = deck[:, 1]
    fluid = np.flatnonzero(it > 0)
    rotor = np.flatnonzero(it == -3)
    walls = np.flatnonzero((it <= 0) & (it != -3) & (np.abs(y - 0.03) < 0.0145))
    nf = len(fluid)
    groups = [fluid, rotor, walls]
    keep = np.concatenate(groups)
    lo = deck[fluid, :3].min(axis=0) - 4 * DX
    hi = deck[fluid, :3].max(axis=0)
    nx = int((hi[0] - lo[0]) / DX) + 9
    ny = int((hi[1] - lo[1]) / DX) + 9
    nz = int((hi[2] - lo[2]) / DX) + 9
    os.makedirs(out_dir, exist_ok=True)
    frames = sorted(n for n in range(100000)
                    if os.path.exists(os.path.join(case_dir, "result%d.sphbin" % n)))
    for idx, n in enumerate(frames):
        cur, hdr = load(os.path.join(case_dir, "result%d.sphbin" % n))
        num = len(cur)
        if idx + 1 < len(frames):
            nxt, _ = load(os.path.join(case_dir, "result%d.sphbin" % frames[idx + 1]))
            d = nxt[:, :3].astype(np.float64) - cur[:, :3]
            v = np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2) / dt
        else:
            v = np.zeros(num)
        # contact pressure: fluid pressure averaged on the 0.005 lattice
        fx, fy, fz = cur[fluid, 0], cur[fluid, 1], cur[fluid, 2]
        fp = cur[fluid, 3].astype(np.float64)
        ix = np.clip(np.rint((fx - lo[0]) / DX).astype(np.int64), 0, nx - 1)
        iy = np.clip(np.rint((fy - lo[1]) / DX).astype(np.int64), 0, ny - 1)
        iz = np.clip(np.rint((fz - lo[2]) / DX).astype(np.int64), 0, nz - 1)
        inside = (fx > lo[0]) & (fx < hi[0]) & (fy > lo[1]) & (fy < hi[1]) & (fz > lo[2]) & (fz < hi[2])
        acc = np.zeros((nz, ny, nx))
        cnt = np.zeros((nz, ny, nx), np.int64)
        np.add.at(acc, (iz[inside], iy[inside], ix[inside]), fp[inside])
        np.add.at(cnt, (iz[inside], iy[inside], ix[inside]), 1)
        pm = np.zeros_like(acc)
        occ = cnt > 0
        pm[occ] = acc[occ] / cnt[occ]
        pmax = np.percentile(fp[inside], 99.5) if inside.any() else 1.0
        if not np.isfinite(pmax) or pmax <= 0:
            pmax = 1.0
        rx, ry, rz = cur[rotor, 0], cur[rotor, 1], cur[rotor, 2]
        cx = np.clip(np.rint((rx - lo[0]) / DX).astype(np.int64), 0, nx - 1)
        cy = np.clip(np.rint((ry - lo[1]) / DX).astype(np.int64), 0, ny - 1)
        cz = np.clip(np.rint((rz - lo[2]) / DX).astype(np.int64), 0, nz - 1)
        acc_r = np.zeros(len(rotor))
        cnt_r = np.zeros(len(rotor), np.int64)
        for dz in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                for dx in (-2, -1, 0, 1, 2):
                    jx, jy, jz = cx + dx, cy + dy, cz + dz
                    ok = (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny) & (jz >= 0) & (jz < nz)
                    vb = np.zeros(len(rotor))
                    vb[ok] = pm[jz[ok], jy[ok], jx[ok]]
                    m2 = vb > 0
                    acc_r[m2] += vb[m2]
                    cnt_r[m2] += 1
        pc = np.where(cnt_r > 0, acc_r / np.maximum(cnt_r, 1), 0.0)
        out = np.empty((len(keep), 4), dtype="<f4")
        out[:, :3] = cur[keep, :3]
        vals = np.empty(len(keep), dtype=np.float32)
        vals[:nf] = np.clip(v[fluid] / vmax, 0.0, 1.0) * V_FLUID
        vals[nf:nf + len(rotor)] = V_ROTOR0 + np.clip(pc / pmax, 0.0, 1.0) * (V_ROTOR1 - V_ROTOR0)
        vals[nf + len(rotor):] = V_WALL
        out[:, 3] = vals
        hdr2 = bytearray(hdr)
        struct.pack_into("<I", hdr2, 16, len(keep))
        struct.pack_into("<I", hdr2, 20, len(keep))
        struct.pack_into("<I", hdr2, 24, 0)
        with open(os.path.join(out_dir, "result%d.sphbin" % n), "wb") as f:
            f.write(hdr2)
            f.write(np.ascontiguousarray(out).tobytes())
        if idx % 100 == 0:
            print("frame %d/%d" % (idx, len(frames)), flush=True)
    print("wrote %d frames to %s: fluid %d, rotor %d, walls %d (total %d)"
          % (len(frames), out_dir, nf, len(rotor), len(walls), len(keep)))


if __name__ == "__main__":
    main()
