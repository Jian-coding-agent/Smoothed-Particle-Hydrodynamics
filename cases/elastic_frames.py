#!/usr/bin/env python3
"""Frames for the elastic-impeller case: fluid by velocity, solid by STRESS.

The result files store, in the 4th column, the pressure for fluid rows and the
Pia diagonal sum (a stress scalar) for the solid rows, so the impeller can be
coloured by its own stress without any projection.

    fluid  (rows [0, nf))        |v| / vmax        -> 0.00 .. 0.70
    solid  (itype == -2x rows)   |stress| / smax   -> 0.70 .. 1.00

usage: elastic_frames.py CASE_DIR OUT_DIR DT VMAX SMAX
"""
import os
import struct
import sys

import numpy as np


def load(path):
    data = open(path, "rb").read()
    num = struct.unpack("<I", data[16:20])[0]
    a = np.frombuffer(data, dtype="<f4", offset=128).reshape(-1, 4)[:num]
    return a, data[:128]


def main():
    case_dir, out_dir, dt, vmax, smax = (sys.argv[1], sys.argv[2],
                                         float(sys.argv[3]), float(sys.argv[4]),
                                         float(sys.argv[5]))
    deck = np.fromfile(os.path.join(case_dir, "input.sphbin"),
                       dtype="<f8", offset=128).reshape(-1, 14)
    it = deck[:, 9]
    nf = int((it > 0).sum())
    solid = np.flatnonzero(it < -10)
    keep = np.concatenate([np.arange(nf), solid])
    os.makedirs(out_dir, exist_ok=True)
    frames = sorted(n for n in range(100000)
                    if os.path.exists(os.path.join(case_dir, "result%d.sphbin" % n)))
    for idx, n in enumerate(frames):
        cur, hdr = load(os.path.join(case_dir, "result%d.sphbin" % n))
        if idx + 1 < len(frames):
            nxt, _ = load(os.path.join(case_dir, "result%d.sphbin" % frames[idx + 1]))
            d = nxt[:, :3].astype(np.float64) - cur[:, :3]
            v = np.sqrt((d ** 2).sum(axis=1)) / dt
        else:
            v = np.zeros(len(cur))
        vals = np.empty(len(keep), dtype=np.float32)
        vals[:nf] = np.clip(v[:nf] / vmax, 0.0, 1.0) * 0.70
        vals[nf:] = 0.70 + np.clip(np.abs(cur[solid, 3]) / smax, 0.0, 1.0) * 0.30
        out = np.empty((len(keep), 4), dtype="<f4")
        out[:, :3] = cur[keep, :3]
        out[:, 3] = vals
        hdr2 = bytearray(hdr)
        struct.pack_into("<I", hdr2, 16, len(keep))
        struct.pack_into("<I", hdr2, 20, len(keep))
        struct.pack_into("<I", hdr2, 24, 0)
        with open(os.path.join(out_dir, "result%d.sphbin" % n), "wb") as f:
            f.write(hdr2)
            f.write(np.ascontiguousarray(out).tobytes())
        if idx % 50 == 0:
            print("frame %d/%d" % (idx, len(frames)), flush=True)
    print("wrote %d frames to %s (fluid %d, solid %d)" % (len(frames), out_dir, nf, len(solid)))


if __name__ == "__main__":
    main()
