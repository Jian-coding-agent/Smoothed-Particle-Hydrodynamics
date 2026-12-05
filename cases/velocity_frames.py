#!/usr/bin/env python3
"""Rebuild filtered frames with the 4th column = |velocity| (m/s).

Velocity comes from frame-to-frame differences of the positions (the solver
writes only x y z p).  dt is the frame interval of the run.

usage: velocity_frames.py SRC_DIR DST_DIR DT
"""
import os
import struct
import sys

import numpy as np


def load(path):
    data = open(path, "rb").read()
    num = struct.unpack("<I", data[16:20])[0]
    a = np.frombuffer(data, dtype="<f4", offset=128).reshape(-1, 4)[:num]
    return a


def main():
    src, dst, dt = sys.argv[1], sys.argv[2], float(sys.argv[3])
    os.makedirs(dst, exist_ok=True)
    frames = sorted(n for n in range(10 ** 6)
                    if os.path.exists(os.path.join(src, "result%d.sphbin" % n)))
    if not frames:
        print("no frames in", src)
        return
    n_out = 0
    for idx, n in enumerate(frames):
        a = load(os.path.join(src, "result%d.sphbin" % n))
        num = len(a)
        if idx + 1 < len(frames):
            b = load(os.path.join(src, "result%d.sphbin" % frames[idx + 1]))
            d0 = (b[:, 0] - a[:, 0]).astype(np.float64)
            d1 = (b[:, 1] - a[:, 1]).astype(np.float64)
            d2 = (b[:, 2] - a[:, 2]).astype(np.float64)
            v = (np.sqrt(d0 * d0 + d1 * d1 + d2 * d2) / dt).astype(np.float32)
        else:
            v = np.zeros(num, dtype=np.float32)
        out = np.empty((num, 4), dtype="<f4")
        out[:, :3] = a[:, :3]
        out[:, 3] = v
        hdr = bytearray(open(os.path.join(src, "result%d.sphbin" % n), "rb").read()[:128])
        with open(os.path.join(dst, "result%d.sphbin" % n), "wb") as f:
            f.write(hdr)
            f.write(np.ascontiguousarray(out).tobytes())
        n_out += 1
    print("wrote %d velocity frames to %s (dt=%.4f s)" % (n_out, dst, dt))


if __name__ == "__main__":
    main()
