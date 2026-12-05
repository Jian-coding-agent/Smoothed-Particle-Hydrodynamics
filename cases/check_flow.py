#!/usr/bin/env python3
"""Quantitative flow checks for the thin-slab pump/turbine runs (x-z plane).

usage: python cases/check_flow.py <frame0> <frameN> [pump|turbine] [step]
"""
import struct
import sys

import numpy as np


def load_sphbin(path):
    with open(path, "rb") as f:
        data = f.read()
    num = struct.unpack("<I", data[16:20])[0]
    a = np.frombuffer(data, dtype="<f4", offset=128).reshape(-1, 4)
    return a[:num]


def main():
    f0, f1, kind = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "pump")
    a0 = load_sphbin(f0)
    a1 = load_sphbin(f1)
    step = int(sys.argv[4]) if len(sys.argv) > 4 else 39500
    nf = struct.unpack("<I", open(f0, "rb").read()[20:24])[0]   # ntotal from header
    t = step * 5e-6
    vx = (a1[:, 0] - a0[:, 0]) / t
    vz = (a1[:, 2] - a0[:, 2]) / t
    x, z, p = a1[:, 0], a1[:, 2], a1[:, 3]
    print("frames: %s (%d rows) vs %s (%d rows), t = %.4f s, fluid block = first %d"
          % (f0, len(a0), f1, len(a1), t, nf))
    print("p: finite=%s  p50 %.0f  p99 %.0f  p99.9 %.0f  max %.0f Pa"
          % (np.isfinite(p).all(), np.percentile(p, 50), np.percentile(p, 99),
             np.percentile(p, 99.9), p.max()))

    if kind == "pump":
        xf, zf, vxf, vzf = x[:nf], z[:nf], vx[:nf], vz[:nf]
        r = np.hypot(xf, zf)
        cav = (r > 0.03) & (r < 0.14)
        th = np.arctan2(zf[cav], xf[cav])
        vt = -np.sin(th) * vxf[cav] + np.cos(th) * vzf[cav]   # CCW positive
        print("cavity annulus (0.03<r<0.14): n=%d  mean tangential v = %+.3f m/s (CCW +)"
              % (int(cav.sum()), vt.mean()))
        sel = {
            "top    (z .26-.285) vx": (np.abs(xf) < 0.25) & (zf > 0.26) & (zf < 0.285),
            "bottom (z -.285--.26) vx": (np.abs(xf) < 0.25) & (zf < -0.26) & (zf > -0.285),
            "right  (x .26-.285) vz": (xf > 0.26) & (xf < 0.285) & (np.abs(zf) < 0.25),
            "left   (x -.285--.26) vz": (xf < -0.26) & (xf > -0.285) & (np.abs(zf) < 0.25),
            "duct in  (bottom) vz": (np.abs(xf) < 0.015) & (zf < -0.115) & (zf > -0.26),
            "duct out (top) vz": (np.abs(xf) < 0.015) & (zf > 0.115) & (zf < 0.26),
        }
        for name, m in sel.items():
            if m.sum() > 0:
                print("  %-26s n=%6d  mean = %+.3f m/s" % (name, int(m.sum()),
                      (vxf[m] if "vx" in name else vzf[m]).mean()))
    else:
        xf, zf, vxf, vzf = x[:nf], z[:nf], vx[:nf], vz[:nf]
        jet = (zf > -0.02) & (zf < 0.02) & (xf > -0.10) & (xf < 0.10)
        tail = (zf > -0.035) & (zf < 0.02) & (xf > 0.40) & (xf < 0.50)
        print("jet region (|z|<0.02, x -0.10..0.10): n=%d mean vx = %+.3f m/s"
              % (int(jet.sum()), vxf[jet].mean() if jet.sum() else 0.0))
        print("tailrace (z -0.035..0.02, x 0.40..0.50): n=%d mean vx = %+.3f m/s"
              % (int(tail.sum()), vxf[tail].mean() if tail.sum() else 0.0))


if __name__ == "__main__":
    main()
