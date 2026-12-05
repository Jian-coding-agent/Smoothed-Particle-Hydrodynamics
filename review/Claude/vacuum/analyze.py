#!/usr/bin/env python3
"""Barometer-tube metrics from result*.sphbin frames.

usage: analyze.py <rundir> [<rundir> ...] [--every K] [--csv out.csv]

  col_h   water inside the tube above z = 0.305 (pool level), as an equivalent
          height: n * dx^3 / (0.09 * 0.11) [m]; 0.30 = tube full to the cap
  z99     99th percentile z of the fluid inside the tube [m]
  p_top   mean p of the tube fluid with z > 0.55 [kPa] (nan if none)
  pmin    min p over all fluid [kPa]
  pool    99th percentile z of the pool away from the tube (x < 0.255 or
          x > 0.545) [m]
  h       z99 - pool: height of the column top above the pool surface [m];
          with a vapour void at p_cav the column settles at |p_cav| / (rho g)
  nfree   fluid particles inside the tube above the pool level that have no
          fluid neighbour within 1.5 dx (isolated spray)
  vrms    RMS speed of the tube fluid between this frame and the previous one
          (|dx| / frame interval) [m/s]: column motion plus particle noise
"""
import glob, os, struct, sys
import numpy as np

DX, DT = 0.01, 1e-5
AREA = 0.09 * 0.11


def load(path):
    with open(path, "rb") as f:
        b = f.read()
    num, nt, sol, nf, step, flags = struct.unpack("<6I", b[16:40])
    dt = np.float32 if flags & 4 else np.float64
    a = np.frombuffer(b[128:], dtype=dt).reshape(num, nf)[:nt].astype(np.float64)
    return step, a


def metrics(a):
    x, z, p = a[:, 0], a[:, 2], a[:, 3]
    tube = (x >= 0.355) & (x <= 0.445) & (z >= 0.10)
    up = tube & (z >= 0.305)
    n_up = int(up.sum())
    top = tube & (z > 0.55)
    out = dict(col_h=n_up * DX ** 3 / AREA,
               z99=float(np.percentile(z[tube], 99)) if tube.any() else float("nan"),
               p_top=float(p[top].mean() / 1e3) if top.any() else float("nan"),
               pmin=float(p.min() / 1e3),
               pool=float(np.percentile(z[(x < 0.255) | (x > 0.545)], 99)))
    # isolated particles in the tube above the pool level
    nfree = 0
    if n_up:
        P = a[up, :3]
        Q = a[tube, :3]
        for i in range(0, len(P), 2048):
            d2 = ((P[i:i + 2048, None, :] - Q[None, :, :]) ** 2).sum(-1)
            nfree += int(((d2 < (1.5 * DX) ** 2).sum(1) <= 1).sum())
    out["nfree"] = nfree
    return out


def main():
    args = sys.argv[1:]
    every, csv = 1, None
    if "--every" in args:
        k = args.index("--every"); every = int(args[k + 1]); del args[k:k + 2]
    if "--csv" in args:
        k = args.index("--csv"); csv = args[k + 1]; del args[k:k + 2]
    rows = []
    for d in args:
        files = sorted(glob.glob(os.path.join(d, "result*.sphbin")),
                       key=lambda f: int(os.path.basename(f)[6:-7]))
        print("\n== %s (%d frames)" % (d, len(files)))
        print("%7s %7s %7s %8s %9s %7s %7s %6s %7s" % ("t[s]", "col_h", "z99", "p_top", "pmin", "pool", "h", "nfree", "vrms"))
        prev = None
        for k, f in enumerate(files):
            step, a = load(f)
            m = metrics(a)
            if prev is not None:
                tube = (a[:, 0] >= 0.355) & (a[:, 0] <= 0.445) & (a[:, 2] >= 0.10)
                dtf = (step - prev[0]) * DT
                v = np.sqrt(((a[tube, :3] - prev[1][tube, :3]) ** 2).sum(1)) / dtf
                m["vrms"] = float(np.sqrt((v ** 2).mean())) if tube.any() else float("nan")
            else:
                m["vrms"] = float("nan")
            prev = (step, a)
            if k % every and k != len(files) - 1:
                continue
            rows.append((os.path.basename(d.rstrip("/")), step * DT, m))
            print("%7.3f %7.3f %7.3f %8.2f %9.2f %7.3f %7.3f %6d %7.3f" % (step * DT, m["col_h"], m["z99"],
                  m["p_top"], m["pmin"], m["pool"], m["z99"] - m["pool"], m["nfree"], m["vrms"]))
    if csv:
        with open(csv, "w") as f:
            f.write("run,t,col_h,z99,p_top,pmin,pool,h,nfree,vrms\n")
            for r, t, m in rows:
                f.write("%s,%.5f,%.5f,%.5f,%.4f,%.4f,%.5f,%.5f,%d,%.5f\n" % (r, t, m["col_h"], m["z99"],
                        m["p_top"], m["pmin"], m["pool"], m["z99"] - m["pool"], m["nfree"], m["vrms"]))


if __name__ == "__main__":
    main()
