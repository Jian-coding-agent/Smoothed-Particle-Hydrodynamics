#!/usr/bin/env python3
"""Dam-break diagnostics: per-frame metrics from the .sphbin result series.

Reads the 14-column deck once (for the per-particle phase / block split) and
then every ``result*.sphbin`` in a run directory.  The result frame is
``x, y, z, p`` (float32 when SPH_OUT_F32=1) -- the same layout the video
pipeline reads.

Metrics written one row per frame to a CSV:

    t             physical time [s]
    n_water/n_air particles inside the tank
    front         leading edge of the water on the floor [m]: the last 5 mm
                  x-bin with at least --mincount water particles below
                  --zfront, so spray ahead of the bore does not win
    front_max     raw max x of the same selection [m]
    runup         max z of the water [m]
    runup_p995    99.5th percentile z of the water (spray-robust)
    runup_x       x where the max sits [m]
    com_x/com_z   water centre of mass
    p_water_max / p_water_p99 / p_air_max / p_air_min   [Pa]
    air_bottom    gas particles with z < 0.03 (would mean air held under the
                  water after the flood passed)
    water_out     water particles outside the tank interior
    ke_water      kinetic energy from a finite difference of consecutive
                  frames is not available (the frame has no velocity); the
                  total water speed is estimated from positions only -- skip

Usage:
    python cases/dambreak_2p/analyze.py --deck cases/dambreak_2p/input.sphbin \
        --dir _local/dam2p/run --out _local/dam2p/run/metrics.csv
"""
import argparse
import glob
import os
import struct

import numpy as np

HDR = struct.Struct("<8sIIIIIIII dd 6d 24x")
assert HDR.size == 128


def read_header(path):
    with open(path, "rb") as f:
        raw = f.read(128)
    (magic, ver, hs, num, ntotal, solnum, nfields, step, flags,
     hsml, dt, gx0, gy0, gz0, gx1, gy1, gz1) = HDR.unpack(raw)
    if magic[:6] != b"SPHBIN":
        raise ValueError("%s: not a .sphbin file" % path)
    return dict(num=num, ntotal=ntotal, solnum=solnum, nfields=nfields,
                step=step, f32=bool(flags & 4), hsml=hsml, dt=dt,
                grid=(gx0, gy0, gz0, gx1, gy1, gz1))


def read_frame(path):
    h = read_header(path)
    dt = "<f4" if h["f32"] else "<f8"
    with open(path, "rb") as f:
        f.seek(128)
        a = np.frombuffer(f.read(), dtype=dt)
    if a.size != h["num"] * 4:
        raise ValueError("%s: %d values, expected %d" % (path, a.size, h["num"] * 4))
    a = a.reshape(h["num"], 4).astype(np.float64)
    return h, a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def read_deck(path):
    h = read_header(path)
    dt = "<f4" if h["f32"] else "<f8"
    with open(path, "rb") as f:
        f.seek(128)
        a = np.frombuffer(f.read(), dtype=dt).reshape(h["num"], h["nfields"])
    return h, a.astype(np.float64)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zfront", type=float, default=0.08,
                    help="z band used for the floor front (default 0.08 m)")
    ap.add_argument("--mincount", type=int, default=10,
                    help="particles a 1-spacing x-bin needs to count as front")
    args = ap.parse_args(argv)

    dh, deck = read_deck(args.deck)
    itype = deck[:, 9]
    water = (itype > 0.0) & (itype <= 2.5)
    gas = itype > 2.5
    mw = deck[:, 8]                     # per-particle mass
    dx = dh["hsml"]
    gx0 = dh["grid"][0]
    print("deck: %d particles, water %d, gas %d, wall %d, dx %.4g m"
          % (dh["num"], water.sum(), gas.sum(), (itype < 0).sum(), dx),
          flush=True)

    files = glob.glob(os.path.join(args.dir, "result*.sphbin"))
    if not files:
        raise SystemExit("no result*.sphbin in " + args.dir)
    files.sort(key=lambda p: int("".join(c for c in os.path.basename(p)
                                         if c.isdigit()) or -1))

    rows = []
    for path in files:
        h, x, y, z, p = read_frame(path)
        t = h["step"] * h["dt"]
        nw = int(water.sum())
        ng = int(gas.sum())
        # floor front -----------------------------------------------------
        sel = water & (z < args.zfront)
        xs = x[sel]
        front = front_max = np.nan
        if xs.size:
            front_max = float(xs.max())
            i0 = np.floor((xs - gx0) / dx).astype(np.int64)
            cnt = np.bincount(i0 - i0.min())
            ok = np.flatnonzero(cnt >= args.mincount)
            if ok.size:
                front = float(gx0 + (i0.min() + ok[-1] + 0.5) * dx)
        # run-up ----------------------------------------------------------
        if nw:
            zw = z[water]
            k = int(np.argmax(zw))
            runup = float(zw[k])
            runup_x = float(x[water][k])
            runup_p995 = float(np.percentile(zw, 99.5))
        else:
            runup = runup_x = runup_p995 = np.nan
        pw = p[water]
        pg = p[gas]
        rows.append(dict(
            t=t, n_water=nw, n_air=ng,
            front=front, front_max=front_max,
            runup=runup, runup_p995=runup_p995, runup_x=runup_x,
            com_x=float((x[water] * mw[water]).sum() / mw[water].sum()),
            com_z=float((z[water] * mw[water]).sum() / mw[water].sum()),
            p_water_max=float(pw.max()), p_water_p99=float(np.percentile(pw, 99)),
            p_air_max=float(pg.max()) if ng else np.nan,
            p_air_min=float(pg.min()) if ng else np.nan,
            air_bottom=int((gas & (z < 0.03)).sum()),
            # "outside" = past the fluid-side plane of the wall shell, i.e. the
            # particle is inside the solid block, not merely in the half gap
            # between the last fluid layer and the first wall layer.
            water_out=int((water & ((x < 0.0) | (x > 0.600) |
                                    (z < 0.0) | (z > 0.600))).sum()),
            gas_out=int((gas & ((x < 0.0) | (x > 0.600) |
                                (z < 0.0) | (z > 0.600) |
                                (y < 0.0) | (y > 0.040))).sum()),
        ))
        r = rows[-1]
        print("%7.3f s  front %.3f (max %.3f)  runup %.3f  water %d air %d  "
              "p_wmax %8.1f  p_amax %6.1f  air_bottom %4d"
              % (r["t"], r["front"], r["front_max"], r["runup"], r["n_water"],
                 r["n_air"], r["p_water_max"], r["p_air_max"], r["air_bottom"]),
              flush=True)

    keys = list(rows[0].keys())
    with open(args.out, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) if isinstance(r[k], int) else "%.9g" % r[k]
                             for k in keys) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
