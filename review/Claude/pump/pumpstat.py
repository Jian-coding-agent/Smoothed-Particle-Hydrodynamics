#!/usr/bin/env python3
"""pump_v6 metrics per result frame (x, y, z, p records; fluid first).

usage: pumpstat.py <rundir> [--every K] [--csv out.csv] [--orphans]

Regions (pump axis along y through (x, z) = (0.02, -0.36), R = radius about it):
  lower    x < -0.18, z < 0                        lower tank
  upper    -0.14 < x < 0.24, z > 0.06              upper tank
  suction  -0.18 <= x < 0.06, y < 0.145, z < -0.25 straight suction pipe + bend
  pump     R < 0.20, y >= 0.145, z < -0.16         casing, volute, discharge bend
  casing   R < 0.105, 0.165 <= y <= 0.235          impeller + tip gap
  eye      R < 0.045, 0.145 <= y < 0.20            eye in front of the impeller
  riser    0.045 < x < 0.145, -0.16 <= z < 0.06
Columns (volumes in litres, 1 particle = 0.125 mL; p in kPa gauge):
  t, L_lower, L_upper, L_suction, L_pump, L_riser, n_casing, n_eye,
  eye_p10, eye_p50, casing_p50, p99, pmax, pmin,
  vx_suc   mean x-velocity in the straight suction pipe (to the next frame; + = toward the pump)
  vz_ris   mean z-velocity in the riser (+ = up)
  n_out    fluid particles outside the deck's domain box
  orphans  fluid particles with no fluid neighbour within 3h (with --orphans)
"""
import glob, os, struct, sys
import numpy as np

DXP = 0.005
VOL_L = DXP ** 3 * 1000.0
BOX = ((-0.60, 0.34), (0.0, 0.30), (-0.58, 0.36))


def load(path):
    with open(path, "rb") as f:
        b = f.read()
    num, nt, sol, nf, step, flags = struct.unpack("<6I", b[16:40])
    dt = struct.unpack("<d", b[48:56])[0]
    a = np.frombuffer(b[128:], dtype=np.float32 if flags & 4 else np.float64).reshape(num, nf)
    return step, dt, a[:nt].astype(np.float64)


def frames(d):
    return sorted(glob.glob(os.path.join(d, "result*.sphbin")),
                  key=lambda f: int(os.path.basename(f)[6:-7]))


def regions(x, y, z):
    R = np.hypot(x - 0.02, z + 0.36)
    return {
        "lower": (x < -0.18) & (z < 0.0),
        "upper": (x > -0.14) & (x < 0.24) & (z > 0.06),
        "suction": (x >= -0.18) & (x < 0.06) & (y < 0.145) & (z < -0.25),
        "pump": (R < 0.20) & (y >= 0.145) & (z < -0.16),
        "casing": (R < 0.105) & (y >= 0.165) & (y <= 0.235),
        "eye": (R < 0.045) & (y >= 0.145) & (y < 0.20),
        "riser": (x > 0.045) & (x < 0.145) & (z >= -0.16) & (z < 0.06),
        "suc_straight": (x > -0.17) & (x < -0.07) & (y > 0.045) & (y < 0.105) & (z > -0.39) & (z < -0.33),
        "ris_mid": (x > 0.07) & (x < 0.12) & (y > 0.175) & (y < 0.225) & (z > -0.10) & (z < 0.05),
    }


def pct(v, q):
    return np.percentile(v, q) / 1e3 if v.size else np.nan


def main():
    args = sys.argv[1:]
    d = args[0]
    every = int(args[args.index("--every") + 1]) if "--every" in args else 1
    csv = args[args.index("--csv") + 1] if "--csv" in args else None
    orph = "--orphans" in args
    fs = frames(d)
    idx = list(range(0, len(fs), every))
    cols = ["t", "L_lower", "L_upper", "L_suction", "L_pump", "L_riser", "n_casing", "n_eye",
            "eye_p10", "eye_p50", "casing_p50", "p99", "pmax", "pmin", "vx_suc", "vz_ris", "n_out"]
    if orph:
        cols.append("orphans")
        from scipy.spatial import cKDTree
    rows = []
    for k in idx:
        step, dt, a = load(fs[k])
        x, y, z, p = a.T
        r = regions(x, y, z)
        vx_s = vz_r = np.nan
        if k + 1 < len(fs):
            s2, _, b = load(fs[k + 1])
            tt = (s2 - step) * dt
            if tt > 0:
                m = r["suc_straight"]
                if m.any():
                    vx_s = np.mean((b[m, 0] - x[m]) / tt)
                m = r["ris_mid"]
                if m.any():
                    vz_r = np.mean((b[m, 2] - z[m]) / tt)
        out = ~((x >= BOX[0][0]) & (x <= BOX[0][1]) & (y >= BOX[1][0]) & (y <= BOX[1][1])
                & (z >= BOX[2][0]) & (z <= BOX[2][1]))
        row = [step * dt, r["lower"].sum() * VOL_L, r["upper"].sum() * VOL_L,
               r["suction"].sum() * VOL_L, r["pump"].sum() * VOL_L, r["riser"].sum() * VOL_L,
               r["casing"].sum(), r["eye"].sum(),
               pct(p[r["eye"]], 10), pct(p[r["eye"]], 50), pct(p[r["casing"]], 50),
               pct(p, 99), p.max() / 1e3, p.min() / 1e3, vx_s, vz_r, out.sum()]
        if orph:
            tree = cKDTree(a[:, :3])
            cnt = tree.query_ball_point(a[:, :3], 3 * DXP, return_length=True)
            row.append(int((cnt <= 1).sum()))
        rows.append(row)
    fmt = {"t": "%7.3f", "n_casing": "%8d", "n_eye": "%6d", "n_out": "%6d", "orphans": "%7d"}
    print(" ".join("%8s" % c[:8] for c in cols))
    for row in rows:
        print(" ".join((fmt.get(c, "%8.3f") % v) if not (isinstance(v, float) and np.isnan(v)) else "%8s" % "nan"
                       for c, v in zip(cols, row)))
    if csv:
        with open(csv, "w") as f:
            f.write(",".join(cols) + "\n")
            for row in rows:
                f.write(",".join("%.6g" % v for v in row) + "\n")


if __name__ == "__main__":
    main()
