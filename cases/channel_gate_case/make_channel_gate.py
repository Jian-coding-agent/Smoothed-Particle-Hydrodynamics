#!/usr/bin/env python3
"""Channel with a slowly lifted gate -- "渠道缓开闸" demonstration case.

Layout (all lengths in m, model scale, dx = 0.01):

    z
    ^
    |   free surface 0.25 - - - - - - - - - - -
    |  +-------------------+ gate (rises at V_LIFT)
    |  |   head pool       |#|
    |  |   x 0.02 .. 1.21  |#|   channel (dry)          basin
    |  +-------------------+#+------------------------+
    +--|-------------------|#|------------------------|----> x
       0                1.22 1.23                   2.06      3.06

The gate is a rigid wall part whose deck velocity is +V_LIFT in z.  The solver
integrates wall velocities in k_update_pos and the wall-mirror term uses the
*relative* (fluid - wall) normal velocity, so a deck velocity is a moving wall:
this is the same mechanism the piston test (cases/piston_test) validates.  The
gate therefore rises at a constant 0.08 m/s and is not stopped by anything --
the run ends at t = 3.0 s, when the opening (0.24 m) is essentially the pool
depth (0.25 m).

Two decks are written from the same geometry:

    slow.sphbin      gate present, lift 0.08 m/s over 2.5 s  (缓开)
    instant.sphbin   no gate at all: the same water column is released at t = 0
                     (骤开 / dam break), the control case for the discharge
                     hydrograph

usage:
    python cases/channel_gate_case/make_channel_gate.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)

from tools import geom2deck as g2d  # noqa: E402

DX = 0.01
HSML = 0.01
DT = 1e-5
V_LIFT = 0.08                      # gate lift speed, m/s

# ---------------- domain ----------------
DX0, DX1 = 0.00, 3.06
DY0, DY1 = 0.00, 0.30
DZ0, DZ1 = -0.22, 0.56

# ---------------- head pool ----------------
PX0, PX1 = 0.02, 1.21
PY0, PY1 = 0.02, 0.28
PZ0, PZ1 = 0.01, 0.25              # bottom 0.01 above the bed, free surface 0.25

# ---------------- gate ----------------
GX0, GX1 = 1.22, 1.23
GY0, GY1 = 0.02, 0.28
GZ0, GZ1 = 0.00, 0.30              # z = 0.00 overlaps the bed -> the bed wins

# ---------------- downstream ----------------
BED_X1 = 2.06                      # channel bed ends here
CH_Y0, CH_Y1 = 0.00, 0.30
DROP_X0, DROP_X1 = 2.05, 2.07
BASIN_Z = -0.22
BASIN_X1 = 3.06
WALL_TOP = 0.30


def B(x0, y0, z0, x1, y1, z1):
    return [x0, y0, z0, x1, y1, z1]


def build_case(with_gate):
    case = {"spacing": DX,
            "domain": {"min": [DX0, DY0, DZ0], "max": [DX1, DY1, DZ1]},
            "parts": []}

    def part(name, boxes, role="rigid", **kw):
        p = {"name": name, "role": role,
             "geom": {"type": "boxes", "boxes": boxes}}
        p.update(kw)
        case["parts"].append(p)

    # ---- gate (before the shell: it must own the bed's top row under it, so
    # its lowest particle sits at z = 0.00 instead of one spacing higher) ----
    if with_gate:
        part("gate", [B(GX0, GY0, GZ0, GX1, GY1, GZ1)],
             velocity=[0.0, 0.0, V_LIFT])

    # ---- tank / channel shell ------------------------------------------
    # NOTE layers=0 (fill), not layers=2: the "layers" thinning keeps only the
    # N layers that touch a fluid or elastic cell *at t = 0*, so a dry stretch
    # of channel bed would be dropped entirely and the water released into it
    # falls straight through the floor.  A 3-cell bed is cheap enough to keep.
    part("bed", [B(DX0, CH_Y0, -0.02, BED_X1, CH_Y1, 0.00)])
    part("basin_floor", [B(DROP_X0, CH_Y0, BASIN_Z, BASIN_X1, CH_Y1, BASIN_Z + 0.02)])
    part("drop_face", [B(DROP_X0, CH_Y0, BASIN_Z + 0.02, DROP_X1, CH_Y1, -0.01)])
    part("wall_y0", [B(DX0, DY0, DZ0, DX1, DY0 + 0.01, WALL_TOP)])
    part("wall_y1", [B(DX0, DY1 - 0.01, DZ0, DX1, DY1, WALL_TOP)])
    part("wall_x0", [B(DX0, DY0, DZ0, DX0 + 0.01, DY1, WALL_TOP)])
    part("wall_x1", [B(DX1 - 0.01, DY0, DZ0, DX1, DY1, WALL_TOP)])

    # ---- water ---------------------------------------------------------
    part("water", [B(PX0, PY0, PZ0, PX1, PY1, PZ1)], role="fluid")
    return case


def hydrostatic_init(rows, z_surface):
    """Start the pool in hydrostatic equilibrium instead of at rho = rho0.

    The solver's EOS is p = c0^2 (rho - 1000), clamped at zero, so a density
    field rho = 1000 + rho0 g (z_s - z) / c0^2 is exactly the hydrostatic
    pressure.  Starting at rho0 everywhere (p = 0) lets the whole column
    collapse for one acoustic period and rings the pool; the measured p99 of
    that transient is ~4 kPa against a 2.4 kPa hydrostatic maximum.
    """
    g, c0 = 9.81, 48.0
    f = rows[0]
    p = 1000.0 * g * np.clip(z_surface - f[:, 2], 0.0, None)
    f[:, 3] = p                       # deck pressure column (recomputed anyway)
    f[:, 7] = 1000.0 + p / (c0 * c0)  # density -> EOS pressure
    return f[:, 7].min(), p.max()


def shell_check(rows):
    """Refuse a deck whose floor is not continuous: every (x, y) column of the
    channel and of the basin must have at least two rigid particles in it."""
    r = rows[2]                       # rigid block
    x, y, z = r[:, 0], r[:, 1], r[:, 2]
    ok = True
    for name, xlo, xhi, zlo, zhi in (("channel bed", 0.0, 2.06, -0.02, 0.0),
                                     ("basin floor", 2.05, 3.06, -0.22, -0.20)):
        sel = (x >= xlo - 1e-9) & (x <= xhi + 1e-9) & (z >= zlo - 1e-9) & (z <= zhi + 1e-9)
        col = np.unique(np.round(np.stack([x[sel], y[sel]], 1), 6), axis=0)
        nx = int(round((xhi - xlo) / DX)) + 1
        ny = int(round(0.30 / DX)) + 1
        print("  %-11s %6d particles over %5d of %5d columns"
              % (name, int(sel.sum()), len(col), nx * ny))
        if len(col) != nx * ny:
            ok = False
    if not ok:
        raise SystemExit("shell check failed: the floor has holes")
    return True


def write_variant(name, with_gate):
    case = build_case(with_gate)
    case_path = os.path.join(HERE, "case_%s.json" % name)
    with open(case_path, "w", encoding="utf-8") as f:
        json.dump(case, f, indent=2)

    print("\n=== %s ===" % name)
    grid, parts = g2d.build(case, HERE, verbose=True)
    rows, report, pids = g2d.assemble(grid, parts, return_pids=True)
    shell_check(rows)
    rmin, pmax = hydrostatic_init(rows, PZ1)
    print("hydrostatic start: rho_min %.4f kg/m3, p_max %.1f Pa"
          % (rmin, pmax))
    deck = os.path.join(HERE, "%s.sphbin" % name)
    g2d.write_sphbin(deck, rows, hsml=HSML, dt=DT)

    names = np.array([p["name"] for p in case["parts"]])
    gate_rows = np.zeros(0, np.int64)
    if with_gate:
        gi = int(np.flatnonzero(names == "gate")[0])
        gate_rows = np.flatnonzero(pids["rigid"] == gi + 1).astype(np.int64)
    nfluid = report["fluid"]["n"]
    np.savez(os.path.join(HERE, "%s_parts.npz" % name),
             fluid=report["fluid"]["n"], ntotal=nfluid,
             wall=nfluid + report["rigid"]["n"],
             gate_rows=gate_rows, part_names=names)
    print("%s: total %d = fluid %d + rigid %d  (gate rows %d)"
          % (name, sum(r.shape[0] for r in rows), nfluid,
             report["rigid"]["n"], gate_rows.size))
    return case, rows


def main():
    write_variant("slow", with_gate=True)
    write_variant("instant", with_gate=False)
    print("\nwrote slow.sphbin / instant.sphbin in %s" % HERE)


if __name__ == "__main__":
    main()
