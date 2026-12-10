#!/usr/bin/env python3
"""Validation decks for the multi-phase model (dx = hsml = 5 mm, dt = 5 us build).

  piston  : sealed column 0.090 x 0.090 m: air 75 mm | water 100 mm | air 75 mm.
            The water column settles onto the lower air layer and oscillates
            between the two air springs.  Isothermal ideal gas:
              equilibrium  p_low - p_up = rho g H = 980 Pa,  p_low = -p_up = 490 Pa,
                           water drop  delta = rho g H / (p_atm (1/L1 + 1/L2)) = 0.363 mm
              period       T = 2 pi sqrt(rho H / (p_atm (1/L1 + 1/L2))) = 38.2 ms
  rest    : closed box 0.120 x 0.120 m: water 55 mm under 60 mm of air.  Must stay at
            rest: no gas under the water, no water in the gas, hydrostatic pressure.
  baro    : quasi-2-D closed tank (4 particles deep) with water 145 mm deep under air,
            and an inverted tube (inner 55 mm, open 100 mm under the surface) full of
            water to its cap, 0.300 m above the pool: the column top starts at
            -rho g h = -2943 Pa gauge.  With SPH_P_VAP = -2000 Pa (run it with
            SPH_MP_OPEN=0) the top cavitates and the column falls until
            p_air - rho g h = p_vap, where p_air rises as the water the column puts
            into the pool compresses the closed air: column drop 14.7 mm, pool rise
            2.8 mm, p_air 772 Pa, h = 0.283 m (baro.py prints this model).  With the
            physical p_vap (-98986 Pa) it holds.

Usage: make_cases.py <repo> <outdir>
"""
import json, os, subprocess, sys

repo, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)


def box(name, role, lo, hi, **kw):
    d = {"name": name, "role": role, "geom": {"type": "box", "min": lo, "max": hi}}
    d.update(kw)
    return d


def air(name, lo, hi):
    return box(name, "fluid", lo, hi, itype=3.0, rho=1.2)


def water(name, lo, hi):
    return box(name, "fluid", lo, hi, itype=2.0, rho=1000.0)


def closed_box(x1, y1, z1, t=0.020):
    """Walls (4 layers, 20 mm) around the inner box [0.010, x1] x [0.010, y1] x [0.010, z1]."""
    lo = 0.010 - t - 0.005   # walls occupy the lattice nodes outside the fluid
    return [
        box("floor", "rigid", [lo, lo, lo], [x1 + t + 0.005, y1 + t + 0.005, 0.005]),
        box("lid",   "rigid", [lo, lo, z1 + 0.005], [x1 + t + 0.005, y1 + t + 0.005, z1 + t + 0.005]),
        box("xlo",   "rigid", [lo, lo, lo], [0.005, y1 + t + 0.005, z1 + t + 0.005]),
        box("xhi",   "rigid", [x1 + 0.005, lo, lo], [x1 + t + 0.005, y1 + t + 0.005, z1 + t + 0.005]),
        box("ylo",   "rigid", [lo, lo, lo], [x1 + t + 0.005, 0.005, z1 + t + 0.005]),
        box("yhi",   "rigid", [lo, y1 + 0.005, lo], [x1 + t + 0.005, y1 + t + 0.005, z1 + t + 0.005]),
    ], [lo, lo, lo], [x1 + t + 0.005, y1 + t + 0.005, z1 + t + 0.005]


def write(name, parts, lo, hi):
    case = {"spacing": 0.005, "domain": {"min": lo, "max": hi}, "parts": parts}
    js = os.path.join(out, name + ".json")
    with open(js, "w") as f:
        json.dump(case, f, indent=1)
    subprocess.check_call([sys.executable, os.path.join(repo, "tools", "geom2deck.py"),
                           js, "--sphbin", os.path.join(out, name + ".sphbin"),
                           "--hsml", "0.005", "--dt", "5e-6", "--quiet"])


# lattice nodes sit on multiples of 5 mm; fluid boxes are inclusive of their nodes
# piston: air z 0.010..0.080 (15 rows), water 0.085..0.180 (20), air 0.185..0.255 (15)
walls, lo, hi = closed_box(0.100, 0.100, 0.255)
write("piston", walls + [air("air_low", [0.010, 0.010, 0.010], [0.100, 0.100, 0.080]),
                         water("water", [0.010, 0.010, 0.085], [0.100, 0.100, 0.180]),
                         air("air_up", [0.010, 0.010, 0.185], [0.100, 0.100, 0.255])], lo, hi)

# rest: water z 0.010..0.060 (11 rows), air 0.065..0.120 (12 rows)
walls, lo, hi = closed_box(0.120, 0.120, 0.120)
write("rest", walls + [water("water", [0.010, 0.010, 0.010], [0.120, 0.120, 0.060]),
                       air("air", [0.010, 0.010, 0.065], [0.120, 0.120, 0.120])], lo, hi)

# baro: tank inner x 0.010..0.400, y 0.010..0.025, z 0.010..0.495
#       pool water z 0.010..0.150, air above it; tube inner x 0.180..0.230,
#       walls x 0.160..0.175 / 0.235..0.250 from z 0.050, cap z 0.455..0.470
walls, lo, hi = closed_box(0.400, 0.025, 0.495)
tube = [
    box("tube_l",   "rigid", [0.160, lo[1], 0.050], [0.175, hi[1], 0.470]),
    box("tube_r",   "rigid", [0.235, lo[1], 0.050], [0.250, hi[1], 0.470]),
    box("tube_cap", "rigid", [0.160, lo[1], 0.455], [0.250, hi[1], 0.470]),
]
fluid = [
    water("pool", [0.010, 0.010, 0.010], [0.400, 0.025, 0.150]),
    water("column", [0.180, 0.010, 0.155], [0.230, 0.025, 0.450]),
    air("air_l", [0.010, 0.010, 0.155], [0.155, 0.025, 0.495]),
    air("air_r", [0.255, 0.010, 0.155], [0.400, 0.025, 0.495]),
    air("air_top", [0.155, 0.010, 0.475], [0.255, 0.025, 0.495]),
]
write("baro", walls + tube + fluid, lo, hi)
