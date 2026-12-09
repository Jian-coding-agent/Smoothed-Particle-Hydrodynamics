"""pump_v6 three-phase deck: water in the tanks, air in the pump loop.

The geometry is pump_v6's, unchanged (make_pump_v6.py builds it).  This script
only re-assigns the phase of the parts:

    water_lower / water_upper        -> liquid   (itype 2, rho 1000)
    water_casing / _volute / _eye /             vapour/air in the pump loop
    _suction / _suction_bend / _discharge_bend
    _riser / _elbow / _out           -> gas      (itype 3, rho 1.2)

which is the self-priming start: the suction line and the casing hold air, the
tanks hold water.  `--primed` leaves the loop full of water (gas nowhere, i.e.
the deck is the single-phase one but with itype = 2), and `--tanks` also fills
the two tank head spaces with gas (a closed air volume; see
docs/THREEPHASE_PUMP.md sec. 8).

The solver reads the phase from itype: 2 = liquid, 3 = gas.

    python cases/pump_v6_case/make_pump_v6_3p.py            # air-loop deck
    python cases/pump_v6_case/make_pump_v6_3p.py --tanks    # + tank head spaces
    python cases/pump_v6_case/make_pump_v6_3p.py --json     # only regenerate the STLs/case.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                                        # make_pump_v6
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "..", "tools"))   # geom2deck

import make_pump_v6 as m6                          # noqa: E402  (the v6 generator)
import geom2deck as g2d                            # noqa: E402

LOOP = ("water_casing", "water_volute", "water_eye", "water_suction",
        "water_suction_bend", "water_discharge_bend", "water_riser",
        "water_elbow", "water_out")

RHO_LIQ = 1000.0
RHO_GAS = 1.2


def build_case(air_loop=True, air_tanks=False):
    case = m6.build_case()
    for p in case["parts"]:
        if p["name"] in LOOP:
            p["itype"] = 3.0 if air_loop else 2.0
            p["rho"] = RHO_GAS if air_loop else RHO_LIQ
        elif p["name"] in ("water_lower", "water_upper"):
            p["itype"] = 2.0
            p["rho"] = RHO_LIQ
    if air_tanks:
        # the tank head spaces: lower tank L_LEVEL..LZ1, upper tank U_LEVEL..UZ1.
        # A gas column that reaches the open top of the lower tank (z = 0) is the
        # atmosphere: its own free surface sits at p = 0, and the weight of the
        # column is rho_g*g*h ~ 3 Pa.
        T = m6.T
        case["parts"].append({
            "name": "air_lower", "role": "fluid", "itype": 3.0, "rho": RHO_GAS,
            "geom": {"type": "boxes", "boxes": [[m6.LX0 + T, m6.LY0 + T, m6.L_LEVEL,
                                                 m6.LX1 - T, m6.LY1 - T, m6.LZ1]]}})
        case["parts"].append({
            "name": "air_upper", "role": "fluid", "itype": 3.0, "rho": RHO_GAS,
            "geom": {"type": "boxes", "boxes": [[m6.UX0 + T, m6.UY0 + T, m6.U_LEVEL,
                                                 m6.UX1 - T, m6.UY1 - T, m6.UZ1]]}})
    return case


def main():
    air_loop = "--primed" not in sys.argv
    air_tanks = "--tanks" in sys.argv
    json_only = "--json" in sys.argv
    case = build_case(air_loop=air_loop, air_tanks=air_tanks)
    out = os.path.join(HERE, "case_3p.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(case, f, indent=2)
    print("wrote case_3p.json (%d parts, loop=%s, tanks=%s)"
          % (len(case["parts"]), "air" if air_loop else "water",
             "air" if air_tanks else "none"))
    if json_only:
        return
    grid, parts = g2d.build(case, HERE, verbose=True)
    rows, report, pids = g2d.assemble(grid, parts, return_pids=True)
    name = "input_3p.sphbin" if not air_tanks else "input_3p_tanks.sphbin"
    g2d.write_sphbin(os.path.join(HERE, name), rows, hsml=0.005, dt=5e-6)
    np.savez(os.path.join(HERE, "input_3p_parts.npz"),
             fluid_pids=pids["fluid"],
             part_names=np.array([p["name"] for p in case["parts"]]))
    n = sum(r.shape[0] for r in rows)
    print("total %d particles: fluid %d, elastic %d, rigid %d"
          % (n, report["fluid"]["n"], report["elastic"]["n"], report["rigid"]["n"]))


if __name__ == "__main__":
    main()
