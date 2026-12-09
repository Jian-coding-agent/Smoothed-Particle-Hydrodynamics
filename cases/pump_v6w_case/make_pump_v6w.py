"""pump_v6 with four-layer walls at dx = 5 mm.

The repository's own rule (docs/GEOMETRY_INPUT.md sec. 3) is
``ceil(3*hsml/dx) + 1`` solid layers behind a wetted face, i.e. **4 layers =
20 mm** at dx = 5 mm.  pump_v6 was generated with

    tank walls   T        = 15 mm  -> 3.0 layers
    pipe walls   R_WALL - R_BORE = 15 mm -> 3.0
    volute wall  WALL_T   = 18 mm  -> 3.6
    return pipe  R_WALL_RET - R_BORE_RET = 17.5 mm -> 3.5

and ``check_deck.py`` on its deck reports only 68.7 % of the 50,018 wetted
faces with >= 4 cells, minimum 1.  This generator keeps the same geometry but
grows every wall outward to 20 mm (the bore, the channel and the tank interior
are unchanged; the extra thickness goes into the ambient space).

    python cases/pump_v6w_case/make_pump_v6w.py            # deck + case json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pump_v6_case"))

import make_pump_v6 as m6          # noqa: E402
import geom2deck as g2d            # noqa: E402

LOOP = ("water_casing", "water_volute", "water_eye", "water_suction",
        "water_suction_bend", "water_discharge_bend", "water_riser",
        "water_elbow", "water_out")


def main():
    # redirect the STL output of the v6 generator into this case
    m6.HERE = HERE
    m6.GEOM = os.path.join(HERE, "geom")
    os.makedirs(m6.GEOM, exist_ok=True)

    # ---- four-layer walls (20 mm at dx = 5 mm) -----------------------------
    m6.T = 0.020            # tank walls            15 -> 20 mm
    m6.WALL_T = 0.020       # volute spiral wall    18 -> 20 mm
    m6.R_WALL = 0.050       # suction/elbow/outlet  15 -> 20 mm of wall
    m6.R_WALL_RET = 0.045   # return pipe           17.5 -> 20 mm
    print("[deck] walls: T=%.1f mm WALL_T=%.1f mm R_WALL-R_BORE=%.1f mm "
          "R_WALL_RET-R_BORE_RET=%.1f mm"
          % (m6.T * 1e3, m6.WALL_T * 1e3, (m6.R_WALL - m6.R_BORE) * 1e3,
             (m6.R_WALL_RET - m6.R_BORE_RET) * 1e3))

    m6.make_geometry()
    case = m6.build_case()
    for p in case["parts"]:
        if p["name"] in LOOP:
            p["itype"] = 3.0
            p["rho"] = 1.2
        elif p["name"] in ("water_lower", "water_upper"):
            p["itype"] = 2.0
            p["rho"] = 1000.0
    with open(os.path.join(HERE, "case_3p.json"), "w", encoding="utf-8") as f:
        json.dump(case, f, indent=2)

    grid, parts = g2d.build(case, HERE, verbose=True)
    rows, report, pids = g2d.assemble(grid, parts, return_pids=True)
    g2d.write_sphbin(os.path.join(HERE, "input_3p.sphbin"), rows, hsml=0.005, dt=5e-6)
    np.savez(os.path.join(HERE, "input_3p_parts.npz"),
             fluid_pids=pids["fluid"],
             part_names=np.array([p["name"] for p in case["parts"]]))
    print("total %d particles: fluid %d, elastic %d, rigid %d"
          % (sum(r.shape[0] for r in rows), report["fluid"]["n"],
             report["elastic"]["n"], report["rigid"]["n"]))


if __name__ == "__main__":
    main()
