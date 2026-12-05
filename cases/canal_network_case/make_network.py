#!/usr/bin/env python3
"""Assemble several reaches into one canal-network deck.

A network is a list of axis-aligned rectangular reaches plus the openings where
they meet.  Each reach becomes: a bed box and two side-wall boxes; a wall is
split into two segments wherever another reach opens into it.  Everything else
(fluid region, layer thinning, deck writing) is `tools/geom2deck.py`.

Topology of the demo:

        y
        ^        branch (0.16 m wide, dead end)
        |        |
        |        |
        +--------+------------------> x   main canal (0.26 m wide)
        0        1.2                2.4

usage:
    python cases/canal_network_case/make_network.py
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
T = 0.01                       # wall thickness, one lattice layer per face
BED_T = 0.02

# reach: axis ('x' or 'y'), from/to along the axis, centre of the cross axis,
# clear water width, bed elevation, wall height
REACHES = [
    dict(name="main", axis="x", a0=0.00, a1=2.40, c=0.15, w=0.26,
         zbed=0.00, top=0.30),
    dict(name="branch", axis="y", a0=0.30, a1=0.90, c=1.22, w=0.14,
         zbed=0.00, top=0.30),
]
# wall openings: the branch mouth in the main canal's +y wall
OPENINGS = [dict(reach="main", side="+", a0=1.12, a1=1.32)]

# fluid: the upper main reach, filled to 0.20 m
WATER = [dict(name="water_main", box=(0.02, 0.03, 0.01, 1.10, 0.27, 0.20))]


def reach_walls(r):
    """(side, y_or_x of the wall lattice line) for the two side walls."""
    half = r["w"] / 2.0 + T / 2.0
    return [(s, r["c"] + s * half) for s in (-1, +1)]


def wall_box(r, side, line, a0, a1):
    """Axis-aligned box of a wall segment."""
    if r["axis"] == "x":
        return [a0, line - T / 2, r["zbed"] - BED_T, a1, line + T / 2, r["top"]]
    return [line - T / 2, a0, r["zbed"] - BED_T, line + T / 2, a1, r["top"]]


def build_case():
    boxes = []

    def part(name, bx, role="rigid", **kw):
        p = {"name": name, "role": role,
             "geom": {"type": "boxes", "boxes": [bx]}}
        p.update(kw)
        return p

    parts = []
    for r in REACHES:
        # bed
        if r["axis"] == "x":
            bed = [r["a0"], r["c"] - r["w"] / 2 - T, r["zbed"] - BED_T,
                   r["a1"], r["c"] + r["w"] / 2 + T, r["zbed"]]
        else:
            bed = [r["c"] - r["w"] / 2 - T, r["a0"], r["zbed"] - BED_T,
                   r["c"] + r["w"] / 2 + T, r["a1"], r["zbed"]]
        parts.append(part(r["name"] + "_bed", bed))
        # side walls, split at the openings that belong to this reach
        for s, line in reach_walls(r):
            cuts = []
            for o in OPENINGS:
                if o["reach"] != r["name"]:
                    continue
                side_sign = +1 if s > 0 else -1
                if (o["side"] == "+" and side_sign > 0) or (o["side"] == "-" and side_sign < 0):
                    cuts.append((o["a0"], o["a1"]))
            segs = [(r["a0"], r["a1"])]
            for c0, c1 in cuts:
                nxt = []
                for s0, s1 in segs:
                    if c1 <= s0 or c0 >= s1:
                        nxt.append((s0, s1))
                        continue
                    if c0 > s0:
                        nxt.append((s0, c0))
                    if c1 < s1:
                        nxt.append((c1, s1))
                segs = nxt
            for k, (s0, s1) in enumerate(segs):
                parts.append(part("%s_wall%s_%d" % (r["name"], "+" if s > 0 else "-", k),
                                  wall_box(r, s, line, s0, s1)))
    # dead ends
    parts.append(part("end_x1", [2.39, 0.00, -BED_T, 2.40, 0.30, 0.30]))
    parts.append(part("end_x0", [0.00, 0.00, -BED_T, 0.01, 0.30, 0.30]))
    parts.append(part("end_y1", [1.12, 0.89, -BED_T, 1.32, 0.90, 0.30]))

    for w in WATER:
        parts.append({"name": w["name"], "role": "fluid",
                      "geom": {"type": "boxes", "boxes": [list(w["box"])]}})
    return {"spacing": DX,
            "domain": {"min": [0.0, 0.0, -0.03], "max": [2.42, 0.92, 0.32]},
            "parts": parts}


def main():
    case = build_case()
    with open(os.path.join(HERE, "case.json"), "w", encoding="utf-8") as f:
        json.dump(case, f, indent=2)
    grid, parts = g2d.build(case, HERE, verbose=True)
    rows, report = g2d.assemble(grid, parts)
    g2d.write_sphbin(os.path.join(HERE, "input.sphbin"), rows, hsml=0.01, dt=1e-5)
    print("network deck: %d particles (fluid %d, rigid %d)"
          % (sum(r.shape[0] for r in rows), report["fluid"]["n"],
             report["rigid"]["n"]))

    # plan view
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans SC"]
    plt.rcParams["axes.unicode_minus"] = False
    allr = np.concatenate(rows, 0)
    it = allr[:, 9]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.scatter(allr[it > 0, 0], allr[it > 0, 1], s=0.4, c="#1f77b4", label="水")
    ax.scatter(allr[it <= 0, 0], allr[it <= 0, 1], s=0.15, c="0.55", label="渠壁/渠底")
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("一主一支的分水渠系（俯视）：主渠 0.26 m + 支渠 0.14 m，分水口 0.20 m")
    ax.legend(markerscale=8, loc="upper left", fontsize=8)
    fig.tight_layout()
    out = os.path.join(HERE, "plan.png")
    fig.savefig(out, dpi=120)
    print("wrote", out)


if __name__ == "__main__":
    main()
