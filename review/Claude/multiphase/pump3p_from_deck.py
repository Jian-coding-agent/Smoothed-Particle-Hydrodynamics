#!/usr/bin/env python3
"""Three-phase pump_v6 decks from the single-phase one, without the STLs.

make_pump_v6_3p.py builds these decks from the geometry (it needs the STLs
that make_pump_v6.py writes).  This does the same on an existing pump_v6 deck:

  default    the liquid inside the two tank water boxes stays water (itype 2);
             every other fluid particle (casing, volute, eye, suction line,
             discharge line) becomes air (itype 3, rho 1.2, mass 1.2 dx^3).
  --primed   the loop keeps its water (itype 2 everywhere).
  --tanks    also fills both tank head spaces with air on the deck's lattice,
             from the water level to the top of the tank walls (the lower tank
             is open at z = 0, the upper one closed at z = 0.32), and the bore of
             the dry return pipe, wherever no deck particle is within 0.75 dx.
             Only sites face-connected to the water get air: none inside a wall.
             These rows go after the deck's fluid rows, so the fluid stays first.
             Run such a deck with SPH_MP_OPEN=0: every liquid surface is then
             under air, and every void in the liquid is vapour (MULTIPHASE
             review L7).
  --lid      closes the lower tank with three wall layers at z = 0.005..0.015,
             and fills the gap above the return pipe in the upper tank's left
             wall (PUMP-2026-12-05 C34) with wall particles, the pipe's bore left
             open in both.  It also fills every one-site hole in the static walls
             (an empty site with static wall sites on both sides along x, y or z,
             not within 2 sites of the rotor), in three passes.  Without that the
             air leaks through the diagonal gaps of the 45-degree return pipe's
             wall, which open to the outside at the upper tank (review V20).
             The air must not border a void (review L11): with the lid the two
             head spaces and the return pipe are one closed air volume, about
             30 L, which water pumped from one tank to the other does not
             compress.

The deck's own walls and rotor are kept as they are; --lid only adds wall particles.

Usage: pump3p_from_deck.py <pump_v6 .sphbin deck> <out .sphbin> [--primed] [--tanks] [--lid] [--dx 0.005]
"""
import sys

import numpy as np

args = sys.argv[1:]
src, dst = args[0], args[1]
primed = "--primed" in args
tanks = "--tanks" in args
lid = "--lid" in args
dx = float(args[args.index("--dx") + 1]) if "--dx" in args else 0.005
T = 0.015                                                     # make_pump_v6.py
LOWER = ((-0.56 + T, 0.02 + T, -0.46 + T), (-0.18 - T, 0.28 - T, -0.24))
UPPER = ((-0.14 + T, 0.02 + T, 0.06 + T), (0.24 - T, 0.28 - T, 0.16))
HEAD_LOWER = ((-0.56 + T, 0.02 + T, -0.24), (-0.18 - T, 0.28 - T, 0.00))   # open top
HEAD_UPPER = ((-0.14 + T, 0.02 + T, 0.16), (0.24 - T, 0.28 - T, 0.32))     # ceiling
RET = (np.array([-0.125, 0.12, 0.28]), np.array([-0.49, 0.12, -0.085]))     # return pipe axis
R_CLEAR = 0.0226                                    # its bore inside the wall particles
LID = ((-0.56, 0.02, 0.005), (-0.18, 0.28, 0.015))   # over the lower tank and its walls
UWALL = ((-0.14, 0.02, 0.075), (-0.125, 0.28, 0.335))   # the upper tank's left wall slab
RHO_GAS = 1.2

with open(src, "rb") as f:
    head = bytearray(f.read(128))
    body = np.fromfile(f, dtype="<f8")
num = int.from_bytes(head[16:20], "little")      # magic 8, version, hsize, num, ntotal
nfl = int.from_bytes(head[20:24], "little")
nf = int.from_bytes(head[28:32], "little")
assert nf == 14 and body.size == num * 14, "expected a float64 14-field deck"
a = body.reshape(num, 14).copy()
fluid = a[:, 9] > 0
assert fluid[:nfl].all() and not fluid[nfl:].any(), "expected the fluid rows first"
eps = 0.25 * dx


def inside(lo, hi):
    x = a[:, 0:3]
    return np.all((x >= np.array(lo) - eps) & (x <= np.array(hi) + eps), axis=1)


def lattice(lo, hi):
    ax = [np.arange(np.ceil(l / dx - 1e-9), np.floor(h / dx + 1e-9) + 1) * dx for l, h in zip(lo, hi)]
    return np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1).reshape(-1, 3)


def in_bore(g, r):
    u = RET[1] - RET[0]
    L = np.linalg.norm(u)
    u = u / L
    d = g - RET[0]
    t = d @ u
    return (t >= 0.0) & (t <= L) & (np.linalg.norm(d - np.outer(t, u), axis=1) < r)


def wall_rows(pos):
    r = np.zeros((pos.shape[0], 14))
    r[:, 0:3] = pos
    r[:, 7] = 1000.0
    r[:, 8] = 1000.0 * dx ** 3
    r[:, 9] = -2.0
    r[:, 10:13] = pos
    r[:, 13] = 1000.0
    return r


def gas_rows(pos):
    r = np.zeros((pos.shape[0], 14))
    r[:, 0:3] = pos
    r[:, 7] = RHO_GAS
    r[:, 8] = RHO_GAS * dx ** 3
    r[:, 9] = 3.0
    r[:, 10:13] = pos
    r[:, 13] = RHO_GAS
    return r


tank = inside(*LOWER) | inside(*UPPER)
gas = fluid & ~tank if not primed else np.zeros(num, bool)
a[gas, 3] = 0.0
a[gas, 4:7] = 0.0
a[gas, 7] = RHO_GAS
a[gas, 8] = RHO_GAS * dx ** 3
a[gas, 9] = 3.0
a[gas, 13] = RHO_GAS

extra = np.zeros((0, 14))
lidw = np.zeros((0, 14))
if tanks or lid:
    from scipy import ndimage as nd
    from scipy.spatial import cKDTree
    tree = cKDTree(a[:, 0:3])
    ijk0 = np.round(a[:, 0:3] / dx).astype(np.int64)
    LO = ijk0.min(0) - 4
    SHAPE = tuple(ijk0.max(0) - LO + 5)


def grid(ijk):
    return tuple((ijk - LO).T)


if lid:
    # the walls first, so that neither the gaps nor the air overlap them
    blocks = []
    for name, g in (("lid", lattice(*LID)), ("upper-tank wall gap", lattice(*UWALL))):
        g = g[~in_bore(g, R_CLEAR)]
        free = tree.query(g, distance_upper_bound=0.75 * dx)[0] == np.inf
        blocks.append(g[free])
        print("%s: %d lattice sites, %d walls" % (name, g.shape[0], int(free.sum())))
    lid_pos = np.concatenate(blocks)
    # one-site holes in the static walls (C34's "W W . W"; the return pipe's diagonal gaps)
    occ = np.zeros(SHAPE, np.int8)                       # 0 empty, 1 fluid, 2 static wall, 3 rotor
    it = a[:, 9]
    occ[grid(ijk0[it > 0])] = 1
    occ[grid(ijk0[(it < 0) & (it != -3.0)])] = 2
    occ[grid(np.round(lid_pos / dx).astype(np.int64))] = 2
    occ[grid(ijk0[it == -3.0])] = 3
    near_rotor = nd.binary_dilation(occ == 3, structure=np.ones((5, 5, 5), bool))
    filled = np.zeros(SHAPE, bool)
    for k in range(3):
        st = occ == 2
        sand = np.zeros(SHAPE, bool)
        for ax in range(3):
            sand |= np.roll(st, 1, ax) & np.roll(st, -1, ax)
        new = (occ == 0) & sand & ~near_rotor
        print("one-site wall holes, pass %d: %d" % (k + 1, int(new.sum())))
        if not new.any():
            break
        occ[new] = 2
        filled |= new
    hole_pos = (np.argwhere(filled) + LO) * dx
    lidw = wall_rows(np.concatenate([lid_pos, hole_pos]))
    tree = cKDTree(np.concatenate([a[:, 0:3], lidw[:, 0:3]]))
if tanks:
    blocks = []
    lo = np.minimum(RET[0], RET[1]) - R_CLEAR
    hi = np.maximum(RET[0], RET[1]) + R_CLEAR
    bore = lattice(lo, hi)
    bore = bore[in_bore(bore, R_CLEAR)]
    for name, g in (("lower head space", lattice(*HEAD_LOWER)), ("upper head space", lattice(*HEAD_UPPER)),
                    ("return pipe bore", bore)):
        # the deck's lattice sits on multiples of dx; the water rows exclude themselves
        free = tree.query(g, distance_upper_bound=0.75 * dx)[0] == np.inf
        blocks.append(g[free])
        print("%s: %d lattice sites, %d free" % (name, g.shape[0], int(free.sum())))
    g = np.concatenate(blocks)
    g = np.unique(np.round(g / dx).astype(np.int64), axis=0)            # the boxes and the bore overlap
    # air only where it is face-connected to the deck's main fluid body, none inside a wall
    ok = np.all((g - LO >= 0) & (g - LO < np.array(SHAPE)), axis=1)
    if not ok.all():
        raise SystemExit("air sites outside the deck's lattice box")
    fl = np.zeros(SHAPE, bool)
    fl[grid(ijk0[a[:, 9] > 0])] = True
    fl[grid(g)] = True
    lab, _ = nd.label(fl, structure=nd.generate_binary_structure(3, 1))
    main = np.argmax(np.bincount(lab[grid(ijk0[a[:, 9] > 0])])[1:]) + 1
    keep = lab[grid(g)] == main
    print("air sites: %d, %d face-connected to the water, %d dropped" % (g.shape[0], int(keep.sum()),
                                                                        int((~keep).sum())))
    extra = gas_rows(g[keep] * dx)

out = np.concatenate([a[:nfl], extra, a[nfl:], lidw])
head[16:20] = int(out.shape[0]).to_bytes(4, "little")
head[20:24] = int(nfl + extra.shape[0]).to_bytes(4, "little")
with open(dst, "wb") as f:
    f.write(bytes(head))
    out.astype("<f8").tofile(f)
fl = out[:, 9] > 0
print("%s: %d particles, liquid %d, gas %d (loop %d, head spaces %d), walls/rotor %d"
      % (dst, out.shape[0], int((out[:, 9] == 2.0).sum()), int((out[:, 9] == 3.0).sum()),
         int(gas.sum()), extra.shape[0], int((~fl).sum())))
