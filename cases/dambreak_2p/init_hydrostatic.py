#!/usr/bin/env python3
"""Put a hydrostatic density field into a dam-break deck.

The deck is written at rest with ``rho = rho0`` everywhere, so every particle
starts at ``p = 0``: the first ~0.05 s of a run is the acoustic settling of the
column instead of the dam break itself (the free surface has to fall by
``H rho g H / c0^2`` before the bottom pressure reaches ``rho g H``).  This
script rewrites the deck's density column to

    rho = rho0 + rho0 g (z_surface - z) / c0^2        (water, z < z_surface)
    rho = rho0                                        (gas)

which is exactly ``p = rho g (z_surface - z)`` through the solver's EOS
``p = c0^2 (rho - rho0)``.  The vertical face at the dam still carries that
pressure -- that is the state before the gate is removed, and releasing it is
what starts the collapse.

Usage:
    python cases/dambreak_2p/init_hydrostatic.py \
        --deck cases/dambreak_2p/input.sphbin --out cases/dambreak_2p/input_hydro.sphbin \
        --level 0.40 --c 48
"""
import argparse
import struct

import numpy as np

HDR = struct.Struct("<8sIIIIIIII dd 6d 24x")
assert HDR.size == 128


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--level", type=float, required=True,
                    help="water surface elevation [m] of the initial column")
    ap.add_argument("--c", type=float, default=48.0,
                    help="liquid sound speed of the build (default 48)")
    ap.add_argument("--g", type=float, default=9.8)
    args = ap.parse_args(argv)

    with open(args.deck, "rb") as f:
        raw = f.read()
    head = raw[:128]
    (magic, ver, hs, num, ntotal, solnum, nfields, step, flags,
     hsml, dt, *grid) = HDR.unpack(head)
    if magic[:6] != b"SPHBIN":
        raise SystemExit("%s: not a .sphbin" % args.deck)
    if flags & 4:
        raise SystemExit("float32 deck not supported")
    a = np.frombuffer(raw[128:], dtype="<f8").reshape(num, nfields).copy()

    itype = a[:, 9]
    water = (itype > 0.0) & (itype <= 2.5)
    z = a[:, 2]
    depth = np.maximum(args.level - z, 0.0)
    p = 1000.0 * args.g * depth
    rho = 1000.0 + p / (args.c * args.c)
    a[water, 7] = rho[water]
    # gas: uniform rho0 (its own weight is 2.4 Pa over the tank height)
    gas = itype > 2.5
    a[gas, 7] = a[gas, 13]

    with open(args.out, "wb") as f:
        f.write(head)
        f.write(np.ascontiguousarray(a, dtype="<f8").tobytes())
    print("water %d: rho %.3f..%.3f (p %.1f..%.1f Pa), gas %d at rho0"
          % (water.sum(), a[water, 7].min(), a[water, 7].max(),
             p[water].min(), p[water].max(), gas.sum()))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
