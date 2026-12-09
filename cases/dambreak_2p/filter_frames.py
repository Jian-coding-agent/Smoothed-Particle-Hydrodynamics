#!/usr/bin/env python3
"""Split a result series by phase for rendering.

The result frame carries no itype: the phase of row i is the itype of row i in
the deck (same order, the solver never reorders storage).  This script writes a
copy of every ``result*.sphbin`` that keeps only the particles of one phase, so
the viewer can render water and air separately (with their own colour scales).

Usage:
    python cases/dambreak_2p/filter_frames.py --deck cases/dambreak_2p/input.sphbin \
        --dir _local/dam2p/run2 --out _local/dam2p/water --phase water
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
    return dict(num=num, ntotal=ntotal, solnum=solnum, nfields=nfields,
                step=step, f32=bool(flags & 4), flags=flags, hsml=hsml, dt=dt,
                grid=(gx0, gy0, gz0, gx1, gy1, gz1))


def frame_number(path):
    return int("".join(c for c in os.path.basename(path) if c.isdigit()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", choices=("water", "air", "both"), default="water")
    ap.add_argument("--split", action="store_true",
                    help="water block first (ntotal, coloured by the field) and "
                         "gas second (solnum, painted grey by the viewer)")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--from", dest="frm", type=int, default=0)
    ap.add_argument("--to", dest="to", type=int, default=10 ** 9)
    args = ap.parse_args(argv)

    dh = read_header(args.deck)
    with open(args.deck, "rb") as f:
        f.seek(128)
        deck = np.frombuffer(f.read(), dtype="<f8" if not dh["f32"] else "<f4")
    deck = deck.reshape(dh["num"], dh["nfields"])
    it = deck[:, 9]
    if args.phase == "water":
        keep = (it > 0.0) & (it <= 2.5)
    elif args.phase == "air":
        keep = it > 2.5
    else:
        keep = it > 0.0
    idx = np.flatnonzero(keep)
    if args.split:
        idx = np.concatenate([np.flatnonzero((it > 0.0) & (it <= 2.5)),
                              np.flatnonzero(it > 2.5)])
        print("split: water %d (ntotal) + gas %d (solnum)"
              % ((it > 0.0).sum() - (it > 2.5).sum(), (it > 2.5).sum()))
    else:
        print("%s: %d of %d particles" % (args.phase, idx.size, dh["num"]))

    os.makedirs(args.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.dir, "result*.sphbin")),
                   key=frame_number)
    n = 0
    for path in files:
        k = frame_number(path)
        if k < args.frm or k > args.to or (k - args.frm) % args.every:
            continue
        h = read_header(path)
        dt = "<f4" if h["f32"] else "<f8"
        with open(path, "rb") as f:
            f.seek(128)
            a = np.frombuffer(f.read(), dtype=dt).reshape(h["num"], 4)
        a = a[idx]
        if args.split:
            nw = int(((it > 0.0) & (it <= 2.5)).sum())
            head = HDR.pack(b"SPHBIN\0\0", 1, 128, idx.size, nw, idx.size - nw, 4,
                            h["step"], h["flags"], h["hsml"], h["dt"], *h["grid"])
        else:
            head = HDR.pack(b"SPHBIN\0\0", 1, 128, idx.size, idx.size, 0, 4,
                            h["step"], h["flags"], h["hsml"], h["dt"], *h["grid"])
        with open(os.path.join(args.out, "result%d.sphbin" % k), "wb") as f:
            f.write(head)
            f.write(np.ascontiguousarray(a, dtype=dt).tobytes())
        n += 1
    print("wrote %d frames to %s" % (n, args.out))


if __name__ == "__main__":
    main()
