#!/usr/bin/env python3
"""Filter result frames down to fluid + rotor rows for the 3D viewer.

The rotor (itype -3) lives in the wall block, and the slab front/back walls
would hide everything, so this keeps only fluid + rotor rows and rewrites the
header (num = fluid+rotor, ntotal = fluid, solnum = 0), which makes the
viewer's `--keep auto` render exactly those.

usage: filter_frames.py SRC_DIR DST_DIR DECK.sphbin
"""
import os
import struct
import sys

import numpy as np


def main():
    src_dir, dst_dir, deck_path = sys.argv[1:4]
    deck = np.fromfile(deck_path, dtype="<f8", offset=128).reshape(-1, 14)
    nf = int((deck[:, 9] > 0).sum())
    rot = np.flatnonzero(deck[:, 9] == -3)
    keep = np.sort(np.concatenate([np.arange(nf), rot]))
    os.makedirs(dst_dir, exist_ok=True)
    n = 0
    for name in sorted(os.listdir(src_dir)):
        if not (name.startswith("result") and name.endswith(".sphbin")):
            continue
        data = open(os.path.join(src_dir, name), "rb").read()
        num = struct.unpack("<I", data[16:20])[0]
        a = np.frombuffer(data, dtype="<f4", offset=128).reshape(-1, 4)[:num]
        b = a[keep]
        hdr = bytearray(data[:128])
        struct.pack_into("<I", hdr, 16, len(keep))
        # ntotal = everything we kept: the viewer's `--keep auto` uses
        # ntotal + solnum, so this renders fluid AND rotor rows
        struct.pack_into("<I", hdr, 20, len(keep))
        struct.pack_into("<I", hdr, 24, 0)
        with open(os.path.join(dst_dir, name), "wb") as f:
            f.write(hdr)
            f.write(np.ascontiguousarray(b, dtype="<f4").tobytes())
        n += 1
    print("wrote %d frames to %s: %d rows each (fluid %d + rotor %d)"
          % (n, dst_dir, len(keep), nf, len(rot)))


if __name__ == "__main__":
    main()
