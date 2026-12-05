#!/usr/bin/env python3
"""Compare two result*.sphbin: header + fluid records byte for byte; wall/solid
records field by field (wall p is accumulated with atomicAdd in HEAD, so its
last bits differ between two runs of the same binary).
usage: fcmp.py a.sphbin b.sphbin   -> one line; exit 0 if header and fluid match"""
import sys, struct, numpy as np
def load(fn):
    b = open(fn, 'rb').read()
    num, nt, sol, nf, step, flags = struct.unpack('<6I', b[16:40])
    w = 4 if flags & 4 else 8
    return b, num, nt, nf, w
ba, num, nt, nf, w = load(sys.argv[1]); bb = load(sys.argv[2])[0]
hdr = ba[:128] == bb[:128]
fl = ba[128:128 + nt * nf * w] == bb[128:128 + nt * nf * w]
dt = np.float32 if w == 4 else np.float64
A = np.frombuffer(ba[128:], dt).reshape(num, nf)[nt:]; B = np.frombuffer(bb[128:], dt).reshape(num, nf)[nt:]
dpos = (A[:, :3] != B[:, :3]).sum()
dp = np.abs(A[:, 3].astype(float) - B[:, 3].astype(float))
rel = dp.max() / max(np.abs(A[:, 3]).max(), 1e-30)
print('header %s  fluid %s  wall xyz differ %d  wall p differ %d (max %.3g Pa, %.1e of max)' % (
    'same' if hdr else 'DIFF', 'identical' if fl else 'DIFFER', dpos, (dp > 0).sum(), dp.max(), rel))
sys.exit(0 if hdr and fl and dpos == 0 else 1)
