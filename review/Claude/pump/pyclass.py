#!/usr/bin/env python3
"""Re-do the SPH_CAV air/vapour classification in Python for result frames
(walls: 3x3x3 block; fluid: THR particles or more per 3x3x3 block; flood from
the box boundary, 6-connected; class A = air within a ball of 4 voxels).
AIRBOX (same format as SPH_CAV_AIRBOX) seeds the flood in the boxes and makes
every voxel in them class A, as the solver does.  The grid comes from an
SPH_CAV_DUMP file.
COMPMIN (default 50) is the smallest component COMP=1 lists.
usage: [THR=9] [COMP=1] [AIRBOX='x0,x1,y0,y1,z0,z1;...'] pyclass.py <vox.bin> <rundir> <frame> [<frame>...]
THR=1 reproduces the 2026-12-04 patch (every particle closes its block).
Prints the vapour volume and the class-V share per region; COMP=1 also lists
the largest vapour components."""
import sys, os, struct, numpy as np
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pumpstat as ps
b = open(sys.argv[1], 'rb').read()
nx, ny, nz = struct.unpack('<3i', b[:12]); ox, oy, oz, inv = struct.unpack('<4d', b[16:48])
def classify(xyz, nt):
    ix = np.floor((xyz[:, 0] - ox) * inv).astype(int); iy = np.floor((xyz[:, 1] - oy) * inv).astype(int); iz = np.floor((xyz[:, 2] - oz) * inv).astype(int)
    ok = (ix >= 0) & (iy >= 0) & (iz >= 0) & (ix < nx) & (iy < ny) & (iz < nz)
    fl = ok.copy(); fl[nt:] = False; wl = ok.copy(); wl[:nt] = False
    cnt = np.zeros((nz, ny, nx), np.int32); np.add.at(cnt, (iz[fl], iy[fl], ix[fl]), 1)
    blk = nd.convolve(cnt, np.ones((3, 3, 3), np.int32), mode='constant')
    occw = np.zeros((nz, ny, nx), bool); occw[iz[wl], iy[wl], ix[wl]] = True
    occw = nd.binary_dilation(occw, structure=np.ones((3, 3, 3), bool))
    occ = occw | (blk >= THR)
    lab, n = nd.label(~occ)
    edge = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]
                                    + ([lab[BOXM].ravel()] if BOXM is not None else [])))
    edge = edge[edge > 0]
    air = np.isin(lab, edge)
    vap = (~occ) & (~air)
    dist = nd.distance_transform_edt(~air)
    near = dist <= 4.0 + 1e-9
    if BOXM is not None:
        near |= BOXM
    return near, vap, lab, (ix, iy, iz, ok)
THR = int(os.environ.get('THR', '9'))
BOXM = None                      # voxels whose centre lies in an air box (k_cav_seed)
if os.environ.get('AIRBOX'):
    cz_, cy_, cx_ = np.meshgrid(oz + (np.arange(nz) + 0.5) / inv, oy + (np.arange(ny) + 0.5) / inv,
                                ox + (np.arange(nx) + 0.5) / inv, indexing='ij')
    BOXM = np.zeros((nz, ny, nx), bool)
    for bx in os.environ['AIRBOX'].split(';'):
        x0, x1, y0, y1, z0, z1 = [float(v) for v in bx.split(',')]
        BOXM |= (cx_ >= x0) & (cx_ <= x1) & (cy_ >= y0) & (cy_ <= y1) & (cz_ >= z0) & (cz_ <= z1)
    del cx_, cy_, cz_
rd = sys.argv[2]; fs = ps.frames(rd)
for k in [int(v) for v in sys.argv[3:]]:
    s, dt, a = ps.load(fs[k])
    import struct as st
    bb = open(fs[k], 'rb').read(); num, nt, sol, nf, stp, fl = st.unpack('<6I', bb[16:40])
    allp = np.frombuffer(bb[128:], dtype=np.float32 if fl & 4 else np.float64).reshape(num, nf)[:, :3].astype(np.float64)
    near, vap, lab, (ix, iy, iz, ok) = classify(allp, nt)
    cV = np.zeros(nt, bool); f = ok[:nt]
    cV[f] = ~near[iz[:nt][f], iy[:nt][f], ix[:nt][f]]
    x, y, z = a[:, 0], a[:, 1], a[:, 2]; r = ps.regions(x, y, z)
    print('t=%.3f  vapour voxels %d (%.3f L)' % (s * dt, vap.sum(), vap.sum() * 0.125e-3 * 1000 / 1000))
    print('   class V share: ' + '  '.join('%s %.1f%%' % (kk, 100 * cV[r[kk]].mean()) for kk in ['lower', 'upper', 'suction', 'pump', 'casing', 'eye', 'riser'] if r[kk].any()))
    vl, nv = nd.label(vap)
    if nv:
        sizes = nd.sum(vap, vl, index=np.arange(1, nv + 1))
        for c in np.argsort(sizes)[::-1][:5]:
            if sizes[c] < int(os.environ.get('COMPMIN', '50')): break
            zz, yy, xx = np.where(vl == c + 1)
            if os.environ.get('COMP'): print('   vapour comp %6d vox: x %6.3f..%6.3f y %5.3f..%5.3f z %6.3f..%6.3f' % (sizes[c], ox + xx.min() / inv, ox + (xx.max() + 1) / inv, oy + yy.min() / inv, oy + (yy.max() + 1) / inv, oz + zz.min() / inv, oz + (zz.max() + 1) / inv))
