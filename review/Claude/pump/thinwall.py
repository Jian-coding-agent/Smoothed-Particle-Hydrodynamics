#!/usr/bin/env python3
"""Thin spots in the walls that enclose liquid: liquid lattice sites whose
distance to the outside air, through the walls, is under 3 lattice spacings.
The deck must be on a lattice of spacing DX.  Only sites in the given boxes
are reported (pools have a free surface and are excluded by the caller).
usage: thinwall.py <deck.sphbin> [x0,x1,y0,y1,z0,z1 ...]"""
import struct, sys, numpy as np
from scipy import ndimage as nd
DX = 0.005
b = open(sys.argv[1], 'rb').read()
n, nt, sol, nf = struct.unpack('<4I', b[16:32]); a = np.frombuffer(b[128:128 + 8 * n * nf], np.float64).reshape(n, nf)
ijk = np.round(a[:, :3] / DX).astype(int); lo = ijk.min(0) - 2; ijk -= lo
shape = ijk.max(0) + 3
occ = np.zeros(shape, np.int8)          # 0 empty, 1 fluid, 2 wall
occ[tuple(ijk[nt:].T)] = 2; occ[tuple(ijk[:nt].T)] = 1
lab, _ = nd.label(occ == 0)
edge = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
air = np.isin(lab, edge[edge > 0])
d = nd.distance_transform_edt(~air)        # lattice spacings to outside air
boxes = [tuple(map(float, s.split(','))) for s in sys.argv[2:]]
f = ijk[:nt]; df = d[tuple(f.T)]; xyz = a[:nt, :3]
sel = np.zeros(nt, bool)
for x0, x1, y0, y1, z0, z1 in boxes:
    sel |= (xyz[:, 0] >= x0) & (xyz[:, 0] <= x1) & (xyz[:, 1] >= y0) & (xyz[:, 1] <= y1) & (xyz[:, 2] >= z0) & (xyz[:, 2] <= z1)
print('liquid sites checked: %d' % sel.sum())
for thr in (2.0, 3.0, 3.5):
    print('  distance to outside air <= %.1f dx: %d' % (thr, (sel & (df <= thr + 1e-9)).sum()))
i = np.where(sel & (df <= 3.0 + 1e-9))[0]
if i.size:
    # cluster them
    from scipy.cluster.hierarchy import fcluster, linkage
    if i.size > 1:
        cl = fcluster(linkage(xyz[i], 'single'), 0.02, 'distance')
    else:
        cl = np.array([1])
    for c in np.unique(cl):
        m = i[cl == c]
        print('  cluster %2d: %4d sites  x %.3f..%.3f  y %.3f..%.3f  z %.3f..%.3f  min dist %.2f dx' % (
            c, m.size, *np.ravel(list(zip(xyz[m].min(0), xyz[m].max(0)))), df[m].min()))
