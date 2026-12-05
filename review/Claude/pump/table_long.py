#!/usr/bin/env python3
"""Table 3 of PUMP-2026-12-05.md (the 30 s run, markdown) at chosen times, from a
series.py CSV written with every frame.  Flows are the mean over the 0.5 s up
to t.  The return crest (0.267) is the upper-pool level at which water first
entered the return pipe.  usage: table_long.py <series.csv> t1,t2,..."""
import csv, sys
import numpy as np
r = list(csv.DictReader(open(sys.argv[1])))
c = {k: np.array([float(x[k]) if x[k] not in ('', 'nan') else np.nan for x in r]) for k in r[0]}
t = c['t']; dt = np.median(np.diff(t)); K = int(round(0.5 / dt))
rows = [('water in the impeller region, % of t = 0', lambda i: '%.0f %%' % c['impeller_pct'][i]),
        ('particles in the straight suction bore, % of t = 0', lambda i: '%.0f %%' % c['bore_npct'][i]),
        ('eye pressure, median, 0.5 s mean (kPa)', lambda i: '%.0f' % np.nanmean(c['eye_p50'][i - K + 1:i + 1])),
        ('flow into the suction mouth (L/s)', lambda i: '%.2f' % np.nanmean(c['q_mouth'][i - K + 1:i + 1])),
        ('flow up the riser into the upper tank (L/s)', lambda i: '%.2f' % np.nanmean(c['q_riser'][i - K + 1:i + 1])),
        ('flow from the return pipe into the lower tank (L/s)', lambda i: '%.2f' % np.nanmean(c['q_return'][i - K + 1:i + 1])),
        ('lower pool surface over the suction bore top (cm)', lambda i: '%+.1f' % (100 * (c['surf_mouth'][i] + 0.330))),
        ('upper pool surface over the return crest (cm)', lambda i: '%+.1f' % (100 * (c['level_upper'][i] - 0.267))),
        ('vapour (mL)', lambda i: '%.1f' % (1000 * c['vapour_L'][i])),
        ('torque (N·m)', lambda i: '%.1f' % c['torque'][i]),
        ('particles out of the box', lambda i: '%d' % c['n_out'][i])]
ts = [float(v) for v in sys.argv[2].split(',')]
idx = [int(np.argmin(np.abs(t - v))) for v in ts]
print('| t (s) | ' + ' | '.join('%g' % round(t[i], 2) for i in idx) + ' |')
print('|---|' + '---|' * len(idx))
for name, f in rows:
    print('| %s | ' % name + ' | '.join(f(i) for i in idx) + ' |')
