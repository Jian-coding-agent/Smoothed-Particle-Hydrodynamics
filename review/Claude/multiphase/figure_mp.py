#!/usr/bin/env python3
"""Figure of MULTIPHASE-2026-12-08.md, V20: pump_v6 with the multi-phase model.

usage: figure_mp.py <dir> <out.png>

<dir> holds, for each run below, <name>_stat.csv (review/Claude/pump/pumpstat.py
--csv) and <name>_mp.csv (pumpmp.py --csv)."""
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d, out = sys.argv[1], sys.argv[2]
# entity -> categorical slot, fixed (palette validated: light mode, 4 slots, adjacent pairs)
RUNS = [('closed', 'closed air, primed', '#257de0'),
        ('aircl', 'closed air, air in the loop', '#f47230'),
        ('open', 'open tanks', '#00b894'),
        ('pv10', 'open tanks, p_vap = -10 kPa', '#f2a600')]
SHORT = {'closed': 'closed, primed', 'aircl': 'closed, air in loop', 'open': 'open', 'pv10': 'open, -10 kPa'}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


data = {}
for n, _, _ in RUNS:
    st, mp = load(os.path.join(d, n + '_stat.csv')), load(os.path.join(d, n + '_mp.csv'))
    m = min(len(st['t']), len(mp['t']))
    if not np.allclose(st['t'][:m], mp['t'][:m]):
        raise SystemExit('%s: the two CSVs have different frames' % n)
    data[n] = {'t': mp['t'][:m], 'L_pump': mp['L_pump'][:m], 'L_lower': mp['L_lower'][:m],
               'eye_p50': st['eye_p50'][:m]}

panels = [
    ('Liquid in the pump: casing, volute and discharge bend (L)', lambda c: c['L_pump']),
    ('Eye pressure, median (kPa)', lambda c: c['eye_p50']),
    ('Water drawn from the lower pool (L)', lambda c: c['L_lower'][0] - c['L_lower']),
]
plt.rcParams.update({'font.size': 9, 'text.color': INK, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2})
fig, axs = plt.subplots(len(panels), 1, figsize=(7.4, 7.6), sharex=True)
for k, (ax, (title, f)) in enumerate(zip(axs, panels)):
    ends = []
    for n, label, col in RUNS:
        c = data[n]
        y = f(c)
        ax.plot(c['t'], y, color=col, lw=2.0, solid_capstyle='round')
        ends.append([c['t'][-1], y[-1], SHORT[n]])
    if k == 0:
        # direct labels at the line ends of the top panel; of two ends that share
        # an x, the lower label moves down to 7 % of the axis height below the other
        lo, hi = ax.get_ylim()
        gap = 0.07 * (hi - lo)
        ends.sort(key=lambda e: (round(e[0], 2), -e[1]))
        for i in range(1, len(ends)):
            if abs(ends[i][0] - ends[i - 1][0]) < 0.05 and ends[i - 1][1] - ends[i][1] < gap:
                ends[i][1] = ends[i - 1][1] - gap
        for x, yl, label in ends:
            ax.annotate(label, (x, yl), xytext=(6, 0), textcoords='offset points',
                        va='center', fontsize=8, color=INK, annotation_clip=False)
    ax.set_title(title, loc='left', fontsize=9.5, color=INK)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color('#bbbbbb')
    ax.set_xlim(0, 1.0)
axs[1].axhline(0, color='#999999', lw=0.8)
axs[-1].set_xlabel('t (s)')
handles = [plt.Line2D([], [], color=col, lw=2.0) for _, _, col in RUNS]
fig.legend(handles, [l for _, l, _ in RUNS], loc='upper center', ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 0.995))
fig.subplots_adjust(left=0.09, right=0.82, top=0.90, bottom=0.07, hspace=0.32)
fig.savefig(out, dpi=130)
print('wrote', out)
