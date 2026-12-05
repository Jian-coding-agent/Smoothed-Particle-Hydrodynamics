#!/usr/bin/env python3
"""Figure 1 of PUMP-2026-12-05.md from the pumpstat.py CSVs of the four runs.
usage: figure.py <dir with base.csv signfix.csv final_imp.csv final.csv> <out.png>"""
import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d, out = sys.argv[1], sys.argv[2]
# entity -> categorical slot, fixed (palette validated: light mode, 4 slots)
RUNS = [('final', 'fix, ramped', '#257de0'),
        ('final_imp', 'fix, impulsive', '#f47230'),
        ('base', 'HEAD', '#00b894'),
        ('signfix', 'C27 only', '#f2a600')]
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'


def load(name):
    with open(os.path.join(d, name + '.csv')) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


data = {n: load(n) for n, _, _ in RUNS}
panels = [
    ('Water in the impeller region, % of t = 0', lambda c: 100.0 * c['n_casing'] / c['n_casing'][0]),
    ('Eye pressure, median (kPa)', lambda c: c['eye_p50']),            # pumpstat: kPa
    ('Water drawn from the lower pool (L)', lambda c: c['L_lower'][0] - c['L_lower']),
]
plt.rcParams.update({'font.size': 9, 'text.color': INK, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2})
fig, axs = plt.subplots(len(panels), 1, figsize=(7.0, 7.6), sharex=True)
for k, (ax, (title, f)) in enumerate(zip(axs, panels)):
    for n, label, col in RUNS:
        c = data[n]
        y = f(c)
        ax.plot(c['t'], y, color=col, lw=2.0, solid_capstyle='round')
        # direct labels where the line ends are apart: the drained runs in the
        # top panel, the working ones in the bottom one
        if (k == 0) == (n in ('base', 'signfix')) and k in (0, len(panels) - 1):
            ax.annotate(label, (c['t'][-1], y[-1]), xytext=(6, 0), textcoords='offset points',
                        va='center', fontsize=8, color=INK)
    ax.set_title(title, loc='left', fontsize=9.5, color=INK)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color('#bbbbbb')
    ax.set_xlim(0, 2.0)
axs[1].axhline(0, color='#999999', lw=0.8)
axs[-1].set_xlabel('t (s)')
handles = [plt.Line2D([], [], color=col, lw=2.0) for _, _, col in RUNS]
fig.legend(handles, [l for _, l, _ in RUNS], loc='upper center', ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 0.995))
fig.subplots_adjust(left=0.09, right=0.84, top=0.92, bottom=0.07, hspace=0.32)
fig.savefig(out, dpi=130)
