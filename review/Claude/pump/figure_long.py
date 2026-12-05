#!/usr/bin/env python3
"""Figure 2 of PUMP-2026-12-05.md: the 30 s run, from a series.py CSV written
with every frame (--every 1).  Flows are shown as 0.5 s means.
usage: figure_long.py <series.csv> <out.png>"""
import csv, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
BORE_TOP = -0.330      # top of the suction bore (pipe axis z -0.36, bore radius 0.03)
CREST = 0.267          # upper-pool level at which water first entered the return pipe (6.8 s)
# categorical slots in fixed order, restarted in each panel (each panel has its own key)
C1, C2, C3 = '#257de0', '#f47230', '#00b894'
INK, INK2, GRID, REF = '#191919', '#666666', '#e6e6e6', '#999999'

with open(src) as f:
    rows = list(csv.DictReader(f))
c = {k: np.array([float(r[k]) if r[k] not in ('', 'nan') else np.nan for r in rows]) for k in rows[0]}
t = c['t']


def mean_05(v):
    """0.5 s means of a per-frame quantity (frames 1..), plotted at the window's end"""
    k = int(round(0.5 / np.nanmedian(np.diff(t))))
    n = (len(v) - 1) // k
    vv = v[1:1 + n * k].reshape(n, k).mean(axis=1)
    return t[k:1 + n * k:k], vv


# (title, series, legend location): legends sit where the lines leave room
panels = [
    ('Water flow, 0.5 s means (L/s)',
     [('into the suction mouth', *mean_05(c['q_mouth']), C1),
      ('up the riser into the upper tank', *mean_05(c['q_riser']), C2),
      ('down the return pipe into the lower tank', *mean_05(c['q_return']), C3)], 'upper right'),
    ('Pool level above the critical height (cm)',
     [('lower pool surface over the suction bore top', t, 100.0 * (c['surf_mouth'] - BORE_TOP), C1),
      ('upper pool surface over the return-pipe crest', t, 100.0 * (c['level_upper'] - CREST), C2),
      ('lower pool, top of the dense water, over the bore top', t, 100.0 * (c['dense_lower'] - BORE_TOP), C3)],
     'upper left'),
    ('Particles, % of t = 0',
     [('straight suction bore (number density)', t, c['bore_npct'], C1),
      ('impeller region', t, c['impeller_pct'], C2)], 'upper right'),
    ('Eye pressure, median, 0.5 s means (kPa)',
     [(None, *mean_05(c['eye_p50']), C1)], None),
]

plt.rcParams.update({'font.size': 9, 'text.color': INK, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2})
fig, axs = plt.subplots(len(panels), 1, figsize=(7.2, 9.0), sharex=True)
t_reach = t[np.argmax(c['surf_mouth'] <= BORE_TOP)] if (c['surf_mouth'] <= BORE_TOP).any() else None
for ax, (title, series, legloc) in zip(axs, panels):
    for label, x, y, col in series:
        ax.plot(x, y, color=col, lw=2.0, solid_capstyle='round', label=label)
    ax.set_title(title, loc='left', fontsize=9.5, color=INK)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color('#bbbbbb')
    if legloc:
        ax.legend(loc=legloc, frameon=False, fontsize=8, handlelength=1.6)
    if t_reach is not None:
        ax.axvline(t_reach, color=REF, lw=0.8, ls='--', zorder=0)
    ax.set_xlim(0, max(30.0, t[-1]))
axs[1].axhline(0, color=REF, lw=0.8)
lo, hi = axs[1].get_ylim()
axs[1].set_ylim(lo, hi + 0.45 * (hi - lo))           # room for the key above the lines
axs[3].axhline(0, color=REF, lw=0.8)
if t_reach is not None:
    axs[0].annotate('lower pool reaches\nthe suction bore top', (t_reach, axs[0].get_ylim()[1]),
                    xytext=(4, -4), textcoords='offset points', fontsize=7.5, color=INK2, va='top')
# where the lower pool stops having any dense layer, say so at the end of that line
dl = c['dense_lower']
if np.isnan(dl[-1]) and (~np.isnan(dl)).any():
    j = np.where(~np.isnan(dl))[0][-1]
    axs[1].annotate('no dense water left\nafter %.1f s' % t[j], (t[j], 100.0 * (dl[j] - BORE_TOP)),
                    xytext=(6, 0), textcoords='offset points', fontsize=7.5, color=INK2, va='center')
axs[-1].set_xlabel('t (s)')
fig.subplots_adjust(left=0.09, right=0.97, top=0.97, bottom=0.06, hspace=0.36)
fig.savefig(out, dpi=130)
