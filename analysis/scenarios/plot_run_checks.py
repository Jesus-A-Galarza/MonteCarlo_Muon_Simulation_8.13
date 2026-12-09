"""Plot observed rates and a fixed-shielding spacing sensitivity example."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

base = Path(__file__).resolve().parent
result = json.loads((base/'run_checks.json').read_text())
spacing = json.loads((base/'spacing_curve.json').read_text())

ink = '#1a3042'
muted = '#4b6172'
teal = '#087a72'
blue = '#315da4'
orange = '#a65916'
grey = '#b7c3cd'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10.7, 'axes.labelcolor': ink,
    'xtick.color': ink, 'ytick.color': ink, 'text.color': ink, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.edgecolor': grey,
})
fig, (observed, model) = plt.subplots(1, 2, figsize=(11.3, 5.3))
fig.subplots_adjust(left=.158, right=.965, top=.745, bottom=.245, wspace=.32)
fig.text(.055, .954, 'What the CosmicWatch runs resolve',
         fontsize=22, fontweight='bold', va='top')
fig.text(.055, .868, '71,624 coincidence events across 127.16 live hours at three MIT sites',
         color=muted, fontsize=11.2, va='top')

groups = [('Baker repeat', 'Baker repeat', teal),
          ('Hayden / Baker', 'Hayden / Baker', blue),
          ('Junior Lab / Baker', 'Junior Lab / Baker', orange)]
methods = [
    ('All recorded coincidences', 'o', .18),
    ('Matched by local hour', 's', 0),
    ('Pulse height ≥ 40 mV', '^', -.18),
]
for index, (key, _, color) in enumerate(groups):
    data = [result['ratios'][key]['pressure_temperature'], result['clock_matched'][key],
            result['cuts'][key]['40']]
    for (_, marker, dy), value in zip(methods, data):
        q = value['ratio']
        lo, hi = value['ci95']
        observed.errorbar(q, 2-index+dy, xerr=[[q-lo], [hi-q]], marker=marker,
                          color=color, markersize=5, capsize=2.5, elinewidth=1.3,
                          markerfacecolor='white' if marker=='^' else color, linestyle='none')
observed.set(xlim=(.85,1.06), ylim=(-.48,2.49),
             yticks=[2,1,0], yticklabels=[g[1] for g in groups],
             xticks=[.85,.90,.95,1.,1.05], xlabel='Measured coincidence-rate ratio')
observed.tick_params(axis='y', length=0, pad=9)
observed.set_title('Recorded rate ratios', loc='left', fontweight='bold', pad=12)
observed.axvline(1, color=muted, linestyle=':', linewidth=1.1, zorder=0)
observed.xaxis.grid(True, color=grey, alpha=.34)
observed.spines['left'].set_visible(False)
fig.legend(handles=[Line2D([], [], linestyle='none', marker=m, color=ink,
                                 markerfacecolor='white' if m=='^' else ink, markersize=5.5,
                                 label=label) for label,m,_ in methods],
                loc='lower left', bbox_to_anchor=(.147,.080), ncol=3, fontsize=8.4,
                frameon=False, handletextpad=.3, columnspacing=1)

x = 10*(np.asarray(spacing['spacing_cm'])-3)
for key, linestyle, color, label in [('midplane', '-', ink, 'Scintillator midplanes'),
                                     ('finite_volume', '--', '#5ea3a6', 'Full scintillator volumes')]:
    model.plot(x, spacing[key]['ratios'], linestyle=linestyle, color=color,
               label=label, linewidth=1.8 if key=='midplane' else 1.2)
h = result['ratios']['Hayden / Baker']['pressure_temperature']['ratio']
j = result['ratios']['Junior Lab / Baker']['pressure_temperature']['ratio']
model.axhspan(h, j, color=blue, alpha=.26, linewidth=0, zorder=0)
model.axhline(1, color=muted, linestyle=':', linewidth=1.1, zorder=0)
model.set(xlim=(-1,7.7), ylim=(.845,1.035),
          xticks=[0,2,4,6], xlabel='Change from 30 mm spacing (mm)',
          yticks=[.85,.9,.95,1.], ylabel='Simulated rate / rate at 30 mm')
model.yaxis.grid(True, color=grey, alpha=.34)
model.set_title('Simulation at fixed shielding', loc='left', fontweight='bold', pad=12)
mid = spacing['midplane']['target_spacing_cm']
gap_example = 10*(np.mean([mid['Hayden / Baker'],mid['Junior Lab / Baker']])-3)
model.annotate('Simulated match to\nmeasured site ratios', xy=(gap_example, (h+j)/2),
               xytext=(1.35,.868), color=blue, fontsize=8.5, ha='left', va='center',
               arrowprops=dict(arrowstyle='-', color=blue, linewidth=1, shrinkA=2, shrinkB=1))
model.legend(loc='upper right', frameon=False, fontsize=8.5, handlelength=2.0, labelspacing=.45)

fig.text(.055, .035,
         'Rates use pressure and modeled atmospheric temperature corrections. Intervals show 95% counting uncertainty. '
         'The spacing scan assumes a 38 cm concrete slab.',
         fontsize=8.6, color=muted)
out = base.parents[1]/'output/cw_existing_data/CosmicWatch_Existing_Data_Checks.png'
fig.savefig(out, dpi=205, facecolor='white')
plt.close(fig)
